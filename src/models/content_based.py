"""
src/models/content_based.py
===========================
Content-Based model: ürün metni (items.csv -> text_for_tfidf) üzerinde TF-IDF,
kullanıcı profili = kullanıcının train'de BEĞENDİĞİ (label == 1) ürünlerin TF-IDF
vektörlerinin ortalaması, skor = profil ile aday ürün arasındaki kosinüs benzerliği.

ItemKNNModel ile aynı arayüz:
    model = ContentBasedModel(max_df=0.3).fit(data["interaction_matrix"], load_item_texts("data"))
    model.score(uid, cands)                  # ham kosinüs skoru (evaluate() score_fn uyumlu)
    model.score_from_items(liked, cands)     # yeni kullanıcı (tercih formu)
    model.recommend_topk(...), recommend_from_items(...)
    model.save(dir) / ContentBasedModel.load(dir)

VERİ SIZINTISI GÜVENCESİ:
    Profil yalnızca fit()'e verilen train_matrix'ten (interaction_matrix = train, label == 1)
    kurulur. Val/test hedef ürünü hiçbir yerde profile girmez.

NOT: Ham skor kosinüstür ([0, 1]). Sözleşmedeki kullanıcı başına min-max normalizasyonu
CBContractAdapter (src/contract_cb.py) tarafında yapılır.
"""
import json
import time
import warnings
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.filtering import FILTERED_SCORE, apply_exclude_seen, validate_indices, validate_user


def load_item_texts(data_dir: str = "data") -> list:
    """items.csv -> item_idx sırasıyla `text_for_tfidf` listesi (Zeynep'in hazırladığı sütun)."""
    items = pd.read_csv(Path(data_dir) / "items.csv", usecols=["item_idx", "text_for_tfidf"])
    items = items.sort_values("item_idx").reset_index(drop=True)
    if not (items["item_idx"].to_numpy() == np.arange(len(items))).all():
        raise ValueError("items.csv item_idx'leri 0..n-1 aralığında ardışık olmalı.")
    return items["text_for_tfidf"].fillna("").tolist()


def load_dup_groups(data_dir: str = "data") -> np.ndarray:
    """items.csv -> item_idx sırasıyla `title_dup_group` (aynı başlığa sahip ürünler aynı grupta)."""
    items = pd.read_csv(Path(data_dir) / "items.csv", usecols=["item_idx", "title_dup_group"])
    items = items.sort_values("item_idx").reset_index(drop=True)
    return items["title_dup_group"].to_numpy(dtype=np.int64)


class ContentBasedModel:
    def __init__(self, max_features: int = 50000, ngram_range=(1, 2), min_df: int = 2,
                 max_df: float = 0.3, sublinear_tf: bool = True) -> None:
        self.params = dict(max_features=int(max_features), ngram_range=tuple(ngram_range),
                           min_df=int(min_df), max_df=float(max_df), sublinear_tf=bool(sublinear_tf))
        self.vectorizer = None
        self.X: Optional[sp.csr_matrix] = None   # (ürün x kelime) L2-normalize TF-IDF
        self.P: Optional[sp.csr_matrix] = None   # (kullanıcı x kelime) L2-normalize profil
        self.has_profile_mask: Optional[np.ndarray] = None
        self.dup_groups: Optional[np.ndarray] = None   # opsiyonel: item_idx -> title_dup_group
        self.fit_seconds = None

    # ------------------------------------------------------------------ eğitim
    def fit(self, train_matrix: sp.csr_matrix, texts, dup_groups=None) -> "ContentBasedModel":
        t0 = time.time()
        texts = list(texts)
        R = train_matrix.tocsr().astype(np.float32)
        if R.shape[1] != len(texts):
            raise ValueError(f"texts ({len(texts)}) ürün sayısıyla ({R.shape[1]}) eşleşmeli (item_idx sırasıyla).")
        R.data[:] = 1.0
        self.vectorizer = TfidfVectorizer(stop_words="english", dtype=np.float32, **self.params)
        self.X = self.vectorizer.fit_transform(texts).tocsr()
        self.P = normalize(R @ self.X).tocsr()
        self.has_profile_mask = np.diff(R.indptr) > 0
        if dup_groups is not None:
            dg = np.asarray(dup_groups, dtype=np.int64)
            if dg.shape != (R.shape[1],):
                raise ValueError("dup_groups uzunluğu ürün sayısına eşit olmalı.")
            self.dup_groups = dg
        self.fit_seconds = time.time() - t0
        return self

    @property
    def n_users(self) -> int: return self.P.shape[0]
    @property
    def n_items(self) -> int: return self.X.shape[0]

    def has_profile(self, uid: int) -> bool:
        """Kullanıcı bilinen mi VE train'de en az bir beğenisi var mı?"""
        return validate_user(uid, self.n_users, warn=False) and bool(self.has_profile_mask[int(uid)])

    # ------------------------------------------------------------------ skorlama
    def score(self, uid: int, cands: np.ndarray) -> np.ndarray:
        """Bir kullanıcı için aday ürünlerin HAM kosinüs skorları (evaluate() arayüzü).

        Bilinmeyen ürün -> FILTERED_SCORE (-1e9, en düşük). Bilinmeyen / profilsiz kullanıcı ->
        tüm geçerli adaylar 0.0 (hata yok; Popularity'ye düşme kararı adaptördedir).
        """
        cands_arr, valid = validate_indices(cands, self.n_items, name="item_idx")
        if cands_arr.size == 0:
            return np.empty(0, dtype=np.float64)
        out = np.full(cands_arr.shape, FILTERED_SCORE, dtype=np.float64)
        if not validate_user(uid, self.n_users, warn=False):
            warnings.warn(f"Bilinmeyen user_idx={uid}; Content-Based skorları 0.0 (profil yok).", stacklevel=2)
            out[valid] = 0.0
            return out
        if valid.any():
            out[valid] = (self.X[cands_arr[valid]] @ self.P[int(uid)].T).toarray().ravel()
        return out

    def score_from_items(self, liked_items, cands: np.ndarray) -> np.ndarray:
        """Eğitimde olmayan (yeni) kullanıcı: seçtiği oyunların ortalama TF-IDF profiline göre skor."""
        liked, lv = validate_indices(liked_items, self.n_items, name="item_idx")
        liked = np.unique(liked[lv])
        cands_arr, valid = validate_indices(cands, self.n_items, name="item_idx")
        if cands_arr.size == 0:
            return np.empty(0, dtype=np.float64)
        out = np.full(cands_arr.shape, FILTERED_SCORE, dtype=np.float64)
        if liked.size == 0:
            out[valid] = 0.0
            return out
        prof = normalize(sp.csr_matrix(self.X[liked].mean(axis=0)))
        if valid.any():
            out[valid] = (self.X[cands_arr[valid]] @ prof.T).toarray().ravel()
        return out

    def score_batch(self, users, cands2d, chunk: int = 1000) -> np.ndarray:
        """Hızlı toplu skor (n_users x n_cand); geçerli kullanıcı/ürünler için score() ile aynı."""
        users = np.asarray(users, dtype=np.int64); cands2d = np.asarray(cands2d, dtype=np.int64)
        n_c = cands2d.shape[1]; out = np.zeros(cands2d.shape, dtype=np.float32)
        for s in range(0, len(users), chunk):
            u, c = users[s:s + chunk], cands2d[s:s + chunk]
            out[s:s + chunk] = np.asarray(
                self.P[np.repeat(u, n_c)].multiply(self.X[c.ravel()]).sum(1)).reshape(len(u), n_c)
        return out

    # ------------------------------------------------------------------ öneri
    def _all_scores_user(self, uid: int) -> np.ndarray:
        return (self.X @ self.P[int(uid)].T).toarray().ravel().astype(np.float64)

    def _topk(self, scores: np.ndarray, k: int, exclude, dedupe: bool = False,
              sim_threshold: float = 0.7) -> list:
        scores = scores.copy()
        if exclude is not None and len(exclude) > 0:
            scores[np.asarray(exclude, dtype=np.int64)] = FILTERED_SCORE
        k = min(k, len(scores))
        if k <= 0:
            return []
        # Eşit skorlarda sıralama belirleyici olsun (sürüm/platform farkından bağımsız):
        # kararlı sıralama, eşitlikte küçük item_idx önce gelir.
        order = np.argsort(-scores, kind="stable")
        if not dedupe:
            idx = order[:k]
            return [(int(i), float(scores[i])) for i in idx if scores[i] > FILTERED_SCORE]
        # Tekilleştirme: skor sırasıyla ilerle; (a) aynı title_dup_group'tan ikinci ürünü ya da
        # (b) seçilmişlerden biriyle TF-IDF kosinüsü >= sim_threshold olan ürünü atla.
        pool = min(len(scores), max(300, k * 40))
        cand = order[:pool]
        chosen, used_groups = [], set()
        for i in cand:
            if scores[i] <= FILTERED_SCORE:
                break
            if self.dup_groups is not None and int(self.dup_groups[i]) in used_groups:
                continue
            if chosen and (self.X[int(i)] @ self.X[chosen].T).max() >= sim_threshold:
                continue
            chosen.append(int(i))
            if self.dup_groups is not None:
                used_groups.add(int(self.dup_groups[i]))
            if len(chosen) == k:
                break
        return [(i, float(scores[i])) for i in chosen]

    def recommend_topk(self, uid: int, k: int = 10, exclude_seen: bool = True,
                       seen_matrix: Optional[sp.csr_matrix] = None, mode: str = "live",
                       target_items=None, extra_exclude=None, dedupe: bool = False,
                       sim_threshold: float = 0.7) -> list:
        """Tüm ürünler arasından Top-K: [(item_idx, ham_skor), ...] (ItemKNNModel ile aynı imza + dedupe).

        dedupe=True: listede aynı title_dup_group'tan ve birbirine çok benzeyen (kosinüs >= sim_threshold)
        ürünlerin yalnızca en yüksek skorlusu kalır. Değerlendirme metriklerini etkilemez (aday havuzu
        üzerinde score() kullanılır); yalnızca kullanıcıya gösterilen Top-K listesini etkiler."""
        if exclude_seen and seen_matrix is None:
            raise ValueError("exclude_seen=True iken seen_matrix zorunludur (load_data()['seen_matrix']).")
        if not validate_user(uid, self.n_users, warn=True):
            raise ValueError(f"Bilinmeyen user_idx={uid}: recommend_from_items / Popularity kullanın.")
        scores = self._all_scores_user(uid)
        if exclude_seen:
            scores = apply_exclude_seen(scores, np.arange(self.n_items), uid, seen_matrix,
                                        mode=mode, target_items=target_items)
        return self._topk(scores, k, extra_exclude, dedupe, sim_threshold)

    def recommend_from_items(self, liked_items, k: int = 10, dedupe: bool = False,
                             sim_threshold: float = 0.7) -> list:
        """Yeni kullanıcı (tercih formu): seçtiği oyunlara benzer Top-K, seçtikleri hariç."""
        all_idx = np.arange(self.n_items)
        s = self.score_from_items(liked_items, all_idx)
        return self._topk(s, k, liked_items, dedupe, sim_threshold)

    # ------------------------------------------------------------------ kaydet / yükle
    def save(self, path: str) -> None:
        """Klasör: tfidf_items.npz, profiles.npz, vectorizer.joblib, params.json."""
        d = Path(path); d.mkdir(parents=True, exist_ok=True)
        sp.save_npz(d / "tfidf_items.npz", self.X)
        sp.save_npz(d / "profiles.npz", self.P)
        joblib.dump(self.vectorizer, d / "vectorizer.joblib")   # yeni ürün metni dönüştürmek için
        if self.dup_groups is not None:
            np.save(d / "dup_groups.npy", self.dup_groups)
        (d / "params.json").write_text(
            json.dumps({**self.params, "fit_seconds": self.fit_seconds}), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "ContentBasedModel":
        d = Path(path)
        p = json.loads((d / "params.json").read_text(encoding="utf-8"))
        fit_seconds = p.pop("fit_seconds", None)
        m = cls(**p)
        m.X = sp.load_npz(d / "tfidf_items.npz").tocsr()
        m.P = sp.load_npz(d / "profiles.npz").tocsr()
        m.vectorizer = joblib.load(d / "vectorizer.joblib")
        m.has_profile_mask = (m.P.getnnz(axis=1) > 0)
        if (d / "dup_groups.npy").exists():
            m.dup_groups = np.load(d / "dup_groups.npy")
        m.fit_seconds = fit_seconds
        return m

    def __repr__(self) -> str:
        v = None if self.X is None else self.X.shape[1]
        return f"ContentBasedModel(vocab={v}, params={self.params})"
