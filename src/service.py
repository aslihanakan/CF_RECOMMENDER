"""
src/service.py
==============
Backend'in kullanacağı öneri servisi (FastAPI'den bağımsız, tek başına test edilebilir).

Sorumluluklar:
  * Veriyi ve kayıtlı modelleri bir kez yükler (Popularity, Content-Based, varsa Item-kNN).
  * recommend_for_user(user_idx, k, dedupe)     : bilinen kullanıcı için Top-K (canlı mod: bilinen tüm ürünler çıkarılır)
  * recommend_from_items(item_idxs, k, dedupe)  : tercih formundan gelen yeni kullanıcı için Top-K
  * popular_items(k), search_items(q), get_item(idx) : ön yüz (tercih formu) yardımcıları

Skor birleştirme (README sözleşmesi, madde 5 ve 7):
  cf_known=True ürünlerde  alpha * CF + (1 - alpha) * CB,  cf_known=False ürünlerde yalnızca CB.
  Item-kNN kayıtlı değilse servis yalnızca Content-Based ile çalışır (source = "content_based").

Yedek (fallback) kuralları:
  * Bilinmeyen / aralık dışı user_idx          -> Popularity
  * Train'de beğenisi olmayan kullanıcı        -> Popularity
  * Tercih formunda geçerli oyun yoksa         -> Popularity
  * Aralık dışı item_idx tercihleri yok sayılır (uyarı listesi döner)
"""
from __future__ import annotations

import contextlib
import io
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.contract_cb import CBContractAdapter
from src.data_loader import load_data
from src.filtering import FILTERED_SCORE
from src.item_types import classify_items
from src.models.content_based import ContentBasedModel
from src.models.popularity import PopularityModel

SIM_THRESHOLD = 0.7        # dedupe benzerlik eşiği (ContentBasedModel ile aynı varsayılan)
MAX_K = 100


# CF modeli adı -> kayıtlı model klasörü (src.recommend.load_saved_adapters ile aynı adlar)
CF_FOLDERS = {"ALS": "mf", "Item-kNN": "itemknn"}


class RecommenderService:
    """Öneri servisi: Aslı'nın dondurulmuş hibriti (src.recommend.HybridModel) + sunum katmanı.

    cf_model="ALS" (varsayılan, ALS + CB, validation'da seçilen alpha=0,8) veya "Item-kNN" (alpha=0,6).
    alpha=None ise src.recommend.FROZEN_HYBRID_WEIGHTS'taki değer kullanılır. use_cf=False yalnızca Content-Based çalıştırır.
    Sunum katmanı (bu sınıf): ürün bilgisi, games_only, dedupe, arama, yedekler.
    """

    def __init__(self, data_dir: str = "data", models_dir: str = "saved_models",
                 alpha: Optional[float] = None, use_cf: bool = True, cf_model: str = "ALS") -> None:
        if cf_model not in CF_FOLDERS:
            raise ValueError(f"cf_model {sorted(CF_FOLDERS)} değerlerinden biri olmalı.")
        if alpha is not None and not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha 0 ile 1 arasında olmalı.")
        self.data_dir, self.models_dir = Path(data_dir), Path(models_dir)

        with contextlib.redirect_stdout(io.StringIO()):          # load_data özet yazdırıyor
            data = load_data(str(self.data_dir))
        self.R, self.seen = data["interaction_matrix"], data["seen_matrix"]
        self.n_users, self.n_items = self.R.shape

        items = pd.read_csv(self.data_dir / "items.csv").sort_values("item_idx").reset_index(drop=True)
        if not (items["item_idx"].to_numpy() == np.arange(len(items))).all():
            raise ValueError("items.csv item_idx'leri ardışık olmalı.")
        self.items = items
        self._titles_lower = items["title_clean"].fillna("").astype(str).str.lower().to_numpy()
        self._dup_group = items["title_dup_group"].to_numpy()
        self._pos_count = np.asarray(self.R.sum(axis=0)).ravel()
        self._all_items = np.arange(self.n_items, dtype=np.int64)
        self.item_type = classify_items(items)            # game / accessory / console / other
        self._is_game = self.item_type == "game"

        pop_path = self.models_dir / "popularity.pkl"
        cb_dir = self.models_dir / "content_based"
        if not pop_path.exists():
            raise FileNotFoundError(f"{pop_path} bulunamadı (saved_models/popularity.pkl gerekli).")
        if not (cb_dir / "params.json").exists():
            raise FileNotFoundError(f"{cb_dir} bulunamadı. Önce: python scripts/train_content_based.py")

        self.cf_name: Optional[str] = None
        self.hybrid = None
        self.cf_ad = None
        if use_cf and (self.models_dir / CF_FOLDERS[cf_model] / "params.json").exists():
            from src.recommend import FROZEN_HYBRID_WEIGHTS, HybridModel, load_saved_adapters   # ALS için implicit gerekir
            with contextlib.redirect_stdout(io.StringIO()):
                self.pop, self.cb_ad, adapters = load_saved_adapters(self.R, self.seen, str(self.models_dir), (cf_model,))
            self.cf_name, self.cf_ad = cf_model, adapters[cf_model]
            self.alpha = float(FROZEN_HYBRID_WEIGHTS[cf_model] if alpha is None else alpha)
            self.hybrid = HybridModel(self.cf_ad, self.cb_ad, self.alpha)
        else:
            if use_cf:
                warnings.warn(f"{cf_model} modeli bulunamadı ({self.models_dir / CF_FOLDERS[cf_model]}); yalnızca Content-Based çalışıyor.")
            with contextlib.redirect_stdout(io.StringIO()):
                self.pop = PopularityModel.load(str(pop_path))
            self.cb_ad = CBContractAdapter(
                model=ContentBasedModel.load(str(cb_dir)), popularity_model=self.pop, seen_matrix=self.seen,
                interaction_matrix=self.R, n_users=self.n_users, n_items=self.n_items)
            self.alpha = float(0.0 if alpha is None else alpha)
        self.cb = self.cb_ad.model

    # ------------------------------------------------------------------ yardımcılar
    @property
    def has_cf(self) -> bool:
        return self.hybrid is not None

    @staticmethod
    def _check_k(k) -> int:
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
            raise ValueError("k pozitif bir tam sayı olmalı.")
        return int(min(k, MAX_K))

    def _top_from_df(self, df: pd.DataFrame, k: int, dedupe: bool, games_only: bool = True) -> List[tuple]:
        vec = np.full(self.n_items, FILTERED_SCORE, dtype=np.float64)
        vec[df["item_idx"].to_numpy()] = df["score"].to_numpy()
        if games_only:
            vec[~self._is_game] = FILTERED_SCORE        # aksesuar / konsol / diğer ürünler listeye girmez
        return self.cb._topk(vec, k, None, dedupe, SIM_THRESHOLD)

    def _format(self, pairs: Sequence[tuple]) -> List[Dict]:
        out = []
        for rank, (i, s) in enumerate(pairs, 1):
            r = self.items.iloc[int(i)]
            price = r.get("price_filled")
            out.append({
                "rank": rank, "item_idx": int(i), "parent_asin": str(r["parent_asin"]),
                "title": str(r["title_clean"]), "item_type": str(self.item_type[int(i)]), "platform": str(r["sub_category"]), "store": str(r.get("store", "")),
                "price": None if pd.isna(price) else float(price),
                "image_url": None if pd.isna(r.get("image_url")) else str(r["image_url"]),
                "score": round(float(s), 4),
            })
        return out

    # ------------------------------------------------------------------ Popularity
    def popular_items(self, k: int = 10, dedupe: bool = True, games_only: bool = True) -> Dict:
        k = self._check_k(k)
        scores = np.asarray(self.pop.score(0, self._all_items), dtype=np.float64)
        if games_only:
            scores[~self._is_game] = FILTERED_SCORE
        top = self.cb._topk(scores, k, None, dedupe, SIM_THRESHOLD)
        lo, hi = (top[-1][1], top[0][1]) if top else (0, 1)
        pairs = [(i, (s - lo) / (hi - lo) if hi > lo else 0.0) for i, s in top]
        return {"source": "popularity", "warnings": [], "items": self._format(pairs)}

    # ------------------------------------------------------------------ bilinen kullanıcı
    def recommend_for_user(self, user_idx: int, k: int = 10, dedupe: bool = True, games_only: bool = True) -> Dict:
        """Canlı mod: kullanıcının bildiği tüm ürünler (label 0 ve 1) önerilerden çıkarılır."""
        k = self._check_k(k)
        if isinstance(user_idx, bool) or not isinstance(user_idx, (int, np.integer)):
            raise ValueError("user_idx tam sayı olmalı.")
        uid = int(user_idx)
        if not 0 <= uid < self.n_users:
            res = self.popular_items(k, dedupe, games_only)
            res["warnings"] = [f"Bilinmeyen user_idx={uid}; Popularity önerisi döndürüldü."]
            return res
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scorer = self.hybrid if self.has_cf else self.cb_ad
            df = scorer.score([uid], self._all_items, mode="live")[["item_idx", "score"]]
        if not self.cb.has_profile(uid):
            source = "popularity"      # train'de beğenisi yok: her iki model de popülerliğe düşer
        else:
            source = "hybrid" if self.has_cf else "content_based"
        notes = ["Kullanıcının eğitimde beğenisi yok; popülerlik tabanlı öneri."] if source == "popularity" else []
        return {"source": source, "warnings": notes, "items": self._format(self._top_from_df(df, k, dedupe, games_only))}

    # ------------------------------------------------------------------ yeni kullanıcı
    def recommend_from_items(self, item_idxs: Sequence[int], k: int = 10, dedupe: bool = True, games_only: bool = True) -> Dict:
        """Tercih formu: seçilen oyunlardan öneri; seçilen oyunlar çıktıda yer almaz."""
        k = self._check_k(k)
        try:
            raw = list(item_idxs)
        except TypeError:
            raise ValueError("item_idxs bir liste olmalı.")
        if any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in raw):
            raise ValueError("item_idxs yalnızca tam sayılardan oluşmalı.")
        valid = sorted({int(x) for x in raw if 0 <= int(x) < self.n_items})
        notes = []
        if len(valid) < len(set(int(x) for x in raw)):
            notes.append("Geçersiz item_idx değerleri yok sayıldı.")
        if not valid:
            res = self.popular_items(k, dedupe, games_only)
            res["warnings"] = notes + ["Geçerli oyun seçilmedi; Popularity önerisi döndürüldü."]
            return res
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scorer = self.hybrid if self.has_cf else self.cb_ad
            df = scorer.score_from_items(valid, self._all_items)[["item_idx", "score"]]
        uses_cf = self.has_cf and bool(self.cf_ad.item_cf_known[valid].any())   # seçilen oyunların hiçbiri CF'de yoksa yalnızca CB
        return {"source": "hybrid" if uses_cf else "content_based", "warnings": notes,
                "items": self._format(self._top_from_df(df, k, dedupe, games_only))}

    # ------------------------------------------------------------------ ön yüz yardımcıları
    def search_items(self, q: str, limit: int = 10, games_only: bool = True) -> List[Dict]:
        """Başlıkta arama (tercih formu için): eğitim popülerliğine göre sıralı, aynı başlık tekrarsız."""
        q = (q or "").strip().lower()
        if len(q) < 2:
            return []
        limit = self._check_k(limit)
        match = np.char.find(self._titles_lower.astype(str), q) >= 0
        if games_only:
            match &= self._is_game
        idx = np.where(match)[0]
        if idx.size == 0:
            return []
        idx = idx[np.argsort(-self._pos_count[idx], kind="stable")]
        seen_groups, picked = set(), []
        for i in idx:
            g = int(self._dup_group[i])
            if g in seen_groups:
                continue
            seen_groups.add(g); picked.append((int(i), 0.0))
            if len(picked) == limit:
                break
        res = self._format(picked)
        for r in res:
            r.pop("score"); r.pop("rank")
        return res

    def get_item(self, item_idx: int) -> Optional[Dict]:
        if isinstance(item_idx, bool) or not isinstance(item_idx, (int, np.integer)):
            raise ValueError("item_idx tam sayı olmalı.")
        if not 0 <= int(item_idx) < self.n_items:
            return None
        r = self._format([(int(item_idx), 0.0)])[0]
        r.pop("score"); r.pop("rank")
        return r

    def health(self) -> Dict:
        return {"status": "ok", "n_users": int(self.n_users), "n_items": int(self.n_items),
                "has_cf": self.has_cf, "cf_model": self.cf_name, "alpha": self.alpha}
