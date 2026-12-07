"""
src/contract_cb.py
Content-Based modelini ortak hibrit sözleşmesine (README §5) bağlayan adaptör.

ContractAdapter (CF) ile aynı girdi/çıktı biçimi: [user_idx, item_idx, score, cf_known].
CF'den farkları (sözleşme madde 5 ve 7):
  * CB her ürünü tanır: cf_known=False ürünler DE skorlanır.
  * Min-max normalizasyonu TÜM geçerli adaylar üzerinde yapılır (cf_known=False dahil).
  * `cf_known` sütunu yalnızca bilgi içindir (hibrit birleştirmede CF'nin bildiği ürünleri
    ayırt etmek için); ContractAdapter ile birebir aynı değerleri taşır.
  * Bilinmeyen kullanıcı VEYA train'de hiç beğenisi olmayan kullanıcı: Popularity'ye düşer.
  * Geçersiz item_idx (aralık dışı): en düşük skor (0.0), cf_known=False.
"""
import warnings
from typing import Dict, Optional, Sequence, Union

import numpy as np
import pandas as pd

from src.contract import CONTRACT_COLUMNS, ContractAdapter
from src.filtering import FILTERED_SCORE, apply_exclude_seen, validate_indices


class CBContractAdapter(ContractAdapter):
    """ContractAdapter'ın yardımcılarını (doğrulama, aday çözümleme, cf_known, normalize) yeniden kullanır."""

    def _filter_seen(self, uid, u_cands, valid_item_mask, mode, u_target):
        """Bilinen ürünleri adaylardan çıkarır (offline modda hedef korunur)."""
        dummy = np.zeros(len(u_cands), dtype=np.float64)
        if np.all(valid_item_mask):
            dummy = apply_exclude_seen(dummy, u_cands, uid, self.seen_matrix, mode=mode, target_items=u_target)
        elif np.any(valid_item_mask):
            sub = apply_exclude_seen(np.zeros(int(valid_item_mask.sum())), u_cands[valid_item_mask], uid,
                                     self.seen_matrix, mode=mode, target_items=u_target)
            dummy[valid_item_mask] = sub
        keep = dummy != FILTERED_SCORE
        return u_cands[keep], valid_item_mask[keep]

    def _finish(self, u_cands, valid_item_mask, raw_valid):
        """raw_valid: geçerli adayların ham skorları -> [0,1]; geçersizler 0.0; cf_known bilgisi."""
        scores = np.zeros(len(u_cands), dtype=np.float64)
        if np.any(valid_item_mask):
            scores[valid_item_mask] = self._normalize_known(np.asarray(raw_valid, dtype=np.float64))
        cf_known = np.zeros(len(u_cands), dtype=bool)
        if np.any(valid_item_mask):
            cf_known[valid_item_mask] = self.item_cf_known[u_cands[valid_item_mask]]
        return scores, cf_known

    def score(self, users, candidates, mode: str = "live", target_items: Optional[object] = None) -> pd.DataFrame:
        if mode not in ("live", "offline"):
            raise ValueError(f"mode 'live' veya 'offline' olmalıdır; alınan: {mode!r}")
        if mode == "offline" and target_items is None:
            raise ValueError("mode='offline' iken target_items verilmelidir (None olamaz).")

        users_arr, valid_users = validate_indices(users, self.n_users, name="user_idx", warn=True)
        if users_arr.size == 0:
            return self._empty_df()
        per_user = self._resolve_candidates_per_user(users_arr, candidates)
        if per_user is None:
            return self._empty_df()

        ou, oi, os_, ok = [], [], [], []
        n_batch = len(users_arr)
        for i in range(n_batch):
            uid = int(users_arr[i]); is_valid_user = bool(valid_users[i])
            u_cands, valid_item_mask = validate_indices(per_user[i], self.n_items, name="item_idx", warn=True)
            if u_cands.size == 0:
                continue
            if is_valid_user:
                u_target = self._resolve_user_target(target_items, i, uid, n_batch) if mode == "offline" else None
                u_cands, valid_item_mask = self._filter_seen(uid, u_cands, valid_item_mask, mode, u_target)
                if u_cands.size == 0:
                    continue
            else:
                warnings.warn(f"Bilinmeyen kullanıcı (user_idx={uid}); Popularity modeline düşülüyor.",
                              UserWarning, stacklevel=2)

            valid_cands = u_cands[valid_item_mask]
            if valid_cands.size:
                if is_valid_user and self.model.has_profile(uid):
                    raw = self.model.score(uid, valid_cands)
                else:   # bilinmeyen kullanıcı ya da train'de beğenisi olmayan kullanıcı -> Popularity
                    raw = self.popularity_model.score(0, valid_cands)
            else:
                raw = np.empty(0)
            s, known = self._finish(u_cands, valid_item_mask, raw)
            ou.append(np.full(len(u_cands), uid, dtype=np.int64)); oi.append(u_cands.astype(np.int64, copy=False))
            os_.append(s); ok.append(known)

        if not ou:
            return self._empty_df()
        return pd.DataFrame({"user_idx": np.concatenate(ou), "item_idx": np.concatenate(oi),
                             "score": np.concatenate(os_), "cf_known": np.concatenate(ok)},
                            columns=CONTRACT_COLUMNS)

    def score_from_items(self, item_idxs: Sequence[int], candidates: Sequence[int]) -> pd.DataFrame:
        """Yeni kullanıcı (tercih formu): user_idx = -1. Geçerli seçim yoksa Popularity'ye düşer."""
        liked_arr, lv = validate_indices(item_idxs, self.n_items, name="item_idx", warn=True)
        cands_arr, valid_mask = validate_indices(candidates, self.n_items, name="item_idx", warn=True)
        if cands_arr.size == 0:
            return self._empty_df()
        valid_liked = liked_arr[lv]
        if valid_liked.size > 0:
            keep = ~np.isin(cands_arr, valid_liked)
            cands_arr, valid_mask = cands_arr[keep], valid_mask[keep]
            if cands_arr.size == 0:
                return self._empty_df()
        valid_cands = cands_arr[valid_mask]
        if valid_cands.size == 0:
            raw = np.empty(0)
        elif valid_liked.size == 0:
            warnings.warn("score_from_items: Geçerli seçilen ürün kalmadı; Popularity modeline düşülüyor.",
                          UserWarning, stacklevel=2)
            raw = self.popularity_model.score(0, valid_cands)
        else:
            raw = self.model.score_from_items(valid_liked, valid_cands)
        s, known = self._finish(cands_arr, valid_mask, raw)
        return pd.DataFrame({"user_idx": np.full(len(cands_arr), -1, dtype=np.int64),
                             "item_idx": cands_arr.astype(np.int64, copy=False),
                             "score": s, "cf_known": known}, columns=CONTRACT_COLUMNS)
