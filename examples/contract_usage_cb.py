"""
examples/contract_usage_cb.py
=============================
Content-Based modelinin CBContractAdapter ile uçtan uca kullanımı ve CF ile hibrit birleştirme örneği.
Yalnızca train ve validation kullanılır (test KULLANILMAZ).

Çalıştırma (proje kökünden):
    python examples/contract_usage_cb.py
Gereken kayıtlı modeller: saved_models/popularity.pkl, saved_models/itemknn/, saved_models/content_based/
(content_based yoksa bu betik eğitip kaydeder).
"""
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.contract import ContractAdapter
from src.contract_cb import CBContractAdapter
from src.data_loader import N_ITEMS, N_USERS, load_data
from src.models.content_based import ContentBasedModel, load_dup_groups, load_item_texts
from src.models.item_knn import ItemKNNModel
from src.models.popularity import PopularityModel


def hybrid_merge(df_cf: pd.DataFrame, df_cb: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Sözleşme md.7: cf_known=True -> alpha*CF + (1-alpha)*CB ; cf_known=False -> yalnızca CB."""
    m = df_cb.merge(df_cf[["user_idx", "item_idx", "score"]], on=["user_idx", "item_idx"],
                    how="left", suffixes=("_cb", "_cf"))
    use_cf = m["cf_known"].to_numpy() & m["score_cf"].notna().to_numpy()
    m["score"] = np.where(use_cf, alpha * m["score_cf"].fillna(0.0) + (1 - alpha) * m["score_cb"], m["score_cb"])
    return m[["user_idx", "item_idx", "score", "cf_known"]]


def main() -> None:
    print("=" * 75)
    print("CBContractAdapter KULLANIM ÖRNEĞİ")
    print("=" * 75)
    data_dir = PROJECT_ROOT / "data"
    data = load_data(str(data_dir))
    pop = PopularityModel.load(str(PROJECT_ROOT / "saved_models" / "popularity.pkl"))
    knn = ItemKNNModel.load(str(PROJECT_ROOT / "saved_models" / "itemknn"))

    cb_dir = PROJECT_ROOT / "saved_models" / "content_based"
    if (cb_dir / "params.json").exists():
        cb = ContentBasedModel.load(str(cb_dir))
    else:
        cb = ContentBasedModel(max_df=0.3).fit(data["interaction_matrix"], load_item_texts(str(data_dir)),
                                               load_dup_groups(str(data_dir)))
        cb.save(str(cb_dir))
    print(f"  CB modeli: {cb}")

    kw = dict(popularity_model=pop, seen_matrix=data["seen_matrix"],
              interaction_matrix=data["interaction_matrix"], n_users=N_USERS, n_items=N_ITEMS)
    cb_ad, cf_ad = CBContractAdapter(model=cb, **kw), ContractAdapter(model=knn, **kw)

    vc = data["val_candidates"]
    users = sorted(vc.keys())[:5]
    cands = np.array([vc[u] for u in users], dtype=np.int64)
    targets = cands[:, 0].tolist()

    # A) Offline: validation, 5 kullanıcı
    print("\n[A] Offline score(): 5 kullanıcı x 100 aday")
    df_cb = cb_ad.score(users, cands, mode="offline", target_items=targets)
    print(f"  satır={len(df_cb)}, sütunlar={list(df_cb.columns)}, skor aralığı=[{df_cb.score.min():.1f}, {df_cb.score.max():.1f}]")
    print(f"  cf_known=False satır sayısı (CB bunları da skorlar): {(~df_cb.cf_known).sum()}")

    # B) Hibrit birleştirme (alpha burada yalnızca örnektir; gerçek alpha validation'da seçilir)
    print("\n[B] Hibrit birleştirme örneği (alpha=0.7, yalnızca gösterim)")
    df_cf = cf_ad.score(users, cands, mode="offline", target_items=targets)
    hyb = hybrid_merge(df_cf, df_cb, alpha=0.7)
    u0 = users[0]
    print(hyb[hyb.user_idx == u0].sort_values("score", ascending=False).head(5).to_string(index=False))

    # C) Canlı mod
    print("\n[C] Canlı mod: bilinen ürünler otomatik çıkarılır")
    seen = data["seen_matrix"]
    known = seen.indices[seen.indptr[u0]:seen.indptr[u0 + 1]]
    live_c = np.concatenate([known[:2], vc[u0][:10]])
    df_live = cb_ad.score([u0], live_c, mode="live")
    print(f"  girdi={len(live_c)} (2 bilinen + 10 aday) -> çıktı={len(df_live)}")

    # D) Yeni kullanıcı (tercih formu)
    print("\n[D] Yeni kullanıcı: 3 seçilen oyun (user_idx = -1)")
    chosen = [0, 10, 25]
    df_new = cb_ad.score_from_items(chosen, np.concatenate([chosen, vc[u0][:15]]))
    print(f"  user_idx değerleri={df_new.user_idx.unique().tolist()}, seçilen oyunlar çıktıda yok={not np.isin(chosen, df_new.item_idx).any()}")
    items = pd.read_csv(data_dir / "items.csv").set_index("item_idx")
    print("  Tercih formundan Top-5 öneri (tekilleştirilmiş):")
    for i, s in cb.recommend_from_items(chosen, k=5, dedupe=True):
        print(f"    {s:.3f}  {str(items.at[i, 'title_clean'])[:70]}")

    # E) Bilinmeyen kullanıcı -> Popularity
    print("\n[E] Bilinmeyen kullanıcı: Popularity'ye düşer (uyarı beklenir)")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        df_unk = cb_ad.score([N_USERS + 10], vc[u0][:20], mode="live")
    print(f"  satır={len(df_unk)}, uyarı sayısı={len(w)}")
    print("=" * 75)


if __name__ == "__main__":
    main()
