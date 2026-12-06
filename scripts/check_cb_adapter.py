"""
scripts/check_cb_adapter.py  (yalnızca train + validation; test KULLANILMAZ)
 1. CBContractAdapter'ı tüm val kullanıcılarında çalıştırır: satır sayısı, NaN/inf, [0,1], süre.
 2. evaluate() ile ham ContentBasedModel.score referansıyla karşılaştırır (regresyon).
 3. Hibrit ön izleme: alpha * CF + (1-alpha) * CB (cf_known=False -> yalnızca CB), alpha 0..1 / 0,1 adım, VAL.
"""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from src.contract import ContractAdapter
from src.contract_cb import CBContractAdapter
from src.data_loader import N_ITEMS, N_USERS, load_data
from src.evaluation import evaluate
from src.models.content_based import ContentBasedModel, load_item_texts
from src.models.item_knn import ItemKNNModel
from src.models.popularity import PopularityModel

data = load_data(str(ROOT / "data")); vc = data["val_candidates"]
pop = PopularityModel.load(str(ROOT / "saved_models/popularity.pkl"))
knn = ItemKNNModel.load(str(ROOT / "saved_models/itemknn"))
cb = ContentBasedModel(max_df=0.3).fit(data["interaction_matrix"], load_item_texts(str(ROOT / "data")))
kw = dict(popularity_model=pop, seen_matrix=data["seen_matrix"], interaction_matrix=data["interaction_matrix"],
          n_users=N_USERS, n_items=N_ITEMS)
cb_ad, cf_ad = CBContractAdapter(model=cb, **kw), ContractAdapter(model=knn, **kw)

uids = list(vc.keys()); cand2d = np.array([vc[u] for u in uids], dtype=np.int64); tg = cand2d[:, 0].tolist()
def run(ad):
    dfs = []; t = time.time()
    for s in range(0, len(uids), 5000):
        dfs.append(ad.score(uids[s:s+5000], cand2d[s:s+5000], mode="offline", target_items=tg[s:s+5000]))
    return pd.concat(dfs, ignore_index=True), time.time() - t
df_cb, t_cb = run(cb_ad); df_cf, t_cf = run(cf_ad)
exp = len(uids) * 100
sc = df_cb.score.to_numpy()
print(f"CB adaptör: {len(df_cb):,} satır (beklenen {exp:,}) | {t_cb:.1f}s ({t_cb*1000/len(uids):.2f} ms/kul) | "
      f"NaN={np.isnan(sc).sum()} inf={np.isinf(sc).sum()} [0,1] dışı={((sc<0)|(sc>1)).sum()} | cf_known=False satır={(~df_cb.cf_known).sum():,}")
assert len(df_cb) == exp and len(df_cf) == exp
assert (df_cb.item_idx.to_numpy() == cand2d.ravel()).all()

S_cb = sc.reshape(len(uids), 100); S_cf = df_cf.score.to_numpy().reshape(len(uids), 100)
known = df_cb.cf_known.to_numpy().reshape(len(uids), 100)
row = {u: i for i, u in enumerate(uids)}
mk = lambda M: (lambda uid, c: M[row[uid]])
ev = lambda fn: evaluate(fn, vc, cold_items=data["cold_items"], user_activity=data["user_activity"], verbose=False)

ref = ev(cb.score)["overall"]; adp = ev(mk(S_cb))["overall"]
print(f"Regresyon  ham CB: HR={ref['hit_rate']:.6f} NDCG={ref['ndcg']:.6f} | adaptör: HR={adp['hit_rate']:.6f} NDCG={adp['ndcg']:.6f} "
      f"| |dHR|={abs(ref['hit_rate']-adp['hit_rate']):.6f}")

rows = []
for a in np.round(np.arange(0, 1.01, 0.1), 1):
    H = np.where(known, a * S_cf + (1 - a) * S_cb, S_cb)     # sözleşme madde 7
    r = ev(mk(H)); o = r["overall"]
    rows.append(dict(alpha=float(a), hr=o["hit_rate"], ndcg=o["ndcg"], coverage_pct=o["coverage_pct"],
                     hr_low=r["activity"]["low"]["hit_rate"], hr_high=r["activity"]["high"]["hit_rate"]))
    print(f"alpha={a:.1f}  HR@10={o['hit_rate']:.4f}  NDCG@10={o['ndcg']:.4f}  Cov={o['coverage_pct']:.1f}%")
pd.DataFrame(rows).to_csv(ROOT / "results/hybrid_preview_val.csv", index=False)
