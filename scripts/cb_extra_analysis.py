"""
scripts/cb_extra_analysis.py  (yalnızca train + validation; TEST KULLANILMAZ)
Rapor için CB'ye ait ek ölçümler:
  A) Hedef ürünün eğitim popülerliğine göre HR@10 (Tablo 4.3 ile aynı kovalar; Popularity ve Item-kNN çapraz kontrol)
  B) Tam katalog Coverage@10 (10.000 val kullanıcısı, seed 42, bilinen ürünler filtreli; dedupe açık/kapalı)
  C) Tercih formu (3/4/5 oyun, 5.000 kullanıcı, seed 42): CB, Item-kNN ve Item-kNN+CB hibriti, ortak evaluate() ile
"""
import io, contextlib, sys, time, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from src.contract import ContractAdapter
from src.contract_cb import CBContractAdapter
from src.data_loader import N_ITEMS, N_USERS, load_data
from src.evaluation import evaluate
from src.models.content_based import ContentBasedModel
from src.models.item_knn import ItemKNNModel
from src.models.popularity import PopularityModel

with contextlib.redirect_stdout(io.StringIO()):
    data = load_data(str(ROOT / "data"))
R, seen, vc, cold = data["interaction_matrix"], data["seen_matrix"], data["val_candidates"], data["cold_items"]
pop = PopularityModel.load(str(ROOT / "saved_models/popularity.pkl"))
knn = ItemKNNModel.load(str(ROOT / "saved_models/itemknn"))
cb = ContentBasedModel.load(str(ROOT / "saved_models/content_based"))
pos_cnt = np.asarray(R.sum(axis=0)).ravel()
out = {}
STAGES = set(sys.argv[1:]) or {"A", "B_knn", "B_cb", "B_dd", "C"}

# ---------------------------------------------------------------- A) popülerlik kovaları
print("A) HR@10 - hedef ürünün eğitim popülerliğine göre")
buckets = {"Cold (0)": (0, 0), "Tail (1-23)": (1, 23), "Mid (24-111)": (24, 111), "Head (112-1901)": (112, 10**9)}
tp = {u: pos_cnt[int(c[0])] for u, c in vc.items()}
rowsA = []
SKIP_A = (ROOT / "results/cb_popularity_buckets_val.csv").exists()
for name, (lo, hi) in ({} if (SKIP_A or "A" not in STAGES) else buckets).items():
    sub = {u: vc[u] for u in vc if lo <= tp[u] <= hi}
    row = {"bucket": name, "users": len(sub)}
    for mname, fn in [("Popularity", pop.score), ("kNN pw=0.01", knn.score), ("CB", cb.score)]:
        row[mname] = evaluate(fn, sub, cold_items=None, verbose=False)["overall"]["hit_rate"]
    rowsA.append(row); print("  ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
if not SKIP_A: pd.DataFrame(rowsA).to_csv(ROOT / "results/cb_popularity_buckets_val.csv", index=False)

# ---------------------------------------------------------------- B) tam katalog coverage
print("B) Tam katalog Coverage@10 (10.000 val kullanıcısı, seed 42)")
users_all = np.array(sorted(vc.keys())); rng = np.random.default_rng(42)
samp = rng.choice(users_all, 10000, replace=False)
order = np.argsort(-pos_cnt, kind="stable"); top100 = set(order[:100].tolist())
def cov(rec_fn):
    items = []
    for n_, u in enumerate(samp):
        items += [i for i, _ in rec_fn(int(u))]
        if n_ % 2000 == 0: print("      ilerleme", n_, flush=True)
    uniq = len(set(items)); share = np.mean([i in top100 for i in items])
    return uniq, 100 * uniq / N_ITEMS, 100 * share
rowsB = []
covfile = ROOT / "results/cb_full_catalog_coverage_val.csv"
prev = pd.read_csv(covfile).to_dict("records") if covfile.exists() else []
for key, name, fn in [("B_knn", "kNN pw=0.01 (çapraz kontrol)", lambda u: knn.recommend_topk(u, k=10, seen_matrix=seen)),
                      ("B_cb", "CB", lambda u: cb.recommend_topk(u, k=10, seen_matrix=seen)),
                      ("B_dd", "CB dedupe=True", lambda u: cb.recommend_topk(u, k=10, seen_matrix=seen, dedupe=True))]:
    if key not in STAGES: continue
    t = time.time(); u_, c_, s_ = cov(fn)
    prev = [r for r in prev if r["model"] != name] + [{"model": name, "unique_items": u_, "coverage_pct": round(c_, 2), "share_top100_pct": round(float(s_), 2)}]
    print("  ", prev[-1], f"{time.time()-t:.0f}s", flush=True)
    pd.DataFrame(prev).to_csv(covfile, index=False)

# ---------------------------------------------------------------- C) tercih formu
print("C) Tercih formu (5.000 kullanıcı, seed 42)")
indptr, indices = R.indptr, R.indices
npos = np.diff(indptr)
eligible = sorted(u for u in vc if npos[u] >= 5)
kw = dict(popularity_model=pop, seen_matrix=seen, interaction_matrix=R, n_users=N_USERS, n_items=N_ITEMS)
cf_ad, cb_ad = ContractAdapter(model=knn, **kw), CBContractAdapter(model=cb, **kw)
rowsC = []
for n_games in ((3, 4, 5) if "C" in STAGES else ()):
    rng = np.random.default_rng(42)
    sampled = rng.choice(eligible, 5000, replace=False).tolist()
    cands_d = {int(u): vc[int(u)] for u in sampled}; row = {int(u): i for i, u in enumerate(sampled)}
    M = {k: np.zeros((5000, 100)) for k in ("pop", "knn", "cb", "hyb")}
    for i, u in enumerate(sampled):
        c = np.asarray(vc[int(u)]); liked = rng.choice(indices[indptr[u]:indptr[u+1]], n_games, replace=False)
        M["knn"][i] = knn.score_from_items(liked, c); M["cb"][i] = cb.score_from_items(liked, c)
        dcf, dcb = cf_ad.score_from_items(liked, c), cb_ad.score_from_items(liked, c)
        assert (dcf.item_idx.values == c).all() and (dcb.item_idx.values == c).all()
        M["hyb"][i] = np.where(dcb.cf_known.values, 0.7 * dcf.score.values + 0.3 * dcb.score.values, dcb.score.values)
    res = {"n_games": n_games}
    res["Popularity"] = evaluate(pop.score, cands_d, cold_items=cold, verbose=False)["overall"]
    for k, lab in [("knn", "Item-kNN pw=0.01"), ("cb", "Content-Based"), ("hyb", "Item-kNN+CB (alpha=0.7)")]:
        res[lab] = evaluate(lambda uid, _c, k=k: M[k][row[uid]], cands_d, cold_items=cold, verbose=False)["overall"]
    for lab in ("Popularity", "Item-kNN pw=0.01", "Content-Based", "Item-kNN+CB (alpha=0.7)"):
        rowsC.append({"n_games": n_games, "model": lab, "hr10": round(res[lab]["hit_rate"], 4), "ndcg10": round(res[lab]["ndcg"], 4)})
        print("  ", rowsC[-1], flush=True)
if rowsC: pd.DataFrame(rowsC).to_csv(ROOT / "results/cb_onboarding_val.csv", index=False)