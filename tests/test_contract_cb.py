"""tests/test_contract_cb.py -- CBContractAdapter + ContentBasedModel doğrulama (pytest gerektirmez, test seti kullanılmaz)."""
import io, os, sys, tempfile, warnings, contextlib
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from src.contract import CONTRACT_COLUMNS
from src.contract_cb import CBContractAdapter
from src.data_loader import N_ITEMS, N_USERS, load_data
from src.models.content_based import ContentBasedModel, load_item_texts, load_dup_groups
from src.models.popularity import PopularityModel

P = F = 0
def check(c, name, d=""):
    global P, F
    P += bool(c); F += (not c); print(f"  [{'GECTI' if c else 'KALDI'}] {name}" + (f" -> {d}" if d and not c else ""))
def quiet(fn, *a, **k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); out = fn(*a, **k)
    return out, [str(x.message) for x in w]

with contextlib.redirect_stdout(io.StringIO()):
    data = load_data(os.path.join(ROOT, "data"))
R, seen, vc = data["interaction_matrix"], data["seen_matrix"], data["val_candidates"]
cb = ContentBasedModel(max_df=0.3).fit(R, load_item_texts(os.path.join(ROOT, "data")), load_dup_groups(os.path.join(ROOT, "data")))
pop = PopularityModel().fit(R)
ad = CBContractAdapter(model=cb, popularity_model=pop, seen_matrix=seen, interaction_matrix=R, n_users=N_USERS, n_items=N_ITEMS)
U = sorted(vc)[0]; c = np.asarray(vc[U]); tgt = int(c[0])

print("[1] Çıktı biçimi ve aralık")
df = ad.score([U], c, mode="offline", target_items=[tgt])
check(list(df.columns) == CONTRACT_COLUMNS, "sütunlar")
check(len(df) == 100 and df.score.between(0, 1).all(), "100 satır, skorlar [0,1]")
check(df.score.max() == 1.0 and df.score.min() == 0.0, "min-max uçları 0 ve 1")
cold_pool = np.array([i for i in range(N_ITEMS) if not ad.item_cf_known[i]][:5])
dfc = ad.score([U], np.concatenate([c[:20], cold_pool]), mode="offline", target_items=[tgt])
check((~dfc.cf_known).sum() == 5 and (dfc[~dfc.cf_known].score > 0).any(), "cf_known=False ürünler CB tarafından SKORLANIYOR (sözleşme md.5)")

print("[2] Seen filtresi")
us = seen.indices[seen.indptr[U]:seen.indptr[U+1]]
dl = ad.score([U], np.concatenate([us[:2], c[:10]]), mode="live")
check(len(dl) == 10 and not np.isin(us, dl.item_idx).any(), "canlı: bilinen ürünler çıkarıldı")
do = ad.score([U], c, mode="offline", target_items=[tgt])
check(tgt in do.item_idx.values, "offline: hedef korunuyor")
try: ad.score([U], c, mode="offline"); check(False, "offline target_items yoksa ValueError")
except ValueError: check(True, "offline target_items yoksa ValueError")

print("[3] Bilinmeyen / sınır durumlar")
d1, w = quiet(ad.score, [N_USERS + 5], c[:20], mode="live")
check(len(d1) == 20 and d1.score.between(0, 1).all() and len(w) >= 1, "bilinmeyen kullanıcı: çökmez, uyarı, Popularity skorları")
ref = pop.score(0, c[:20]); ex = (ref - ref.min()) / (ref.max() - ref.min())
check(np.allclose(np.sort(d1.score.values), np.sort(ex)), "bilinmeyen kullanıcı skorları = normalize Popularity")
noprof = [u for u in vc if not cb.has_profile(u)][0]
d2 = ad.score([noprof], vc[noprof], mode="offline", target_items=[int(vc[noprof][0])])
check(len(d2) == 100 and d2.score.std() > 0, "train'de beğenisi olmayan kullanıcı: Popularity'ye düşüyor (sıfır skor yok)")
d3, w = quiet(ad.score, [U], np.array([N_ITEMS + 3, -1, 7, 9]), mode="live")
bad = d3[d3.item_idx.isin([N_ITEMS + 3, -1])] if len(d3) else d3
check(len(d3) == 4 and (bad.score == 0).all() and (~bad.cf_known).all() and len(w) >= 1, "geçersiz item_idx: skor 0, cf_known=False, uyarı")
check(ad.score([U], np.array([], dtype=np.int64)).empty and ad.score([], c).empty, "boş aday / boş kullanıcı -> boş tablo")
try: ad.score([U], np.array([1.5])); check(False, "float item_idx TypeError")
except TypeError: check(True, "float item_idx TypeError")
d4 = ad.score([U], np.array([c[1]]), mode="offline", target_items=[tgt])
check(len(d4) == 1 and d4.score.iloc[0] == 0.0, "tek aday -> skor 0")

print("[4] score_from_items (yeni kullanıcı)")
chosen = [int(x) for x in R.indices[R.indptr[U]:R.indptr[U+1]][:3]]
pool = np.concatenate([chosen, c[:30]])
d5 = ad.score_from_items(chosen, pool)
check(set(d5.user_idx) == {-1} and not np.isin(chosen, d5.item_idx).any() and len(d5) == 30, "user_idx=-1, seçilen oyunlar çıktıda yok")
check(d5.score.between(0, 1).all() and d5.score.max() == 1.0, "skorlar [0,1]")
d6, w = quiet(ad.score_from_items, [N_ITEMS + 9, -3], c[:20])
check(len(d6) == 20 and len(w) >= 1 and d6.score.std() > 0, "geçerli oyun yok -> Popularity fallback + uyarı")
check(ad.score_from_items(chosen, np.array([], dtype=np.int64)).empty, "boş aday -> boş tablo")
rec = cb.recommend_from_items(chosen, k=10)
check(len(rec) == 10 and not np.isin([i for i, _ in rec], chosen).any(), "recommend_from_items: 10 öneri, seçilenler hariç")

print("[5] Model: leak güvencesi, kayıt")
full = cb.recommend_topk(U, k=N_ITEMS, seen_matrix=seen, mode="live")
check(not np.isin([i for i, _ in full], us).any() and len(full) == N_ITEMS - len(us), "recommend_topk canlı: bilinen ürün yok")
s0 = cb.score(U, np.array([-1, 5]))
check(s0[0] == -1e9, "model.score(item=-1) -> -1e9")
with tempfile.TemporaryDirectory() as d:
    cb.save(d); m2 = ContentBasedModel.load(d)
    check(np.allclose(m2.score(U, c), cb.score(U, c)) and np.array_equal(m2.has_profile_mask, cb.has_profile_mask), "save/load birebir aynı skor")
    check(sorted(os.listdir(d)) == ["dup_groups.npy", "params.json", "profiles.npz", "tfidf_items.npz", "vectorizer.joblib"], "kayıtlı dosyalar")
# sızıntı: hedef ürünün profile girmediğini kanıtla (profil yalnızca train pozitiflerinden)
tr_pos = set(R.indices[R.indptr[U]:R.indptr[U+1]].tolist())
check(tgt not in tr_pos, "val hedef ürünü train pozitiflerinde değil (profile girmez)")
print("[6] Tekilleştirme (dedupe)")
raw10 = cb.recommend_topk(U, k=10, seen_matrix=seen)
dd10 = cb.recommend_topk(U, k=10, seen_matrix=seen, dedupe=True)
check(len(dd10) == 10 and cb.recommend_topk(U, k=10, seen_matrix=seen, dedupe=False) == raw10, "dedupe=False davranışı değişmedi; dedupe=True 10 öneri verir")
users_chk = [u for u in sorted(vc)[:300] if cb.has_profile(u)][:200]
ok_g = ok_s = ok_seen = ok_ord = ok_top = True; bad_top = []
for u in users_chk:
    rr = cb.recommend_topk(u, k=10, seen_matrix=seen, dedupe=True); ids = [i for i, _ in rr]
    g = cb.dup_groups[ids]; ok_g &= len(set(g.tolist())) == len(ids)
    sim = (cb.X[ids] @ cb.X[ids].T).toarray(); np.fill_diagonal(sim, 0); ok_s &= sim.max() < 0.7
    sn = seen.indices[seen.indptr[u]:seen.indptr[u+1]]; ok_seen &= not np.isin(ids, sn).any()
    sc = [x for _, x in rr]; ok_ord &= all(a >= b for a, b in zip(sc, sc[1:]))
    top1 = cb.recommend_topk(u, k=1, seen_matrix=seen)[0]
    same = ids[0] == top1[0] or abs(rr[0][1] - top1[1]) < 1e-9   # eşit skorlu ürünlerde kimlik yerine skor karşılaştırılır
    ok_top &= same
    if not same: bad_top.append(u)
check(ok_g, "aynı title_dup_group'tan birden fazla ürün yok (200 kullanıcı)")
check(ok_s, "listedeki hiçbir çiftin TF-IDF kosinüsü >= 0.7 değil")
check(ok_seen, "dedupe listesinde bilinen ürün yok")
check(ok_ord, "dedupe listesinde skorlar azalan")
check(ok_top, "dedupe 1. önerisinin skoru, dedupe'sız 1. öneriyle aynı", f"farklı kullanıcılar: {bad_top[:5]}")
rf = cb.recommend_from_items(chosen, k=10, dedupe=True)
check(len(rf) == 10 and not np.isin([i for i, _ in rf], chosen).any(), "recommend_from_items(dedupe=True): 10 öneri, seçilenler hariç")
with tempfile.TemporaryDirectory() as d:
    cb.save(d); m3 = ContentBasedModel.load(d)
    check(m3.dup_groups is not None and m3.recommend_topk(U, k=10, seen_matrix=seen, dedupe=True) == dd10, "dup_groups save/load sonrası aynı tekilleştirilmiş liste")

print(f"\nSONUC: {P}/{P+F} kontrol geçti."); sys.exit(0 if F == 0 else 1)
