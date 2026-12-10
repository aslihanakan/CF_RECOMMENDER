"""tests/test_service.py -- RecommenderService doğrulaması (FastAPI gerekmez; test seti kullanılmaz)."""
import os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from src.service import RecommenderService

P = F = 0
def check(c, name, d=""):
    global P, F
    P += bool(c); F += (not c); print(f"  [{'GECTI' if c else 'KALDI'}] {name}" + (f" -> {d}" if d and not c else ""))
def raises(exc, fn, *a, **k):
    try: fn(*a, **k)
    except exc: return True
    return False

D, M = os.path.join(ROOT, "data"), os.path.join(ROOT, "saved_models")
svc = RecommenderService(D, M)
cb_only = RecommenderService(D, M, use_cf=False)
U = 5; seen = svc.seen.indices[svc.seen.indptr[U]:svc.seen.indptr[U+1]]
print(f"CF yüklü: {svc.has_cf}")

print("[1] Bilinen kullanıcı")
r = svc.recommend_for_user(U, k=10)
ids = [x["item_idx"] for x in r["items"]]
check(len(ids) == 10 and r["source"] == ("hybrid" if svc.has_cf else "content_based"), "10 öneri, kaynak doğru", r["source"])
check(not np.isin(ids, seen).any(), "kullanıcının bildiği hiçbir ürün önerilmedi")
check(all(0 <= x["score"] <= 1 for x in r["items"]) and [x["rank"] for x in r["items"]] == list(range(1, 11)), "skorlar [0,1], sıralama 1..10")
check(all(k in r["items"][0] for k in ("item_idx", "parent_asin", "title", "platform", "image_url", "score")), "alanlar tam")
rc = cb_only.recommend_for_user(U, k=10)
check(rc["source"] == "content_based" and len(rc["items"]) == 10, "yalnızca CB modu çalışıyor")
check(len(svc.recommend_for_user(U, k=10, dedupe=False)["items"]) == 10, "dedupe=False")
check(len(svc.recommend_for_user(U, k=500)["items"]) == 100, "k üst sınırı 100")

print("[2] Yedek senaryolar")
for bad in (-1, svc.n_users, 10**9):
    rr = svc.recommend_for_user(bad, k=5)
    check(rr["source"] == "popularity" and len(rr["items"]) == 5 and rr["warnings"], f"bilinmeyen user_idx={bad} -> Popularity")
noprof = int(np.where(~svc.cb.has_profile_mask)[0][0])
check(svc.recommend_for_user(noprof, k=5)["source"] == "popularity", "train'de beğenisi olmayan kullanıcı -> Popularity")
check(raises(ValueError, svc.recommend_for_user, 1.5), "float user_idx -> ValueError")
check(raises(ValueError, svc.recommend_for_user, True), "bool user_idx -> ValueError")
check(raises(ValueError, svc.recommend_for_user, U, k=0), "k=0 -> ValueError")

print("[3] Yeni kullanıcı (tercih formu)")
liked = [int(x) for x in svc.R.indices[svc.R.indptr[U]:svc.R.indptr[U+1]][:3]]
rf = svc.recommend_from_items(liked, k=10)
rids = [x["item_idx"] for x in rf["items"]]
check(len(rids) == 10 and not np.isin(liked, rids).any(), "10 öneri, seçilen oyunlar hariç")
check(rf["source"] == ("hybrid" if svc.has_cf else "content_based"), "kaynak doğru")
mixed = svc.recommend_from_items(liked + [-5, 10**9], k=5)
check(len(mixed["items"]) == 5 and mixed["warnings"], "geçersiz item_idx yok sayıldı + uyarı")
check(svc.recommend_from_items([-1, 10**9], k=5)["source"] == "popularity", "geçerli oyun yok -> Popularity")
check(svc.recommend_from_items([], k=5)["source"] == "popularity", "boş liste -> Popularity")
check(svc.recommend_from_items(liked + liked, k=5)["items"] == svc.recommend_from_items(liked, k=5)["items"], "tekrarlı seçim = tekil seçim")
check(raises(ValueError, svc.recommend_from_items, ["a"]), "metin item_idx -> ValueError")
check(raises(ValueError, svc.recommend_from_items, [1.5]), "float item_idx -> ValueError")

print("[4] Ön yüz yardımcıları")
s = svc.search_items("mario kart", limit=5)
check(0 < len(s) <= 5 and all("mario kart" in x["title"].lower() for x in s), "başlık araması", f"{len(s)}")
check(len({x["item_idx"] for x in s}) == len(s), "aramada tekrar yok")
check(svc.search_items("a") == [] and svc.search_items("zzzzqqqq") == [], "kısa/bulunamayan sorgu -> boş")
check(svc.get_item(0)["parent_asin"] == "B00000DMAM" and svc.get_item(-1) is None and svc.get_item(10**9) is None, "get_item")
pp = svc.popular_items(10)
check(len(pp["items"]) == 10 and pp["source"] == "popularity", "popular_items")
check(svc.health()["n_items"] == 25610, "health")

print("[5] games_only süzgeci")
import numpy as _np
def types(res): return {x["item_type"] for x in res["items"]}
ok_all = all(types(svc.recommend_for_user(u, 10)) == {"game"} for u in range(0, 400, 20))
check(ok_all, "varsayılan: tüm kullanıcı önerileri yalnızca oyun")
check(types(svc.recommend_from_items(liked, 10)) == {"game"} and types(svc.popular_items(10)) == {"game"}, "tercih formu ve popüler listesi yalnızca oyun")
check(all(x["item_type"] == "game" for x in svc.search_items("controller", 10)) , "aramada yalnızca oyun")
mixed_users = [u for u in range(0, 400, 10) if types(svc.recommend_for_user(u, 10, games_only=False)) - {"game"}]
check(len(mixed_users) > 0, "games_only=False aksesuar/konsol da gösterebilir", "örnek kullanıcıda hiç aksesuar çıkmadı")
check("accessory" in {x["item_type"] for x in svc.search_items("controller", 10, games_only=False)}, "games_only=False aramada aksesuar bulunur")
check(len(svc.recommend_for_user(U, 10)["items"]) == 10 and len(svc.popular_items(10)["items"]) == 10, "süzgeçle de 10 öneri döner")

print("[6] Aslı'nın HybridModel'i ile tutarlılık ve CF modeli seçimi")
h = svc.health()
check(h["cf_model"] in ("ALS", "Item-kNN") and h["alpha"] == (0.8 if h["cf_model"] == "ALS" else 0.6), "varsayılan dondurulmuş ağırlık", str(h))
same_user = all([x["item_idx"] for x in svc.recommend_for_user(u, 10, dedupe=False, games_only=False)["items"]]
                == [r["item_idx"] for r in svc.hybrid.recommend_for_user(u, k=10)] for u in (5, 77, 1234, 40000))
check(same_user, "recommend_for_user (süzgeçsiz) = HybridModel.recommend_for_user")
same_form = [x["item_idx"] for x in svc.recommend_from_items(liked, 10, dedupe=False, games_only=False)["items"]] == \
            [r["item_idx"] for r in svc.hybrid.recommend_from_items(liked, k=10)]
check(same_form, "recommend_from_items (süzgeçsiz) = HybridModel.recommend_from_items")
knn_svc = RecommenderService(D, M, cf_model="Item-kNN")
check(knn_svc.cf_name == "Item-kNN" and knn_svc.alpha == 0.6 and len(knn_svc.recommend_from_items(liked, 10)["items"]) == 10, "cf_model='Item-kNN' (alpha=0,6) çalışıyor")
check(RecommenderService(D, M, alpha=0.5).alpha == 0.5, "alpha elle verilebilir")
check(raises(ValueError, RecommenderService, D, M, cf_model="SVD"), "geçersiz cf_model -> ValueError")

print("[7] Hız (ms / çağrı)")
t = time.time(); [svc.recommend_for_user(u, 10) for u in range(30, 60)]; a = (time.time()-t)/30*1000
t = time.time(); [svc.recommend_from_items(liked, 10) for _ in range(30)]; b = (time.time()-t)/30*1000
print(f"  recommend_for_user ~{a:.0f} ms | recommend_from_items ~{b:.0f} ms")
check(a < 500 and b < 500, "her çağrı < 500 ms")
print(f"\nSONUC: {P}/{P+F} kontrol geçti."); sys.exit(0 if F == 0 else 1)
