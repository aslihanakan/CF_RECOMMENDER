"""tests/test_api.py -- HTTP uç noktaları (fastapi, httpx ve uvicorn kurulu olmalı: pip install -r requirements-backend.txt)."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
try:
    from fastapi.testclient import TestClient
except Exception as e:
    print("ATLANDI: fastapi/httpx kurulu değil ->", e); sys.exit(0)
import tempfile
os.environ["CF_DB_PATH"] = os.path.join(tempfile.mkdtemp(), "api_test.db")   # gerçek app.db'ye dokunma
from api.main import app

P = F = 0
def check(c, name, d=""):
    global P, F
    P += bool(c); F += (not c); print(f"  [{'GECTI' if c else 'KALDI'}] {name}" + (f" -> {d}" if d and not c else ""))

with TestClient(app) as c:
    r = c.get("/health"); check(r.status_code == 200 and r.json()["status"] == "ok", "/health")
    r = c.get("/recommendations/user/5?k=10"); j = r.json()
    check(r.status_code == 200 and len(j["items"]) == 10 and j["source"] in ("hybrid", "content_based"), "kullanıcı önerisi", r.text[:120])
    check(c.get("/recommendations/user/-1?k=5").json()["source"] == "popularity", "bilinmeyen kullanıcı -> popularity")
    check(c.get("/recommendations/user/5?k=0").status_code == 422, "k=0 -> 422")
    r = c.post("/recommendations/from-items", json={"item_idxs": [0, 10, 25], "k": 5}); j = r.json()
    check(r.status_code == 200 and len(j["items"]) == 5 and not {0, 10, 25} & {x["item_idx"] for x in j["items"]}, "tercih formu önerisi")
    check(c.post("/recommendations/from-items", json={"item_idxs": []}).json()["source"] == "popularity", "boş seçim -> popularity")
    check(c.post("/recommendations/from-items", json={"item_idxs": ["a"]}).status_code == 422, "metin item_idx -> 422")
    r = c.get("/items/search", params={"q": "mario kart", "limit": 3}); check(r.status_code == 200 and 0 < len(r.json()["items"]) <= 3, "/items/search")
    check(c.get("/items/search", params={"q": "a"}).status_code == 422, "kısa sorgu -> 422")
    check(c.get("/items/0").json()["parent_asin"] == "B00000DMAM", "/items/0")
    check(c.get("/items/99999999").status_code == 404, "olmayan ürün -> 404")
    check(len(c.get("/recommendations/popular?k=7").json()["items"]) == 7, "/recommendations/popular")
    j = c.get("/recommendations/user/5?k=10").json()
    check({x["item_type"] for x in j["items"]} == {"game"}, "varsayılan games_only: yalnızca oyun")
    j2 = c.post("/recommendations/from-items", json={"item_idxs": [0, 10, 25], "k": 10, "games_only": False}).json()
    check(len(j2["items"]) == 10 and "item_type" in j2["items"][0], "games_only=false kabul ediliyor")
    check(c.get("/").status_code == 200, "/ -> /docs yönlendirmesi")

    print("[Kimlik doğrulama ve profil]")
    pre = c.options("/auth/login", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST",
                                             "Access-Control-Request-Headers": "authorization,content-type"})
    check(pre.headers.get("access-control-allow-origin") == "http://localhost:5173", "CORS: localhost:5173 izinli", str(dict(pre.headers)))
    r = c.post("/auth/register", json={"username": "gulcin_test", "password": "gizli-sifre-1"})
    check(r.status_code == 201 and r.json()["token"], "kayıt 201")
    tok = r.json()["token"]; H = {"Authorization": f"Bearer {tok}"}
    check(c.post("/auth/register", json={"username": "GULCIN_TEST", "password": "baska-sifre-1"}).status_code == 409, "aynı kullanıcı adı 409")
    check(c.post("/auth/register", json={"username": "x", "password": "gizli-sifre-1"}).json()["detail"]["code"] == "invalid_username", "geçersiz kullanıcı adı: detail.code")
    check(c.post("/auth/login", json={"username": "gulcin_test", "password": "yanlis-sifre"}).status_code == 401, "yanlış şifre 401")
    check(c.get("/me").status_code == 401 and c.get("/me", headers={"Authorization": "Bearer sahte"}).status_code == 401, "/me token olmadan/sahte token 401")
    m = c.get("/me", headers=H).json()
    check(m["username"] == "gulcin_test" and m["has_preferences"] is False and m["limits"] == {"min": 3, "max": 5}, "/me başlangıç durumu")
    r = c.get("/me/recommendations", headers=H)
    check(r.status_code == 409 and r.json()["detail"]["code"] == "preferences_required", "tercih yokken öneri 409")
    found = c.get("/items/search", params={"q": "zelda", "limit": 6}).json()["items"]
    ids = [x["item_idx"] for x in found]
    check(c.put("/me/preferences", headers=H, json={"item_idxs": ids[:2]}).status_code == 422, "2 oyun 422")
    check(c.put("/me/preferences", headers=H, json={"item_idxs": ids[:6]}).status_code == 422, "6 oyun 422")
    r = c.put("/me/preferences", headers=H, json={"item_idxs": ids[:3]})
    check(r.status_code == 200 and r.json()["has_preferences"] and len(r.json()["preferences"]) == 3, "3 oyun kaydedildi")
    rec = c.get("/me/recommendations?k=10", headers=H).json()
    rids = [x["item_idx"] for x in rec["items"]]
    check(len(rids) == 10 and not set(ids[:3]) & set(rids) and rec["based_on"] == ids[:3], "kayıtlı tercihlerden 10 öneri")
    tok2 = c.post("/auth/login", json={"username": "gulcin_test", "password": "gizli-sifre-1"}).json()
    check(tok2["user"]["has_preferences"] is True, "tekrar girişte has_preferences=true")
    rec2 = c.get("/me/recommendations?k=10", headers={"Authorization": f"Bearer {tok2['token']}"}).json()
    check([x["item_idx"] for x in rec2["items"]] == rids, "tekrar girişte aynı öneriler (form yok)")
    c.put("/me/preferences", headers=H, json={"item_idxs": ids[3:6]})
    rec3 = [x["item_idx"] for x in c.get("/me/recommendations?k=10", headers=H).json()["items"]]
    check(rec3 != rids, "tercih güncellenince öneriler değişti")
    check(c.post("/auth/logout", headers=H).status_code == 200 and c.get("/me", headers=H).status_code == 401, "çıkış sonrası token geçersiz")
print(f"\nSONUC: {P}/{P+F} kontrol geçti."); sys.exit(0 if F == 0 else 1)
