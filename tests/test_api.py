"""tests/test_api.py -- HTTP uç noktaları (fastapi, httpx ve uvicorn kurulu olmalı: pip install -r requirements-backend.txt)."""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
try:
    from fastapi.testclient import TestClient
except Exception as e:
    print("ATLANDI: fastapi/httpx kurulu değil ->", e); sys.exit(0)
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
print(f"\nSONUC: {P}/{P+F} kontrol geçti."); sys.exit(0 if F == 0 else 1)
