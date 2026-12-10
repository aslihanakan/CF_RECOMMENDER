"""tests/test_accounts.py -- kayıt/giriş, oturum ve tercih profili (FastAPI gerekmez; test seti kullanılmaz)."""
import os, sys, tempfile
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from src.accounts import AccountError, AccountService, UserStore, LOCK_SECONDS, SESSION_TTL
from src.service import RecommenderService

P = F = 0
def check(c, name, d=""):
    global P, F
    P += bool(c); F += (not c); print(f"  [{'GECTI' if c else 'KALDI'}] {name}" + (f" -> {d}" if d and not c else ""))
def code(fn, *a, **k):
    try: fn(*a, **k); return None
    except AccountError as e: return e.code

svc = RecommenderService(os.path.join(ROOT, "data"), os.path.join(ROOT, "saved_models"))
tmp = tempfile.mkdtemp(); db = os.path.join(tmp, "t.db")
now = [1_000_000.0]
acc = AccountService(UserStore(db), svc, iterations=1000, clock=lambda: now[0])
games = [int(i) for i in svc.search_items("zelda", 5)[:3] and [x["item_idx"] for x in svc.search_items("zelda", 5)]][:5]
games += [x["item_idx"] for x in svc.search_items("mario", 5)]
games = list(dict.fromkeys(games))[:8]
acc_item = int(np.where(svc.item_type == "accessory")[0][0])

print("[1] Kayıt")
r = acc.register("Esra_01", "gizli-sifre-1")
check(r["token"] and r["user"]["username"] == "Esra_01" and r["user"]["has_preferences"] is False, "kayıt + otomatik giriş")
check(code(acc.register, "esra_01", "baska-sifre-1") == "username_taken", "kullanıcı adı büyük/küçük harfe duyarsız benzersiz")
check(code(acc.register, "ab", "gizli-sifre-1") == "invalid_username", "kısa kullanıcı adı reddedilir")
check(code(acc.register, "bad name!", "gizli-sifre-1") == "invalid_username", "geçersiz karakter reddedilir")
check(code(acc.register, "yeni_kisi", "kisa") == "weak_password", "kısa şifre reddedilir")
check(code(acc.register, "yeni_kisi", "yeni_kisi") == "weak_password", "şifre = kullanıcı adı reddedilir")
check(code(acc.register, 123, "gizli-sifre-1") == "invalid_username", "metin olmayan kullanıcı adı")
import sqlite3
raw = sqlite3.connect(db).execute("SELECT password_hash FROM users").fetchone()[0]
check("gizli-sifre-1" not in raw and raw.startswith("pbkdf2_sha256$"), "şifre düz metin saklanmıyor")

print("[2] Giriş ve oturum")
l = acc.login("ESRA_01", "gizli-sifre-1"); tok = l["token"]
check(acc.authenticate(tok)["username"] == "Esra_01", "giriş (büyük/küçük harfe duyarsız) + token doğrulama")
check(code(acc.login, "esra_01", "yanlis-sifre") == "invalid_credentials", "yanlış şifre")
check(code(acc.login, "yok_boyle_biri", "gizli-sifre-1") == "invalid_credentials", "olmayan kullanıcı aynı hata")
check(code(acc.authenticate, None) == "unauthorized" and code(acc.authenticate, "sahte") == "unauthorized", "token yok/sahte -> unauthorized")
tok_hash_in_db = sqlite3.connect(db).execute("SELECT token_hash FROM sessions").fetchall()
check(all(tok not in h[0] for h in tok_hash_in_db), "token düz metin saklanmıyor")
acc.logout(tok); check(code(acc.authenticate, tok) == "unauthorized", "çıkış sonrası token geçersiz")
tok = acc.login("esra_01", "gizli-sifre-1")["token"]
now[0] += SESSION_TTL + 1
check(code(acc.authenticate, tok) == "unauthorized", "süresi dolan oturum geçersiz")
now[0] += 10
for _ in range(5): code(acc.login, "esra_01", "yanlis")
check(code(acc.login, "esra_01", "gizli-sifre-1") == "too_many_attempts", "5 hatalı denemeden sonra geçici kilit")
now[0] += LOCK_SECONDS + 1
tok = acc.login("esra_01", "gizli-sifre-1")["token"]
check(bool(tok), "kilit süresi sonunda giriş tekrar çalışır")

print("[3] Tercihler")
user = acc.authenticate(tok)
check(acc.get_profile(user)["has_preferences"] is False and acc.get_profile(user)["limits"] == {"min": 3, "max": 5}, "başlangıçta tercih yok, limitler 3-5")
check(code(acc.recommend, user) == "preferences_required", "tercih yokken öneri -> preferences_required")
check(code(acc.set_preferences, user, games[:2]) == "invalid_preferences", "2 oyun reddedilir")
check(code(acc.set_preferences, user, (games * 2)[:6] if len(set(games)) >= 6 else games[:1] * 6) == "invalid_preferences", "6 oyun / tekrarlı seçim reddedilir")
check(code(acc.set_preferences, user, [games[0], games[0], games[1]]) == "invalid_preferences", "tekrarlar çıkınca 3'ten az -> reddedilir")
check(code(acc.set_preferences, user, games[:2] + [acc_item]) == "invalid_preferences", "aksesuar seçimi reddedilir")
check(code(acc.set_preferences, user, games[:2] + [10**9]) == "invalid_preferences", "aralık dışı item_idx reddedilir")
check(code(acc.set_preferences, user, [games[0], games[1], "a"]) == "invalid_preferences", "metin item_idx reddedilir")
check(code(acc.set_preferences, user, [games[0], games[1], 2.5]) == "invalid_preferences", "float item_idx reddedilir")
p = acc.set_preferences(user, games[:3])
check(p["has_preferences"] and [x["item_idx"] for x in p["preferences"]] == games[:3], "3 oyun kaydedildi, sıra korunuyor")

print("[4] Öneri ve tercih güncelleme")
r1 = acc.recommend(user, k=10)
ids1 = [x["item_idx"] for x in r1["items"]]
check(len(ids1) == 10 and not set(games[:3]) & set(ids1) and r1["based_on"] == games[:3], "10 öneri, seçilen oyunlar hariç, based_on dolu")
check({x["item_type"] for x in r1["items"]} == {"game"}, "yalnızca oyun önerilir")
tok2 = acc.login("esra_01", "gizli-sifre-1")["token"]; user2 = acc.authenticate(tok2)
check(acc.login("esra_01", "gizli-sifre-1")["user"]["has_preferences"] is True, "tekrar girişte has_preferences=true")
check([x["item_idx"] for x in acc.recommend(user2, k=10)["items"]] == ids1, "tekrar girişte form doldurmadan aynı öneriler")
new = games[3:8][:5]
acc.set_preferences(user2, new)
ids2 = [x["item_idx"] for x in acc.recommend(user2, k=10)["items"]]
check(ids2 != ids1 and not set(new) & set(ids2), "tercih güncellenince öneriler değişir, yeni seçimler hariç")
check([x["item_idx"] for x in acc.get_profile(user2)["preferences"]] == new, "eski tercihler tamamen değiştirildi")
other = acc.register("baska_kisi", "baska-sifre-1")["user"]
check(acc.get_profile(other)["has_preferences"] is False, "başka kullanıcının tercihleri karışmıyor")
print(f"\nSONUC: {P}/{P+F} kontrol geçti."); sys.exit(0 if F == 0 else 1)
