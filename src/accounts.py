"""
src/accounts.py
===============
Basit kayıt / giriş sistemi ve kullanıcı tercih profili (yalnızca standart kütüphane: sqlite3, hashlib, secrets).

  * Şifreler PBKDF2-HMAC-SHA256 (tuzlu, yinelemeli) ile saklanır; düz şifre hiçbir yere yazılmaz.
  * Oturum: rastgele opak token (Authorization: Bearer <token>); veritabanında yalnızca SHA-256 özeti tutulur, süresi dolar.
  * Tercih profili: kullanıcı tercih formunda 3-5 oyun seçer, sıralı olarak saklanır; sonraki girişlerde form tekrar doldurulmaz.
  * Öneri: kayıtlı kullanıcılar eğitim verisinde olmadığı için öneri her zaman kayıtlı tercihlerden üretilir
    (RecommenderService.recommend_from_items).

Bu bir ders projesi düzeyinde kimlik doğrulamadır: e-posta doğrulaması, şifre sıfırlama ve HTTPS bu katmanda yoktur.
"""
from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

MIN_PREFS, MAX_PREFS = 3, 5
SESSION_TTL = 7 * 24 * 3600                 # saniye
PBKDF2_ITER = 200_000
MAX_FAILS, LOCK_SECONDS = 5, 15 * 60        # 15 dakikada 5 hatalı girişte geçici kilit
_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,30}$")
_FAKE_HASH = None                           # kullanıcı yokken süre farkını gizlemek için sahte doğrulama


class AccountError(Exception):
    """Ön yüzün `code` alanına göre davranabilmesi için kodlu hata."""
    def __init__(self, code: str, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


# ---------------------------------------------------------------------- şifre
def _hash_password(password: str, iterations: int) -> str:
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${dk.hex()}"


def _verify_password(password: str, stored: str) -> bool:
    try:
        algo, iters, salt_hex, hash_hex = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iters))
        return hmac.compare_digest(dk.hex(), hash_hex)
    except (ValueError, TypeError):
        return False


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------- depolama
class UserStore:
    """SQLite deposu. Her çağrı kısa ömürlü bir bağlantı açar (FastAPI iş parçacıklarıyla uyumlu)."""

    def __init__(self, path: str) -> None:
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with closing(self._conn()) as c:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS users(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL,
                    username_lower TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    prefs_updated_at REAL);
                CREATE TABLE IF NOT EXISTS preferences(
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    item_idx INTEGER NOT NULL,
                    position INTEGER NOT NULL,
                    PRIMARY KEY(user_id, item_idx));
                CREATE TABLE IF NOT EXISTS sessions(
                    token_hash TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    expires_at REAL NOT NULL);
            """)
            c.commit()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys = ON")
        return c

    def create_user(self, username: str, password_hash: str, now: float) -> int:
        try:
            with closing(self._conn()) as c:
                cur = c.execute("INSERT INTO users(username, username_lower, password_hash, created_at) VALUES(?,?,?,?)",
                                (username, username.lower(), password_hash, now))
                c.commit()
                return int(cur.lastrowid)
        except sqlite3.IntegrityError:
            raise AccountError("username_taken", "Bu kullanıcı adı zaten alınmış.", 409)

    def get_user_by_name(self, username: str) -> Optional[sqlite3.Row]:
        with closing(self._conn()) as c:
            return c.execute("SELECT * FROM users WHERE username_lower = ?", (username.lower(),)).fetchone()

    def create_session(self, user_id: int, token_hash: str, expires_at: float) -> None:
        with closing(self._conn()) as c:
            c.execute("INSERT INTO sessions(token_hash, user_id, expires_at) VALUES(?,?,?)", (token_hash, user_id, expires_at))
            c.commit()

    def get_session_user(self, token_hash: str, now: float) -> Optional[sqlite3.Row]:
        with closing(self._conn()) as c:
            return c.execute("""SELECT u.id, u.username FROM sessions s JOIN users u ON u.id = s.user_id
                                WHERE s.token_hash = ? AND s.expires_at > ?""", (token_hash, now)).fetchone()

    def delete_session(self, token_hash: str) -> None:
        with closing(self._conn()) as c:
            c.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,)); c.commit()

    def purge_expired(self, now: float) -> None:
        with closing(self._conn()) as c:
            c.execute("DELETE FROM sessions WHERE expires_at <= ?", (now,)); c.commit()

    def set_preferences(self, user_id: int, item_idxs: Sequence[int], now: float) -> None:
        with closing(self._conn()) as c:
            c.execute("DELETE FROM preferences WHERE user_id = ?", (user_id,))
            c.executemany("INSERT INTO preferences(user_id, item_idx, position) VALUES(?,?,?)",
                          [(user_id, int(i), pos) for pos, i in enumerate(item_idxs)])
            c.execute("UPDATE users SET prefs_updated_at = ? WHERE id = ?", (now, user_id))
            c.commit()

    def get_preferences(self, user_id: int) -> List[int]:
        with closing(self._conn()) as c:
            rows = c.execute("SELECT item_idx FROM preferences WHERE user_id = ? ORDER BY position", (user_id,)).fetchall()
        return [int(r["item_idx"]) for r in rows]


# ---------------------------------------------------------------------- iş kuralları
class AccountService:
    def __init__(self, store: UserStore, recommender, iterations: int = PBKDF2_ITER,
                 clock: Callable[[], float] = time.time) -> None:
        self.store, self.rec, self.iterations, self.clock = store, recommender, int(iterations), clock
        self._fails: Dict[str, List[float]] = {}
        self._lock = threading.Lock()
        global _FAKE_HASH
        _FAKE_HASH = _hash_password("sahte-sifre", self.iterations)

    # --- doğrulamalar
    @staticmethod
    def _check_username(username) -> str:
        if not isinstance(username, str) or not _USERNAME_RE.match(username):
            raise AccountError("invalid_username", "Kullanıcı adı 3-30 karakter olmalı; harf, rakam, '_', '.' ve '-' içerebilir.", 422)
        return username

    @staticmethod
    def _check_password(password, username: str) -> str:
        if not isinstance(password, str) or not 8 <= len(password) <= 128:
            raise AccountError("weak_password", "Şifre 8-128 karakter olmalı.", 422)
        if password.lower() == username.lower():
            raise AccountError("weak_password", "Şifre kullanıcı adıyla aynı olamaz.", 422)
        return password

    # --- oturum
    def _issue(self, user_id: int, username: str) -> Dict:
        now = self.clock()
        token = secrets.token_urlsafe(32)
        self.store.purge_expired(now)
        self.store.create_session(user_id, _token_hash(token), now + SESSION_TTL)
        return {"token": token, "token_type": "bearer", "expires_in": SESSION_TTL,
                "user": {"id": user_id, "username": username,
                         "has_preferences": len(self.store.get_preferences(user_id)) > 0}}

    def register(self, username, password) -> Dict:
        username = self._check_username(username)
        password = self._check_password(password, username)
        uid = self.store.create_user(username, _hash_password(password, self.iterations), self.clock())
        return self._issue(uid, username)

    def _locked(self, key: str) -> bool:
        now = self.clock()
        with self._lock:
            recent = [t for t in self._fails.get(key, []) if now - t < LOCK_SECONDS]
            self._fails[key] = recent
            return len(recent) >= MAX_FAILS

    def login(self, username, password) -> Dict:
        bad = AccountError("invalid_credentials", "Kullanıcı adı veya şifre hatalı.", 401)
        if not isinstance(username, str) or not isinstance(password, str) or not username:
            raise bad
        key = username.lower()
        if self._locked(key):
            raise AccountError("too_many_attempts", "Çok fazla hatalı deneme. Bir süre sonra tekrar deneyin.", 429)
        row = self.store.get_user_by_name(username)
        ok = _verify_password(password, row["password_hash"] if row else _FAKE_HASH) and row is not None
        if not ok:
            with self._lock:
                self._fails.setdefault(key, []).append(self.clock())
            raise bad
        with self._lock:
            self._fails.pop(key, None)
        return self._issue(int(row["id"]), row["username"])

    def authenticate(self, token: Optional[str]) -> Dict:
        if not token or not isinstance(token, str):
            raise AccountError("unauthorized", "Giriş gerekli.", 401)
        row = self.store.get_session_user(_token_hash(token), self.clock())
        if row is None:
            raise AccountError("unauthorized", "Oturum geçersiz veya süresi dolmuş.", 401)
        return {"id": int(row["id"]), "username": row["username"]}

    def logout(self, token: Optional[str]) -> None:
        if token:
            self.store.delete_session(_token_hash(token))

    # --- profil ve tercihler
    def get_profile(self, user: Dict) -> Dict:
        prefs = self.store.get_preferences(user["id"])
        items = [self.rec.get_item(i) for i in prefs]
        return {"id": user["id"], "username": user["username"], "has_preferences": bool(prefs),
                "preferences": [x for x in items if x is not None],
                "limits": {"min": MIN_PREFS, "max": MAX_PREFS}}

    def _validate_prefs(self, item_idxs) -> List[int]:
        if not isinstance(item_idxs, (list, tuple)) or any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in item_idxs):
            raise AccountError("invalid_preferences", "item_idxs tam sayılardan oluşan bir liste olmalı.", 422)
        uniq = list(dict.fromkeys(int(x) for x in item_idxs))
        if not MIN_PREFS <= len(uniq) <= MAX_PREFS:
            raise AccountError("invalid_preferences", f"En az {MIN_PREFS}, en fazla {MAX_PREFS} farklı oyun seçmelisin.", 422)
        bad = [i for i in uniq if not 0 <= i < self.rec.n_items]
        if bad:
            raise AccountError("invalid_preferences", f"Geçersiz ürün: {bad[:3]}", 422)
        not_games = [i for i in uniq if not self.rec._is_game[i]]
        if not_games:
            raise AccountError("invalid_preferences", "Yalnızca oyun seçilebilir (aksesuar/konsol değil).", 422)
        return uniq

    def set_preferences(self, user: Dict, item_idxs) -> Dict:
        prefs = self._validate_prefs(item_idxs)
        self.store.set_preferences(user["id"], prefs, self.clock())
        return self.get_profile(user)

    def recommend(self, user: Dict, k: int = 10, dedupe: bool = True, games_only: bool = True) -> Dict:
        prefs = self.store.get_preferences(user["id"])
        if not prefs:
            raise AccountError("preferences_required", "Önce tercih formunu doldurmalısın.", 409)
        res = self.rec.recommend_from_items(prefs, k=k, dedupe=dedupe, games_only=games_only)
        res["based_on"] = prefs
        return res
