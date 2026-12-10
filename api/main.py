"""
api/main.py
===========
FastAPI arka ucu: öneri servisini (src/service.py) HTTP uç noktaları olarak sunar.

Çalıştırma (proje kökünden):
    pip install -r requirements-backend.txt
    python -m uvicorn api.main:app --reload
Etkileşimli belge: http://127.0.0.1:8000/docs

Ortam değişkenleri (hepsi isteğe bağlı):
    CF_DATA_DIR     veri klasörü            (varsayılan: <proje>/data)
    CF_MODELS_DIR   kayıtlı modeller        (varsayılan: <proje>/saved_models)
    CF_MODEL        ALS | Item-kNN          (varsayılan: ALS  -> ALS + CB, alpha=0.8)
    CF_ALPHA        hibrit ağırlığı 0-1     (boşsa seçilen dondurulmuş değer: ALS 0.8, Item-kNN 0.6)
    CF_DB_PATH      kullanıcı veritabanı    (varsayılan: <proje>/app.db  -> .gitignore'a eklenmeli)
    CF_CORS_ORIGINS izinli ön yüz adresleri, virgülle ayrılmış (varsayılan: http://localhost:5173,http://127.0.0.1:5173)
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from src.accounts import AccountError, AccountService, UserStore
from src.service import RecommenderService

ROOT = Path(__file__).resolve().parent.parent
state = {}


def get_service() -> RecommenderService:
    svc = state.get("svc")
    if svc is None:
        raise HTTPException(status_code=503, detail="Servis henüz hazır değil.")
    return svc


def get_accounts() -> AccountService:
    acc = state.get("acc")
    if acc is None:
        raise HTTPException(status_code=503, detail="Servis henüz hazır değil.")
    return acc


def _http(e: AccountError) -> HTTPException:
    """Ön yüz `detail.code` alanına göre davranabilsin diye {code, message} döner."""
    return HTTPException(status_code=e.status, detail={"code": e.code, "message": e.message})


bearer = HTTPBearer(auto_error=False)


def current_user(creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer)):
    """Authorization: Bearer <token> başlığından kullanıcıyı çözer; yoksa/geçersizse 401."""
    try:
        return get_accounts().authenticate(creds.credentials if creds else None)
    except AccountError as e:
        raise _http(e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    svc = RecommenderService(
        data_dir=os.getenv("CF_DATA_DIR", str(ROOT / "data")),
        models_dir=os.getenv("CF_MODELS_DIR", str(ROOT / "saved_models")),
        alpha=float(os.getenv("CF_ALPHA")) if os.getenv("CF_ALPHA") else None,
        cf_model=os.getenv("CF_MODEL", "ALS"),
    )
    state["svc"] = svc
    state["acc"] = AccountService(UserStore(os.getenv("CF_DB_PATH", str(ROOT / "app.db"))), svc)
    yield
    state.clear()


app = FastAPI(title="Video Games Recommender API", version="0.1.0", lifespan=lifespan)

_origins = [o.strip() for o in os.getenv("CF_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["*"], allow_headers=["*"])


class FromItemsRequest(BaseModel):
    item_idxs: List[int] = Field(default_factory=list, description="Tercih formunda seçilen oyunların item_idx değerleri (3-5 önerilir)")
    k: int = Field(10, ge=1, le=100)
    dedupe: bool = True
    games_only: bool = Field(True, description="True: aksesuar/konsol/diğer ürünler listeye girmez")


class Credentials(BaseModel):
    username: str
    password: str


class PreferencesRequest(BaseModel):
    item_idxs: List[int] = Field(default_factory=list, description="Seçilen oyunlar (en az 3, en fazla 5 farklı oyun)")


@app.post("/auth/register", status_code=201)
def register(body: Credentials):
    """Kayıt olur ve otomatik giriş yapar: {token, token_type, expires_in, user}."""
    try:
        return get_accounts().register(body.username, body.password)
    except AccountError as e:
        raise _http(e)


@app.post("/auth/login")
def login(body: Credentials):
    try:
        return get_accounts().login(body.username, body.password)
    except AccountError as e:
        raise _http(e)


@app.post("/auth/logout")
def logout(creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer)):
    get_accounts().logout(creds.credentials if creds else None)
    return {"status": "ok"}


@app.get("/me")
def me(user=Depends(current_user)):
    """Profil: kullanıcı adı, tercih var mı (has_preferences), kayıtlı oyunlar ve limitler."""
    return get_accounts().get_profile(user)


@app.put("/me/preferences")
def set_preferences(body: PreferencesRequest, user=Depends(current_user)):
    """Tercihleri kaydeder / günceller (eskisi tamamen değişir). 3-5 farklı oyun gerekir (422)."""
    try:
        return get_accounts().set_preferences(user, body.item_idxs)
    except AccountError as e:
        raise _http(e)


@app.get("/me/recommendations")
def my_recommendations(k: int = Query(10, ge=1, le=100), dedupe: bool = True, games_only: bool = True,
                       user=Depends(current_user)):
    """Kayıtlı tercihlerden kişisel öneriler. Tercih yoksa 409 (detail.code = preferences_required)."""
    try:
        return get_accounts().recommend(user, k=k, dedupe=dedupe, games_only=games_only)
    except AccountError as e:
        raise _http(e)


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    return get_service().health()


@app.get("/recommendations/user/{user_idx}")
def recommend_for_user(user_idx: int, k: int = Query(10, ge=1, le=100), dedupe: bool = True, games_only: bool = True):
    """Bilinen kullanıcı için Top-K (bildiği ürünler hariç). Bilinmeyen kullanıcıda Popularity."""
    try:
        return get_service().recommend_for_user(user_idx, k=k, dedupe=dedupe, games_only=games_only)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/recommendations/from-items")
def recommend_from_items(body: FromItemsRequest):
    """Yeni kullanıcı (tercih formu): seçilen oyunlara göre Top-K. Geçerli oyun yoksa Popularity."""
    try:
        return get_service().recommend_from_items(body.item_idxs, k=body.k, dedupe=body.dedupe, games_only=body.games_only)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/recommendations/popular")
def popular(k: int = Query(10, ge=1, le=100), dedupe: bool = True, games_only: bool = True):
    return get_service().popular_items(k=k, dedupe=dedupe, games_only=games_only)


@app.get("/items/search")
def search_items(q: str = Query(..., min_length=2), limit: int = Query(10, ge=1, le=100), games_only: bool = True):
    """Tercih formu için başlık araması (popülerliğe göre sıralı, aynı başlık tekrarsız)."""
    return {"items": get_service().search_items(q, limit=limit, games_only=games_only)}


@app.get("/items/{item_idx}")
def get_item(item_idx: int):
    item = get_service().get_item(item_idx)
    if item is None:
        raise HTTPException(status_code=404, detail="Ürün bulunamadı.")
    return item
