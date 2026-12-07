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
    CF_ALPHA        hibrit ağırlığı 0-1     (varsayılan: 0.7)
    CF_CORS_ORIGINS izinli ön yüz adresleri, virgülle ayrılmış (varsayılan: *  -> yalnızca geliştirme için)
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from src.service import RecommenderService

ROOT = Path(__file__).resolve().parent.parent
state = {}


def get_service() -> RecommenderService:
    svc = state.get("svc")
    if svc is None:
        raise HTTPException(status_code=503, detail="Servis henüz hazır değil.")
    return svc


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["svc"] = RecommenderService(
        data_dir=os.getenv("CF_DATA_DIR", str(ROOT / "data")),
        models_dir=os.getenv("CF_MODELS_DIR", str(ROOT / "saved_models")),
        alpha=float(os.getenv("CF_ALPHA", "0.7")),
    )
    yield
    state.clear()


app = FastAPI(title="Video Games Recommender API", version="0.1.0", lifespan=lifespan)

_origins = [o.strip() for o in os.getenv("CF_CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_origins, allow_methods=["*"], allow_headers=["*"])


class FromItemsRequest(BaseModel):
    item_idxs: List[int] = Field(default_factory=list, description="Tercih formunda seçilen oyunların item_idx değerleri (3-5 önerilir)")
    k: int = Field(10, ge=1, le=100)
    dedupe: bool = True
    games_only: bool = Field(True, description="True: aksesuar/konsol/diğer ürünler listeye girmez")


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
