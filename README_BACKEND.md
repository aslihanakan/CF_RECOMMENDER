# Backend: Öneri Servisi ve HTTP API

`src/service.py` (`RecommenderService`) öneri mantığını, `api/main.py` bunun FastAPI sarmalayıcısını içerir. Servis FastAPI'den bağımsız test edilebilir.

## Kurulum ve çalıştırma

```powershell
pip install -r requirements.txt -r requirements-backend.txt
python -m uvicorn api.main:app --reload
```

Gerekli dosyalar: `data/`, `saved_models/popularity.pkl`, `saved_models/content_based/` (zorunlu), `saved_models/itemknn/` (varsa hibrit, yoksa yalnızca Content-Based).
CB modelini yerelde hazırlamak ve `vectorizer.joblib` için gerekli ortam sürümlerini görmek için [CB model dokümantasyonuna](README.md#6-content-based-ve-hibrit-ön-izleme) bakın.
Etkileşimli belge: `http://127.0.0.1:8000/docs` (kök adres `/` buraya yönlendirir)

## Uç noktalar

| Yöntem | Yol | Açıklama |
|---|---|---|
| GET | `/health` | Servis durumu, ürün/kullanıcı sayısı, CF yüklü mü, alpha |
| GET | `/recommendations/user/{user_idx}?k=10&dedupe=true&games_only=true` | Bilinen kullanıcı için Top-K (bildiği tüm ürünler hariç) |
| POST | `/recommendations/from-items` | Tercih formu: gövde `{"item_idxs": [..], "k": 10, "dedupe": true, "games_only": true}` |
| GET | `/recommendations/popular?k=10&games_only=true` | Popülerlik listesi |
| GET | `/items/search?q=zelda&limit=10&games_only=true` | Tercih formu için başlık araması (popülerliğe göre, aynı başlık tekrarsız) |
| GET | `/items/{item_idx}` | Tek ürün bilgisi (404: yok) |

Yanıt (öneri uç noktaları): `source` (`hybrid` / `content_based` / `popularity`), `warnings` (liste) ve `items` (sıralı liste; her biri `rank, item_idx, parent_asin, title, item_type, platform, store, price, image_url, score`).

```json
{
  "source": "hybrid",
  "warnings": [],
  "items": [
    { "rank": 1, "item_idx": 264, "parent_asin": "B00004WGW1", "title": "Grim Fandango (Jewel Case) - PC", "item_type": "game",
      "platform": "PC", "store": "LucasArts", "price": 31.95,
      "image_url": "https://m.media-amazon.com/images/I/51XZ2KNKZWL.jpg", "score": 0.6724 }
  ]
}
```

PowerShell örnekleri:

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/recommendations/user/5?k=5"
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/recommendations/from-items" `
  -ContentType "application/json" -Body '{"item_idxs":[0,10,25],"k":5}'
Invoke-RestMethod "http://127.0.0.1:8000/items/search?q=mario kart&limit=5"
```

## Davranış kuralları (README sözleşmesiyle uyumlu)

- **Skor birleştirme:** `cf_known=True` ürünlerde `alpha * CF + (1 - alpha) * CB`, `cf_known=False` ürünlerde yalnızca CB. Skorlar kullanıcı başına, bilinen ürünler çıkarıldıktan sonraki tüm katalog üzerinde 0–1'e min-max normalize edilir.
- **Canlı seen filtresi:** Kullanıcının train'de gördüğü tüm ürünler (label 0 ve 1) önerilmez. Tercih formunda seçilen oyunlar da önerilmez.
- **Yedek (fallback):** Bilinmeyen / aralık dışı `user_idx`, train'de beğenisi olmayan kullanıcı ve geçerli oyun seçmeyen tercih formu `popularity` döndürür (`warnings` dolu olur).
- **Geçersiz girdi:** Tam sayı olmayan `user_idx` / `item_idx` 400 (servis) veya 422 (API doğrulaması) döndürür; aralık dışı `item_idx` tercihleri yok sayılır ve `warnings`'e yazılır.
- **`games_only=true` (varsayılan):** Öneri, popüler listesi ve aramada yalnızca `item_type == "game"` olan ürünler döner; aksesuar, konsol ve diğer (amiibo, üyelik/hediye kodu) ürünler elenir. `false` verilirse hepsi dahil edilir. Tür, `src/item_types.py` içinde kategori etiketleri ve başlık anahtar kelimeleriyle (sezgisel) belirlenir; `python scripts/check_item_types.py` örnek listeler basar.
- **Tekilleştirme:** `ContentBasedModel.recommend_topk` ve `recommend_from_items` doğrudan çağrıldığında `dedupe=False`. Mevcut serviste ve kullanıcı, tercih formu ile popüler öneri uç noktalarında varsayılan `dedupe=true`. Sıralanmış listede, daha önce seçilen bir ürünle aynı `title_dup_group` değerine sahip **veya** TF-IDF kosinüs benzerliği en az 0,7 olan aday atlanır. `dedupe=false` verilerek bu adım kapatılabilir. Tekilleştirme öneri listesini etkiler. `score()` ve adaptör skorları bu adımı uygulamaz. Başlık araması, kendi akışında `title_dup_group` üzerinden tekilleştirir.
- **`k`:** 1–100 arası (üstü 100'e kırpılır servis tarafında, API 100 üstünü reddeder).
- **CORS:** Varsayılan `*` (yalnızca geliştirme). Canlıda `CF_CORS_ORIGINS` ile ön yüz adresi verin.

## Ortam değişkenleri

`CF_DATA_DIR`, `CF_MODELS_DIR`, `CF_ALPHA` (varsayılan 0,7), `CF_CORS_ORIGINS`.

## Testler

```powershell
python tests/test_service.py     # 35 kontrol, FastAPI gerekmez
python tests/test_api.py         # 15 kontrol, HTTP uç noktaları; fastapi/httpx kurulu değilse atlanır
```

## Bilinen sınırlamalar

- Her çağrıda tüm katalog (25.610 ürün) skorlanır; tek çağrı yaklaşık 25–30 ms (geliştirici makinesi ölçümü). Çok eşzamanlı canlı kullanım için önbellek veya aday daraltma gerekir.
- `alpha` tam geçmişli validation'dan seçildi; tercih formu için ayrı ayarlanmadı. MF eklenirse `RecommenderService`'e ikinci bir CF modeli bağlanmalı (şimdilik yalnızca Item-kNN).
- Ürün türü sınıflandırması sezgiseldir ve kusursuz değil: aksesuarla gelen oyun paketleri (ör. mikrofonlu karaoke oyunları) aksesuar sayılıp elenebilir, bazı konsol/aksesuar ürünleri oyun görünebilir (örn. "Master Edition" konsol etiketi alan bir Zelda ürünü). Eğitimdeki beğenilerin yaklaşık %35'i aksesuar ürünlerinden geldiği için CF/CB bu ürünleri sık önerir; `games_only` süzgeci bunu yalnızca gösterim aşamasında temizler, modeli değiştirmez.
- Ön yüz bağlantısı ve kimlik doğrulama bu sürümde yok.
