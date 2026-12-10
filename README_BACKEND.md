# Backend: Öneri Servisi ve HTTP API

`src/service.py` (`RecommenderService`) öneri mantığını, `api/main.py` bunun FastAPI sarmalayıcısını içerir. Servis FastAPI'den bağımsız test edilebilir.

## Kurulum ve çalıştırma

```powershell
pip install -r requirements-backend.txt          # fastapi, uvicorn, httpx
python scripts/train_content_based.py            # saved_models/content_based yoksa (bir kez)
python -m uvicorn api.main:app --reload
```

Gerekli dosyalar: `data/`, `saved_models/popularity.pkl`, `saved_models/content_based/` (zorunlu) ve CF modeli klasörü: `saved_models/mf/` (varsayılan, ALS) veya `saved_models/itemknn/`. Seçilen CF modeli bulunamazsa servis uyarı verip yalnızca Content-Based ile çalışır. ALS için `implicit` paketi kurulu olmalı (`requirements.txt`).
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

## Kayıt, giriş ve tercih profili (ön yüz akışı)

Akış: **kayıt/giriş → (ilk girişte) tercih formu → kişisel öneriler → tercih güncelleme**.

| Yöntem | Yol | Açıklama |
|---|---|---|
| POST | `/auth/register` | Gövde `{"username","password"}`. 201 + `{token, token_type, expires_in, user}` (otomatik giriş) |
| POST | `/auth/login` | Aynı gövde. 200 + aynı yanıt; `user.has_preferences` ilk giriş mi anlamak için |
| POST | `/auth/logout` | Token'ı geçersiz kılar |
| GET | `/me` | Profil: `username`, `has_preferences`, `preferences` (oyun kartları), `limits` (`{min:3,max:5}`) |
| PUT | `/me/preferences` | Gövde `{"item_idxs":[...]}`; 3–5 farklı **oyun**. Eski tercihlerin yerine geçer (güncelleme de bu) |
| GET | `/me/recommendations?k=10` | Kayıtlı tercihlerden öneri. Tercih yoksa 409 (`detail.code = "preferences_required"`) |

Korumalı uç noktalar `Authorization: Bearer <token>` başlığı ister. Hata gövdesi: `{"detail": {"code": "...", "message": "..."}}`.
Kodlar: `username_taken` (409), `invalid_username` / `weak_password` / `invalid_preferences` (422), `invalid_credentials` / `unauthorized` (401), `too_many_attempts` (429), `preferences_required` (409).

Kurallar: kullanıcı adı 3–30 karakter (harf, rakam, `_ . -`), büyük/küçük harfe duyarsız benzersiz; şifre 8–128 karakter; 15 dakikada 5 hatalı girişten sonra o kullanıcı adı geçici kilitlenir; oturum 7 gün geçerli.

React + Vite örneği (`http://localhost:5173`):

```js
const API = "http://127.0.0.1:8000";
const call = async (path, { method = "GET", body, token } = {}) => {
  const res = await fetch(API + path, {
    method,
    headers: { "Content-Type": "application/json", ...(token ? { Authorization: `Bearer ${token}` } : {}) },
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json();
  if (!res.ok) throw Object.assign(new Error(data.detail?.message ?? "Hata"), { code: data.detail?.code, status: res.status });
  return data;
};

const { token, user } = await call("/auth/login", { method: "POST", body: { username, password } });
localStorage.setItem("token", token);                       // basit çözüm; canlıda güvenli saklama düşünün
if (!user.has_preferences) { /* tercih formunu göster */ }
await call("/me/preferences", { method: "PUT", token, body: { item_idxs: [264, 15, 902] } });
const recs = await call("/me/recommendations?k=10", { token });   // recs.items[...]
```

Güvenlik notu (ders projesi düzeyi): şifreler PBKDF2-SHA256 ile tuzlu saklanır, token'lar veritabanında yalnızca özet olarak tutulur. E-posta doğrulama, şifre sıfırlama ve HTTPS yoktur; canlıya almadan önce HTTPS arkasına koyun. Kullanıcılar `app.db` (SQLite) dosyasında tutulur, `.gitignore`'a ekleyin.

## Davranış kuralları (README sözleşmesiyle uyumlu)

- **Hibrit model:** Servis, `src/recommend.py` içindeki dondurulmuş `HybridModel`'i kullanır: varsayılan **ALS + CB, alpha = 0,8** (validation'da seçildi; ortak validation protokolünde en yüksek NDCG@10). `CF_MODEL=Item-kNN` ile Item-kNN + CB (alpha = 0,6) seçilebilir. `CF_ALPHA` yalnızca ağırlığı elle değiştirmek içindir (boşsa dondurulmuş değer). Tercih formu akışında ALS, seçilen oyunlardan ridge fold-in ile kullanıcı vektörü hesaplar.
- **Skor birleştirme:** `cf_known=True` ürünlerde `alpha * CF + (1 - alpha) * CB`, `cf_known=False` ürünlerde yalnızca CB. Skorlar kullanıcı başına, bilinen ürünler çıkarıldıktan sonraki tüm katalog üzerinde 0–1'e min-max normalize edilir.
- **Canlı seen filtresi:** Kullanıcının train'de gördüğü tüm ürünler (label 0 ve 1) önerilmez. Tercih formunda seçilen oyunlar da önerilmez.
- **Yedek (fallback):** Bilinmeyen / aralık dışı `user_idx`, train'de beğenisi olmayan kullanıcı ve geçerli oyun seçmeyen tercih formu `popularity` döndürür (`warnings` dolu olur).
- **Geçersiz girdi:** Tam sayı olmayan `user_idx` / `item_idx` 400 (servis) veya 422 (API doğrulaması) döndürür; aralık dışı `item_idx` tercihleri yok sayılır ve `warnings`'e yazılır.
- **`games_only=true` (varsayılan):** Öneri, popüler listesi ve aramada yalnızca `item_type == "game"` olan ürünler döner; aksesuar, konsol ve diğer (amiibo, üyelik/hediye kodu) ürünler elenir. `false` verilirse hepsi dahil edilir. Tür, `src/item_types.py` içinde kategori etiketleri ve başlık anahtar kelimeleriyle (sezgisel) belirlenir; `python scripts/check_item_types.py` örnek listeler basar.
- **`dedupe=true` (varsayılan):** Aynı `title_dup_group`'tan ve TF-IDF kosinüsü ≥ 0,7 olan ürünlerden yalnızca en yüksek skorlusu listelenir.
- **`k`:** 1–100 arası (üstü 100'e kırpılır servis tarafında, API 100 üstünü reddeder).
- **CORS:** Varsayılan olarak yalnızca `http://localhost:5173` ve `http://127.0.0.1:5173` izinli. Canlıda `CF_CORS_ORIGINS` ile ön yüz adresini verin.

## Ortam değişkenleri

`CF_DATA_DIR`, `CF_MODELS_DIR`, `CF_MODEL` (`ALS` varsayılan | `Item-kNN`), `CF_ALPHA` (boşsa dondurulmuş: ALS 0,8 / Item-kNN 0,6), `CF_DB_PATH` (varsayılan `app.db`), `CF_CORS_ORIGINS` (varsayılan `http://localhost:5173,http://127.0.0.1:5173`).

## Testler

```powershell
python tests/test_service.py     # 41 kontrol (HybridModel tutarlılığı dahil), FastAPI gerekmez
python tests/test_accounts.py    # 34 kontrol, kayıt/giriş/tercih, FastAPI gerekmez
python tests/test_api.py         # 30 kontrol (CORS ve kimlik doğrulama dahil), HTTP uç noktaları; fastapi/httpx kurulu değilse atlanır
```

## Bilinen sınırlamalar

- Her çağrıda tüm katalog (25.610 ürün) skorlanır; tek çağrı yaklaşık 25–30 ms (geliştirici makinesi ölçümü). Çok eşzamanlı canlı kullanım için önbellek veya aday daraltma gerekir.
- `alpha` (ALS için 0,8, Item-kNN için 0,6) tam geçmişli ortak validation'dan seçildi; tercih formu için ayrı ayarlanmadı. Aynı anda yalnızca bir CF modeli kullanılır (üçlü ALS + Item-kNN + CB hibriti yok).
- Ürün türü sınıflandırması sezgiseldir ve kusursuz değil: aksesuarla gelen oyun paketleri (ör. mikrofonlu karaoke oyunları) aksesuar sayılıp elenebilir, bazı konsol/aksesuar ürünleri oyun görünebilir (örn. "Master Edition" konsol etiketi alan bir Zelda ürünü). Eğitimdeki beğenilerin yaklaşık %35'i aksesuar ürünlerinden geldiği için CF/CB bu ürünleri sık önerir; `games_only` süzgeci bunu yalnızca gösterim aşamasında temizler, modeli değiştirmez.
- Kayıtlı kullanıcılar eğitim verisinde olmadığı için öneriler her zaman kayıtlı tercihlerden üretilir (kullanıcı etkileşim geçmişi tutulmaz); tıklama/beğeni geri bildirimi henüz yok.
