# cf_recommender — Amazon Reviews 2023 (Video Games) Öneri Modelleri

## 1. Proje Özeti ve Klasör Yapısı

Bu proje **Amazon Reviews 2023 (Video Games)** veri seti için Popularity, Item-kNN, Implicit ALS ve Content-Based (CB) modellerini içerir. `ContractAdapter` ve `CBContractAdapter` ortak skor sözleşmesini uygular. Mevcut Item-kNN + CB hibrit ön izlemesi ve ilk backend sürümü de projede yer alır. [ALS teknik notları](docs/mf_notes.md) ve [backend dokümantasyonu](README_BACKEND.md) ilgili kullanım ayrıntılarını içerir.

### Klasör Yapısı

```text
cf_recommender/
├── data/                              # Veri dosyaları (.gitignore ile hariç tutulur)
│   ├── train.csv                      # Eğitim etkileşimleri (624.971 satır)
│   ├── val.csv                        # Doğrulama etkileşimleri (94.745 satır)
│   ├── test.csv                       # Test etkileşimleri (94.745 satır)
│   ├── eval_negatives.csv             # Kullanıcı başına 99 negatif aday (94.745 satır)
│   ├── user_map.csv                   # user_id <-> user_idx eşlemesi (94.745 kullanıcı)
│   ├── item_map.csv                   # parent_asin <-> item_idx eşlemesi (25.610 ürün)
│   └── items.csv                      # Ürün meta verileri
├── src/                               # Kaynak kod modülleri
│   ├── __init__.py
│   ├── data_loader.py                 # Veri yükleme, CSR matrisler ve aday havuzu inşası
│   ├── evaluation.py                  # Standart değerlendirme (HR@10, NDCG@10, Prec@10, Rec@10, Cov@10)
│   ├── filtering.py                   # Girdi doğrulama ve bilinen ürünleri çıkarma (apply_exclude_seen)
│   ├── contract.py                    # Hibrit entegrasyon için ortak sözleşme adaptörü (ContractAdapter)
│   ├── contract_cb.py                 # Content-Based sözleşme adaptörü (CBContractAdapter)
│   ├── recommend.py                   # Item-kNN veya ALS + CB için ortak hibrit skorlayıcı
│   ├── service.py                     # Mevcut Item-kNN + CB öneri servisi
│   ├── item_types.py                  # Servisin kullandığı ürün türü sınıflandırması
│   └── models/
│       ├── __init__.py
│       ├── popularity.py              # Popülerlik baseline modeli (PopularityModel)
│       ├── item_knn.py                # Kosinüs + Shrinkage Item-kNN modeli (ItemKNNModel)
│       ├── mf.py                      # Implicit ALS Matrix Factorization (ALSModel)
│       └── content_based.py           # TF-IDF ve kosinüs tabanlı model
├── api/                               # Mevcut FastAPI sarmalayıcısı
├── saved_models/                      # Eğitilmiş model ağırlıkları (.gitignore ile hariç tutulur)
│   ├── popularity.pkl                 # Kayıtlı PopularityModel
│   ├── itemknn/                       # Kayıtlı en iyi ItemKNNModel (W.npz, R.npz, params.json)
│   ├── mf/                            # ALS kullanıcı ve ürün faktörleri, R.npz, params.json
│   └── content_based/                 # Yerelde üretilen CB model dosyaları
├── results/                           # Değerlendirme ve arama sonuçları
│   ├── popularity_activity_val.csv
│   ├── popularity_activity_test.csv
│   ├── itemknn_val_grid_stage1.csv
│   ├── itemknn_val_grid_stage2.csv
│   ├── itemknn_activity_val.csv
│   ├── adapter_val_check.json         # ContractAdapter validation regresyon ve performans raporu
│   ├── mf_val_main_comparison.csv     # CF modellerinin validation karşılaştırması
│   ├── hybrid_preview_val.csv         # Item-kNN + CB validation ağırlık taraması
│   └── cb_*_val.csv                   # CB kapsam, popülerlik ve tercih formu analizleri
├── notebooks/                         # Deney ve analiz defterleri
│   ├── 01_baseline.ipynb
│   ├── 02_item_based_cf.ipynb
│   ├── 02b_cf_analysis.ipynb
│   ├── 03_mf.ipynb
│   ├── 03_matrix_factorization.ipynb
│   └── 04_comparison_examples.ipynb
├── tests/                             # Doğrulama test betikleri (pytest gerektirmez)
│   ├── test_exclude_seen.py           # seen_matrix, filtreleme ve sınır durum testleri (39 kontrol)
│   ├── test_contract.py               # ContractAdapter ortak sözleşme testleri (27 kontrol)
│   ├── test_mf_contract.py            # ALS sözleşme testleri
│   ├── test_contract_cb.py            # CB modeli ve adaptör testleri
│   ├── test_service.py                # Öneri servisi testleri
│   └── test_api.py                    # FastAPI uç nokta testleri
├── scripts/                           # Doğrulama ve regresyon betikleri
│   └── check_adapter_regression.py    # Tüm validation üzerinde adaptör regresyon, süre ve bellek ölçümü
├── examples/                          # Entegrasyon ve kullanım örnekleri
│   ├── contract_usage.py              # Kayıtlı Item-kNN ve ContractAdapter örneği
│   ├── mf_usage.py                    # Kayıtlı ALS kullanım örneği
│   ├── contract_usage_cb.py           # CB adaptörü ve mevcut hibrit örneği
│   └── hybrid_usage.py                # Sabit hibrit ile iki öneri akışı
├── requirements.txt                   # Temel paket bağımlılıkları
├── requirements-backend.txt           # API ve HTTP test bağımlılıkları
└── README.md
```

---

## 2. Kurulum ve Çalıştırma

### Ortam ve Paket Sürümleri (Gerçek Ortamdan)

- **Python Sürümü:** `Python 3.14.0`
- **Temel Paket Sürümleri (`.venv` ortamından):**
  - `numpy==2.5.4`
  - `pandas==3.0.6`
  - `scipy==1.18.1`
  - `scikit-learn==1.9.1`
  - `matplotlib==3.11.2`
  - `tqdm==4.70.1`
  - `jupyter==1.1.1`
  - `implicit==0.7.3`
  - `psutil==7.2.2`

Kurulum için:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Sabitler ve Tohum (Seed) Değerleri

- **`TIE_BREAK_SEED = 42`** (`src/evaluation.py`): Eşit skorlu adayların sıralamasında aday listesi sırasından kaynaklanan yanlılığı önlemek için `np.random.default_rng(42)` ile üretilen `1e-10` ölçekli deterministik gürültü tohumu.
- **`K = 10`** (`src/evaluation.py`): Top-K değerlendirme kesim noktası.
- **`COLD_ITEM_PENALTY_DEFAULT = -1e9`** (`src/evaluation.py`) ve **`FILTERED_SCORE = -1e9`** (`src/filtering.py`): Soğuk ve filtrelenen ürünlere atanan sonlu taban skor (`-np.inf` yerine sonlu `-1e9` kullanılarak tie-break mekanizmasının korunması sağlanır).

### Testlerin ve Betiklerin Çalıştırılması

Proje kök dizininden:

```bash
# 1. Bilinen ürün filtresi ve sınır durum testleri (39/39 kontrol)
.venv\Scripts\python.exe tests/test_exclude_seen.py

# 2. Ortak sözleşme adaptörü (ContractAdapter) doğrulama testleri (27/27 kontrol)
.venv\Scripts\python.exe tests/test_contract.py

# 3. Tüm validation seti (75.799 kullanıcı) uçtan uca regresyon, süre ve bellek kontrolü
.venv\Scripts\python.exe scripts/check_adapter_regression.py

# 4. Kayıtlı Item-kNN modelini yükleme ve ContractAdapter örnek kullanımı
.venv\Scripts\python.exe examples/contract_usage.py
```

---

## 3. Veri

- **Boyutlar:**
  - Kullanıcı sayısı (`N_USERS`): **94.745** (`user_idx`: `0 .. 94744`)
  - Ürün sayısı (`N_ITEMS`): **25.610** (`item_idx`: `0 .. 25609`)
- **Bölünmeler (Splits) ve Satır Sayıları:**
  - `train.csv`: **624.971** satır (`label == 1`: **504.975**, `label == 0`: **119.996**)
  - `val.csv`: **94.745** satır (`label == 1`: **75.799**, `label == 0`: **18.946**)
  - `test.csv`: **94.745** satır (`label == 1`: **74.021**, `label == 0`: **20.724**)
- **Etiket (`label`) Tanımı:** Kullanıcının ürüne verdiği puan `rating >= 4` ise pozitif etkileşim (`label = 1`), düşük puan ise negatif etkileşim (`label = 0`) olarak tanımlanmıştır.
- **`interaction_matrix` vs `seen_matrix` Farkı:**
  - `interaction_matrix` (`94.745 x 25.610` seyrek CSR): Sadece `train.csv` içindeki **`label == 1`** (beğeni) satırlarından oluşturulur (`nnz = 504.975`). CF modellerinin eğitiminde ve benzerlik hesaplarında kullanılır.
  - `seen_matrix` (`94.745 x 25.610` seyrek CSR): `train.csv` içindeki **tüm** satırlardan (`label == 0` ve `label == 1`, `nnz = 624.971`) oluşturulur. Canlı öneride kullanıcının daha önce gördüğü (beğendiği veya beğenmediği) hiçbir ürünün tekrar önerilmemesi için filtrelemede kullanılır. Veri sızıntısını önlemek amacıyla `val` ve `test` etkileşimlerini içermez.
- **100'lük Aday Havuzları (`val_candidates`, `test_candidates`):**
  - İlgili bölünmede `label == 1` etkileşimi bulunan her kullanıcı için (`val`: 75.799 kullanıcı, `test`: 74.021 kullanıcı) 100 elemanlı aday dizisi oluşturulur:
    - **İndeks `0`:** Kullanıcının gerçek pozitif (hedef) ürünü.
    - **İndeks `1 .. 99`:** `eval_negatives.csv` dosyasından gelen 99 negatif ürün.

---

## 4. Değerlendirme Protokolü

- **Veri Disiplini:** Tüm model mimarisi, hiperparametre (`k=2000`, `shrink=100.0`, `pop_weight=0.01`) ve hibrit birleştirme ağırlığı (`alpha`) kararları **SADECE validation** seti üzerinde verilir. Test seti hiçbir seçim veya ayar aşamasında kullanılmaz; yalnızca final karşılaştırmada bir kez çalıştırılır.
- **Metrikler (`K = 10`):**
  - **`HR@10` (`HitRate@10`):** Hedef pozitif ürün kullanıcının Top-10 listesine girdiyse `1`, girmediyse `0` alır; tüm değerlendirme kullanıcıları üzerinden ortalaması alınır.
  - **`NDCG@10`:** Hedef pozitif ürün Top-10 içinde `r` (`1 .. 10`) sırasındaysa `1 / log2(r + 1)`, değilse `0` alır; sıralama kalitesini ölçer.
  - **`Precision@10`:** Kullanıcı başına tek pozitif hedef ürün bulunduğu için `HR@10 / 10` değerine eşittir.
  - **`Recall@10`:** Kullanıcı başına tek pozitif hedef ürün bulunduğu için `HR@10` değerine eşittir.
  - **`Coverage@10`:** Mevcut tanımıyla, değerlendirilen tüm kullanıcıların modele göre sıralanmış **100'lük aday havuzu içindeki gerçek Top-10** listelerinde görünen benzersiz ürün sayısının toplam katalog büyüklüğüne (`25.610`) oranıdır. **Önemli Not:** Bu ölçüm 100'lük aday havuzuna bağlıdır; rastgele bir model bile her kullanıcıda farklı adaylar seçildiği için aday havuzu üzerinde yüksek kapsama üretir.

---

## 5. Ortak Model Sözleşmesi

1. Kimlik: Ortak anahtar item_idx (parent_asin <-> item_idx eşlemesi data_v1_final'dan gelir).
2. Arayüz: score(users, candidates) ve score_from_items(item_idxs, candidates). Çıktı: user_idx, item_idx, score, cf_known. Yeni kullanıcıda user_idx = -1.
3. Adaylar: val/test için hazır 100'lük havuzlar (1 pozitif + 99 negatif).
4. Skor: 0-1 aralığı. Kullanıcı başına aday havuzunda min-max; tüm skorlar eşitse normalize skor 0. Bilinen ürünler önce adaylardan çıkarılır, sonra skorlanır ve normalize edilir; maskelenmiş (-1e9) değerler normalizasyona girmez. Canlı sistemde aday havuzu ve normalizasyon backend aşamasında ayrıca tanımlanır.
5. cf_known: interaction_matrix'te hiç pozitif etkileşimi olmayan ürünler cf_known=False'tur; CF skoru bu ürünler için üretilmez (score=0.0). CF tarafı normalizasyonu sadece cf_known=True adaylar üzerinde yapar. Content-Based model ise her ürünü tanıdığı için normalizasyonunu TÜM adaylar (cf_known=False dahil) üzerinde yapar.
6. Seen filtresi: Canlı sistemde kullanıcının bildiği tüm ürünler (label 0 ve 1) filtrelenir. Offline değerlendirmede val/test hedef ürünü filtrelenmez.
7. Hybrid: cf_known=True ürünler için alpha * CF + (1 - alpha) * CB; cf_known=False ürünler için yalnızca CB skoru kullanılır. alpha 0-1 arasında 0,1 adımlarla sadece validation üzerinde seçilir.
8. Bilinmeyen durumlar: hiçbir modelin tanımadığı ürün en düşük skoru alır; bilinmeyen kullanıcıda Popularity'ye düşülür.
9. Yeni kullanıcı: tercih formundan 3-5 oyun seçerse Item-kNN ve Content-Based birlikte score_from_items ile öneri üretir; geçersiz oyunlar yok sayılır; geçerli oyun kalmazsa Popularity kullanılır.

---

## 6. Content-Based ve Hibrit Ön İzleme

`ContentBasedModel`, `items.csv` içindeki `text_for_tfidf` alanını `item_idx` sırasıyla okur. İngilizce durak sözcükleri elenir ve TF-IDF için unigram ve bigram, `max_features=50000`, `min_df=2`, `max_df=0.3` ve `sublinear_tf=True` kullanılır. Kullanıcı profili train beğenilerinden oluşturulur ve adaylar kosinüs benzerliğiyle skorlanır. `CBContractAdapter` ortak çıktı şemasını üretir ve geçerli adayların tamamında min-max uygular. Bilinmeyen veya profilsiz kullanıcı için Popularity kullanılır. Gösterim sırasında isteğe bağlı tekilleştirme, aynı `title_dup_group` değerini veya en az 0,7 TF-IDF kosinüs benzerliğini kullanır.

`saved_models/` Git dışında tutulur. Yerel CSV bölünmeleri, `user_idx` ve `item_idx` eşlemeleri ile kayıtlı CF modellerinin train matrisleri doğrulandıktan sonra, CB dosyaları eksikse `python scripts/train_content_based.py` komutunu proje kökünden çalıştırın. Betik, train pozitif matrisi ve katalog metninden yalnızca `saved_models/content_based/` altında `tfidf_items.npz`, `profiles.npz`, `vectorizer.joblib`, `params.json` ve `dup_groups.npy` üretir. `examples/contract_usage_cb.py` örneğini bu dosyalar hazırken çalıştırın. Örnek, `params.json` yoksa kendi eğitimini başlatır.

`vectorizer.joblib` Python 3.14.0, scikit-learn 1.9.1, joblib 1.6.0, NumPy 2.5.4 ve SciPy 1.18.1 ile yeniden üretildi ve aynı sürümlerle yeni bir süreçte yüklendi. Backend ortamında kayıtlı dosyayı yeniden kullanırken bu sürümleri eşleştirin. [scikit-learn model saklama dokümantasyonu](https://scikit-learn.org/stable/model_persistence.html)

[Hibrit ön izleme](results/hybrid_preview_val.csv), 75.799 validation kullanıcısı üzerinde Item-kNN + CB karışım ağırlığını 0,1 adımlarla tarar. En yüksek HR@10 `alpha=0.7` için 0,6836, en yüksek NDCG@10 `alpha=0.6` için 0,4820. Mevcut servis `0.7` kullanır. Bu taramada `evaluate` train'de hiç görünmeyen ürünlere soğuk ürün cezası uygular. Yeni ortak validation deneyinin protokolü aşağıda açıklanmıştır. Hibrit karışım ağırlığı, ALS eğitimindeki `alpha` parametresinden ayrıdır.

Kayıtlı CB modeliyle yapılan salt okunur kontrolde ham CB'nin HR@10 değeri 0,479993, adaptörünki 0,483331. NDCG@10 0,296757'den 0,298846'ya çıktı. Yalnızca train'de beğenisi olmayan 590 kullanıcının skorları Popularity ile değiştirildiğinde adaptörle aynı değerler elde edildi. Train'de beğenisi bulunan 75.209 kullanıcının hedef ürün sıraları değişmedi. Bu kontrol mevcut ön izleme protokolünün soğuk ürün cezasını ve eşitlik çözümünü kullandı.

Ek sonuçlar [popülerlik kovaları](results/cb_popularity_buckets_val.csv), [tam katalog kapsamı](results/cb_full_catalog_coverage_val.csv), [tercih formu](results/cb_onboarding_val.csv) ve [örnek öneriler](results/example_recommendations_cb.md) dosyalarında yer alır. `scripts/check_cb_adapter.py` CB'yi tekrar eğitir ve `results/hybrid_preview_val.csv` üzerine yazar. Kayıtlı modeli doğrularken eğitim ve sonuç yazımı içermeyen kontrolleri kullanın.

### Ortak hibrit skorlayıcı ve öneri arayüzü

`src.recommend.HybridModel(cf_adapter, cb_adapter, alpha)` bir `ContractAdapter` (Item-kNN veya ALS) ve aynı veriyle oluşturulmuş bir `CBContractAdapter` alır. `score(users, candidates, mode="live", target_items=None)` ve `score_from_items(item_idxs, candidates)` çağrıları `user_idx`, `item_idx`, `score`, `cf_known` sütunlarını döndürür. Offline çağrıda `mode="offline"` ve hedef ürünler verilir. Aday kimlikleri, sırası ve CF maskesi iki çıktı arasında kontrol edilir.

Adaptörler kullanıcı başına min-max uygular. CF, pozitif train etkileşimi bulunan adayları; CB, tüm geçerli adayları normalize eder. Hibrit, CF skoru kullanılabiliyorsa `alpha * CF + (1 - alpha) * CB` hesaplar ve diğer adaylarda CB skorunu korur. Bilinmeyen veya profilsiz kullanıcıda ve geçerli tercih kalmadığında Popularity kullanılır. Seçilen ürünler yalnızca CB ile skorlanabiliyorsa öneriler CB profilinden üretilir.

Gülçin modeli başlangıçta bir kez yükleyip iki akışta da aynı nesneyi kullanabilir. Varsayılan `ALS + CB`, `alpha=0.8`. `cf_model="Item-kNN"` verilirse `Item-kNN + CB`, `alpha=0.6` yüklenir. Her iki ağırlık validation'da seçilip `FROZEN_HYBRID_WEIGHTS` içinde sabitlenmiştir.

```python
from src.recommend import load_recommender

model = load_recommender(data_dir="data", models_dir="saved_models")
existing_user = model.recommend_for_user(user_idx=5, k=5)
preference_form = model.recommend_from_items(item_idxs=[0, 10, 25], k=5)
```

Her çağrı JSON'a çevrilebilir bir liste döndürür. Satır alanları `rank`, `item_idx`, `score` ve `cf_known`. `candidates` verilmezse tüm katalog skorlanır. Bilinen kullanıcının train geçmişi ve tercih formunda seçilen ürünler ilgili akıştan çıkarılır. Canlı skor eşitliklerinde küçük `item_idx` önce gelir. Ürün başlığı, görsel, tür filtreleme, tekilleştirme ve HTTP bağlantısı backend'in sunum katmanına aittir. Çalıştırılabilir örnek için `python examples/hybrid_usage.py` kullanın.

### Ortak validation protokolü

- 75.799 pozitif validation hedefi, kullanıcı başına 100 aday ve eşitlik çözümünde seed 42. Tüm modeller aynı aday sırasını kullanır. Saf CF, pozitif train etkileşimi olmayan adayları sıralamaz. CB ve hibritlerde genel soğuk ürün cezası uygulanmaz. Bu nedenle hibritin `alpha=1.0` satırında soğuk adayların CB skoru korunur.
- Her CF modeli için 11 ağırlık, NDCG@10 ile seçilir. Eşitlikte HR@10 ve ardından daha küçük ağırlık kullanılır. Tam katalog kapsamı, tüm modellerde ortak 10.000 kişilik validation örnekleminde, train geçmişi elenerek ölçülür. `games_only` ve `dedupe` uygulanmaz. Bu kapsam, 100 aday içindeki Coverage@10'dan ayrı raporlanır.
- Tercih formu, train'de en az beş beğenisi olan 5.000 validation kullanıcısıyla simüle edilir. Her kullanıcı için seed 42 ile seçilen aynı beş oyunun ilk 3, 4 ve 5'i bütün modellerde kullanılır. Hibrit ağırlıkları genel validation seçiminden alınır.

En yüksek validation NDCG@10 değerini `ALS + CB`, `alpha=0.8` ile aldı (0,523587). Aynı protokolde saf ALS 0,505024, en iyi `Item-kNN + CB` ise `alpha=0.6` ile 0,481194 aldı. Bu seçim validation sonuçlarına dayanır. [Model karşılaştırması](results/hybrid_common_val_comparison.csv) · [Ağırlık taraması](results/hybrid_common_val_alpha.csv) · [Soğuk hedefler](results/hybrid_common_val_cold_items.csv) · [Tam katalog](results/hybrid_common_val_catalog.csv) · [Tercih formu](results/hybrid_common_val_onboarding.csv)

`python scripts/run_hybrid_validation.py --output-dir <yeni-sonuc-klasoru>` kayıtlı modelleri kullanır ve mevcut sonuç dosyalarının üzerine yazmaz. `python tests/test_hybrid.py` eğitim gerektirmeyen hibrit, sıralama ve metrik kontrollerini çalıştırır.

### Nihai test protokolü

`scripts/run_hybrid_test.py` altı modeli aynı 74.021 pozitif test hedefi, kullanıcı başına 100 aday ve seed 42 ile değerlendirir. Validation'da seçilen ağırlıkları doğrudan kullanır. Aday havuzu kapsamı ve train geçmişi elenmiş tam katalog kapsamı farklı sütunlardadır. Tam katalog için test kullanıcılarından seed 42 ile ortak 10.000 kişilik örneklem alınır. Aktivite grupları, train'deki toplam etkileşim sayısına göre 3, 4–6 ve 7+ olarak tanımlanır. Train'de hiç görülmemiş ürünler ve train'de pozitif etkileşimi olmayan ürünler ayrı raporlanır. Mevcut dosyaları koruyarak tekrar çalıştırmak için yeni bir `--output-dir` verin.

Nihai testte sabit `ALS + CB` (`alpha=0.8`) HR@10 **0,620729**, NDCG@10 **0,431101** ve tam katalog Coverage@10 **%13,65** elde etti. Aynı protokolde saf ALS için bu değerler **0,600938**, **0,417219** ve **%8,17**. Train'de pozitif etkileşimi bulunmayan 462 hedefte `Item-kNN + CB` en yüksek NDCG@10 değerine ulaştı (0,362816). Teslim edilen varsayılan, validation'da seçilen `ALS + CB` yapılandırmasıdır.

[Nihai test karşılaştırması](results/hybrid_final_test_comparison.csv) · [Soğuk hedefler](results/hybrid_final_test_cold_items.csv) · [Aktivite kırılımı](results/hybrid_final_test_activity.csv) · [Tam katalog kapsamı](results/hybrid_final_test_catalog.csv)

### Gülçin'e aktarılacak Git dışı dosyalar

Bu dosyaları eşleşen tek veri sürümünden, listedeki dizin yapısıyla aktarın. Öneri işlevi için `train.csv` ve kullanılacak model dosyaları yeterli. Ürün ve kullanıcı kimliği eşlemeleri ile katalog meta verileri, ürünü ve kullanıcıyı uygulama tarafında çözmek için kullanılır. Validation ve test bölünmeleri değerlendirme içindir.

| Konum | Dosyalar |
|---|---|
| `data/` | `train.csv`, `user_map.csv`, `item_map.csv`, `items.csv` |
| `data/` değerlendirme | `val.csv`, `test.csv`, `eval_negatives.csv` |
| `saved_models/` | `popularity.pkl` |
| `saved_models/mf/` | `params.json`, `R.npz`, `user_factors.npy`, `item_factors.npy` |
| `saved_models/itemknn/` | `params.json`, `R.npz`, `W.npz` |
| `saved_models/content_based/` | `params.json`, `tfidf_items.npz`, `profiles.npz`, `vectorizer.joblib`, `dup_groups.npy` |

Python ortamı için `python -m pip install -r requirements.txt` kullanın. Kayıtlı modellerin doğrulandığı sürümler Python 3.14.0, NumPy 2.5.4, SciPy 1.18.1, pandas 3.0.6, `implicit` 0.7.3, scikit-learn 1.9.1, joblib 1.6.0 ve threadpoolctl 3.7.0. CB dosyaları eksikse aynı `train.csv` ve `items.csv` ile [CB yeniden üretim adımını](#6-content-based-ve-hibrit-ön-izleme) kullanın. Teslim için tablodaki dosyalar yeterlidir. Backend ve frontend entegrasyonu Gülçin ve ekibinin sorumluluğundadır.

---

## 7. Veri Denetimi Bulguları

- `train ∩ val`, `train ∩ test`, `val ∩ test` kullanıcı-ürün çifti kesişimi: **0 / 0 / 0**.
- Negatiflerin kullanıcının train'inde olması: **0**.
- Negatifler katalogdan düzgün (uniform) örneklenmiş: negatif ürünlerin ortalama/medyan popülerliği **19,7 / 7**, katalogla aynı.
- Test pozitiflerinin ortalama/medyan popülerliği **139,8 / 43** (pozitifler negatiflere göre yaklaşık 6-7 kat daha popüler); bu yüzden Popularity baseline yüksek görünür.
- `cf_known=False` ürün sayısı **243** (aday satırlarının yaklaşık **%0,95**'i, katalog payıyla aynı).

---

## 8. Bilinen Sınırlamalar

- `src/evaluation.py` içindeki Coverage@10, 100 adaydan oluşturulan Top-10 listelerini kullanır. Tam katalog Coverage@10 ayrı bir ölçümdür. Mevcut ölçümler [CF karşılaştırmasında](results/mf_val_main_comparison.csv) ve [CB kapsam sonuçlarında](results/cb_full_catalog_coverage_val.csv) yer alır.
