# ai-microservice

Yapay zekâ servisi (Python, FastAPI). Sıfırdan yazılır; `server` (ASP.NET Core API) bu servisi HTTP üzerinden çağırır, sözleşme OpenAPI ile tanımlanır. Arayüz bu servise doğrudan bağlanmaz.

Kapsam:

- **NLP:** serbest metinden proje bilgisini çıkarma (il, kat, daire, alan, kalite …)
- **Tamamlama:** yazılmayan girdilerin (kat, daire, arsa, blok) tahmini
- **Parsel ve imar:** TAKS, KAKS, Hmax ve plan kat adedinden yapının yasal üst sınırları (Planlı Alanlar İmar Yönetmeliği), projenin bu sınırlarla denetimi
- **Süre:** bitiş süresi tahmini ve belirsizlik aralığı
- **Çizim:** DXF kat planı okuma ve kural tabanlı plan alternatifi üretme

## Durum

| Bileşen | Durum |
|---|---|
| Süre tahmini | Model, eğitim betiği, model kartı ve API ucu hazır |
| Tamamlama: kat, daire, arsa, blok | Tek model (`completion_v4`, alan başına iki model, ortak regresörden, hepsi Lasso: dört hücrede sabit, dört hücrede seçimli tarif), eğitim betiği, model kartı ve API ucu hazır |
| Tamamlama → süre → maliyet | Tek uç (`/v1/estimate`): boş alanlar tamamlanır, aynı değerler süreye ve maliyete girer |
| Parsel ve imar | Yapı sınırları, tutarlılık denetimi, metinden imar bilgisi; kat tahmini imar sınırını aşmaz |
| NLP: metinden proje bilgisi | Kural tabanlı ayrıştırıcı ve API ucu hazır |
| Miktar, birim fiyat, maliyet (65 kalem) | Hesap çekirdeği, hesap izi ve API ucu hazır (C# uygulamasının referansı) |
| Piyasa kalibrasyonu | `market_v1` (kalite katsayısı, 16 internet yayını) ve piyasa bandı hazır, serviste varsayılan açık (deneysel market_v2 19 Aralık'ta kaldırıldı) |
| Çizim | DXF okuyucu ve ölçüm (mahal, daire, pencere, kapı, metraj, mevzuat ön kontrolü), kural tabanlı plan çizici (9 düzen); `/v1/drawing/read`, `/v1/drawing/alternatives` (çiz → oku → imar → süre ve maliyet) |

## Yapı

Ürün tek dağıtım dosyasıdır: `models/engine/esticrete-regressor-v1-<tarih>.ckpt`. Üründe yapay sinir ağı yoktur.

| Parça | Nasıl çalışır | `.ckpt` içinde |
|---|---|---|
| Süre | Lasso (`duration_v5`) | evet, 1 görev |
| Maliyet referans bandı | Lasso (`cost_band_v6`) | evet, 1 görev |
| Tamamlama: kat, daire, arsa, blok | Lasso (`completion_v4`) | evet, 8 görev |
| Beton ve demir miktarı | doğrusal regresyon (`quantity_v3`) | evet, 2 görev; motor katsayıyı katalogdan okur |
| Miktar, fiyat, maliyet (65 kalem) | kural ve formül (`cost/`) | hayır |
| Piyasa kalibrasyonu | yayın ortancasına eşitleme (`market_v1.json`) | hayır |
| Metin ayrıştırıcı, imar, çizim | kural (`nlp/`, `zoning.py`, `drawing/`) | hayır |

Yöntem kıyasları ürünün dışında, `experiments/` altındadır ([liste](experiments/README.md)).

## Klasörler

```
ai-microservice/
├── src/esticrete_ai/
│   ├── settings.py     yollar (ESTICRETE_DATA_DIR, ESTICRETE_MODELS_DIR)
│   ├── data/           şema ve yükleyici: ham CSV → temiz, tipli tablo
│   ├── loglinear.py    ortak ürün modeli (log hedefte Lasso; JSON olarak saklanır; aralık ve yuvarlama kuralı)
│   ├── tasks.py        model kaydı: dört öğrenen ürün modeli ve .ckpt'nin 12 görevi tek yerde
│   ├── validation.py   tek doğrulama çekirdeği: il gruplu 5 kat × 3 tekrar, skorlar, aralık kapsaması
│   ├── datasets.py     eğitim kümeleri (kesilmesiz kohort, bant, tamamlama, sentetik miktar); servis yüklemez
│   ├── regressor.py    .ckpt biçimi ve hazır modellerle aynı arayüz (EsticreteRegressor)
│   ├── duration/       süre: özellikler (6), model (Lasso), kesilme analizi, değerlendirme
│   ├── completion/     tamamlama: kat, daire, arsa, blok; alan başına iki Lasso (yazılan alanlarla / yalnız kapalı alan)
│   ├── zoning.py       parsel ve imar: yapı sınırları, denetim, öneriler (PAİY maddeleriyle)
│   ├── nlp/            metin ayrıştırıcı: normalizasyon, il bulucu, alan çıkarıcılar, ölçüm
│   ├── drawing/        çizim: DXF okuyucu (reader), ölçüm (measure), daire modülleri ve kat düzenleri (modules, layout), DXF yazıcı (writer), plan alternatifleri (generator), mevzuat ön kontrolü (check), servis akışı (service)
│   ├── regions.py      il → bölge (yalnız tamamlama modelinin girdisi; süre ve maliyet bölgeden bağımsız)
│   ├── cost/           katalog, güvenli formül değerleyici, miktar motoru (+ girdi denetimi), fiyat (+ TÜİK taşıma), maliyet (+ Türk referans bandı)
│   └── api/            FastAPI uygulaması ve istek / yanıt şemaları
├── training/           eğitim betikleri (model + model kartı üretir), paketleme, eşitlik denetimi
├── market/             piyasa taraması: 16 yayın, piyasa bandı ve kalem fiyatları (market/README.md)
├── experiments/        ürün dışı kıyas, ölçüm ve deneme betikleri (liste: experiments/README.md)
├── tahmin.py           düz yazıdan tek seferde süre ve maliyet (denemek için buradan başla)
├── rapor.py            aynı tahminin bütün çıktısı tek PDF'te (süre, maliyet, 65 kalem)
├── demo.py             aynı akışın adım adım gösterimi, her adımın dosyasıyla
├── run_all.py          bütün işleri sırayla çalıştırır (raporlar data/outputs/raporlar/)
├── train_and_test.py   yalnız eğitim ve test adımları
├── tests/              pytest
├── openapi.json        API sözleşmesi (C# istemcisi bundan üretilir)
├── data/               veri (repoya girmez; liste: data/README.md)
└── models/             eğitilmiş modeller (repoya girmez)
```

## Kurulum ve testler

```bash
cd ai-microservice
uv sync                 # sanal ortam ve bağımlılıklar
uv run pytest           # testler (yerel veri yoksa gerçek veri testleri atlanır)
uv run ruff check .     # kod denetimi
```

## Terminalde deneme (yerel veri ve modeller gerekir)

```bash
uv run tahmin.py "İzmir'de 3 bloklu, 8 katlı, 96 daireli, 12.000 m² site"
uv run tahmin.py "ankara 5600 m2 lüks" --kalemler   # 65 kalemin dökümüyle
```

En az il ve kapalı alan gerekir; yazılmayan kat, daire, blok ve arsa tahmin edilir. Sonuç `/v1/estimate` ucuyla aynıdır.

Bütün çıktıyı tek PDF olarak almak için (Chrome ya da Edge gerekir; yoksa aynı içerik HTML yazılır):

```bash
uv run rapor.py                                      # İzmir örneği
uv run rapor.py "ankara 5600 m2 lüks" --cikti ankara.pdf
```

PDF'te proje bilgisi, süre ve aralıkları, maliyetin adımları, dağılımı ve 65 kalemin sözcüklerle yazılmış formülü, miktarı, fiyatı ve tutarı bulunur. `--cikti` verilmezse dosya `data/outputs/tahminler/` altına yazılır.

## Modeli eğitme (yerel veri gerekir)

```bash
uv run python training/train_all.py               # hepsi: beton/demir, süre, tamamlama, maliyet bandı, sonra .ckpt paketi
uv run python training/train_all.py --esitlik b6  # aynı + eşitlik denetimi (görüntü data/outputs/esitlik/b6); fark → çıkış kodu 1
uv run python training/train_quantity.py          # models/quantity_v3.json + kart (beton/demir; sentetik veri data/inputs/sentetik_beton_demir.csv)
uv run python training/train_duration.py          # models/duration_v5.json + duration_v5.md
uv run python training/train_completion.py        # models/completion_v4.json + kart (kat, daire, arsa, blok; ≈ 10 dk)
uv run python training/train_cost_band.py         # models/cost_band_v6.json + kart (projeye özel maliyet bandı, Lasso; önce tamamlama)
uv run python training/pack_checkpoint.py         # yalnız paketleme: models/engine/esticrete-regressor-v1-<tarih>.ckpt (train_all son adımı)
uv run python training/esitlik_denetimi.py al <ad>   # anlık görüntü; karsilastir <a> [<b>], ckpt
uv run python experiments/maliyet.py --alan 12000 --il Antalya --kat 8 --daire 96 --blok 3 --bodrum 1   # maliyeti terminalde dene
uv run python experiments/sure.py --alan 12000 --il Antalya --daire 96 --blok 3   # süreyi terminalde dene
uv run python experiments/quantity_eval.py        # beton/demir: görülmemiş Türkel projelerinde doğruluk
uv run python experiments/zoning_measure.py       # imar alanlarının çıkarımı: yeni ve fizibilite
uv run python experiments/duration_ladder.py      # referanslar ve modellerin karşılaştırma tablosu
uv run python experiments/kiyas.py urun sure      # ürün yöntem kıyası (sure | bant | tamamlama | miktar), il gruplu 5 × 3
uv run python experiments/kiyas.py kendi ayarli   # kendi modelimizin denemeleri (kayip | ayarli | sentetik); bütçe dolunca kaldığı yerden sürer
uv run --with catboost --with xgboost python experiments/kiyas.py kendi boosting sure bant   # CatBoost ve XGBoost kıyası (ürün bağımlılığı değil)
uv run python experiments/kiyas.py doldurma olc   # doldurma deneyi; tabloya: doldurulmuş tabloyu outputs'a yazar
uv run python experiments/kiyas.py genel [--kural 1se] tamamlama # genel tablo regresörü ürünle aynı doğrulamada (sure | bant | tamamlama | tamamlama-alan | miktar)
uv run python run_all.py --quick                  # bütün işler, uzun deneyler hariç; raporlar data/outputs/raporlar/
uv run python experiments/nlp_measure.py --fields # ayrıştırıcının ölçümü (data/nlp gerekir)
uv run python experiments/drawing_measure.py      # çizim: veri seti, bozulmuş set, çiz → oku (data/drawings gerekir)
```

## Servisi çalıştırma

```bash
uv run uvicorn esticrete_ai.api.app:app --port 8000
```

- Etkileşimli belge: http://localhost:8000/docs
- Sözleşme: http://localhost:8000/openapi.json (dosyaya yazmak için `uv run python -m esticrete_ai.api.export_openapi`)

| Uç | Ne yapar |
|---|---|
| `GET /health` | Servis ayakta mı, model yüklü mü |
| `POST /v1/duration/predict` | Süre tahmini (çeyrek), %50 ve %80 aralık; `startYear` ve `startQuarter` verilirse bitiş çeyreği; `explanation`: girdilerin süreye etkisi (tam Shapley değeri, çeyrek) |
| `GET /v1/duration/model` | Süre modelinin sürümü, eğitim bilgisi, katsayıları |
| `POST /v1/estimate` | Uygulamanın ana ucu. Kullanıcı girdisi sekiz alan: `grossAreaM2`, `province` (il → bölge), `floorCount`, `unitCount`, `blockCount`, `basementFloors`, `quality`, `features`; isteğe bağlı `startYear` + `startQuarter`, `zoning` ve hesap ayarları. Boş kat / daire / blok ve arsa tamamlanır (imar verildiyse arsa parselden), aynı değerlerle süre ve maliyet hesaplanır. Mülkiyet sorulmaz (özel) |
| `POST /v1/completion/project` | Boş bırakılan kat, daire, arsa ve blok sayısının tahmini ve aralığı; imar verilirse kat sınırlanır |
| `GET /v1/completion/model` | Tamamlama modelinin sürümü ve sekiz alt modelin katsayıları |
| `POST /v1/parcel/limits` | Parsel ve imar değerlerinden en çok kat, taban, emsal ve emsal dışı alan; dayanak maddeleri; proje verilirse uyarılar ve öneriler |
| `POST /v1/cost/estimate` | 65 kalemin miktarı, birim fiyatı ve tutarı; ana başlık toplamları; Türk projeleriyle kalibre %10–%90 bandı ve görülmemiş illerde ölçülen kapsaması; uyarılar. Maliyet ulusaldır (il, bölge, USD, imar girdisi yoktur; imar için `/v1/parcel/limits`) |
| `POST /v1/cost/explain` | Tek kalemin hesap izi: koşul, formül, değişkenler, miktar |
| `POST /v1/drawing/read` | Yüklenen DXF kat planları (base64) ve vaziyet: mahal, daire, pencere, kapı, alanlar, metraj; mevzuat ön kontrolü; ölçüden maliyet ve `/v1/cost/estimate` isteği |
| `POST /v1/drawing/alternatives` | Kural tabanlı plan alternatifleri: düzen başına DXF çizilir, okuyucuyla ölçülür, imar sınırıyla denetlenir, aynı ölçülerle süre ve maliyet; çizim geometrisi |
| `POST /v1/nlp/parse` | Serbest metinden proje bilgisi: bulunan alanlar, sorulacak alanlar, eksik temel alanlar; imar bilgisi ve yapı sınırları |

Örnek istek:

```bash
curl -X POST http://localhost:8000/v1/duration/predict -H "Content-Type: application/json" -d '{"grossAreaM2": 12000, "region": "Karadeniz", "startYear": 2027, "startQuarter": 2, "unitCount": 96, "blockCount": 3, "amenities": ["Güvenlik Sistemleri"]}'
```

Süre ve tamamlama uçlarında zorunlu alanlar `grossAreaM2`, `region`; `/v1/estimate` için `grossAreaM2` ve `province`. Isıtma tipi, ısı dağıtımı, kalıp sistemi, daire tipi, bina yüksekliği, taban alanı ve kapalı otopark alanı kullanıcı girdisi değildir (2026-12-05): motor kuralla seçer ya da çizim okuyucu ölçer (`measured`). Kapalı otopark kapalı alanın içinde (bodrum) sayılır. Diğerleri isteğe bağlı; süre isteğinde boş daire ve blok tamamlama modeliyle doldurulur. JSON alan adları camelCase, bütün yanıt alanları tiplidir (C# istemcisi için tipsiz sözlük ya da demet yok).

Maliyet merdiveni (`/v1/cost/estimate` ve `/v1/estimate`): doğrudan yapım (kalem × ÇŞB fiyatı) → piyasa kalibrasyonu → yapım dönemi fiyat artışı → genel gider + kâr (%25) → idari giderler → KDV. Hesap ayarları:

| Alan | Varsayılan | Ne yapar |
|---|---|---|
| `marketCalibration` | `true` | `true` / `"v1"`: kalite katsayısı (`models/market_v1.json`; ekonomik ×1,000, standart ×1,162, lüks ×1,309) ve piyasa bandı (`market.bandTl`, yayınların %25–%75'i). |
| `marketFactor` | 1,0 | Firmanın kendi katsayısı (kalibrasyonla çarpılır) |
| `userPrices` | — | Kalem kodu → firma birim fiyatı |
| `includeAdmin` | `true` | Yapı denetim (yönetmelik m.26), proje bedelleri, belediye harcı |
| `projectFeeTl` | — | Proje bedelleri toplamı (mimar ve mühendis teklifleri); boşsa yapı yaklaşık maliyeti × %4,5 ile tahmin, güven "düşük" |
| `municipalFeeTl` | — | Belediye harç ve ücretleri toplamı (belediye tarifesi); boşsa 100 TL/m² ödenek, güven "düşük" |
| `vatRate`, `overheadProfit`, `priceMonth`, `constructionStart`, `constructionMonths` | 0,20 · 0,25 · 2026-10 · — | KDV, genel gider + kâr, fiyat ayı, yapım dönemi |

Girilen tutar yanıtta `confidence: "kullanıcı"` olarak işaretlenir.

Hata yanıtları: geçersiz girdi **422**, gövde `{"detail": [{"loc", "msg", "type"}]}` (servisin kendi denetimleri de bu biçimde; NaN ve sonsuz sayılar reddedilir); model yüklü değilse **503** `{"detail": "..."}`. İki durum da `openapi.json`'da tanımlı.

## C# tarafından çağırma

`server`, bu servisi `HttpClient` ile çağırır; tipli istemci `openapi.json` dosyasından üretilebilir (NSwag ya da Kiota). Servis adresi yapılandırmadan okunur (örnek: `AiService:BaseUrl = http://localhost:8000`).

## Veri kuralı

`data/` ve `models/` içindeki hiçbir dosya repoya girmez; yalnız iki README izlenir. Özel veri (YapıRadar) yalnız model eğitiminde kullanılır, arayüzde ya da API yanıtında gösterilmez.
