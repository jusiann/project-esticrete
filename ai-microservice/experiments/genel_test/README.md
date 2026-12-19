# EsticreteRegressor · bağımsız dış test

Proje kökünden tek komutla çalıştır.

```sh
sh ai-microservice/experiments/genel_test/run.sh
```

Python 3.12 ve uv gerekir. `uv sync --frozen` bağımlılıkları kilitten kurar. Mevcut .venv korunur. UV_PROJECT_ENVIRONMENT tanımsızsa ayrı bir geçici ortam açılır. Ağ yoksa kilitteki paketleri içeren yazılabilir bir UV_CACHE_DIR gerekli. Yalnız ürün kontrolünde models/engine/esticrete-regressor-v1-20261219.ckpt okunur. Testlerin real_data işareti taşıyanları atlanır. Hiçbir veri indirilmez.

## İş sırası

- `sample.py` sklearn Diyabet, Linnerud (Waist) ve yerel simülasyonları hazırlar. Tohum 403. Menüde restoran gruplu, diğerlerinde satır bazlı 5 × 3 dış test bölmeleri üretir.
- `benchmark.py` dört Esticrete seçeneğini ayrı eğitir. Aynı anda sekiz dış iş, her işte bir CPU sınırı vardır. Metrikleri, seçim listesini ve yeni paketleri saklar.
- `baselines.py` altı sklearn karşılaştırmasını, ek olarak Atwater ve ham hedefli linear kalori kontrolünü yapar. Karşılaştırmalar aynı dış satırları kullanır.
- `oracle.py` tamamlanan her katın adaylarını yalnız dış eğitimde yeniden kurar. Dış test MAE sırasını seçimden sonra ölçer. Seçilen adayın asıl MAE ile eşleşmesi gerekir.
- `checks.py` sınır durumları, grup kullanımı, bit düzeyi eşitlik, ZIP/NPY/JSON ve elle hazırlanmış ürün örneklerini sınar. Keşif testlerinde kalan maddeler hata örnekleriyle raporlanır. Bu durum mevcut pytest testlerinden ayrıdır.
- `scale.py` iki boyut ve üç tarif için ayrı süreçlerde süre ile tepe RSS ölçer. 20.000 satırda auto ormanları için joblib üst sınırı üç işçi, diğerlerinde birdir.
- `verify.py` her tekrarda her satırın yalnız bir kez test edildiğini ve tüm dış kat paketleri yeniden yüklendiğinde kayıtlı ölçülerin üretilebildiğini denetler.
- `report.py` tüm katlar tamamlandığında proje içindeki `documents/docs/yonetim/assistant/astra-2026-12-19-genel-regresor-test-rapor.md` dosyasını ve özet CSV'leri üretir. En sonda Ruff ve özel veri gerektirmeyen pytest kontrolleri çalışır.

## Çıktılar ve tekrar

`ai-microservice/data/outputs/raporlar/genel-test/` yerel deney alanıdır. `folds/` kat ölçümlerini, `fold-*.ckpt` yalnız yeni görevleri, `oracle-*.json` dış aday hatalarını, `metrics.csv` yöntem ölçülerini, `selection.csv` seçim ayrıntılarını tutar. Süreler makineye ve eşzamanlı yüke duyarlıdır. Hiçbir `.ckpt` ürün dizinine yazılmaz.

Kesinti olursa aynı sürüm ve ayarlarla tek komutu yeniden çalıştır. Geçerli kat, senaryo kontrolü, ölçek ve oracle kayıtları tekrar kullanılabilir. Aynı çıkışa iki koşuyu birden başlatma. Sıfırdan çalıştırmak için komutun önüne `ESTICRETE_RUN_ID=repeat-01` gibi yeni bir ad ekle. Böylece sonuçlar genel-test altında ayrı bir dizine yazılır. Ana rapor güncel koşuyla yeniden oluşturulur. Veri, seed veya model sürümü değiştiğinde de yeni bir ad kullan. Bu koşu çevrimdışı kapsama aittir. California Housing, Ames, TabPFN-2 ve TabICL v2 otomatik çalışmaz.
