# Genel regresörün bağımsız inşaat deneyi

Proje kökünden tek komutla çalıştırın.

```sh
sh ai-microservice/experiments/genel_insaat_test/run.sh
```

Python 3.12 ve uv gerekir. İlk kurulum paket önbelleğine bağlıdır. Ağsız çalıştırmak için önceden dolu uv önbelleğiyle `UV_OFFLINE=1` kullanın. `UV_PROJECT_ENVIRONMENT` verilmezse mevcut servis ortamını korumak için geçici bir sanal ortam kurulur. Veri ve ağırlıklar hiçbir uzak servise gönderilmez. TabPFN paketi bu koşunun yerel önbelleğinde yoktu.

Yerel girdiler servis ayarlarındaki proje, olanak, maliyet referansı ve Türkel tabloları ile tarihsel `data/outputs/raporlar/genel-regresor/ozet.md` dosyasıdır. C4 özeti yalnız son karşılaştırmada okunur. Ana rapor yerel yönetim klasörüne ve varsa `Claude outputs/antigravity/` klasörüne yazılır. Kaynak tabloları bu klasöre kopyalamayın.

- `tables.py` görevleri, pozitif etiket filtresini, özellikleri ve dış eğitimden üretilen miktar havuzunu kurar.
- `engine.py` model eğitimini, iç tahmin paylaşımını, aralık kontrollerini ve ham girdi bozulmalarını yürütür. `audit.py` aynı eğitimde doğrudan API ile eşitliği ve sentetik aralık hatasını denetler.
- `main.py` il gruplu dış katları, `quantity.py` proje dışı miktar testini çalıştırır. `transfer.py` kayma, hacim, grup etkisi, seçim gürültüsü ve C4 uyumluluk denemelerini içerir.
- `candidate.py` ana kıyasın ardından seçilen yalnız alan daire linear/min ayarını ayrıca sınar.
- `summary.py` benzersiz satır eşiğini, eşleşik bootstrap ve dilim özetlerini üretir. `suite.py` sekiz yerel süreçle işleri dağıtır. `report.py` toplu sonuçlardan Markdown oluşturur.
- `run.sh` son olarak frozen sync, Ruff, pytest ve kapsamlı dizinler için Git durumunu çalıştırır. Test çıktısından yalnız toplu durumlar gösterilir.

Yarıda kalan koşu aynı komutla tamamlanır. Tamamlanmış görevler `data/outputs/raporlar/genel-insaat-test/` altındaki toplu JSON dosyalarından okunur. Girdi, kod veya kütüphane değiştiyse eski özetleri kullanmamak için yeni bir koşu adı verin.

```sh
ESTICRETE_RUN=repeat-01 sh ai-microservice/experiments/genel_insaat_test/run.sh
```

Ana dış bölmelerin tohumları 0, 1, 2. İç seçim varsayılan üç tekrar. Bootstrap 403, bozulma ve hacim 403 + kat indeksi, kararlılık 403–407. Süreler makine yüküne bağlıdır. JSON ve raporlar yalnız yerel kullanım içindir. Yeni bir koşu aynı rapor yollarını günceller. Kişi, firma, proje ve satır dökümlerini loglamayın.
