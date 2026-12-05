# data

Bu klasördeki dosyaların **hiçbiri repoya girmez** (`ai-microservice/.gitignore`: `data/*`, yalnız bu README izlenir). Dosyalar yerelde, eski çalışma alanından (`documents/data/`) 15 Kasım 2026'da kopyalandı; 24 Kasım 2026'da 4 katmanlı yapıya ve tek biçim CSV standardına (UTF-8 BOM'suz, `LF`, `;` ayraç, ondalık `.`) geçirildi.

```
data/
├── catalog/   hesap kuralları ve katalog (projenin kendi tabloları)
├── raw/       dışarıdan gelen ham kaynaklar; içeriği değiştirilmez, yalnız biçim standardı uygulanır (kaynak başına klasör veya dosya)
├── derived/   ham kaynaklardan kodla türetilmiş ara çıktılar
└── datasets/  NLP ve imar çıkarımı için etiketli geliştirme/test kümeleri
```

## Gizlilik sınıfları

| Sınıf | Anlamı |
|---|---|
| **Hassas** | YapıRadar verisi. Yalnız model eğitiminde kullanılır; arayüzde, API yanıtında, sunumda gösterilmez, repoya girmez. |
| **Lisanslı** | Kaynağın kullanım koşulu var (ÇŞB listeleri). Repoya girmez. |
| **Açık** | Kamuya açık ya da projenin kendi tablosu. Yine de bu klasörde tutulur, repoya girmez. |

## Biçim standardı (aktif CSV dosyaları)

`_to_delete/` dışındaki tüm aktif CSV dosyaları şu kurallara uyar:
- **Kodlama ve satır sonu:** UTF-8 (BOM'suz), `LF` (`\n`).
- **Ayraç ve sayılar:** `;` ayraç, ondalık `.` (nokta), binlik ayracı yok; metin içinde `;` geçtiğinde çift tırnak (`"..."`).
- **Dosya adlandırma:** `kaynak_icerik[_yil_ay].csv` (`snake_case`).
- **Katalog sütun düzeni:** önce anahtar ve ad, sonra sınıflama, sayısal değerler, kaynak ve güven, en sonda açıklama/not.

## catalog/

| Dosya | Amaç | Sınıf |
|---|---|---|
| `kalem_liste.csv` | 61 maliyet kalemi, 19 sütun: ana başlık, birim, miktar formülü, eklenme koşulu (`kosul`: `ifade  # açıklama`), kaynak, güven, aralık, kalite tanımı. Eski 30 sütunlu hâli `catalog/_to_delete/kalem_liste_30-sutun.csv` | Açık |
| `kalem_parametre.csv` | Formüllerin ve mevzuat eşiklerinin sayıları: katsayılar (`varsayim`), mevzuat eşikleri (`esik`), yapı sınıfı referans maliyeti (`teblig_*`); kaynak ve madde numarasıyla | Açık |
| `fiyat_model.csv` | Kalem × kalite birim fiyatı (tez + TÜİK endeksi, piyasa, ödenek) | Açık |
| `kalem_poz.csv` | Kalem → ÇŞB poz numarası eşlemesi (8 sütun: kalem, kalite, poz, birim, çarpan, rol, kapsam, not) | Açık |
| `kalem_akademik_esleme.csv` | Kalem → akademik kaynak eşlemesi | Açık |
| `cizim_alternatif.csv` | Dokuz plan alternatifi (A–I; sıra 2+1, 3+1, 4+1 modülü, her grupta katta 2, 3, 4 daire): daire modülü ve katta daire sayısı | Açık |
| `cizim_kurallar.csv` | Oda dizilim kuralları D01–D10 (plan denetimi; eşikler bu çalışmanın kararı) | Açık |
| `cizim_parametre.csv` | Çizim bileşeninin ölçüleri (dış duvar kalınlığı, döşeme, pencere yüksekliği …); `kalem_parametre`'den ayrıldı | Açık |
| `cizim_sozluk.csv` | DXF okuyucunun katman ve mahal adı sözlüğü | Açık |
| `README.md`, `README_kalem_poz.md` | Katalog açıklamaları | Açık |

## raw/

Dışarıdan gelen ham veri. İçeriği değiştirilmez; yalnız biçim standardı (ayraç, ondalık, BOM, satır sonu) uygulanmıştır, birim yazımları ve değerler kaynaktaki gibidir. Eski klasör README'leri `raw/_to_delete/` altında.

| Dosya | İçerik | Kim okur | Sınıf |
|---|---|---|---|
| `yapiradar/projeler.csv` | 2.100 proje: konum, alan, kat, daire, blok, başlangıç ve bitiş (Türkçe sütun adları) | Süre ve tamamlama eğitimi (`settings.projects_csv`) | **Hassas** |
| `yapiradar/ozellikler.csv` | Proje başına özellikler (havuz, otopark …), 8.901 satır | Aynı (`settings.features_csv`) | **Hassas** |
| `yapiradar/_to_delete/talepler.csv` | Malzeme talepleri (katalog oranlarının eski kaynağı); 22 Kasım'da kenara alındı | Yok | **Hassas** |
| `csb/csb_poz_2026_10.csv` | ÇŞB 2026 Ekim PDF'lerinden ayrıştırılmış 30.195 poz (6 liste: inşaat, makine tesisatı, elektrik × birim fiyat / rayiç) | Kod okumaz; `kalem_poz.csv` eşlemesinin arama havuzu | Lisanslı |
| `hgm_il_ilce.csv` | İl ve ilçe listesi (922 ilçe, Harita Genel Müdürlüğü, "İl ve İlçe Yüz Ölçümleri" 2026); sütunlar `il;ilce` | `nlp/gazetteer.py` (metinden il bulma) | Açık |
| `tuik_ime_aylik.csv` | TÜİK İnşaat Maliyet Endeksi (2015=100), aylık 2015-01 → 2026-09, 141 ay, 5 grup × toplam/malzeme/işçilik. 2026-08 ve 2026-09 (5 Aralık 2026 eki): genel inşaat değerleri ve Eylül bina / bina dışı toplamları bültenden; bina, konut ve konut dışı bina alt serileri bültenin bina inşaatı grubu aylık değişimleriyle (Ağustos toplam %1,59, malzeme %2,00, işçilik %0,89; Eylül %1,24, %2,14, −%0,32), bina dışı kendi değişimleriyle taşındı (konut alt kırılımı haber bültenlerinde yok; TÜİK tablosu indirilince değiştirilecek). Ekim 2026 bülteni 9 Aralık'ta | `cost/prices.py` (`cost_index`) | Açık |
| `tcmb_usd_try.csv` | TCMB gösterge USD alış/satış, 143 bülten (2015-01 → 2026-10), satır başına kaynak adresi | `training/cost_band_data.py` (`usd_rate`, satış kuru; yalnız Türk bandının eğitimi ve deneyler) | Açık |
| `literature/turkel2016_binalar.csv` | Türkel (2016) tezi: 65 yüksek konut binası (9–47 kat), metraj ve 2013 fiyatlı maliyet; katalog katsayılarının kaynağı | `experiments/quantity_check.py`, `evaluation_report.py` | Açık |
| `market/piyasa_gozlem_2026_10.csv` | 804 piyasa fiyatı gözlemi (735 ana tarama + 69 ek tur gözlemi, `tur` sütunuyla ayrılmış) | Kod okumaz; `fiyat_model.csv` piyasa satırlarının kanıtı | Açık |

## derived/

Ham verilerden üretilen ara çıktılar (`settings.derived_dir`). Üreten betikler: ÇŞB fiyatı `experiments/csb_fiyat_listesi.py`, sentetik beton / demir `training/train_quantity.py`, bant eğitim tablosu `training/train_cost_band.py` (bu repoda); `kohort_626`, şüpheli projeler ve piyasa kaynak sicili eski çalışma alanındaki hazırlama betikleriyle (`ml/prepare/…`) üretildi. `kohort_626` ve kaynak sicilini hiçbir kod okumaz, kayıt olarak durur (süre kohortu eğitimde yeniden hesaplanır). **Sayılar:** 14 şüpheli proje (daire başına alan 40 m² altı 6, 600 m² üstü 7, kapalı alan 1.000.000 m² üstü 1); 4'ü kohortta idi, çıkarılınca 630 → 626.

| Dosya | İçerik | Kim okur | Sınıf |
|---|---|---|---|
| `csb/csb_fiyat_2026_10.csv` | `csb_poz_2026_10.csv`'den eşlenen 103 pozun fiyatı (yalnız `*_birim` listeleri; inşaat ÷ 1,25, tesisat ve elektrik birim + montaj); `alt`/`ust` = 0,70× (tesisat 0,80×) / 1,50× kural aralığı. Üreten `experiments/csb_fiyat_listesi.py` (2026-12-05) | `cost/prices.py` | Lisanslı |
| `quantity/sentetik_beton_demir_50x100.csv` | quantity_v1'in eğitim verisi: 50 tohum × 100 sentetik proje (tohum, proje, kat, beton m³/m², demir kg/m², eğri parçası: ayyarkin / geçiş / turkel, sapmanın alındığı Türkel binası). Türkel 2016 + Ayyarkın 2023'ten türer. Üreten `training/train_quantity.py` (2026-12-05) | Kod okumaz (eğitim her çalışmada yeniden üretir; kayıt) | Açık |
| `quantity/sentetik_beton_demir_100.csv` | Aynı verinin tohum 0'ı: örnek 100 proje (grafik ve anlatım için) | Kod okumaz | Açık |
| `yapiradar/bant_egitim_626.csv` | Maliyet bandının (cost_band_v4) eğitim tablosu: proje, il, başlangıç, alan, kat, daire, blok (kayıtlı mı / tamamlandı mı), **`bedel_usd`**, $/m², başlangıç ayı, TCMB kuru, TÜİK taşıma çarpanı, referans TL (÷ 1,25), motorun doğrudan maliyeti, oran. Üreten `training/train_cost_band.py` (2026-12-05) | Kod okumaz (kayıt) | **Hassas** |
| `yapiradar/kohort_626.csv` | Süre modelinin eğitim ve ölçüm kohortu: gözlem penceresine göre süresi kesilmemiş 630 projeden veri girişi hatası şüpheli 4'ü çıkarılmış hâli, 626 proje, İngilizce sütunlar, özellik göstergeleri; `projeler.csv`'den türetildi | Doğrudan okuyan kod yok (kayıt); eğitim aynı kümeyi `train_duration.py` içinde hesaplar | **Hassas** |
| `yapiradar/supheli_projeler.md` | Tüm konut kayıtlarındaki 14 şüpheli proje (proje no, yıl, süre, gerekçe, kohortta mıydı); proje numaraları içerdiği için yalnız yerelde, repoya girmez | Yok (not) | **Hassas** |
| `market/piyasa_kaynak_sicili_2026_10.csv` | Gözlem yapılan 255 sitenin kabul/dışlama özeti ve 6 akademik/resmî kaynak sicili | Kod okumaz (denetim özeti) | Açık |

## datasets/

NLP ve imar çıkarımı için etiketli değerlendirme/geliştirme kümeleri (`settings.datasets_dir`).

| Klasör / dosya | Amaç | Sınıf |
|---|---|---|
| `nlp/tur0` … `tur5`, `nlp/zor_kume.jsonl`, `nlp/resmi_ilan/etiketli*.jsonl` | Ayrıştırıcının etiketli geliştirme kümeleri (590 metin) | Açık (resmî ilanlar) / projenin kendi metinleri |
| `nlp/tur6/`, `nlp/resmi_ilan/etiketli_2020_21.jsonl` | Ayrılmış test (174 metin); kurallar bunlara bakılarak değiştirilmez | Aynı |
| `imar_etiketli.jsonl` | İmar alanları (TAKS, KAKS, Hmax, plan kat adedi, nizam, ada / parsel): geliştirme kümelerinden 14 ilan + 30 yazılmış örnek (2026-11-18). Geliştirme kümesidir, bağımsız test değil | Aynı |

## Kopyalanmayanlar (yerelde, `documents/data/`)

| Ne | Neden |
|---|---|
| `input/swiss-dwellings/` (1,9 GB) | Çizim okuyucu ve plan denetimi için; büyük. Gerekirse buraya `raw/swiss-dwellings/` olarak kopyalanır (CC BY 4.0, Archilyse AG). |
| `input/csb-prices/csb_2026_10_pdf/` (91 MB) | ÇŞB'nin özgün PDF'leri; CSV'ler bunlardan ayrıştırıldı. |
| `output/` (türetilmiş dosyalar, sentetik veri, çizim setleri, TKGM önbelleği) | Betik çıktıları; yeni serviste yeniden üretilir. `output/synthetic/projeler_sentetik.csv` YapıRadar satırlarından türetildiği için hassas sayılır. |

## Veri standardı durumu (24 Kasım 2026)

- Tüm aktif CSV dosyalarında UTF-8 (BOM'suz), `LF`, `;` ayraç ve çift tırnaklama standartlaştırıldı.
- `derived/csb/csb_fiyat_2026_10.csv` sütunları `catalog/fiyat_model.csv` (13 sütun) ile eşitlendi; `kalem_poz.csv` ve `csb_fiyat_2026_10.csv` birim yazımları standartlaştırıldı (`m2`, `m3`, `adet`, `ton`, `takım`).

## YapıRadar verisinin kullanımı

`raw/yapiradar/projeler.csv`: 2.100 proje, 1.569'u konut. Bunlardan **626'sı** (`derived/yapiradar/kohort_626.csv`: süresi kesilmesiz gözlenen, şüpheli satırlar çıkarılmış, 2019–2021 başlangıçlı) hem süre modelini hem maliyet referans bandını eğitir. 2023 sonrası projelerde `bedel_usd` çoğunlukla sabit 550 USD/m² kestirimi olduğu için maliyet bandında kullanılmaz. `derived/yapiradar/ortak_kume_isaretleri.csv`: 1.565 konutta sabit-550 işareti ve kohort üyeliği (inceleme için).

## drawings/ (çizim ölçüm seti, 45 MB)

Fizibilite çizim setinin kopyası (`documents/data/output/cizim-seti`): `manifest.csv` (50 kat: 27 sentetik, 4 örnek, 19 Swiss Dwellings), her katın `beklenen.json` doğru değerleri, `bozuk/t0–t9` (19 Swiss katı × 10 bozma türü). `experiments/drawing_measure.py` okur. Swiss Dwellings CC BY 4.0 (Archilyse AG).
