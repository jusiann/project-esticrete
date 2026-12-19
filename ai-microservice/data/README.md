# data

Bu klasördeki dosyaların **hiçbiri repoya girmez** (`ai-microservice/.gitignore`: `data/*`, yalnız bu README izlenir).

**Düzen (5 Aralık 2026):** iki klasör; sistemin okuduğu her şey `inputs/`, ürettiği her şey `outputs/`:

```
data/
├── inputs/    SİSTEMİN OKUDUĞU HER ŞEY
│   ├── (eğitim verisi)  yapiradar_projeler.csv, sentetik_beton_demir.csv, turkel2016_binalar.csv,
│   │                    nlp/, imar_etiketli.jsonl, cizim/ (test setleri)
│   ├── katalog/         61 kalem, parametre, poz eşleme, işçilik payı, çizim kuralları
│   ├── fiyat/           fiyat modeli + ÇŞB 103 poz
│   ├── endeks/          TÜİK, TCMB kur ve beklenti
│   └── il_ilce.csv
└── outputs/   SİSTEMİN ÜRETTİKLERİ
    ├── raporlar/        değerlendirme raporu, run_all.py adım çıktıları, yöntem kıyasları, bölge kıyası
    ├── tahminler/       kaydedilen maliyet ve süre tahminleri (maliyet.py / sure.py --kaydet)
    ├── cizim/           uygulamanın ürettiği çizimler (plan alternatifleri, DXF)
    └── esitlik/         eşitlik denetiminin anlık görüntüleri (kod toparlanırken sayılar değişmedi mi)
```

Ham kaynaklar (orijinaller: YapıRadar ham dışa aktarımı, ÇŞB ham poz listesi, piyasa gözlemleri, Türkel tezi, TÜİK, TCMB,
HGM, Swiss Dwellings) sistemin verisi değildir. Bunlar genel proje çalışma alanında, `documents/data/input/` altında
durur (repo dışı; `documents/data/README.md`). `inputs/` dosyaları oradan kodla üretilir; üreten betik her satırda yazılı. Yollar tek yerde: `src/esticrete_ai/settings.py`.

## Gizlilik sınıfları

| Sınıf | Anlamı |
|---|---|
| **Hassas** | YapıRadar verisi. Yalnız model eğitiminde kullanılır; arayüzde, API yanıtında, sunumda gösterilmez, repoya girmez. |
| **Lisanslı** | Kaynağın kullanım koşulu var (ÇŞB listeleri). Repoya girmez. |
| **Açık** | Kamuya açık ya da projenin kendi tablosu. Yine de bu klasörde tutulur, repoya girmez. |

## Biçim standardı

UTF-8 (BOM'suz), `LF`, `;` ayraç, ondalık `.`, binlik ayracı yok; metin içinde `;` geçtiğinde çift tırnak. Dosya adları
`snake_case`. Katalog sütun düzeni: anahtar ve ad, sınıflama, sayılar, kaynak ve güven, en sonda not.

## inputs/: eğitim verisi

| Dosya | İçerik | Kullanan | Üreten | Sınıf |
|---|---|---|---|---|
| `yapiradar_projeler.csv` | **YapıRadar tek tablosu**, 2.100 proje, satır başına bütün bilgi: ham sütunlar (konum, alan, kat, daire, blok, başlangıç ve bitiş, `bedel_usd` …, Türkçe adlar) + `ozellikler` ("\|" ayraçlı) + `bedel_usd_m2`, `sabit_550` + `supheli_neden` (14 proje) + `kohort_626` (süre modelinin ve maliyet bandının eğitim kohortu) + kohortta bedelin çevrimi (`baslangic_ayi`, `usd_kuru`, `tuik_carpani`, `referans_tl` = bedel × kur × TÜİK ÷ 1,25) + bant eğitim sütunları (`bant_kat`, `bant_daire`, `motor_dogrudan_tl`, `oran`) + doldurma deneyinin sütunları (`deney_*`, yalnız 1.569 konut satırında: küme kohort / kohort_disi / supheli, tamamlanmış kat / daire / arsa / blok ve hangilerinin doldurulduğu, ürün modellerinin süre ve oran tahmini, kohort dışı gerçek bedelli projelerin hesaplanan oranı ve kaynağı; ürün okumaz) | süre, tamamlama, maliyet bandı eğitimi (`data/loader.py` yalnız kendi sütunlarını okur; `bedel_usd` sızıntı olmasın diye yükleyiciden geçmez) | `training/build_inputs.py` (ham `documents/data/input/yapiradar/`); bant sütunlarını `training/train_cost_band.py`, `deney_*` sütunlarını `experiments/kiyas.py doldurma tabloya` doldurur | **Hassas** |
| `sentetik_beton_demir.csv` | quantity_v1'in eğitim ve test verisi, tek dosya: 50 tohum × 100 sentetik proje; `split` = train (tohum 0–39) / test (40–49); sütunlar tohum, split, proje, kat, beton m³/m², demir kg/m², eğri parçası (ayyarkin / geçiş / turkel), sapmanın alındığı Türkel binası. Türkel 2016 + Ayyarkın 2023'ten türer | `training/train_quantity.py` (eğitim dosyadan okur) | `training/train_quantity.py` | Açık |
| `turkel2016_binalar.csv` | Türkel (2016) tezi: 65 yüksek konut binası (9–47 kat), metraj ve 2013 fiyatlı maliyet. Sentetik verinin kaynağı ve beton / demir / kalıp / şap doğruluğunun gerçek test kümesi | `train_quantity.py`, `experiments/quantity_*.py`, testler | `build_inputs.py` (kopya; orijinal `documents/data/input/literature/`) | Açık |
| `nlp/` | Metin ayrıştırıcının etiketli geliştirme / test kümeleri (resmî ilan, tur 0–6, zor küme) | `experiments/nlp_*.py`, `evaluation_report.py` | elle etiketlendi (Ekim 2026) | Açık |
| `imar_etiketli.jsonl` | İmar bilgisi çıkarımının etiketli kümesi | `experiments/zoning_measure.py` | elle etiketlendi | Açık |
| `cizim/` | Çizim okuyucunun test setleri: 50 kat (`manifest.csv`; sentetik 27, örnek 4, Swiss Dwellings 19), her katın `beklenen.json` doğru değerleri, `bozuk/t0–t9` bozulmuş kopyalar, `dokuz/` plan alternatifi görselleri | `experiments/drawing_measure.py`, `tests/test_drawing.py` | fizibilite çizim seti (`documents/data/output/cizim-seti`) | Açık |

## inputs/: sistemin çalışırken okuduğu tablolar

| Dosya | İçerik | Kullanan | Üreten | Sınıf |
|---|---|---|---|---|
| `katalog/kalem_liste.csv` | 61 maliyet kalemi: ana başlık, birim, miktar formülü, açılma koşulu, kaynak, güven, kalite tanımı | `cost/catalog.py` | elle (karar defteri) | Açık |
| `katalog/kalem_parametre.csv` | Formüllerin sayıları: katsayılar (beton / demir quantity_v1'den), mevzuat eşikleri, tebliğ ve idari değerler | `cost/catalog.py` | elle; beton / demir `train_quantity.py` çıktısıyla aynı tutulur (test korur) | Açık |
| `katalog/kalem_poz.csv` | Kalem → ÇŞB poz paketi (çarpan, kapsam tam / eksik) | `cost/catalog.py`, `prices.py` | elle | Açık |
| `katalog/kalem_iscilik_payi.csv` | Kalem × kalite × fiyat yolu → malzeme / işçilik / birleşik payı | `cost/estimate.py` | `documents/ml/prepare/iscilik_payi.py` | Açık |
| `katalog/kazan_kapasite.csv` | Merkezi ısıtma kazanı kapasitesi → ÇŞB pozu (T01) | `cost/estimate.py` | elle | Açık |
| `katalog/kalem_akademik_esleme.csv` | Kalem → NRM1 / AACE / RSMeans eşlemesi ve fiyat dayanağı (kod okumaz, rapor tablosu) | — | elle; `fiyat_dayanagi` `experiments/kalem_fiyat_dayanagi.py` | Açık |
| `katalog/cizim_*.csv` | Çizim bileşeni: plan alternatifleri, oda dizilim kuralları, ölçüler, DXF sözlüğü | `drawing/` | elle | Açık |
| `katalog/README.md`, `README_kalem_poz.md` | Katalog ve fiyat katmanı açıklaması, Aralık değişiklikleri | — | — | — |
| `fiyat/fiyat_model.csv` | Sistem fiyat modeli: kalem × kalite birim fiyatı (tez + TÜİK, piyasa taraması, ödenek; `sinif` güven) | `cost/prices.py` | `documents/ml/prepare/fiyat_modeli.py`, `piyasa_tarama.py` | Açık |
| `fiyat/csb_fiyat_2026_10.csv` | Eşlenen 103 ÇŞB pozunun fiyatı (inşaat ÷ 1,25; tesisat ve elektrik birim + montaj; alt / üst 0,70 (tesisat 0,80) / 1,50) | `cost/prices.py` | `experiments/csb_fiyat_listesi.py` (ham `documents/data/input/csb-prices/csb_2026_10.csv`) | Lisanslı |
| `fiyat/teklif_defteri.csv` | Yerel sözleşmeler, kontroller ve önseller. Gözlem başına bir satır. Servis okumaz. `degerleme_raporu`: KAP SPK lisanslı değerleme raporları (`tur=D` eğitim, `DX` yalnız envanter; tutar = inşaat maliyeti ÷ (1 + ek kalem)); 19 Aralık'tan beri hiçbir model okumaz (market_v2 kaldırıldı, betiği `documents/arsiv/market_v2/`) | — | Kaynak kontrolüyle elle | Hassas |
| `fiyat/piyasa_referans.csv` | Piyasa kalibrasyonu hedefi: kalite başına KDV dahil TL/m² (brüt kapalı alan, 2026-10; ekonomik 40.000, standart 50.000, lüks 60.000). Kaynak uzman görüşü, teklif verisi değil | `cost/market.py`, `training/train_market.py` | elle (Adil, 2026-12-18) | İç görüş |
| `endeks/tuik_ime_aylik.csv` | TÜİK İnşaat Maliyet Endeksi (2015=100), 2015-01 → 2026-09, 5 grup × toplam / malzeme / işçilik. 2026-08 ve 2026-09: genel inşaat ve Eylül bina toplamı bültenden; bina, konut ve konut dışı alt serileri bina grubunun aylık değişimiyle taşındı (konut kırılımı haber bültenlerinde yok; TÜİK tablosu indirilince değiştirilecek). Ekim bülteni 9 Aralık | `cost/prices.py` | elle (bülten); orijinal `documents/data/input/tuik/` | Açık |
| `endeks/tcmb_usd_try.csv` | TCMB gösterge USD alış / satış, 2015-01 → 2026-10 | `cost/currency.py`, `cost/reference.py` (bant eğitim kümesi) | orijinal `documents/data/input/tcmb/` | Açık |
| `endeks/tcmb_enflasyon_beklenti.csv` | TCMB enflasyon beklentisi senaryoları (yapım dönemi fiyat artışı) | `cost/prices.py` | elle (TCMB raporu) | Açık |
| `il_ilce.csv` | İl ve ilçe listesi (922 ilçe, HGM 2026), `il;ilce` | `nlp/parser.py` (il bulma), `drawing/catalog.py` | orijinal `documents/data/input/geo/` | Açık |

## outputs/: sistemin ürettikleri

| Klasör | İçerik | Üreten |
|---|---|---|
| `raporlar/` | Bütün servisin değerlendirme raporu (`degerlendirme.md/.json`, yalnız toplu sayılar), `run_all.py`'ın adım çıktıları ve `ozet.md`, yöntem kıyasları (`16-model-kiyas-<bölüm>.txt`; `kendi-model-deneyleri/`, `hazir-model-kiyasi/`, `doldurma-deneyi/` klasörleri, hesap parçaları `_parcalar/` altında), bölge kıyası CSV'leri | `run_all.py`, `experiments/evaluation_report.py`, `experiments/kiyas.py`, `experiments/bolge_kiyas.py` |
| `tahminler/` | Kaydedilen maliyet ve süre tahminleri (girdi + tam sonuç, JSON) | `experiments/maliyet.py --kaydet`, `experiments/sure.py --kaydet` |
| `cizim/` | Uygulamanın ürettiği çizimler (şimdilik servis geçici klasör kullanıyor; kalıcı çıktı buraya) | — |
| `esitlik/<ad>/` | Eşitlik denetiminin görüntüsü: ürün model JSON'ları ve kartları, en yeni .ckpt, girdi tablolarının SHA-256 özeti, `openapi.json`, deney tabloları. `_simdi` son karşılaştırmanın geçici görüntüsü | `training/esitlik_denetimi.py al <ad>`, `training/train_all.py --esitlik <taban>` |

## Piyasa defteri

UTF-8, noktalı virgül, ondalık nokta. Aynı projenin tüm tekliflerinde aynı anonim `proje` kodunu kullan. Özel kayıtta kimlik, firma adı, kişi veya ham kayda bağlantı ekleme. Kamuda İKN, ad, yer, etap, sözleşme ayı ve tutarla tekilleştir. `kaynak`, `ek_kaynak` ve `erisim` ile kaydı izle. Aynı ihalenin haberi yeni gözlem oluşturmaz.

- `kamu_sozlesme` için yalnız `tur=S`. `kamu_kesif` kontrol grubunda keşif K, beyan Y olarak ayrılır. `uzman_gorusu` ve `internet_araligi` için P, değerler `alt_tl_m2` ve `ust_tl_m2`. Bunlar proje sayılmaz. `yapiradar_teklif` ancak karşılaştırılabilir anahtar teslim toplamıyla kullanılabilir. Kaba ve kalem tutarlarını bina tutarına çevirmeyin.
- `tutar` TL, `fiyat_ayi` YYYY-MM, `kapali_alan_m2` brüt bina alanı. İhale eşiği, parsel, emsal veya satılabilir alanı brüt alana yazmayın. Ek özellikler | ile ayrılır. Eksik kat, blok ve daire boş kalır. Bilinmeyen kaliteyi standart olarak kaydetmeyin.
- KDV, GG+kâr ve idari alanları evet, hayır veya boş. `kdv_orani` kesir. Kapsam kuşkuluysa `kapsam_belirsiz=1`, varsayımları not alanına ekleyin. Toplam fiyat, brüt alan veya fiyat ayı olmayan satırlar defterde kalır.
`uv run python experiments/demand-quantity.py` ayrı metraj denetimini `demand-quantity.csv` olarak yazar. Hiçbir gözlem tablosu sürüm kontrolüne girmez.

## Yeniden üretme sırası

```bash
uv run python training/build_inputs.py          # inputs/yapiradar_projeler.csv (+ Türkel kopyası), ham kaynaktan
uv run python experiments/csb_fiyat_listesi.py  # inputs/fiyat/csb_fiyat_2026_10.csv, ham ÇŞB listesinden
uv run python training/train_all.py             # quantity_v1 (sentetik veriyi de yazar), süre, tamamlama, bant; son adım .ckpt paketi
uv run python experiments/kiyas.py doldurma tabloya  # deney_* sütunları (isteğe bağlı; ürün okumaz)
```

Eski düzenin (`raw/`, `derived/`, `catalog/`, `datasets/`, `drawings/`) kopya ve ara dosyaları `_to_delete/` altında
(ham kaynakların kopyaları, `kohort_626.csv`, `bant_egitim_626.csv`, şüpheli proje notu, eski sentetik dosyalar); içerikleri
yeni tek tablolarda. Elle silinebilir.
