# Piyasa taraması

Piyasa katsayısı ve piyasa bandı, 16 internet yayınının 2026 m² yapım maliyetlerinden gelir. Yayınların listesi elle derlendi; bu klasördeki betik fiyat toplamaz, kayıtlı fiyatın sayfada hâlâ yazıp yazmadığını denetler.

## Adımlar

| # | Ne yapılır | Nerede |
| --- | --- | --- |
| 1 | 16 yayın elle okundu, kalite başına TL/m² değeri elle yazıldı | `data/inputs/fiyat/piyasa_kaynaklari.csv` |
| 2 | Betik aynı sayfaları açar (robots.txt'in izin verdiği kadar) | `fetch_market.py`: `fetch_all` |
| 3 | Kayıtlı fiyatı sayfada yeniden arar | `fetch_market.py`: `check_sources` |
| 4 | Kalite başına %25 dilimi, ortanca ve %75 dilimi bulunur | `fetch_market.py`: `quartiles` |
| 5 | Ortanca × 1,20 = KDV dahil hedef; katsayı bu hedeften bulunur | `piyasa_referans.csv`, [`train_market.py`](../training/train_market.py): `solve` |
| 6 | Band = tahmin × (%25 / ortanca) ile tahmin × (%75 / ortanca) arası | `train_market.py`; serviste [`cost/`](../src/esticrete_ai/cost/) |

**Listeye yazılan değer (adım 1).** Aralık veren yayında orta nokta alındı: 24–36 bin → 30.000. "35 bin+" gibi ifadede alt sınır alındı. Değerler KDV hariç kabul edilir; Vital A.Ş. bunu açıkça yazıyor, Plansizin KDV'yi belirtmiyor.

**Arama (adım 3).** Orta nokta çoğu sayfada yazmaz, bu yüzden aralığın uçları aranır (24.000 ve 36.000). "Bulundu", bu sayıların sayfada geçtiğini gösterir; cümlenin anlamını denetlemez.

**Katsayı (adım 5).** Maliyet motoru, eğitim kümesindeki 626 projenin alan, kat, daire ve özellik bilgileriyle çalıştırılır; projelerin bedeli kullanılmaz. Standart kalitede motorun ortancası KDV dahil 31.204 TL/m², hedef 30.000 × 1,20 = 36.000 TL/m². Doğrudan maliyet × 1,162 olunca ortanca hedefe eşitlenir. Katsayı oranın kendisi (36.000 / 31.204 = 1,154) değildir, çünkü proje, ruhsat ve denetim giderleri bu çarpanla büyümez.

| Kalite | Yayın | %25 | Ortanca | %75 | KDV dahil hedef | Katsayı |
| --- | --- | --- | --- | --- | --- | --- |
| Ekonomik | 6 | 20.000 | 20.500 | 21.750 | 24.600 | × 1,000 |
| Standart | 15 | 24.250 | 30.000 | 30.500 | 36.000 | × 1,162 |
| Lüks | 15 | 41.250 | 46.500 | 49.000 | 55.800 | × 1,309 |

%25, ortanca ve %75 KDV hariç TL/m². Ekonomikte hesap 0,828 verir; katsayı 1'in altına indirilmediği için 1,000 kullanılır. Bu yüzden motorun ekonomik ortancası (KDV dahil 29.327) hedefin üstünde kalır.

## Örnek: İzmir, 12.000 m², standart

| Adım | Hesap | Sonuç (milyon TL) |
| --- | --- | --- |
| Doğrudan yapım | 65 kalemin miktar × birim fiyat toplamı | 242,1 |
| Piyasa katsayısı | 242,1 × 1,1624 | 281,4 |
| Genel gider ve kâr (%25) | 281,4 × 1,25 | **351,8** (KDV hariç) |
| Bandın altı | 351,8 × 24.250 / 30.000 | **284** |
| Bandın üstü | 351,8 × 30.500 / 30.000 | **358** |

351,8 milyon TL, m² başına 29.315 TL eder; tam 30.000 değildir. Hedefe eşitlenen tek tek projeler değil, 626 projenin ortancasıdır. Her projenin tahmini kendi alanına, katına ve kalemlerine göre bunun altında ya da üstünde kalır.

## Band neden altta geniş, üstte dar?

15 standart değer küçükten büyüğe:

| Sıra | Yayın | TL/m² | |
| --- | --- | --- | --- |
| 1 | Sermimar | 21.250 | |
| 2 | Realart Mimarlık | 21.500 | |
| 3 | Kentsele Dönüşüm | 23.500 | |
| 4 | Acun Hukuk | 23.500 | |
| | | **24.250** | **← %25: 4. ile 5. değerin ortası** |
| 5 | Özkaya Mühendislik | 25.000 | |
| 6 | Vital A.Ş. | 25.800 | |
| 7 | Kainta | 27.000 | son denetimde bulunamadı |
| 8 | Kaçkar Grup | **30.000** | **← ortanca: 8. değer** |
| 9 | Denge Değerleme | 30.000 | |
| 10 | Vivo İnşaat | 30.000 | |
| 11 | İnşaat Hesabı | 30.000 | |
| | | **30.500** | **← %75: 11. ile 12. değerin ortası** |
| 12 | Akademi İnşaat | 31.000 | |
| 13 | Çanakkale Mimar | 32.000 | son denetimde sayfa açılmadı |
| 14 | Sanal Ofis Online | 37.000 | |
| 15 | Plansizin | 40.000 | |

Dört yayın aynı değeri, 30.000'i veriyor (8–11. sıra). Ortanca bu kümenin ilk değeridir, %75 dilimi de kümenin hemen bitişine düşer. Bu yüzden üst sınır yalnız 500 TL (%1,7) uzaktadır. Ortancanın altındaki değerler ise 21.250 ile 27.000 arasına yayılır; alt sınır 5.750 TL (%19,2) uzaktadır.

Band, yayınların ortadaki yarısını gösterir. Güven aralığı değildir ve gerçek maliyetin üst sınırı sayılmaz: iki yayın 37.000 ve 40.000 veriyor.

## Son denetim

**Yayınlar, 28 Aralık 2026:** 36 değerin 31'i sayfada bulundu, 5'i doğrulanamadı.

| Yayın | Kayıtlı değerler | Sonuç |
| --- | --- | --- |
| Kainta | ekonomik 20.000, standart 27.000, lüks 35.000 | sayfa açıldı, sayılar bulunamadı |
| Çanakkale Mimar | standart 32.000, lüks 46.500 | sayfa açılmadı |

Bu değerler 19 Aralık'ta sayfadan elle okunmuştu; listede ve hesapta duruyorlar. İkisi standart listeden çıkarılsa ortanca yine 30.000 olur, %25–%75 aralığı 23.500–30.000'e iner.

**Kalem fiyatları, 27 Aralık 2026:** `piyasa-kalemleri.json` içindeki 534 gözlemin 141'i sayfada bulundu, 273'ünde sayfa açıldı ama fiyat artık yazmıyor, 120'sinde sayfa açılamadı ya da robots.txt izin vermedi. Kayıtlı fiyatlar okundukları tarihe aittir.

## Dosyalar ve komutlar

| Dosya | İçerik |
| --- | --- |
| `fetch_market.py` | Denetim betiği; bölümleri yukarıdaki adımları izler |
| `piyasa-bandi.json` | Kalite başına yayınlar, dilimler, katsayı ve son denetim sonucu |
| `piyasa-kalemleri.json` | Kalem başına hesaptaki birim fiyat ve okunan 534 gözlem |

```powershell
uv run python market/fetch_market.py            # 16 yayını yeniden denetler
uv run python market/fetch_market.py --items    # kalem fiyatlarının sayfalarını denetler
uv run python market/fetch_market.py --json     # sayfa açmadan iki JSON'u yeniler
```

Betik yeni kaynak eklemez, kayıtlı değerleri ve modeli değiştirmez. Girdi listeleri (`data/`) ve `models/market_v1.json` repoda değildir.
