# models

**Kural: her ürün modeli `<sürüm>.json` + kart (`.md`); `.ckpt` yalnız dağıtım paketidir (`engine/`), servis süre, tamamlama ve tarihsel bandı paketten, isteğe bağlı piyasa modellerini ayrı JSON dosyalarından okur. `experiment/` yalnız denenen hazır modellerin ağırlıklarıdır, ürün değil.**

Eğitilmiş model dosyaları burada durur, repoya girmez (özel veriden türedikleri için). Hepsi tek komutla üretilir
(dört çekirdek model, piyasa kalibrasyonu v1 ve yalnız çekirdek modelleri içeren `.ckpt` dağıtım paketi; sürüm adları ve sıra `src/esticrete_ai/tasks.py`'de):

```bash
uv run python training/train_all.py                  # --esitlik <taban>: sonunda eşitlik denetimi
```

| Dosya | Ne | Eğitim betiği |
|---|---|---|
| `duration_v4.json` + `.md` | Süre tahmini (Lasso, log hedef, 12 özellik; 626 projeyle) | `training/train_duration.py` |
| `completion_v4.json` + `.md` | Tamamlama: kat, daire, arsa, blok (alan başına iki model: yazılan alanlarla / yalnız kapalı alan; hepsi Lasso: dört hücrede sabit tarif, dört hücrede seçimli Lasso; her hücre genişletilmiş log-doğrusal model: katsayılar, kodlayıcı, özellik tarifi; pickle yok) | `training/train_completion.py` |
| `quantity_v2.json` + `.md` | Beton ve demir miktarı: m² başına beton / demirin toplam kat adedi ve katalog bodrum çevre perde yüzeyine (`perde_yuzey`) doğrusal regresyonu (en küçük kareler); eğitim verisi Türkel 2016 + Ayyarkın 2023 sabitli 50 × 100 sentetik proje (`data/inputs/sentetik_beton_demir.csv`; train / test bölünmüş). Katsayılar kataloğa (`kalem_parametre.csv`) yazılır; eşitlik ve çift sayım yokluğu testlerle korunur. Görülmemiş Türkel projelerinde LOPO MAPE beton %8,1, demir %9,7 (`experiments/quantity_eval.py`) | `training/train_quantity.py` |
| `cost_band_v6.json` + `.md` | Maliyet referans bandı: log(oran) üzerinde Lasso (oran = YapıRadar bedeli ÷ 1,25 / doğrudan maliyet tahmini; alan, kat, blok, daire başına alan; bölge yok), %80 bant artıkların %10–%90 dilimi; süre modeliyle aynı 626 proje; kayıtsız kat ve daire `completion_v4` ile; yüksek yapı kaynaklı kalem eklemeleri (`O01`, `T21`, `T22`, `T23`, `T06`, `G07`) üzerinde yeniden kalibre | `training/train_cost_band.py` |
| `market_v1.json` + `.md` | Piyasa kalibrasyonu (öğrenen model değil, `.ckpt`'ye girmez): kalite başına doğrudan maliyet katsayısı; 626 kohort projesinde motorun KDV dahil TL/m² medyanını `data/inputs/fiyat/piyasa_referans.csv` hedefine (16 internet yayınının ortancası) eşitler; `bant_katsayi` yayınların %25–%75 dilimi (piyasa bandı), kartta kapsam sağlaması. Varsayılan kapalı (`marketCalibration`) | `training/train_market.py` |
| `engine/esticrete-regressor-v1-<tarih>.ckpt` + `engine/README.md` | Yukarıdaki dört JSON'un ağırlıkları tek dağıtım paketinde, hazır modellerle (`hazir/*.ckpt`) aynı kullanım için: `esticrete_ai.regressor.EsticreteRegressor(model_path=...)`, `predict(x, task=...)`, `fit(x, y)`. ZIP (npz) kapsayıcı, pickle yok; 12 görev (süre, bant, 8 tamamlama, beton, demir); tahminler model dosyalarıyla aynı (test). **Servis süre, bant ve tamamlamayı yalnız en yeni paketten okur** (`esticrete_ai.products`); model dosyaları eğitim çıktısı ve insan okuması için. Miktar maliyet motoruna katalog formülüyle girer | `training/pack_checkpoint.py` (`products.pack`) |
| `experiment/*.ckpt` + `experiment/README.md` | Hazır modeller (TabPFN-2, TabICL v2; Hugging Face), yalnız `experiments/kiyas.py hazir` için (`uv run --with tabpfn --with tabicl`; ürün bağımlılığı değil) | elle indirildi |

Her model bir model kartıyla (veri, sürüm, doğrulama ölçümleri) birlikte saklanır. Fizibilite döneminin modelleri yalnız yerelde, eski çalışma alanında kalır.

**Eğitim verisi:** YapıRadar'ın 2.100 projesinden 1.569'u konuttur; bunlardan süresi kesilmesiz gözlenen ve veri girişi hatası olmayan **626 proje** hem süre modelinin hem maliyet bandının eğitiminde kullanılır (2019–2021 başlangıçlı). Tamamlama modeli her alanın kayıtlı olduğu projelerle eğitilir (kat 600, daire 1.565, arsa 1.223, blok 1.545). Eski sürümler (duration_v2/v3, completion_v1/v2/v3, cost_band_v1/v2/v3/v4/v5, quantity_v1, floor_v1) `_to_delete/` altındadır; hiçbir kod okumaz.
