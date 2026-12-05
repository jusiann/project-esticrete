# models

Eğitilmiş model dosyaları burada durur, repoya girmez (özel veriden türedikleri için). Hepsi tek komutla üretilir:

```bash
uv run python training/train_all.py
```

| Dosya | Ne | Eğitim betiği |
|---|---|---|
| `duration_v4.json` + `.md` | Süre tahmini (Lasso, log hedef, 12 özellik; 626 projeyle) | `training/train_duration.py` |
| `completion_v2.json` + `.md` | Tamamlama: kat, daire, arsa, blok (alan başına iki Lasso: yazılan alanlarla / yalnız kapalı alan) | `training/train_completion.py` |
| `quantity_v1.json` + `.md` | Beton ve demir miktarı: m² başına beton / demirin kat adedine doğrusal regresyonu (en küçük kareler); eğitim verisi Türkel 2016 + Ayyarkın 2023'ten 50 × 100 sentetik proje (`data/derived/quantity/`). Katsayılar kataloğa (`kalem_parametre.csv`) yazılır; eşitliği test korur. Görülmemiş Türkel projelerinde MAPE beton %8,1, demir %10,1 (`experiments/quantity_eval.py`) | `training/train_quantity.py` |
| `cost_band_v4.json` + `.md` | Maliyet referans bandı: log(oran) üzerinde Lasso (oran = YapıRadar bedeli ÷ 1,25 / doğrudan maliyet tahmini; alan, kat, blok, daire başına alan; bölge yok), %80 bant artıkların %10–%90 dilimi; süre modeliyle aynı 626 proje; kayıtsız kat ve daire `completion_v2` ile | `training/train_cost_band.py` |

Her model bir model kartıyla (veri, sürüm, doğrulama ölçümleri) birlikte saklanır. Fizibilite döneminin modelleri yalnız yerelde, eski çalışma alanında kalır.

**Eğitim verisi:** YapıRadar'ın 2.100 projesinden 1.569'u konuttur; bunlardan süresi kesilmesiz gözlenen ve veri girişi hatası olmayan **626 proje** hem süre modelinin hem maliyet bandının eğitiminde kullanılır (2019–2021 başlangıçlı). Tamamlama modeli her alanın kayıtlı olduğu projelerle eğitilir (kat 600, daire 1.565, arsa 1.223, blok 1.545). Eski sürümler `_to_delete/` altındadır.
