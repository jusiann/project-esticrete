# Esticrete

**Esticrete** (*estimate* + *concrete*): yapay zekâ destekli inşaat maliyet ve süre tahmin sistemi. BLG403 Uygulama Projesi (bitirme projesi), Güz 2026-2027.

Konut projeleri için serbest metinden proje bilgisini çıkarır, eksik girdileri tamamlar, kalem bazında yaklaşık doğrudan maliyet ve bitiş süresini belirsizlik aralığıyla hesaplar; DXF kat planı okuyup plan alternatifi üretir.

## Mimari

```
client (React) ──► server (ASP.NET Core API, C#) ──► ai-microservice (Python, FastAPI)
                          │
                          ▼
                      PostgreSQL
```

| Klasör | İçerik |
|---|---|
| `server/` | Asıl back-end: kullanıcı ve proje yönetimi, veritabanı, miktar motoru, fiyat ve maliyet |
| `client/` | Web arayüzü |
| `ai-microservice/` | NLP, tamamlama, süre ve çizim servisleri |

## Deneme

Yapay zekâ servisi bir cümleden süre ve maliyet üretir (yerel veri ve eğitilmiş modeller gerekir):

```bash
cd ai-microservice
uv sync
uv run tahmin.py "İzmir'de 3 bloklu, 8 katlı, 96 daireli, 12.000 m² site"   # terminalde
uv run rapor.py                                                             # aynı örnek, bütün çıktı tek PDF'te
```

Bu örnekte sonuç: 7 çeyrek (21 ay), 351,8 milyon TL (KDV hariç), piyasa bandı 284–358 milyon TL.

## Durum

| Dönem | İş | Durum |
|---|---|---|
| Güz 2026 | Analiz, tasarım, yapay zekâ servisi (173 otomatik test) | Tamamlandı |
| Bahar 2027 | Sunucu, arayüz, veritabanı, uçtan uca test ve dağıtım | Planlandı |

## Veri

Model eğitiminde kullanılan özel veri ve türetilmiş dosyalar repoda yoktur.
