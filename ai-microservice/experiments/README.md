# experiments

Ürün dışı betikler: servis bunları içe aktarmaz, hiçbiri modeli ya da `.ckpt` dosyasını değiştirmez. Komutlar `ai-microservice/` klasöründen, `uv run python experiments/<ad>.py` biçiminde çalışır; çoğu yerel veri ister.

| Grup | Betikler |
|---|---|
| Yöntem kıyasları | `kiyas.py` (tek giriş), `yontemler.py`, `bolumler.py`, `kiyas_genel.py`, `kiyas_tarif.py`, `kiyas_doldurma.py`, `duration_ladder.py`, `boosting_fark.py` (CatBoost, XGBoost), `bolge_etkisi.py`, `lasso_yolu.py` |
| Süre ve maliyet ölçümleri | `sure_saglamlik.py`, `uc_deger.py`, `evaluation_report.py`, `public_tender_check.py`, `turkish_projects.py`, `compare_legacy_cost.py`, `endeks_projeksiyon.py`, `yuksek_bina_tarama.py` |
| Miktar (beton, demir) | `quantity_eval.py`, `quantity_check.py`, `quantity_regression.py`, `quantity_kafkas.py`, `demand-quantity.py` |
| Açıklama (SHAP) | `shap_denetimi.py`, `shap_maliyet.py` |
| NLP, imar, çizim, hız | `nlp_measure.py`, `nlp_ablation.py`, `zoning_measure.py`, `drawing_measure.py`, `api_latency.py` |
| Terminalde deneme | `tam_tahmin.py`, `sure.py`, `maliyet.py`, `maliyet_merdiveni.py`, `yeni_proje.py`, `kalem_tablosu.py`, `bolge_kiyas.py` (`ornek-proje.txt` örnek girdi) |
| Tablo ve veri üretimi | `egitim_tablolari.py`, `csb_fiyat_listesi.py`, `kalem_fiyat_dayanagi.py` |
| Testle sınanan analiz kodu | `linear_gd.py`, `efron_petrosian.py` |
