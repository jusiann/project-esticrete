"""Ayrıştırıcı senaryoları. Cümleler bu testler için yazıldı; ölçüm kümelerinden alınmadı."""

import pytest
from fastapi.testclient import TestClient

from esticrete_ai.api.app import app
from esticrete_ai.nlp.normalize import normalize
from esticrete_ai.nlp.parser import find_province, parse
from tests.test_cost import needs_provinces

CASES = [
    (
        "Sakarya'da 4 blok, 9 katlı, 144 daire, havuzlu",
        {"il": "Sakarya", "blok_sayisi": 4, "kat": 9, "daire_sayisi": 144},
    ),
    (
        "denizlide on iki katli iki blok yuz daire",
        {"il": "Denizli", "kat": 12, "blok_sayisi": 2, "daire_sayisi": 100},
    ),
    ("Ordu 3blk 7kt 84dr", {"il": "Ordu", "blok_sayisi": 3, "kat": 7, "daire_sayisi": 84}),
    (
        "Çanakkale: B+Z+6, tek blok, kat başı 3 daire",
        {"il": "Çanakkale", "kat": 7, "blok_sayisi": 1, "daire_sayisi": 21},
    ),
    ("Aydın'da 3 blok x 8 kat x 4 daire", {"blok_sayisi": 3, "kat": 8, "daire_sayisi": 96}),
    ("Uşak'ta 5 blok, her blokta 20 daire", {"blok_sayisi": 5, "daire_sayisi": 100}),
    ("Bolu'da 30 daire, pardon 36 daire, 6 kat", {"daire_sayisi": 36, "kat": 6}),
    ("Tokat'ta 2 kule, 22'şer kat, toplam 176 konut", {"blok_sayisi": 2, "kat": 22, "daire_sayisi": 176}),
    ("Kütahya'da arsa 1.800 m², inşaat alanı 5.400 m², 36 daire", {"arsa_m2": 1800, "kapali_alan_m2": 5400}),
    ("Isparta'da 3 dönüm arazide 24 villa", {"arsa_m2": 3000, "daire_sayisi": 24}),
    ("Niğde'de on sekiz bin metrekare inşaat, 150 daire", {"kapali_alan_m2": 18000, "daire_sayisi": 150}),
    ("Yozgat'ta 900 m² taban alanı, 5 kat", {"kapali_alan_m2": 4500, "kat": 5}),
    ("Kaç blok? 3. Kaç kat? 10. Kaç daire? 120.", {"blok_sayisi": 3, "kat": 10, "daire_sayisi": 120}),
    ("Edirne'de eski bina 12 daire, yerine 20 daireli 5 katlı bina", {"daire_sayisi": 20, "kat": 5}),
    ("Giresun 2028'de başlıyoruz, 40 daire", {"baslangic_yil": 2028}),
    ("Karaman'da TOKİ eliyle 400 konut", {"kamu_ozel": "Kamu", "daire_sayisi": 400}),
    ("Rize'de lüks değil ekonomik 30 daire, kombili", {"kalite": "ekonomik", "isitma_tipi": "kombi"}),
    ("Sinop'ta 3+1 daireler, 48 konut, yerden ısıtma", {"daire_tipi": "3+1", "isitma_dagitim": "yerden"}),
]


@pytest.mark.parametrize(("text", "expected"), CASES)
@needs_provinces
def test_scenarios(text, expected):
    slots = parse(text).slots
    assert {k: slots.get(k) for k in expected} == expected


@needs_provinces
def test_features_and_negation():
    slots = parse("Bartın'da 60 daire, havuz yok, otopark ve jeneratör var, fitness salonu").slots
    assert set(slots["ozellikler"]) == {"Açık / Kapalı Otopark", "Jeneratör", "Fitness"}


@needs_provinces
def test_uncertain_values_become_questions():
    result = parse("Kırşehir'de 3 ya da 4 blok, 200 civarı daire")
    assert "blok_sayisi" not in result.slots and "daire_sayisi" not in result.slots
    assert set(result.questions) >= {"blok_sayisi", "daire_sayisi"}


@needs_provinces
def test_two_types_or_qualities_ask():
    result = parse("Amasya'da 2+1 ve 3+1 daireler, lüks mü standart mı karar vermedik, 40 daire")
    assert {"daire_tipi", "kalite"} <= set(result.questions)
    assert "kalite" not in result.slots


@needs_provinces
def test_numbers_that_are_not_project_values_are_ignored():
    slots = parse(
        "Ben Ali, tel 0532 111 22 33. Bütçe 80 milyon TL. Burdur'da 24 daire, denize 300 metre"
    ).slots
    assert slots == {"il": "Burdur", "daire_sayisi": 24}


@needs_provinces
def test_per_unit_area_is_not_total_area():
    assert "kapali_alan_m2" not in parse("Muş'ta 10 villa, her biri 220 m²").slots


@needs_provinces
def test_formal_text_is_conservative():
    text = "KAT KARŞILIĞI İNŞAAT İHALE EDİLECEKTİR Tunceli ili, Merkez ilçesi 12 ada 4 parsel 850,50 m² yüzölçümlü taşınmaz, 16 adet konut, bedel 12.500.000,00 TL"
    result = parse(text)
    assert result.formal
    assert result.slots == {"il": "Tunceli", "daire_sayisi": 16, "arsa_m2": 850.5}


@needs_provinces
def test_province_matching():
    assert find_province(normalize("kat karşılığı 20 daire")) is None  # "karşılığı" Kars değildir
    assert find_province(normalize("Çankaya'da 20 daire")) == "Ankara"
    assert find_province(normalize("istanbuldaki proje")) == "İstanbul"


def test_normalize():
    assert normalize("7.820 m²") == "7820 m2"
    assert normalize("yüz yirmi beş") == "125"
    assert normalize("2,5 bin metrekare") == "2500 m2 lik"
    assert "bir bina" in normalize("Güzel bir bina")


@needs_provinces
def test_api_parse():
    with TestClient(app) as client:
        body = client.post("/v1/nlp/parse", json={"text": "Düzce'de 4 kat 16 daire kombili"}).json()
        found = {k: v for k, v in body["slots"].items() if v not in (None, [])}
        assert found == {"province": "Düzce", "floorCount": 4, "unitCount": 16, "heatingType": "kombi"}
        assert body["missing"] == ["grossAreaM2"] and body["questions"] == [] and body["formalText"] is False
        assert client.post("/v1/nlp/parse", json={"text": ""}).status_code == 422


@needs_provinces
def test_zoning_floor_count_phrase_is_not_project_floor():
    r = parse("Ankara 5600 m2 konut projesi, imar kat adedi 4")
    assert r.zoning["imar_kat"] == 4 and "kat" not in r.slots
    r = parse("İzmir 8000 m2, plan kat sayısı: 5, 6 katlı bina yapacağız")
    assert r.zoning["imar_kat"] == 5 and r.slots["kat"] == 6


@needs_provinces
def test_footprint_times_floors_only_in_user_text():
    assert parse("Trabzon'da 1.200 m² taban alanı, 6 kat").slots["kapali_alan_m2"] == 7200
    ilan = parse("Belediyemize ait 1250 ada 4 parsel, 800 m2 taban alanı, 5 kat, ihale edilecektir")
    assert ilan.slots.get("kapali_alan_m2") != 4000
