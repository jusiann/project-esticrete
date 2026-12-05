from esticrete_ai.regions import REGION_OF, region_of


def test_region_lookup():
    assert len(REGION_OF) == 81 and len(set(REGION_OF.values())) == 7
    assert region_of("İstanbul - Avrupa") == "Marmara" and region_of("Mersin (İçel)") == "Akdeniz"
    assert region_of("sanliurfa") == "Güneydoğu Anadolu" and region_of("Atlantis") is None
