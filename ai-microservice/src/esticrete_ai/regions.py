"""İl → coğrafi bölge (81 il, 7 bölge). Maliyet bölgeden bağımsızdır; bölge yalnız tamamlama modelinin girdisidir."""

from esticrete_ai.nlp.normalize import fold

_REGIONS = {
    "Akdeniz": "Adana Antalya Burdur Hatay Isparta Kahramanmaraş Mersin Osmaniye",
    "Doğu Anadolu": "Ağrı Ardahan Bingöl Bitlis Elazığ Erzincan Erzurum Hakkari Iğdır Kars Malatya Muş Tunceli Van",
    "Ege": "Afyonkarahisar Aydın Denizli İzmir Kütahya Manisa Muğla Uşak",
    "Güneydoğu Anadolu": "Adıyaman Batman Diyarbakır Gaziantep Kilis Mardin Siirt Şanlıurfa Şırnak",
    "İç Anadolu": "Aksaray Ankara Çankırı Eskişehir Karaman Kayseri Kırıkkale Kırşehir Konya Nevşehir Niğde Sivas Yozgat",
    "Karadeniz": "Amasya Artvin Bartın Bayburt Bolu Çorum Düzce Giresun Gümüşhane Karabük Kastamonu Ordu Rize Samsun "
    "Sinop Tokat Trabzon Zonguldak",
    "Marmara": "Balıkesir Bilecik Bursa Çanakkale Edirne İstanbul Kırklareli Kocaeli Sakarya Tekirdağ Yalova",
}  # fmt: skip
REGION_OF = {fold(p): r for r, names in _REGIONS.items() for p in names.split()}


def region_of(province: str | None) -> str | None:
    """'İstanbul - Avrupa', 'Mersin (İçel)' gibi biçimler ilk sözcüğüne indirgenir; bilinmeyen il None."""
    if not province:
        return None
    key = fold(province.replace("(", " ").replace("-", " ").split()[0])
    return REGION_OF.get(key)
