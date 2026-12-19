"""Proje, ruhsat ve yapı denetim giderleri (yapı sahibinin idari giderleri).

Bunlar yapım maliyetine (bizim tahminimize) değil, Bakanlığın resmî "yapı yaklaşık maliyeti"ne bağlıdır:
    YYM = yapı inşaat alanı × tebliğdeki sınıf birim maliyeti (teblig2026; sınıf kat sayısından, kalem_parametre teblig_kat)

- Yapı denetim hizmet bedeli (yd2026, Yapı Denetimi Uygulama Yönetmeliği m.26): alan × denetim birim maliyeti (tebliğ
  sınıfının grubu) × oran(alan dilimi, yapım süresi). Oran 1 yıl için dilime göre %1,75 / %1,50 / %1,25; her ek yıl ×1,05.
- Proje bedelleri (mimari, statik, mekanik, elektrik): YYM × proje_orani. Oda en az ücret tarifelerinden kaba oran;
  DÜŞÜK GÜVEN (oda tablolarıyla tam hesap açık iş).
- Belediye harç ve ücretleri: alan × belediye_harc_tl_m2 (ödenek; kullanıcı değiştirir). DÜŞÜK GÜVEN.

Genel gider + yüklenici kârı ve yapım dönemi fiyat artışı bunlara uygulanmaz (yapı sahibinin doğrudan ödediği bedeller).
"""

import math

from esticrete_ai.cost.catalog import Catalog

CLASS_ORDER = ("III-A", "III-B", "III-C", "IV-A", "IV-B")


def building_class(floors_total: float, catalog: Catalog) -> str:
    """Tebliğ sınıfı: zemin üstü kat sayısının sığdığı ilk sınıf (kalem_parametre teblig_kat; 3,0 m kat eşdeğeri)."""
    limits = catalog.group("teblig_kat")
    for c in CLASS_ORDER:
        if floors_total <= limits[c]:
            return c
    return CLASS_ORDER[-1]


def supervision_rate(area: float, years: int, p: dict) -> float:
    base = (
        p["denetim_oran_kucuk"]
        if area <= 1000
        else p["denetim_oran_orta"]
        if area <= 50000
        else p["denetim_oran_buyuk"]
    )
    return round(base * (1 + p["denetim_yil_artis"]) ** (max(1, years) - 1), 4)


def admin_costs(area: float, floors: float, months: int | None, catalog: Catalog, municipal_tl_m2: float | None = None,
                project_rate: float | None = None, project_fee_tl: float | None = None,
                municipal_fee_tl: float | None = None) -> dict:  # fmt: skip
    """Yapı denetim yönetmelik formülüyle hesaplanır. Proje bedeli ve belediye harcı kullanıcı tutarı girerse o tutar
    kullanılır (mimar / mühendis teklifi, belediye tarifesi); girmezse formülle tahmin edilir ve "tahmini" işaretlenir."""
    p = catalog.group("idari")
    cls = building_class(floors, catalog)
    yym = area * catalog.group("teblig_tl")[cls]
    group = "denetim_bm_III" if cls.startswith("III") else "denetim_bm_IV_V"
    years = math.ceil((months or 24) / 12)
    rate = supervision_rate(area, years, p)
    supervision = area * p[group] * rate
    project = yym * (p["proje_orani"] if project_rate is None else project_rate)
    municipal = area * (p["belediye_harc_tl_m2"] if municipal_tl_m2 is None else municipal_tl_m2)
    project_user = project_fee_tl is not None
    municipal_user = municipal_fee_tl is not None or municipal_tl_m2 is not None
    if project_user:
        project = float(project_fee_tl)
    if municipal_fee_tl is not None:
        municipal = float(municipal_fee_tl)
    items = [
        {"anahtar": "yapi_denetim", "ad": "Yapı denetim hizmet bedeli", "tutar": supervision, "guven": "yüksek",
         "kaynak": f"Yapı Denetimi Uygulama Yönetmeliği m.26: {area:,.0f} m² × {p[group]:,.0f} TL/m² × %{100 * rate:.2f} "
                   f"({years} yıl)"},
        {"anahtar": "proje", "ad": "Proje bedelleri (mimari, statik, mekanik, elektrik)", "tutar": project,
         "guven": "kullanıcı" if project_user else "düşük (tahmini; kullanıcı girmeli)",
         "kaynak": "kullanıcı girdisi (mimar ve mühendis teklifleri)" if project_user else
                   f"yapı yaklaşık maliyeti ({cls}) × %{100 * (p['proje_orani'] if project_rate is None else project_rate):.1f}"
                   " (oda en az ücret tarifelerinden kaba oran)"},
        {"anahtar": "belediye", "ad": "Belediye ruhsat harç ve ücretleri", "tutar": municipal,
         "guven": "kullanıcı" if municipal_user else "düşük (tahmini; kullanıcı girmeli)",
         "kaynak": "kullanıcı girdisi (belediye tarifesi)" if municipal_fee_tl is not None else
                   f"kullanıcı girdisi {municipal_tl_m2:,.0f} TL/m² × alan" if municipal_tl_m2 is not None else
                   "ödenek 100 TL/m² × alan (belediyeye göre değişir)"},
    ]  # fmt: skip
    return {"sinif": cls, "yym": yym, "kalemler": items, "toplam": sum(i["tutar"] for i in items)}
