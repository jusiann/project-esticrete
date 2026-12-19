"""Parsel ve imar: parsele yapılabilecek yapının yasal üst sınırları ve projenin bu sınırlarla tutarlılığı.

Dayanak: Planlı Alanlar İmar Yönetmeliği, konsolide metin (kaynakça `mevzuat2026`; Mevzuat Bilgi Sistemi'nden okundu
2026-11-18, 1/7/2026 değişikliği sonrası):
- m.4: TAKS = taban alanı / imar parseli alanı; KAKS (emsal) = yapının inşa edilen tüm kat alanları toplamı / parsel alanı.
- m.5/5: taban alanı ve emsal hesabı net imar parseli alanı üzerinden yapılır.
- m.5/6: ayrık ya da blok nizamda planda açıkça belirlenmemişse TAKS %40'ı geçemez; KAKS verilmeyen parselde TAKS %60'ı
  geçmemek şartıyla taban alanı × kat adedi uygulanır. Ayrık ikiz nizam ayrık nizamın türü sayılır (bu çalışmanın yorumu).
- m.5/8: emsal harici alanların toplamı parselin emsale esas alanının %30'unu aşamaz (zorunlu yangın merdiveni gibi
  istisnalar maddede sayılmıştır; burada ayrıca hesaplanmaz).
- m.21/4: emsal verilmeyen parselde katlar alanı = TAKS × kat adedi (× parsel).
- m.28/1-c: konut bölgesinde kat yüksekliği en fazla 3,60 m (bodrum hariç 3 katı geçmeyen binada 4,00 m).

Hmax'tan kat adedi bu çalışmanın varsayımıyla (kat yüksekliği 3,0 m, katalog `kat_yuksekligi_m`; tebliğ sınıfıyla aynı)
bulunur. Sonuçlar bilgi amaçlıdır: imar durumu belgesi esastır.
"""

import math
from dataclasses import dataclass

TAKS_DEFAULT_MAX = 0.40  # m.5/6
TAKS_NO_KAKS_MAX = 0.60  # m.5/6
EXTRA_SHARE = 0.30  # m.5/8
FLOOR_HEIGHT_LEGAL_MAX = 3.60  # m.28/1-c
FLOOR_HEIGHT = 3.0  # varsayım; katalog yoksa
LAYOUTS = ("ayrik", "blok", "bitisik", "ikiz")
EPS = 1e-9


def _m2(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


class ZoningError(ValueError):
    pass


@dataclass(frozen=True)
class Zoning:
    parcel_m2: float | None = None
    taks: float | None = None
    kaks: float | None = None
    hmax_m: float | None = None
    max_floors: int | None = None  # planın yençok kat adedi
    layout: str | None = None  # ayrik / blok / bitisik / ikiz

    def empty(self) -> bool:
        return all(v is None for v in (self.taks, self.kaks, self.hmax_m, self.max_floors))

    @classmethod
    def from_project(cls, p: dict) -> "Zoning":
        return cls(
            parcel_m2=p.get("parsel_m2") or p.get("arsa_m2"), taks=p.get("taks"), kaks=p.get("kaks"), hmax_m=p.get("hmax_m"),
            max_floors=p.get("imar_kat"), layout=p.get("nizam"),
        )  # fmt: skip


def floor_height() -> float:
    try:
        from esticrete_ai.cost.catalog import load_catalog

        return float(load_catalog().group("varsayim").get("kat_yuksekligi_m", FLOOR_HEIGHT))
    except Exception:  # katalog yerel veri; yoksa varsayılan
        return FLOOR_HEIGHT


def validate(z: Zoning) -> None:
    errors = []
    checks = [("parcel_m2", z.parcel_m2, 1, 10_000_000), ("taks", z.taks, 0.01, 1.0), ("kaks", z.kaks, 0.05, 25.0),
              ("hmax_m", z.hmax_m, 2.5, 400.0), ("max_floors", z.max_floors, 1, 100)]  # fmt: skip
    for name, value, low, high in checks:
        if value is not None and not low <= value <= high:
            errors.append(f"{name} {low}–{high} arasında olmalı: {value!r}")
    if z.layout is not None and z.layout not in LAYOUTS:
        errors.append(f"nizam {' / '.join(LAYOUTS)} olmalı: {z.layout!r}")
    if errors:
        raise ZoningError("; ".join(errors))


def limits(z: Zoning, blocks: int = 1, height: float | None = None) -> dict:
    """Yapı sınırları. Yalnız verilen değerlerden türetilebilenler döner; her değerin dayanağı `dayanak`ta."""
    validate(z)
    height = height or floor_height()
    out: dict = {"dayanak": {}, "varsayimlar": []}
    taks, kaks = z.taks, z.kaks
    if (
        taks is None
        and z.parcel_m2
        and z.layout != "bitisik"
        and (kaks is not None or z.max_floors or z.hmax_m)
    ):
        taks = TAKS_DEFAULT_MAX if kaks is not None else TAKS_NO_KAKS_MAX
        out["taks_ust_siniri"] = taks
        out["dayanak"]["taks_ust_siniri"] = (
            "PAİY m.5/6: planda TAKS yoksa ayrık / blok nizamda en çok %40"
            if kaks is not None
            else "PAİY m.5/6: KAKS verilmeyen parselde TAKS en çok %60"
        )
        out["varsayimlar"].append(
            "TAKS planda verilmedi; yönetmeliğin üst sınırı kullanıldı (yapı yaklaşma mesafeleri daha az izin verebilir)"
        )
        if z.layout is None:
            out["varsayimlar"].append("nizam yazılmadı; ayrık / blok nizam varsayıldı")

    # Yasal kat sınırı: planın kat adedi ve Hmax. KAKS / TAKS sınır değildir (küçük kat oturumuyla daha çok kat çıkılabilir);
    # tabanı tam kullanan yapının kat sayısı olarak ayrıca verilir, yasal sınır yoksa onun yerine kullanılır.
    legal = []
    if z.max_floors:
        legal.append((int(z.max_floors), "plan kat adedi (yençok)"))
    if z.hmax_m:
        legal.append(
            (
                max(1, math.floor(z.hmax_m / height + EPS)),
                f"Hmax {z.hmax_m:g} m / {height:g} m kat yüksekliği",
            )
        )
        out["varsayimlar"].append(
            f"Hmax'tan kat: {height:g} m kat yüksekliği varsayımı (yönetmelik konutta en çok {FLOOR_HEIGHT_LEGAL_MAX:g} m)"
        )
    if z.taks and kaks:
        out["kat_tam_taban"] = max(1, math.floor(kaks / z.taks + EPS))
        out["dayanak"]["kat_tam_taban"] = (
            f"KAKS / TAKS = {kaks:g} / {z.taks:g} (her kat tabanı tam kullanırsa)"
        )
    if legal:
        floors, _ = min(legal)
        out["kat_en_cok"] = floors
        out["kat_siniri_turu"] = "yasal"
        out["dayanak"]["kat_en_cok"] = "; ".join(f"{n} kat: {w}" for n, w in legal)
    # KAKS / TAKS yasal sınır değildir: yalnız bilgi ve öneri olarak verilir; uyarı ve kırpma üretmez (2026-11-18 incelemesi)

    parcel = z.parcel_m2
    if parcel and taks:
        out["taban_en_cok_m2"] = parcel * taks
        out["taban_blok_basi_en_cok_m2"] = parcel * taks / max(1, blocks)
        out["dayanak"]["taban_en_cok_m2"] = "PAİY m.4 ve m.5/5: TAKS × net parsel alanı"
    if parcel and kaks is None and taks and taks > TAKS_NO_KAKS_MAX and z.layout != "bitisik":
        out["varsayimlar"].append(
            f"PAİY m.5/6: KAKS verilmeyen parselde TAKS %60'ı geçemez; verilen TAKS {taks:g}, hesapta 0,60 alındı"
        )
        taks = TAKS_NO_KAKS_MAX
    if parcel and kaks:
        out["emsal_alani_m2"] = parcel * kaks
        out["dayanak"]["emsal_alani_m2"] = "PAİY m.4 ve m.5/5: KAKS × net parsel alanı"
    elif parcel and taks and out.get("kat_en_cok"):
        out["emsal_alani_m2"] = parcel * taks * out["kat_en_cok"]
        out["dayanak"]["emsal_alani_m2"] = "PAİY m.21/4: emsal verilmemiş; TAKS × kat adedi × parsel"
    if "emsal_alani_m2" in out:
        out["emsal_disi_en_cok_m2"] = EXTRA_SHARE * out["emsal_alani_m2"]
        out["toplam_alan_yaklasik_en_cok_m2"] = (1 + EXTRA_SHARE) * out["emsal_alani_m2"]
        out["dayanak"]["emsal_disi_en_cok_m2"] = (
            "PAİY m.5/8: emsal harici alanlar emsale esas alanın %30'unu aşamaz (maddedeki istisnalar hariç)"
        )
    for k, v in out.items():
        if k.endswith("_m2"):
            out[k] = round(v, 1)
    return out


def check(project: dict, lim: dict, z: Zoning) -> list[str]:
    """Proje değerleri imar sınırlarını aşıyorsa uyarı (ret değil: belgeyi gören kullanıcı karar verir)."""
    warnings = []
    floors, area = project.get("kat_sayisi"), project.get("kapali_alan_m2")
    blocks = project.get("blok_sayisi") or 1
    if floors and lim.get("kat_en_cok") and floors > lim["kat_en_cok"]:
        warnings.append(
            f"{floors} kat, imarın izin verdiği en çok {lim['kat_en_cok']} katı aşıyor ({lim['dayanak']['kat_en_cok']})"
        )
    height = project.get("bina_yuksekligi_m")
    if height and z.hmax_m and height > z.hmax_m + 0.01:
        warnings.append(f"bina yüksekliği {height:g} m, Hmax {z.hmax_m:g} m'yi aşıyor")
    if area and lim.get("toplam_alan_yaklasik_en_cok_m2") and area > lim["toplam_alan_yaklasik_en_cok_m2"]:
        warnings.append(
            f"kapalı alan {_m2(area)} m², emsal alanı ({_m2(lim['emsal_alani_m2'])} m²) ile %30 emsal dışı payının toplamını "
            f"({_m2(lim['toplam_alan_yaklasik_en_cok_m2'])} m²) aşıyor; tamamen gömülü bodrum otopark ve m.5/8 istisnaları "
            "dahilse olağan olabilir"
        )
    footprint = project.get("taban_alani_m2")
    if footprint and lim.get("taban_en_cok_m2") and footprint * blocks > lim["taban_en_cok_m2"] * 1.0001:
        warnings.append(
            f"taban oturumu toplamı {_m2(footprint * blocks)} m², TAKS sınırını ({_m2(lim['taban_en_cok_m2'])} m²) aşıyor"
        )
    if z.parcel_m2 and project.get("arsa_m2") and abs(project["arsa_m2"] - z.parcel_m2) > 1:
        warnings.append("arsa alanı ile parsel alanı farklı; imar hesabı parsel alanıyla yapıldı")
    return warnings


def suggestions(project: dict, lim: dict) -> dict:
    """Yazılmayan alanlar için imardan çıkan değer (kullanıcı onayına sunulur)."""
    out = {}
    if not project.get("kat_sayisi") and lim.get("kat_en_cok"):
        out["kat_sayisi"] = {
            "deger": lim["kat_en_cok"],
            "neden": "imarın izin verdiği en çok kat; proje bu sınıra kadar mı çıkıyor?",
        }
    elif not project.get("kat_sayisi") and lim.get("kat_tam_taban"):
        out["kat_sayisi"] = {"deger": lim["kat_tam_taban"],
                             "neden": "KAKS / TAKS: tabanı tam kullanan kat sayısı (yasal sınır değil; planda kat adedi ya da Hmax yok)"}  # fmt: skip
    if not project.get("kapali_alan_m2") and lim.get("emsal_alani_m2"):
        out["kapali_alan_m2"] = {"deger": round(lim["emsal_alani_m2"]),
                                 "neden": "emsale esas alan; bodrum, otopark gibi emsal dışı alanlar eklenmedi"}  # fmt: skip
    if not project.get("taban_alani_m2") and lim.get("taban_blok_basi_en_cok_m2"):
        out["taban_alani_m2"] = {"deger": round(lim["taban_blok_basi_en_cok_m2"]),
                                 "neden": "TAKS × parsel (blok başına); yapı yaklaşma mesafeleri daha az izin verebilir"}  # fmt: skip
    return out
