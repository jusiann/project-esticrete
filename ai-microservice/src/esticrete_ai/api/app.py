"""FastAPI uygulaması. Çalıştırma: uv run uvicorn esticrete_ai.api.app:app --port 8000"""

import base64
import logging
import math
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic.alias_generators import to_camel

from esticrete_ai import __version__, products
from esticrete_ai.api.base import ServiceUnavailable
from esticrete_ai.api.cost_schemas import (
    AdminCosts,
    AdminItem,
    CostItem,
    CostProject,
    CostRequest,
    CostResponse,
    CostSettings,
    CostSplit,
    DrawingMeasures,
    Escalation,
    EstimateRequest,
    EstimateResponse,
    ExplainRequest,
    ExplainResponse,
    GroupTotal,
    GroupUsd,
    HeadingTotal,
    LadderStep,
    MarketCalibration,
    MarketSource,
    PhaseUsd,
    Range,
    ReferenceBand,
    UsdView,
)
from esticrete_ai.api.drawing_schemas import (
    Alternative,
    AlternativesRequest,
    AlternativesResponse,
    DrawingReadRequest,
    DrawingReadResponse,
    Finding,
)
from esticrete_ai.api.schemas import (
    CompletionModelInfo,
    CompletionRequest,
    CompletionResponse,
    CompletionTargetInfo,
    DurationExplanation,
    DurationRequest,
    DurationResponse,
    EffectItem,
    FieldCompletion,
    Health,
    Interval,
    ModelEffect,
    ModelInfo,
    ParsedProject,
    ParsedZoning,
    ParseRequest,
    ParseResponse,
    QuarterDate,
    QuarterRange,
    ValueInterval,
)
from esticrete_ai.api.zoning_schemas import BuildingLimits, ParcelRequest, ParcelResponse, suggestion_list
from esticrete_ai.completion.features import TARGETS
from esticrete_ai.completion.model import CompletionModel, FieldEstimate, completion_method
from esticrete_ai.cost.estimate import estimate
from esticrete_ai.cost.quantities import InputError, explain
from esticrete_ai.drawing.service import plan_alternatives, read_drawings, save_uploads
from esticrete_ai.loglinear import LogLinearModel
from esticrete_ai.nlp.parser import parse
from esticrete_ai.settings import get_settings
from esticrete_ai.zoning import Zoning, ZoningError
from esticrete_ai.zoning import check as zoning_check
from esticrete_ai.zoning import limits as zoning_limits
from esticrete_ai.zoning import suggestions as zoning_suggestions

log = logging.getLogger(__name__)


def load_products():
    """Süre ve tamamlama ürün paketinden (`products.latest`); paket ya da görev yoksa None."""
    path = products.latest(get_settings().models_dir)
    if path is None:
        log.warning("ürün paketi bulunamadı: models/engine/ (training/train_all.py üretir)")
        return None, None
    duration, completion = products.load_duration(path), products.load_completion(path)
    for name, model in (("süre", duration), ("tamamlama", completion)):
        if model is None:
            log.warning("%s görevi pakette yok: %s", name, path.name)
    return duration, completion


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.duration_model, app.state.completion_model = load_products()
    yield


app = FastAPI(
    title="Esticrete AI",
    version=__version__,
    description="Esticrete yapay zekâ servisi. `server` (ASP.NET Core) tarafından çağrılır.",
    lifespan=lifespan,
    generate_unique_id_function=lambda route: to_camel(route.name),  # C# istemcisinde düzgün metot adları
)


def _json_safe(value):
    """422 gövdesinde NaN / sonsuz girdi geri yazılırken JSON bozulmasın (aksi halde 500 dönüyordu)."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    return value if isinstance(value, str | int | float | bool | type(None)) else str(value)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    errors = [{"loc": list(e.get("loc", [])), "msg": e.get("msg", ""), "type": e.get("type", ""), "input": _json_safe(e.get("input"))}
              for e in exc.errors()]  # fmt: skip
    return JSONResponse(status_code=422, content={"detail": errors})


NEEDS_MODEL = {503: {"model": ServiceUnavailable, "description": "Model yüklü değil (models/ altında yok)"}}


def require(model, name: str):
    if model is None:
        raise HTTPException(status_code=503, detail=f"{name} modeli yüklü değil")
    return model


def unprocessable(message: str, field: str = "body") -> HTTPException:
    """Servisin kendi denetimleri de FastAPI doğrulama hatasıyla aynı biçimde 422 döner (OpenAPI'deki şema)."""
    return HTTPException(
        status_code=422, detail=[{"loc": ["body", field], "msg": message, "type": "value_error"}]
    )


def assumed(body) -> list[str]:
    pairs = (("unitCount", body.unit_count), ("blockCount", body.block_count))
    return [name for name, value in pairs if value is None]


def interval(pair: tuple[int, int]) -> Interval:
    return Interval(low=pair[0], high=pair[1])


def model_info(model: LogLinearModel, target: str) -> ModelInfo:
    meta = model.metadata
    return ModelInfo(
        model_version=meta.get("version", "bilinmiyor"),
        trained_on=meta.get("trained_on"),
        training_rows=meta.get("n_train"),
        cohort=meta.get("cohort"),
        method=f"Lasso (alpha={meta.get('alpha')}), hedef log({target})",
        effects=[ModelEffect(feature=k, coefficient=round(v, 4)) for k, v in model.effects().items()],
    )


def add_quarters(year: int, quarter: int, n: int) -> QuarterDate:
    index = year * 4 + (quarter - 1) + n
    return QuarterDate(year=index // 4, quarter=index % 4 + 1)


@app.get("/health", response_model=Health, tags=["sistem"])
def health(request: Request) -> Health:
    return Health(
        status="ok",
        service_version=__version__,
        duration_model_loaded=request.app.state.duration_model is not None,
        completion_model_loaded=request.app.state.completion_model is not None,
    )


@app.get("/v1/duration/model", response_model=ModelInfo, tags=["süre"], responses=NEEDS_MODEL)
def duration_model_info(request: Request) -> ModelInfo:
    return model_info(require(request.app.state.duration_model, "Süre"), "süre")


@app.post("/v1/duration/predict", response_model=DurationResponse, tags=["süre"], responses=NEEDS_MODEL)
def predict_duration(body: DurationRequest, request: Request) -> DurationResponse:
    model = require(request.app.state.duration_model, "Süre")
    units, blocks = body.unit_count, body.block_count
    fields_model = request.app.state.completion_model
    if fields_model is not None and (
        units is None or blocks is None
    ):  # boş daire / blok tamamlama modeliyle dolar
        filled = fields_model.complete({"gross_area_m2": body.gross_area_m2, "region": body.region.value,
                                        "unit_count": units, "block_count": blocks})  # fmt: skip
        units = units or filled["unit_count"].value
        blocks = blocks or filled["block_count"].value
    inputs = {"gross_area_m2": body.gross_area_m2, "unit_count": units, "block_count": blocks,
              "ownership": body.ownership.value, "amenities": tuple(body.amenities)}  # fmt: skip
    estimate = model.predict_one(**inputs)
    why = model.explain_one(**inputs)
    end = end_80 = None
    if body.start_year is not None and body.start_quarter is not None:
        end = add_quarters(body.start_year, body.start_quarter, estimate.quarters)
        low, high = estimate.interval_80
        end_80 = QuarterRange(start=add_quarters(body.start_year, body.start_quarter, low),
                              end=add_quarters(body.start_year, body.start_quarter, high))  # fmt: skip
    return DurationResponse(
        duration_quarters=estimate.quarters,
        duration_months=estimate.quarters * 3,
        interval_50=interval(estimate.interval_50),
        interval_80=interval(estimate.interval_80),
        estimated_end=end,
        estimated_end_80=end_80,
        assumed_fields=assumed(body),
        explanation=DurationExplanation(
            base_quarters=why.base_quarters,
            unrounded_quarters=why.unrounded_quarters,
            effects=[
                EffectItem(key=e.key, label=e.label, quarters=e.quarters, factor=e.factor)
                for e in why.effects
            ],
        ),
        model_version=model.metadata.get("version", "bilinmiyor"),
    )


@app.get(
    "/v1/completion/model", response_model=CompletionModelInfo, tags=["tamamlama"], responses=NEEDS_MODEL
)
def completion_model_info(request: Request) -> CompletionModelInfo:
    model = require(request.app.state.completion_model, "Tamamlama")
    rows = [CompletionTargetInfo(field=to_camel(t), scenario=to_camel(kind), training_rows=m.metadata["n_train"],
                                 effects=[ModelEffect(feature=k, coefficient=round(v, 4)) for k, v in m.effects().items()])
            for t, pair in model.models.items() for kind, m in pair.items()]  # fmt: skip
    return CompletionModelInfo(model_version=model.version, trained_on=model.metadata.get("trained_on"),
                               method=completion_method(model),
                               models=rows)  # fmt: skip


def _zoning_limits(zoning: Zoning, blocks: int, height: float | None = None) -> dict:
    try:
        return zoning_limits(zoning, blocks=blocks, height=height)
    except ZoningError as e:
        raise unprocessable(f"imar: {e}", "zoning") from e


def field_completion(target: str, e: FieldEstimate) -> FieldCompletion:
    return FieldCompletion(field=to_camel(target), value=e.value,
                           interval_50=ValueInterval(low=e.interval_50[0], high=e.interval_50[1]),
                           interval_80=ValueInterval(low=e.interval_80[0], high=e.interval_80[1]),
                           method=e.method, capped_by_zoning=e.capped)  # fmt: skip


def complete(model: CompletionModel, body, land_area_m2: float | None) -> dict[str, FieldEstimate]:
    """Boş alanları tamamlar; imar verildiyse kat tahmini imarın en çok katını aşmaz."""
    known = {"gross_area_m2": body.gross_area_m2, "region": body.region.value, "unit_count": body.unit_count,
             "land_area_m2": land_area_m2, "block_count": body.block_count, "floor_count": body.floor_count}  # fmt: skip
    max_floors = None
    if body.zoning and body.floor_count is None:
        max_floors = _zoning_limits(body.zoning.zoning(), body.block_count or 1).get("kat_en_cok")
    return model.complete(known, max_floors)


@app.post(
    "/v1/completion/project", response_model=CompletionResponse, tags=["tamamlama"], responses=NEEDS_MODEL
)
def complete_project(body: CompletionRequest, request: Request) -> CompletionResponse:
    """Boş bırakılan kat, daire, arsa ve blok sayısını tahmin eder; her tahmin yalnız kullanıcının yazdığı alanları kullanır."""
    model = require(request.app.state.completion_model, "Tamamlama")
    out = [field_completion(t, e) for t, e in complete(model, body, body.land_area_m2).items()]
    return CompletionResponse(completions=out, model_version=model.version)


@app.post("/v1/parcel/limits", response_model=ParcelResponse, tags=["parsel"])
def parcel_limits(body: ParcelRequest) -> ParcelResponse:
    """İmar değerlerinden yapının üst sınırları (Planlı Alanlar İmar Yönetmeliği); proje verilirse tutarlılık denetimi."""
    zoning = body.zoning()
    project = body.project()
    h, floors = body.building_height_m, body.floor_count
    floor_h = (
        h / floors if h and floors and 2.4 <= h / floors <= 5.0 else None
    )  # Hmax'tan kat: gerçek kat yüksekliği
    lim = _zoning_limits(zoning, body.block_count, floor_h)
    return ParcelResponse(
        limits=BuildingLimits.from_engine(lim),
        warnings=zoning_check(project, lim, zoning),
        suggestions=suggestion_list(zoning_suggestions(project, lim)),
    )


REQUIRED_SLOTS = ("il", "kapali_alan_m2", "daire_sayisi", "kat")
# ayrıştırıcının iç alan adları → API alan adları (ParsedProject / ParsedZoning)
SLOT_NAMES = {
    "il": "province", "daire_sayisi": "unit_count", "kapali_alan_m2": "gross_area_m2", "kat": "floor_count",
    "blok_sayisi": "block_count", "arsa_m2": "land_area_m2", "baslangic_yil": "start_year", "kamu_ozel": "ownership",
    "daire_tipi": "unit_type", "kalite": "quality", "isitma_tipi": "heating_type", "isitma_dagitim": "heating_distribution",
    "ozellikler": "features",
}  # fmt: skip
ZONING_NAMES = {
    "taks": "taks",
    "kaks": "kaks",
    "hmax_m": "hmax_m",
    "imar_kat": "max_floors",
    "nizam": "layout",
    "ada": "ada",
    "parsel": "parsel",
}


@app.post("/v1/nlp/parse", response_model=ParseResponse, tags=["nlp"])
def parse_text(body: ParseRequest) -> ParseResponse:
    result = parse(body.text)
    missing = [name for name in REQUIRED_SLOTS if name not in result.slots and name not in result.questions]
    slots = {SLOT_NAMES[k]: v for k, v in result.slots.items() if k in SLOT_NAMES}
    zoning_slots = {ZONING_NAMES[k]: v for k, v in result.zoning.items() if k in ZONING_NAMES}
    response = ParseResponse(
        slots=ParsedProject(**slots),
        questions=[to_camel(SLOT_NAMES.get(q, q)) for q in result.questions],
        missing=[to_camel(SLOT_NAMES.get(q, q)) for q in missing],
        formal_text=result.formal,
        zoning=ParsedZoning(**zoning_slots),
    )
    project = _slots_to_project(result.slots)
    zoning = Zoning.from_project({**result.zoning, **project})
    if not zoning.empty():
        try:
            lim = zoning_limits(zoning, blocks=project.get("blok_sayisi", 1))
        except ZoningError:  # metinden okunan değer aralık dışı: sınır hesaplanmaz, alan yine döner
            return response
        response.building_limits = BuildingLimits.from_engine(lim)
        response.zoning_warnings = zoning_check(project, lim, zoning)
        response.suggestions = suggestion_list(zoning_suggestions(project, lim))
    return response


def _slots_to_project(slots: dict) -> dict:
    names = {
        "kat": "kat_sayisi",
        "kapali_alan_m2": "kapali_alan_m2",
        "blok_sayisi": "blok_sayisi",
        "arsa_m2": "arsa_m2",
    }
    return {target: slots[source] for source, target in names.items() if source in slots}


def _round(value: float | None, step: float) -> float | None:
    return None if value is None else round(value / step) * step


def _market_view(c: dict | None) -> MarketCalibration | None:
    if not c:
        return None
    return MarketCalibration(version=c["surum"], quality=c["kalite"], factor=round(c["katsayi"], 4),
                             target_tl_m2=c.get("hedef_tl_m2"), engine_median_tl_m2=c.get("motor_medyan_tl_m2"),
                             scope=c["kapsam"], source=c["kaynak"], projects=c["n_proje"],
                             source_median_tl_m2=c.get("kaynak_ortanca_tl_m2"), source_range_tl_m2=c.get("kaynak_aralik_tl_m2"),
                             gross_to_net=c.get("brut_net"), source_quartiles_tl_m2=c.get("kaynak_ceyrek_tl_m2"),
                             band_factors=c.get("bant_katsayi"),
                             band_tl=[_round(v, 10000) for v in c["bant_tl"]] if c.get("bant_tl") else None,
                             project_tl_m2_gross=None if c.get("proje_tl_m2_brut") is None else round(c["proje_tl_m2_brut"]),
                             project_tl_m2_net=None if c.get("proje_tl_m2_net") is None else round(c["proje_tl_m2_net"]),
                             sources=[MarketSource(publisher=s["yayinci"], url=s["url"], value_tl_m2=s["tl_m2"])
                                      for s in c["kaynaklar"]] if c.get("kaynaklar") else None)  # fmt: skip


def _range(d: dict, step: float) -> Range:
    return Range(low=_round(d["alt"], step), mid=_round(d["orta"], step), high=_round(d["ust"], step))


def _split(d: dict) -> CostSplit:
    return CostSplit(
        material_tl=_round(d["malzeme"], 1000),
        labor_tl=_round(d["iscilik"], 1000),
        combined_tl=_round(d["birlesik"], 1000),
    )


@app.post("/v1/cost/estimate", response_model=CostResponse, tags=["maliyet"])
def cost_estimate(body: CostRequest) -> CostResponse:
    """Miktar × birim fiyat. Tutarlar yuvarlanır. Maliyet ulusaldır: il ya da bölge girdisi yoktur."""
    try:
        result = estimate(body.engine_input(), price_month=body.price_month, own_prices=body.user_prices or None,
                          overhead_profit=body.overhead_profit, contingency=body.contingency, vat=body.vat_rate,
                          market_factor=body.market_factor, construction=body.construction(),
                          admin=body.include_admin, municipal_tl_m2=body.municipal_fee_tl_m2,
                          project_fee_tl=body.project_fee_tl, municipal_fee_tl=body.municipal_fee_tl,
                          market_calibration=body.market_calibration)  # fmt: skip
    except InputError as e:
        raise unprocessable(str(e)) from e
    m, rows = result["maliyet"], result["kalemler"]
    headings: dict[str, float] = {}
    for r in rows:
        if r["tutar"]["orta"] is not None:
            headings[r["ana_baslik"]] = headings.get(r["ana_baslik"], 0.0) + r["tutar"]["orta"]
    items = None
    if body.include_items:
        items = [
            CostItem(
                item_id=r["kalem_id"], name=r["ad"], heading=r["ana_baslik"], unit=r["birim"], active=r["aktif"],
                quantity=Range(low=round(r["alt"], 1), mid=round(r["orta"], 1), high=round(r["ust"], 1)),
                unit_price_tl=None if r["birim_fiyat"] is None else round(r["birim_fiyat"], 2),
                amount_tl=_range(r["tutar"], 1000) if r["tutar"]["orta"] is not None else Range(low=None, mid=None, high=None),
                price_source=r["fiyat_kaynagi"], price_class=r["fiyat_sinifi"], confidence=r["guven"],
                group=r["grup"], labor_share=None if r.get("iscilik_payi") is None else round(r["iscilik_payi"], 3),
                combined_share=None if r.get("birlesik_payi") is None else round(r["birlesik_payi"], 3),
                split_source=r.get("pay_kaynagi"),
                amount_usd=None if r.get("tutar_usd") is None else _round(r["tutar_usd"], 10),
                phase=r.get("asama"),
                price_policy=r.get("fiyat_politikasi"),
                csb_reference_price_tl=round(r["csb_referans"]["fiyat"], 2) if r.get("csb_referans") else None,
                csb_ratio=round(r["csb_referans"]["oran"], 3) if r.get("csb_referans") and r["csb_referans"]["oran"] else None,
                csb_coverage=r["csb_referans"]["kapsam"] if r.get("csb_referans") else None,
                csb_poz=r["csb_referans"]["pozlar"] if r.get("csb_referans") else None,
                phase_shares={k: round(v, 3) for k, v in r["asama_paylari"].items()} if r.get("asama_paylari") else None,
            )
            for r in rows
        ]  # fmt: skip
    # Piyasa bandı varsa tek bant odur; tarihsel referans bandı yalnız resmî fiyat düzeyinde döner.
    band = None if (m.get("piyasa") or {}).get("bant_tl") else m["turk_bandi"]
    reference_band = None
    if band:
        historical_mid = m["toplam"]["orta"]
        reference_band = ReferenceBand(
            version=band["surum"],
            method=band["yontem"],
            direct_cost_tl=Range(low=_round(band["dogrudan"]["alt"], 10000), mid=_round(m["dogrudan"]["orta"], 10000), high=_round(band["dogrudan"]["ust"], 10000)),
            total_cost_tl=Range(low=_round(band["toplam"]["alt"], 10000), mid=_round(historical_mid, 10000), high=_round(band["toplam"]["ust"], 10000)),
            ratio_low=round(band["oran"]["q10"], 3), ratio_mid=round(band["oran"]["q50"], 3), ratio_high=round(band["oran"]["q90"], 3),
            coverage_unseen_provinces=round(band["kapsama_gorulmemis_il"], 3), projects=band["n_proje"],
        )  # fmt: skip
    return CostResponse(
        direct_cost_tl=_range(m["dogrudan"], 10000), total_cost_tl=_range(m["toplam"], 10000),
        reference_band=reference_band, tl_per_m2=_round(m["tl_m2"], 100), price_month=m["fiyat_ayi"],
        priced_share=round(m["kapsam_orani"], 3), allowance_share=round(m["odenek_orani"], 3),
        headings=[HeadingTotal(heading=h, amount_tl=_round(v, 1000)) for h, v in sorted(headings.items(), key=lambda x: -x[1])],
        split=_split(m["kirilim"]), scope=m["kapsam"],
        groups=[GroupTotal(group=g, amount_tl=_round(v["orta"], 1000), split=_split(v)) for g, v in m["gruplar"].items()],
        items=items, warnings=result["uyarilar"], usd=_usd_view(m, float(body.gross_area_m2)),
        escalation=_escalation_view(m.get("yapim_donemi")),
        market=_market_view(m.get("piyasa")),
        admin=_admin_view(m.get("idari")),
    )  # fmt: skip


def _escalation_view(e: dict | None) -> Escalation | None:
    if not e:
        return None
    return Escalation(start=e["baslangic"], end=e["bitis"], months=e["ay"], factor=round(e["katsayi"], 4),
                      factor_low=round(e["katsayi_alt"], 4), factor_high=round(e["katsayi_ust"], 4), source=e["kaynak"],
                      mid_month=e["orta_ay"], labor_share=round(e["iscilik_payi"], 3),
                      combined_share=round(e["birlesik_payi"], 3))  # fmt: skip


def _admin_view(a: dict | None) -> AdminCosts | None:
    if not a:
        return None
    return AdminCosts(building_class=a["sinif"], official_cost_tl=_round(a["yym"], 1000), total_tl=_round(a["toplam"], 1000),
                      items=[AdminItem(key=i["anahtar"], name=i["ad"], amount_tl=_round(i["tutar"], 1000),
                                       confidence=i["guven"], basis=i["kaynak"]) for i in a["kalemler"]])  # fmt: skip


def _usd_view(m: dict, area: float) -> UsdView:
    u = m["usd"]
    k = u["kur"]
    direct, est = m["dogrudan"]["orta"], m["kirilim_tahmini"]
    return UsdView(
        exchange_rate=round(k, 4), rate_date=u["kur_tarihi"], rate_source=u["kur_kaynagi"],
        usd_per_m2=_round(u["usd_m2"], 1), direct_usd_per_m2=_round(u["dogrudan_usd_m2"], 1),
        direct_cost_usd=_range(u["dogrudan"], 1000), total_cost_usd=_range(u["toplam"], 1000),
        total_with_vat_usd=_range(u["kdv_dahil"], 1000),
        ladder=[LadderStep(key=s["anahtar"], label=s["ad"], rate=s["oran"], added_usd=_round(s["ek_usd"], 1000),
                           total_usd=_round(s["toplam_usd"], 1000), total_usd_per_m2=_round(s["toplam_usd_m2"], 1),
                           added_tl=_round(s["ek_tl"], 10000), total_tl=_round(s["toplam_tl"], 10000))
                for s in u["merdiven"]],
        groups=[GroupUsd(group=g, amount_usd=_round(v["orta"] / k, 1000), material_usd=_round(v["malzeme"] / k, 1000),
                         labor_usd=_round(v["iscilik"] / k, 1000), combined_usd=_round(v["birlesik"] / k, 1000),
                         usd_per_m2=_round(v["orta"] / k / area, 1))
                for g, v in m["gruplar"].items()],
        phases=[PhaseUsd(phase=ph, amount_usd=_round(v["orta"] / k, 1000), usd_per_m2=_round(v["orta"] / k / area, 1),
                         share=round(v["orta"] / direct, 3) if direct else 0.0,
                         material_usd=_round(v["malzeme"] / k, 1000), labor_usd=_round(v["iscilik"] / k, 1000),
                         combined_usd=_round(v["birlesik"] / k, 1000),
                         estimated_labor_share=round(v["iscilik_tahmini"] / v["orta"], 3) if v["orta"] else 0.0)
                for ph, v in m["asamalar"].items()],
        estimated_labor_share=round(est["iscilik"] / (est["iscilik"] + est["malzeme"]), 3)
        if est["iscilik"] + est["malzeme"] else 0.0,
    )  # fmt: skip


@app.post("/v1/cost/explain", response_model=ExplainResponse, tags=["maliyet"])
def cost_explain(body: ExplainRequest) -> ExplainResponse:
    """Tek kalemin miktar izi: açılma koşulu, formül, kullandığı değişkenler ve sonuç."""
    try:
        e = explain(body.engine_input(), body.item_id)
    except InputError as err:
        raise unprocessable(str(err)) from err
    return ExplainResponse(
        item_id=e["kalem_id"], name=e["ad"], unit=e["birim"], active=e["aktif"], condition=e["kosul"],
        condition_met=e["kosul_saglandi"], quality_levels=e["kalite_seviyeleri"], formula=e["formul"],
        variables=e["degiskenler"], quantity=Range(low=e["miktar"]["alt"], mid=e["miktar"]["orta"], high=e["miktar"]["ust"]),
        range_rule=e["aralik_kurali"], source=e["kaynak"], confidence=e["guven"],
    )  # fmt: skip


@app.post("/v1/estimate", response_model=EstimateResponse, tags=["tahmin"], responses=NEEDS_MODEL)
def estimate_project(body: EstimateRequest, request: Request) -> EstimateResponse:
    """Tek istekte üç adım: boş alanları tamamla → süre → maliyet. Tamamlanan değerler süreye ve maliyete aynen girer."""
    model = require(request.app.state.completion_model, "Tamamlama")
    land = (
        body.zoning.parcel_area_m2 if body.zoning else None
    )  # arsa kullanıcı girdisi değil: parselden ya da tahmin
    filled = complete(model, body, land)
    given = {"floor_count": body.floor_count, "unit_count": body.unit_count, "block_count": body.block_count,
             "land_area_m2": land}  # fmt: skip
    value = {t: (filled[t].value if t in filled else given[t]) for t in TARGETS}
    duration = predict_duration(DurationRequest(
        gross_area_m2=body.gross_area_m2, region=body.region, unit_count=value["unit_count"],
        block_count=value["block_count"], amenities=body.features,
        start_year=body.start_year, start_quarter=body.start_quarter), request)  # fmt: skip
    extra = {}
    if body.escalate and body.start_year:
        extra = {"construction_start": f"{body.start_year}-{3 * body.start_quarter - 2:02d}",
                 "construction_months": duration.duration_months}  # fmt: skip
    settings = body.model_dump(include=set(CostSettings.model_fields))
    cost = cost_estimate(CostRequest(**settings, **value, **extra, gross_area_m2=body.gross_area_m2,
                                     basement_floors=body.basement_floors, quality=body.quality, features=body.features))  # fmt: skip
    duration.assumed_fields = [to_camel(t) for t in filled]
    versions = [model.version, duration.model_version] + (
        [cost.reference_band.version] if cost.reference_band else []
    ) + ([cost.market.version] if cost.market else [])
    return EstimateResponse(completions=[field_completion(t, e) for t, e in filled.items()], duration=duration,
                            cost=cost, model_versions=versions)  # fmt: skip


def _finding(f: dict) -> Finding:
    return Finding(
        item=f["kalem"],
        name=f["ad"],
        drawn=f["cizimde"],
        required=f["mevzuat"],
        unit=f["birim"],
        note=f["not"],
    )


def _cost_request(p: dict) -> CostProject:
    unit_type = p.get("daire_tipi") if p.get("daire_tipi") and p["daire_tipi"][-1] in "01" else None
    measured = DrawingMeasures(unit_type=unit_type, building_height_m=p.get("bina_yuksekligi_m"),
                               footprint_per_block_m2=p.get("taban_alani_m2"), closed_parking_m2=p.get("kapali_otopark_m2"))  # fmt: skip
    return CostProject(gross_area_m2=p["kapali_alan_m2"], floor_count=p["kat_sayisi"], unit_count=max(1, p["daire_sayisi"]),
                       block_count=p["blok_sayisi"], basement_floors=p["bodrum_kat"], land_area_m2=p.get("arsa_m2"), quality=p["kalite"],
                       features=p.get("ozellikler", []), measured=measured)  # fmt: skip


@app.post("/v1/drawing/read", response_model=DrawingReadResponse, tags=["çizim"])
def drawing_read(body: DrawingReadRequest) -> DrawingReadResponse:
    """DXF kat planlarını (ve vaziyeti) okur: mahal, daire, pencere, kapı, alanlar; metraj, mevzuat ön kontrolü, ölçüden maliyet."""
    files = []
    for f in body.files:
        try:
            files.append((f.name, base64.b64decode(f.content_base64, validate=True)))
        except ValueError as e:
            raise unprocessable(f"{f.name}: base64 çözülemedi", "files") from e
    with tempfile.TemporaryDirectory() as tmp:
        paths = save_uploads(files, Path(tmp))
        try:
            r = read_drawings(paths, body.layer_roles or None, body.quality.value, body.price_month)
        except (OSError, ValueError) as e:  # ezdxf DXFStructureError ValueError'dan türer
            raise unprocessable(f"DXF okunamadı: {e}", "files") from e
        except InputError as e:
            raise unprocessable(f"ölçüden maliyet hesaplanamadı: {e}", "files") from e
    return DrawingReadResponse(
        measured=r["measured"], plans=r["plans"], site=r["site"], findings=[_finding(f) for f in r["findings"]],
        cost_request=_cost_request(r["costInputs"]) if r["costInputs"] else None, cost=r["cost"], warnings=r["warnings"],
    )  # fmt: skip


@app.post("/v1/drawing/alternatives", response_model=AlternativesResponse, tags=["çizim"])
def drawing_alternatives(body: AlternativesRequest, request: Request) -> AlternativesResponse:
    """Kural tabanlı plan alternatifleri: çiz → oku → imar denetimi → aynı ölçülerle süre ve maliyet (tek blok çizilir)."""
    zoning = body.zoning.zoning() if body.zoning else None
    try:
        r = plan_alternatives(body.floor_count, body.basement_floors, body.block_count, body.unit_count, body.land_area_m2,
                              body.province or body.region.value, body.quality.value, zoning,
                              request.app.state.duration_model, body.letters, body.floor_height_m, body.amenities,
                              body.ownership.value, body.price_month)  # fmt: skip
    except InputError as e:
        raise unprocessable(str(e)) from e
    alts = []
    for a in r["alternatives"]:
        if "error" in a:
            alts.append(Alternative(letter=a["letter"], name=a["name"], error=a["error"]))
            continue
        alts.append(Alternative(
            letter=a["letter"], name=a["name"], description=a["description"], per_floor=a["perFloor"], measured=a["measured"],
            findings=[_finding(f) for f in a["findings"]], cost=a["cost"], duration=a["duration"], zoning_fits=a["zoningFits"],
            zoning_warnings=a["zoningWarnings"], notes=a["notes"], plans=a["plans"] if body.include_plans else None,
            site=a["site"] if body.include_plans else None, typical=a["typical"],
        ))  # fmt: skip
    return AlternativesResponse(per_floor=r["perFloor"], per_floor_raw=r["perFloorRaw"], alternatives=alts)
