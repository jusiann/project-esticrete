"""Ortak şema tabanı: JSON alan adları camelCase (C# tarafının varsayılanı), bilinmeyen alan reddedilir."""

from pydantic import BaseModel, ConfigDict
from pydantic.alias_generators import to_camel


class ApiModel(BaseModel):
    # NaN ve sonsuz sayılar reddedilir (aksi halde hesap NaN ile ilerleyip 500 veriyordu)
    model_config = ConfigDict(
        alias_generator=to_camel, populate_by_name=True, extra="forbid", allow_inf_nan=False
    )


class ServiceUnavailable(BaseModel):
    """503: istenen model yüklü değil (models/ altında yok)."""

    detail: str


class ErrorItem(BaseModel):
    loc: list[str | int]
    msg: str
    type: str


class Unprocessable(BaseModel):
    """422: FastAPI doğrulama hatasıyla aynı biçim (detail bir liste); servisin kendi denetimleri de bu biçimi kullanır."""

    detail: list[ErrorItem]
