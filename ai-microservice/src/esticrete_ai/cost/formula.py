"""Katalog formüllerinin güvenli değerleyicisi.

Formüller Python ifade sözdizimiyle yazılı (örn. `A * sap_orani if kat > 4 else 0`). `eval` doğrudan
kullanılmaz: ifade önce ayrıştırılır, yalnız izin verilen düğümler (aritmetik, karşılaştırma, mantık,
koşullu ifade, `in`, ad, sabit, max / min / ceil çağrısı) varsa derlenir. Öznitelik, indeks, lambda,
içe aktarma ve başka işlev çağrısı reddedilir.
"""

import ast
import math
from collections.abc import Callable, Mapping

FUNCTIONS = {"max": max, "min": min, "ceil": math.ceil}
ALLOWED = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Name, ast.Load, ast.Constant,
    ast.Call, ast.Tuple, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.USub, ast.UAdd,
    ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
)  # fmt: skip


class FormulaError(ValueError):
    """Formül izin verilmeyen bir yapı içeriyor ya da değerlenemiyor."""


def compile_expression(source: str, label: str = "formül") -> Callable[[Mapping[str, object]], object]:
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as e:
        raise FormulaError(f"{label}: sözdizimi hatası: {source!r}") from e
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED):
            raise FormulaError(f"{label}: izin verilmeyen yapı {type(node).__name__}: {source!r}")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS):
            raise FormulaError(f"{label}: yalnız {', '.join(FUNCTIONS)} çağrılabilir: {source!r}")
    code = compile(tree, label, "eval")

    def evaluate(names: Mapping[str, object]):
        try:
            # yerel adlar max / min / ceil'i gölgeleyemez
            return eval(code, {"__builtins__": {}}, {**dict(names), **FUNCTIONS})  # noqa: S307 (doğrulanmış AST)
        except NameError as e:
            raise FormulaError(f"{label}: bilinmeyen ad ({e}): {source!r}") from e
        except (TypeError, ZeroDivisionError, OverflowError, ValueError) as e:
            raise FormulaError(f"{label}: değerlenemedi ({type(e).__name__}: {e}): {source!r}") from e

    return evaluate
