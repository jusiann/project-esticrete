"""Çift taraflı kesilmiş süre dağılımı (Efron–Petrosian, 1999 NPMLE); yalnız analizde, ürün kodu değil."""

import numpy as np


def efron_petrosian(duration, lower, upper, max_iter: int = 5000, tol: float = 1e-10):
    """Çift kesilmiş veriden süre dağılımı: (değerler, olasılıklar, gözlem başına seçilme olasılığı)."""
    duration, lower, upper = (np.asarray(a, dtype=float) for a in (duration, lower, upper))
    if ((duration < lower) | (duration > upper)).any():
        raise ValueError("süre kendi gözlem sınırlarının dışında")
    support, counts = np.unique(duration, return_counts=True)
    inside = (lower[:, None] <= support[None, :]) & (support[None, :] <= upper[:, None])
    f = counts / counts.sum()
    for _ in range(max_iter):
        selection = inside @ f
        updated = counts / (inside / selection[:, None]).sum(axis=0)
        updated /= updated.sum()
        if np.abs(updated - f).max() < tol:
            f = updated
            break
        f = updated
    return support, f, inside @ f
