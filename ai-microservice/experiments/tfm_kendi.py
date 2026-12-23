"""Küçük, kendi eğittiğimiz tablo temel modeli (TFM): sentetik tablolarda önceden eğitilmiş transformer, ağırlık
güncellemesiz bağlamdan öğrenme (TabPFN tarzı, prior-fitted network).

Ürünü değiştirmez, yalnız ölçer. torch ürün bağımlılığı değildir:
    uv run --with torch python experiments/tfm_kendi.py egit [--dk 30]       # ön eğitim: models/experiment/esticrete-tfm-v0.pt
    uv run --with torch python experiments/tfm_kendi.py olc sure bant        # il gruplu 5 × 3, Lasso ve hazır modellerle aynı tablo
    uv run --with torch python experiments/tfm_kendi.py olc tamamlama
    uv run --with torch python experiments/tfm_kendi.py dogrula              # sızıntı ve aşırı uyum sınamaları

Ön eğitimde hiçbir gerçek (YapıRadar, Türkel) satırı kullanılmaz: veri yalnız `prior` fonksiyonunun ürettiği
rastgele tablolardır (seyrek doğrusal + doğrusal olmayan + etkileşim, yüksek gürültü, ikili / çarpık sütunlar).
Gerçek tablo yalnız test anında bağlam (context) olarak verilir; tahmin tek ileri geçiştir, ağırlık değişmez.
"""

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from esticrete_ai.settings import get_settings

FMAX = 16  # en çok özellik (fazlası sıfırla doldurulmaz: ilk FMAX sütun alınır)
D, HEADS, LAYERS = 128, 4, 4
CKPT = get_settings().models_dir / "experiment" / "esticrete-tfm-v0.pt"
DEV = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


# --- Model -----------------------------------------------------------------------------------------------------


class TFM(nn.Module):
    """Satır = jeton. Bağlam satırı: özellik + hedef gömmesi; sorgu satırı: özellik + 'hedef yok' jetonu.
    Dikkat yalnız bağlam satırlarına (sorgular birbirini görmez). Çıktı: standartlaştırılmış hedefin ortalaması ve
    log-ölçeği (Gauss)."""

    def __init__(self):
        super().__init__()
        self.xin = nn.Sequential(nn.Linear(FMAX, D), nn.GELU(), nn.Linear(D, D))
        self.yin = nn.Linear(1, D)
        self.qtok = nn.Parameter(torch.zeros(D))
        layer = nn.TransformerEncoderLayer(D, HEADS, 4 * D, dropout=0.0, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D), nn.GELU(), nn.Linear(D, 2))

    def forward(self, x, y, n_ctx):
        """x: (B, N, FMAX), y: (B, n_ctx); ilk n_ctx satır bağlam. → (ortalama, log_ölçek) (B, N - n_ctx)."""
        b, n, _ = x.shape
        h = self.xin(x)
        yh = self.yin(y.unsqueeze(-1))
        h = h + torch.cat([yh, self.qtok.expand(b, n - n_ctx, D)], dim=1)
        mask = torch.zeros(n, n, dtype=torch.bool, device=x.device)
        mask[:, n_ctx:] = True  # hiçbir satır sorguya bakmaz
        h = self.enc(h, mask=mask)[:, n_ctx:]
        o = self.out(h)
        return o[..., 0], o[..., 1].clamp(-4, 3)


# --- Prior: sentetik tablolar ------------------------------------------------------------------------------------


def prior(rng: np.random.Generator, n: int):
    """Bir sentetik tablo: (X (n, FMAX), y (n,)), ikisi de standartlaştırılmış. Gerçek veriye benzeyen yapı:
    seyrek doğrusal etki, az sayıda etkileşim / eğrilik, ikili ve çarpık sütunlar, düşük ile yüksek arası gürültü."""
    f = int(rng.integers(2, FMAX + 1))
    z = rng.normal(size=(n, f))
    mix = np.eye(f) + rng.normal(0, rng.uniform(0, 0.8), (f, f))  # sütunlar arası korelasyon
    x = z @ mix
    for j in range(f):  # sütun türleri
        u = rng.random()
        if u < 0.15:
            x[:, j] = (x[:, j] > rng.normal(0, 0.7)).astype(float)
        elif u < 0.35:
            x[:, j] = np.exp(0.6 * x[:, j])
        elif u < 0.45:
            x[:, j] = np.round(x[:, j] * 2)
    xs = (x - x.mean(0)) / np.where(x.std(0) > 1e-9, x.std(0), 1.0)
    k = max(1, int(rng.geometric(0.35)))  # etkili sütun sayısı
    idx = rng.choice(f, min(k, f), replace=False)
    w = np.zeros(f)
    w[idx] = rng.normal(size=len(idx)) * rng.choice([0.3, 1.0, 2.0])
    y = xs @ w
    if rng.random() < 0.6:  # eğrilik ve etkileşim
        for _ in range(int(rng.integers(1, 4))):
            a, b = rng.integers(0, f, 2)
            kind = rng.integers(0, 3)
            t = xs[:, a] * xs[:, b] if kind == 0 else (xs[:, a] ** 2 if kind == 1 else np.tanh(2 * xs[:, a]))
            y += rng.normal() * rng.uniform(0.2, 1.0) * (t - t.mean())
    if rng.random() < 0.3:  # hedefte basamak (ikili / eşikli etki)
        y += rng.normal() * (xs[:, rng.integers(0, f)] > 0)
    y = (y - y.mean()) / (y.std() + 1e-9)
    snr = rng.choice([0.1, 0.25, 0.5, 1.0, 3.0, 10.0])  # sinyal / gürültü (R² ≈ snr / (1 + snr))
    y = y * math.sqrt(snr / (1 + snr)) + rng.normal(size=n) * math.sqrt(1 / (1 + snr))
    if rng.random() < 0.2:  # sütun gürültüsü: kullanılmayan çarpık aykırı değerler
        y = y + (rng.random(n) < 0.03) * rng.normal(0, 3, n)
    y = (y - y.mean()) / (y.std() + 1e-9)
    xp = np.zeros((n, FMAX))
    xp[:, :f] = xs
    perm = rng.permutation(FMAX)  # sütun sırasından bağımsızlık
    return xp[:, perm], y


def batch(rng, b: int, n: int):
    xs, ys = zip(*(prior(rng, n) for _ in range(b)), strict=True)
    return torch.tensor(np.stack(xs), dtype=torch.float32), torch.tensor(np.stack(ys), dtype=torch.float32)


# --- Ön eğitim -----------------------------------------------------------------------------------------------------


def train(minutes: float, batch_size: int = 24, seed: int = 0, lr: float = 3e-4):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TFM().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    t0, step, ema = time.time(), 0, None
    total = minutes * 60
    while (el := time.time() - t0) < total:
        frac = el / total
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, step / 200) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.97 + 0.03)
        n_ctx = int(rng.choice([32, 64, 128, 256, 400, 640]))
        n_q = 64
        x, y = batch(rng, batch_size, n_ctx + n_q)
        x, y = x.to(DEV), y.to(DEV)
        mu, ls = model(x, y[:, :n_ctx], n_ctx)
        t = y[:, n_ctx:]
        nll = (0.5 * ((t - mu) / ls.exp()) ** 2 + ls).mean()
        opt.zero_grad()
        nll.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        ema = nll.item() if ema is None else 0.98 * ema + 0.02 * nll.item()
        if step % 100 == 0:
            print(f"[{time.strftime('%H:%M:%S')}] adım {step}  nll {ema:.4f}  {el / 60:.1f} dk", flush=True)
            torch.save(model.state_dict(), CKPT)
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CKPT)
    print(f"bitti: {step} adım, kayıt {CKPT}", flush=True)


# --- sklearn uyumlu kestirici ---------------------------------------------------------------------------------------


class EsticreteTFM:
    """fit = bağlamı saklamak (ağırlık değişmez); predict = bağlamla tek ileri geçiş. Özellik sırası ile dört
    topluluk üyesi ortalanır."""

    def __init__(self, n_ens: int = 4, seed: int = 0):
        self.n_ens, self.seed = n_ens, seed
        self._model = None

    def get_params(self, deep=False):
        return {"n_ens": self.n_ens, "seed": self.seed}

    def _load(self):
        if EsticreteTFM._shared is None:
            m = TFM().to(DEV)
            m.load_state_dict(torch.load(CKPT, map_location=DEV))
            EsticreteTFM._shared = m.eval()
        return EsticreteTFM._shared

    _shared = None

    def fit(self, x, y):
        x = np.asarray(x, float)
        self.f_ = x.shape[1]
        if self.f_ > FMAX:
            raise ValueError(f"en çok {FMAX} özellik")
        self.med_ = np.nanmedian(x, axis=0)
        x = np.where(np.isnan(x), self.med_, x)
        self.mu_, self.sd_ = x.mean(0), np.where(x.std(0) > 1e-9, x.std(0), 1.0)
        self.xc_ = np.clip((x - self.mu_) / self.sd_, -6, 6)
        y = np.asarray(y, float)
        self.ym_, self.ys_ = y.mean(), y.std() + 1e-9
        self.yc_ = (y - self.ym_) / self.ys_
        return self

    @torch.no_grad()
    def predict(self, x):
        x = np.asarray(x, float)
        x = np.where(np.isnan(x), self.med_, x)
        xq = np.clip((x - self.mu_) / self.sd_, -6, 6)
        model = self._load()
        rng = np.random.default_rng(self.seed)
        preds = []
        for _ in range(self.n_ens):
            perm = rng.permutation(FMAX)  # her üye özellikleri farklı konumlara yazar
            pos = perm[: self.f_]
            xc = np.zeros((len(self.xc_), FMAX), np.float32)
            xc[:, pos] = self.xc_
            xt = np.zeros((len(xq), FMAX), np.float32)
            xt[:, pos] = xq
            out = []
            for s in range(0, len(xt), 128):
                q = xt[s : s + 128]
                xa = torch.tensor(np.concatenate([xc, q]))[None].to(DEV)
                ya = torch.tensor(self.yc_, dtype=torch.float32)[None].to(DEV)
                mu, _ = model(xa, ya, len(xc))
                out.append(mu[0].cpu().numpy())
            preds.append(np.concatenate(out))
        return np.mean(preds, axis=0) * self.ys_ + self.ym_


# --- Ölçüm -------------------------------------------------------------------------------------------------------------


def olc(sections: list[str]):
    import bolumler
    from yontemler import MODELS

    from esticrete_ai.validation import run_methods

    methods = {
        "Genel medyan": None,
        "Lasso (ürün)": MODELS["Lasso (L1)"],
        "Random Forest (klasik)": MODELS["Random Forest"],
        "Esticrete TFM (kendi, ön eğitimli)": lambda: EsticreteTFM(),
    }
    outs = []
    for sec in sections:
        for t in bolumler.TABLES[sec]():
            if t.x.shape[1] > FMAX:
                outs.append(f"## {t.title}\n\nAtlandı: {t.x.shape[1]} özellik > {FMAX}.\n")
                continue
            t0 = time.time()
            rows = run_methods(methods, t.x, t.log_y, t.groups, t.score)
            outs.append(bolumler.table(t.title, t.header, rows, t.note))
            print(f"{t.title}: {time.time() - t0:.0f} sn", flush=True)
    text = "\n".join(outs)
    d = get_settings().reports_dir / "tfm-kendi"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{'-'.join(sections)}.md").write_text(text, encoding="utf-8")
    print(text)


def dogrula():
    """Aşırı uyum ve sızıntı sınamaları: (1) karıştırılmış hedef, (2) tutulan sentetik seri, (3) bağlam büyüklüğü
    eğrisi, (4) topluluk tohumu kararlılığı. Gerçek veri: süre (il gruplu 5 × 3)."""
    import bolumler

    from esticrete_ai.validation import run_methods

    t = bolumler.TABLES["sure"]()[0]
    y = t.log_y
    mae = lambda ly, lp: np.abs(np.round(np.exp(ly)) - np.maximum(1, np.round(np.exp(lp)))).mean()  # noqa: E731
    out = ["## TFM doğrulama sınamaları (süre, il gruplu 5 × 3, MAE çeyrek)", ""]

    # (1) karıştırılmış hedef: gerçek ilişki yok; TFM genel medyana yakın olmalı (sızıntı varsa çok daha iyi çıkar)
    rng = np.random.default_rng(0)
    ys = rng.permutation(y)
    r = run_methods({"medyan": None, "TFM": lambda: EsticreteTFM()}, t.x, ys, t.groups, mae)
    out += [f"1) Karıştırılmış hedef: genel medyan {r['medyan']:.3f}, TFM {r['TFM']:.3f} (beklenen: TFM medyandan iyi değil)", ""]

    # (2) tutulan sentetik seri: eğitimde kullanılmayan tohum, bağlam 256, sorgu 64
    model = EsticreteTFM()._load()
    g = np.random.default_rng(987654)
    with torch.no_grad():
        x, yy = batch(g, 64, 256 + 64)
        mu, ls = model(x.to(DEV), yy[:, :256].to(DEV), 256)
        tt = yy[:, 256:].to(DEV)
        nll = (0.5 * ((tt - mu) / ls.exp()) ** 2 + ls).mean().item()
    out += [f"2) Tutulan sentetik seri (yeni tohum): nll {nll:.4f} (eğitim günlüğündeki son nll ile kıyasla)", ""]

    # (3) bağlam büyüklüğü: eğitim katından rastgele alt küme
    out += ["3) Bağlam büyüklüğü eğrisi (eğitim satırlarının oranı → MAE):", ""]
    for frac in (0.1, 0.25, 0.5, 1.0):
        class Sub(EsticreteTFM):
            def fit(self, x, yv, frac=frac):
                k = np.random.default_rng(1).permutation(len(x))[: max(8, int(frac * len(x)))]
                return super().fit(np.asarray(x)[k], np.asarray(yv)[k])

        r = run_methods({"TFM": lambda: Sub()}, t.x, y, t.groups, mae)
        out.append(f"   oran {frac:.2f}: {r['TFM']:.3f}")
    out.append("")

    # (4) topluluk tohumu
    out += ["4) Topluluk tohumu kararlılığı:", ""]
    for s in (0, 1, 2):
        r = run_methods({"TFM": lambda s=s: EsticreteTFM(seed=s)}, t.x, y, t.groups, mae)
        out.append(f"   tohum {s}: {r['TFM']:.3f}")
    text = "\n".join(out)
    d = get_settings().reports_dir / "tfm-kendi"
    d.mkdir(parents=True, exist_ok=True)
    (d / "dogrulama.md").write_text(text, encoding="utf-8")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["egit", "olc", "dogrula"])
    ap.add_argument("sections", nargs="*")
    ap.add_argument("--dk", type=float, default=30)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).parent))
    if a.cmd == "egit":
        train(a.dk)
    elif a.cmd == "dogrula":
        dogrula()
    else:
        olc(a.sections or ["sure", "bant"])


if __name__ == "__main__":
    main()
