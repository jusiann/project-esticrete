"""İçe aktarma sınırı: servis eğitim kümelerini ve bant referansını yüklemez.

`esticrete_ai.datasets` ve `esticrete_ai.cost.reference` motorun bilmediği `bedel_usd` bilgisini okur; yalnız
eğitim betikleri ve deneyler kullanır. Ayrı süreçte denetlenir, çünkü test oturumunda başka testler bu
modülleri zaten yüklemiş olabilir.
"""

import subprocess
import sys

FORBIDDEN = ("esticrete_ai.datasets", "esticrete_ai.cost.reference")


def test_service_does_not_import_training_modules():
    code = (
        "import sys, esticrete_ai.api\n"
        f"bad = [m for m in {FORBIDDEN!r} if m in sys.modules]\n"
        "print(','.join(bad))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "", f"servis şunları içe aktarıyor: {out.stdout.strip()}"
