#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
export UV_PYTHON=3.12 PYTHONDONTWRITEBYTECODE=1
export LOKY_MAX_CPU_COUNT=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$(mktemp -d "${TMPDIR:-/tmp}/esticrete-construction.XXXXXXXX")}"
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
D=experiments/genel_insaat_test
uv sync --frozen
python "$D/audit.py"
python "$D/suite.py"
python "$D/candidate.py"
python "$D/report.py"
uv sync --frozen
ruff check --no-cache .
python - <<'PY'
import subprocess, sys, re
p=subprocess.run([sys.executable,"-m","pytest","--tb=no","--disable-warnings","-p","no:cacheprovider"],capture_output=True,text=True)
print("pytest", ", ".join(re.findall(r"\d+ (?:passed|failed|skipped|errors?|deselected|xfailed)\b",p.stdout)[-6:]))
sys.exit(p.returncode)
PY
git status --short --untracked-files=all -- "$D" data/inputs data/outputs/raporlar/genel-insaat-test
