#!/bin/sh
# Dış test dosyalarını korur. Aynı kurulumla eksik katlardan sürdürür.
set -eu
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1
export UV_PYTHON=3.12
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$(mktemp -d "${TMPDIR:-/tmp}/esticrete-general.XXXXXXXX")}"
export LOKY_MAX_CPU_COUNT=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
uv sync --frozen
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
d=experiments/genel_test
o=data/outputs/raporlar/genel-test
mkdir -p "$o"
python "$d/benchmark.py"
python "$d/baselines.py"
python "$d/oracle.py"
if [ ! -s "$o/${ESTICRETE_RUN_ID:-}/checks.json" ] || [ ! -s "$o/${ESTICRETE_RUN_ID:-}/groups.json" ]; then
    python "$d/checks.py"
fi
python "$d/scale.py"
python "$d/verify.py"
python "$d/report.py"
ruff check --no-cache .
python -m pytest -m "not real_data" -p no:cacheprovider
git status --short --untracked-files=all -- "$d" data/inputs/genel_test "$o"
