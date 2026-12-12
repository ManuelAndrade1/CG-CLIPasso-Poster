#!/usr/bin/env bash
set -euo pipefail
CG_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$CG_ROOT"
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  echo "Este instalador requiere macOS con terminal arm64 nativa (sin Rosetta)." >&2
  exit 1
fi
if ! xcrun --find clang++ >/dev/null 2>&1; then
  echo "Instalá Command Line Tools: xcode-select --install. Después repetí este script." >&2
  exit 1
fi
CG_PYTHON="${CG_PYTHON:-python3.11}"
if ! command -v "$CG_PYTHON" >/dev/null 2>&1; then
  echo "Falta Python 3.11 arm64. Con Homebrew: brew install python@3.11" >&2
  exit 1
fi
"$CG_PYTHON" -c 'import platform,sys; assert platform.machine()=="arm64" and sys.version_info[:2]==(3,11), "Se requiere Python 3.11 arm64"'
if [[ ! -d .venv ]]; then
  "$CG_PYTHON" -m venv .venv
fi
.venv/bin/python -c 'import platform,sys; assert platform.machine()=="arm64" and sys.version_info[:2]==(3,11), "La .venv existente no es Python 3.11 arm64"'
export PATH="$CG_ROOT/.venv/bin:$PATH"
export MPLBACKEND=Agg
export MPLCONFIGDIR="$CG_ROOT/.cache/matplotlib"
export OMP_NUM_THREADS=4
python -m pip install --upgrade 'pip<26'
python -m pip install -r requirements-mac.txt
python -m pip install --no-build-isolation --no-deps ./vendor/diffvg
python -m pip install --no-build-isolation --no-deps -e .
python -m pip check
