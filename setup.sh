#!/bin/sh
# Install only into this standalone folder. uv downloads Python if unavailable.
set -eu

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if ! command -v uv >/dev/null 2>&1; then
    printf '%s\n' 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/' >&2
    exit 1
fi

install_environment() {
    name=$1
    requested=$2
    expected=$3
    requirements=$4
    target="$ROOT/$name"
    if [ -x "$target/bin/python" ]; then
        actual=$("$target/bin/python" -c 'import sys; print("%s.%s" % sys.version_info[:2])')
        if [ "$actual" != "$expected" ]; then
            printf '%s\n' "$target uses Python $actual; expected $expected. Move it aside and rerun setup." >&2
            exit 1
        fi
    fi
    uv venv --python "$requested" --allow-existing "$target"
    actual=$("$target/bin/python" -c 'import sys; print("%s.%s" % sys.version_info[:2])')
    if [ "$actual" != "$expected" ]; then
        printf '%s\n' "$requested selected Python $actual; expected $expected." >&2
        exit 1
    fi
    uv pip sync --python "$target/bin/python" "$ROOT/$requirements"
}

# Interpreter paths may be supplied for offline installations. No parent checkout
# or environment is inspected, sourced, copied or modified.
install_environment .venv "${REFOLD_SETUP_PYTHON:-3.10}" 3.10 requirements.txt
install_environment .venv-engine "${REFOLD_SETUP_ENGINE_PYTHON:-3.14}" 3.14 requirements-engine.txt

# Exercise the native libraries, not just package metadata. z3-solver 5.1.0.0's
# macOS wheel advertises a 13_3 tag that uv pip check rejects even on macOS 15.
# Importing it and solving a formula also checks that its native library loads.
"$ROOT/.venv/bin/python" - <<'PY'
import numpy as np
import pytest
import relate
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from shapely.geometry import Point
import z3

assert np.allclose(spsolve(sp.csc_matrix([[2.0]]), [4.0]), [2.0])
assert Point(0, 0).distance(Point(3, 4)) == 5
x = z3.Int('setup_check')
solver = z3.Solver()
solver.add(x > 0, x < 2)
assert solver.check() == z3.sat and solver.model()[x].as_long() == 1
print('Python 3.10: Relate, validation, tests and sparse motion solver ready.')
PY
"$ROOT/.venv-engine/bin/python" - <<'PY'
import absl, immutabledict, lxml, matplotlib, more_itertools
import networkx, numpy, PIL, plotly, pydantic, scipy
print('Python 3.14: P57/COrigami-derived engine and renderer dependencies ready.')
PY

printf '\n%s\n' 'Setup complete. Start ReFold from this folder:'
printf '  cd "%s"\n  .venv/bin/python -m relate_hybrid.live\n' "$ROOT"
