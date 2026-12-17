#!/usr/bin/env bash
# Checks; CI runs this on every PR. Uses .venv when present.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python
"$PY" -m py_compile recsys/*.py scripts/*.py
"$PY" -m unittest discover -s tests -v
"$PY" -m recsys.validate docs/data
for f in docs/*.js; do node --check "$f"; done
"$PY" scripts/check_docs.py
