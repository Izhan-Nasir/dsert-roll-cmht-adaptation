#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec "${DSERT_INTERFACE_PYTHON:-$HOME/.cache/dsert-interface-env/bin/python}" server.py
