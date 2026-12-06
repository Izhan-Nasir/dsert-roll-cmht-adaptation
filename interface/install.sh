#!/usr/bin/env bash
set -euo pipefail
python3 -m venv "${DSERT_INTERFACE_ENV:-$HOME/.cache/dsert-interface-env}"
"${DSERT_INTERFACE_ENV:-$HOME/.cache/dsert-interface-env}/bin/python" -m pip install numpy==2.2.6
