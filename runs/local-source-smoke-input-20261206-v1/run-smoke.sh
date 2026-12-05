#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here/../local-detector-build-v2/environment.sh"
umask 077
exec "$LEGACY_ENV/bin/python" "$here/smoke.py" "$@"
