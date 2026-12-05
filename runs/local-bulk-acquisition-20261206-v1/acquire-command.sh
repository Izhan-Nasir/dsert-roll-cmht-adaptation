#!/usr/bin/env bash
set -euo pipefail
r=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$r/../.."
umask 077
df -B1 "$HOME/dsert-build" /mnt/d
exec timeout --kill-after=10s 21590 /usr/bin/time -v \
  "$HOME/dsert-build/env/bin/python" -u "$r/run_bulk.py" --execute
