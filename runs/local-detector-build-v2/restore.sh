#!/usr/bin/env bash
set -euo pipefail
evidence=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$evidence/environment.sh"
restore_root="$RUN_ROOT/restore"
for target in "$LEGACY_ENV" "$CUDA_HOME" "$DETECTOR_SOURCE"; do
    restored="$restore_root/${target##*/}"
    live_inode=$(stat -c '%d:%i' "$target")
    restored_inode=$(stat -c '%d:%i' "$restored")
    [[ "$live_inode" != "$restored_inode" ]]
    mount --bind "$restored" "$target"
    [[ $(stat -c '%d:%i' "$target") == "$restored_inode" ]]
    printf 'Isolated restore mount: %s (%s) overlays live inode %s at %s\n' \
        "$restored" "$restored_inode" "$live_inode" "$target"
done
cd "$RUN_ROOT"
git -C "$DETECTOR_SOURCE" rev-parse HEAD
[[ $(git -C "$DETECTOR_SOURCE" rev-parse HEAD) == $(cat "$evidence/upstream-revision.txt") ]]
python -m pip freeze --all > "$evidence/restored-packages.txt"
cmp "$evidence/packages-after.txt" "$evidence/restored-packages.txt"
export RESTORE_MODE=1
bash "$evidence/verify-all.sh"
