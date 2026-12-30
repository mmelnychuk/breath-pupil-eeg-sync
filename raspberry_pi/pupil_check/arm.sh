#!/usr/bin/env bash
# Run a command inside the emulated 64-bit ARM Debian 12 environment.
set -euo pipefail
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$BASE/.arm64-root"
sudo mkdir -p "$ROOT/work"
if ! mountpoint -q "$ROOT/proc"; then sudo mount -t proc proc "$ROOT/proc"; fi
if ! mountpoint -q "$ROOT/dev"; then sudo mount --bind /dev "$ROOT/dev"; fi
if ! mountpoint -q "$ROOT/work"; then sudo mount --bind "$BASE" "$ROOT/work"; fi
exec sudo chroot "$ROOT" /usr/bin/env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root LANG=C.UTF-8 DEBIAN_FRONTEND=noninteractive /bin/bash -c 'cd /work && exec "$@"' bash "$@"
