#!/usr/bin/env bash
# Create an emulated 64-bit ARM Debian 12 environment and compile the libraries.
set -euo pipefail
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$BASE/.arm64-root"

QEMU_STATIC=""
for candidate in /usr/bin/qemu-aarch64-static /usr/libexec/qemu-binfmt/aarch64-binfmt-P; do
  if [ -x "$candidate" ]; then
    QEMU_STATIC="$candidate"
    break
  fi
done
if [ -z "$QEMU_STATIC" ]; then
  echo "Could not find a static 64-bit ARM Quick Emulator binary."
  echo "Install the qemu-user-static package and run this script again."
  exit 1
fi

if [ ! -f /proc/sys/fs/binfmt_misc/register ]; then
  sudo mount -t binfmt_misc binfmt_misc /proc/sys/fs/binfmt_misc
fi
if [ ! -f /proc/sys/fs/binfmt_misc/qemu-aarch64 ]; then
  if [ -f /usr/lib/binfmt.d/qemu-aarch64.conf ]; then
    ENTRY=$(sed "s|/usr/libexec/qemu-binfmt/aarch64-binfmt-P:OPF|${QEMU_STATIC}:F|" /usr/lib/binfmt.d/qemu-aarch64.conf)
    sudo sh -c 'printf "%s\n" "$1" > /proc/sys/fs/binfmt_misc/register' sh "$ENTRY"
  else
    echo "The 64-bit ARM binary format is not registered."
    echo "Register the static Quick Emulator for aarch64 and run this script again."
    exit 1
  fi
fi

if [ ! -x "$ROOT/bin/bash" ]; then
  sudo debootstrap --arch=arm64 --variant=minbase     --include=ca-certificates,build-essential,cmake,pkg-config,git,python3,python3-dev,python3-venv,python3-pip,libusb-1.0-0-dev,libturbojpeg0-dev,libjpeg-dev,libgl1,libglib2.0-0,libeigen3-dev,libudev-dev,file     bookworm "$ROOT" http://deb.debian.org/debian
fi
sudo cp "$QEMU_STATIC" "$ROOT/usr/bin/qemu-aarch64-static"

mkdir -p "$BASE/logs" "$BASE/wheels" "$BASE/patches"

"$BASE/arm.sh" bash -c '
set -euo pipefail
uname -m
cat /etc/os-release
apt-get update
apt-get install -y --no-install-recommends libopencv-dev
dpkg-query -W > /work/logs/aarch64-system-packages.txt
'
"$BASE/arm.sh" bash /work/install.sh /work aarch64 /usr/bin/python3
sudo chown -R "$(id -u):$(id -g)" "$BASE/logs" "$BASE/wheels" "$BASE/patches"
