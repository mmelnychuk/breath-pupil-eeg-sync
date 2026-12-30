#!/usr/bin/env bash
# Run the same detection and camera import checks on native x86 and emulated ARM.
set -euo pipefail
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE"
mkdir -p logs results

if [ ! -f sample/research/eye0-first800-frames.npz ]; then
  .venv-x86_64/bin/python prepare_frames.py
fi

.venv-x86_64/bin/python check_camera_import.py | tee logs/x86_64-camera-import.log
.venv-x86_64/bin/python run_detection.py

./arm.sh /work/.venv-aarch64/bin/python /work/check_camera_import.py | tee logs/aarch64-camera-import.log
./arm.sh /work/.venv-aarch64/bin/python /work/run_detection.py
sudo chown "$(id -u):$(id -g)" results/aarch64.json

.venv-x86_64/bin/python compare_results.py | tee logs/comparison.log
