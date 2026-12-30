#!/usr/bin/env bash
# Download the exact source revisions and public sample files used for this check.
set -euo pipefail
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE"
mkdir -p sources sample/research

fetch_source() {
  local name="$1" commit="$2"
  if [ ! -d "sources/$name/.git" ]; then
    git clone "https://github.com/pupil-labs/$name.git" "sources/$name"
  fi
  git -C "sources/$name" checkout --detach "$commit"
  git -C "sources/$name" submodule update --init --recursive
}

fetch_source pupil-detectors cd297a0bca5a8dd7ca306f7dee1c50dcc667f1b8
fetch_source pye3d-detector eb50e384ce131e2a27e0de058c25fa16254c63ed
fetch_source pyuvc 7a018b3acd9e7ae1eeba25fd88a5e6df2da9a532

download_if_missing() {
  local destination="$1" url="$2"
  if [ ! -f "$destination" ]; then
    curl -fsSL -o "$destination" "$url"
  fi
}

RESEARCH="https://raw.githubusercontent.com/pupil-labs/petersch_dierkes_brm_2021_data_materials/$(cat sample/research-commit.txt)"
download_if_missing sample/research/eye0_timestamps.npy "$RESEARCH/data/subject_01-B1/001/eye0_timestamps.npy"
download_if_missing sample/research/camera_properties.p "$RESEARCH/data/subject_01-B1/001/camera_properties.p"
download_if_missing sample/research/readme.txt "$RESEARCH/readme.txt"

# Use the committed 800-frame clip when it is present. Download the full
# recording and cut the clip only when that committed file is missing.
if [ ! -f sample/research/eye0-first800.mkv ]; then
  curl -fsSL -o sample/research/original-eye0.mp4 "$RESEARCH/data/subject_01-B1/001/eye0.mp4"
  ffmpeg -y -v error -i sample/research/original-eye0.mp4 -map 0:v:0 -frames:v 800 -c:v copy -an sample/research/eye0-first800.mkv
fi

RECOVERY="https://raw.githubusercontent.com/pupil-labs/pl-recover-recording/$(cat sample/recovery-commit.txt)"
download_if_missing sample/pi-eye-ref.mp4 "$RECOVERY/src/pupil_labs/recover_recording/reference-videos/pi-eye-ref.mp4"
download_if_missing sample/pl-recover-recording-LICENSE "$RECOVERY/LICENSE"

# Check the committed clip, timestamps and readable calibration against the recorded hashes.
# Other listed files are checked only when the scripts have downloaded or generated them.
if command -v sha256sum >/dev/null 2>&1; then
  (
    cd sample
    while read -r hash path; do
      if [ -f "$path" ]; then
        printf '%s  %s\n' "$hash" "$path" | sha256sum -c -
      fi
    done < SHA256SUMS
  )
fi

# Regenerate the shared decoded frames and readable camera calibration.
if [ -x .venv-x86_64/bin/python ]; then
  .venv-x86_64/bin/python prepare_frames.py
else
  echo "Run prepare_frames.py with the x86 Python environment after installing the libraries."
fi
