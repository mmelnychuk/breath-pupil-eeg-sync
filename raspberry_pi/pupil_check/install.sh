#!/usr/bin/env bash
# Build the detector libraries and install them in an isolated Python environment.
set -euo pipefail
if [ "$#" -lt 3 ]; then
  echo "Usage: bash install.sh BASE ARCH PYTHON"
  echo "BASE is the pupil_check folder. ARCH is aarch64 or x86_64. PYTHON is the interpreter used to create the environment."
  exit 1
fi
BASE="$1"
ARCH="$2"
ENV="$BASE/.venv-$ARCH"
if [ ! -x "$ENV/bin/python" ]; then
  "$3" -m venv "$ENV"
fi
PY="$ENV/bin/python"
"$PY" -m pip install --disable-pip-version-check   'pip==25.3' 'setuptools==75.8.0' 'setuptools_scm==8.2.0' 'wheel==0.45.1'   'scikit-build==0.18.1' 'cmake==3.31.6' 'ninja==1.11.1.4' 'Cython==3.0.12'   'numpy==1.26.4' 'opencv-python==4.10.0.84' 'cysignals==1.11.4'   'msgpack==1.1.0' 'sortedcontainers==2.4.0' 'matplotlib==3.9.4'

mkdir -p "$BASE/wheels/$ARCH" "$BASE/.work-$ARCH" "$BASE/logs"
export PIP_DISABLE_PIP_VERSION_CHECK=1
if command -v nproc >/dev/null 2>&1; then
  export CMAKE_BUILD_PARALLEL_LEVEL="$(nproc)"
else
  export CMAKE_BUILD_PARALLEL_LEVEL=1
fi

for package in pupil-detectors pye3d-detector pyuvc; do
  echo "===== Building $package for $ARCH"
  rm -rf "$BASE/.work-$ARCH/$package"
  cp -a "$BASE/sources/$package" "$BASE/.work-$ARCH/$package"
  if [ "$package" = pupil-detectors ]; then export SETUPTOOLS_SCM_PRETEND_VERSION=2.0.2; fi
  if [ "$package" = pye3d-detector ]; then export SETUPTOOLS_SCM_PRETEND_VERSION=0.3.2; fi
  if [ "$package" = pyuvc ]; then unset SETUPTOOLS_SCM_PRETEND_VERSION || true; export FORCE_LOCAL_LIBUVC_BUILD=ON; fi
  if "$PY" -m pip wheel --no-build-isolation --no-deps --wheel-dir "$BASE/wheels/$ARCH" "$BASE/.work-$ARCH/$package" > "$BASE/logs/$ARCH-$package.log" 2>&1; then
    echo "Built $package"
  else
    echo "Failed to build $package"
    tail -60 "$BASE/logs/$ARCH-$package.log"
  fi
done

for wheel in "$BASE"/wheels/"$ARCH"/*.whl; do
  "$PY" -m pip install --no-deps --force-reinstall "$wheel"
done
"$PY" -m pip freeze > "$BASE/logs/$ARCH-python-packages.txt"
ls -l "$BASE/wheels/$ARCH"
