#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the dependency-free MUSA production slices with separate device and
# host compilation, followed by an MUSA link.  Outputs/logs stay under
# /outputs so the source worktree remains clean.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MCC=/usr/local/musa/bin/mcc
MUSA_HOME=${MUSA_HOME:-/usr/local/musa}
OUT=/outputs
LOGDIR="$OUT/logs"
mkdir -p "$OUT/cache" "$OUT/tmp" "$LOGDIR"
export USER=${USER:-gluon} LOGNAME=${LOGNAME:-gluon} PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$OUT/cache} TMPDIR=${TMPDIR:-$OUT/tmp}
if [[ -f /artifacts/runtime/lib/libittnotify.so.1 ]]; then
  export LD_PRELOAD=/artifacts/runtime/lib/libittnotify.so.1
fi

"$MCC" -mtgpu --musa-path="$MUSA_HOME" --offload-arch=mp_31 -std=c++17 -I"$ROOT/musa" \
  -c "$ROOT/musa/kernels.mu" -o "$OUT/musa_kernels.o" \
  >"$LOGDIR/musa_device_compile.log" 2>&1
"$MCC" -mtgpu --musa-path="$MUSA_HOME" --offload-arch=mp_31 -std=c++17 -I"$ROOT/musa" \
  -c "$ROOT/musa/backend.mu" -o "$OUT/musa_backend.o" \
  >>"$LOGDIR/musa_device_compile.log" 2>&1

/usr/bin/g++ -std=c++17 -I"$ROOT" -I"$MUSA_HOME/include" \
  -c "$ROOT/tests/musa_full_regression.cpp" -o "$OUT/musa_full_regression.o" \
  >"$LOGDIR/musa_host_compile.log" 2>&1

"$MCC" -mtgpu --musa-path="$MUSA_HOME" --offload-arch=mp_31 \
  "$OUT/musa_full_regression.o" "$OUT/musa_backend.o" "$OUT/musa_kernels.o" \
  -L"$MUSA_HOME/lib" -lmusart -o "$OUT/musa_full_regression" \
  >"$LOGDIR/musa_link.log" 2>&1

"$MCC" -mtgpu --musa-path="$MUSA_HOME" --offload-arch=mp_31 -std=c++17 \
  -I"$ROOT/python/morpheus/morpheus/_lib/include" \
  "$ROOT/python/morpheus/morpheus/_lib/src/utilities/musa_threshold.cu" \
  "$ROOT/python/morpheus/morpheus/_lib/tests/test_musa_threshold.cu" \
  -L"$MUSA_HOME/lib" -lmusart -o "$OUT/morpheus_musa_threshold_test" \
  >"$LOGDIR/threshold_compile.log" 2>&1

echo "device_compile_rc=0 host_compile_rc=0 link_rc=0 threshold_compile_rc=0"
