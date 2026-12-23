#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

OUT=/outputs
mkdir -p "$OUT/logs"
if [[ -f /artifacts/runtime/lib/libittnotify.so.1 ]]; then
  export LD_PRELOAD=/artifacts/runtime/lib/libittnotify.so.1
fi

"$OUT/morpheus_musa_threshold_test" >"$OUT/logs/threshold_runtime.log" 2>&1
threshold_rc=$?
"$OUT/musa_full_regression" >"$OUT/logs/musa_full_regression.log" 2>&1
regression_rc=$?
tail -n 20 "$OUT/logs/threshold_runtime.log"
tail -n 20 "$OUT/logs/musa_full_regression.log"
echo "threshold_runtime_rc=$threshold_rc regression_rc=$regression_rc"
[[ "$threshold_rc" -eq 0 && "$regression_rc" -eq 0 ]]
