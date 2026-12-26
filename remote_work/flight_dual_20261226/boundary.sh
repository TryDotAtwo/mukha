#!/bin/bash
set -euo pipefail
base=/workspace/flight_dual
cd "$base/project"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONFAULTHANDLER=1
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$base/project/remote_work/hige_order_20261106:$base/project"
cp "$base/incoming/binocular_full_boundary.py" simplified_flight/
test "$(cat "$base/worker.exit")" = 0
run() {
    CUDA_VISIBLE_DEVICES="$1" timeout -k 15s 850s python -u -m simplified_flight.binocular_full_boundary "$2" \
        --parents "$base/incoming" --evidence "$base/evidence/result" > "$base/evidence/$2-boundary.log" 2>&1
}
run 0 population & p=$!
run 1 yaw & y=$!
r=0
wait "$p" || r=$?
echo "$r" > "$base/evidence/population-boundary.exit"
s=0
wait "$y" || s=$?
echo "$s" > "$base/evidence/yaw-boundary.exit"
echo "$r $s"
