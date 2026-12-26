#!/bin/bash
set -euo pipefail
base=/workspace/flight_dual
cd "$base/project"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONFAULTHANDLER=1
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$base/project/remote_work/hige_order_20261106:$base/project"
cp "$base/check/binocular_full_boundary.py" simplified_flight/
run() {
  CUDA_VISIBLE_DEVICES="$1" timeout -k 5s 145s python -u "$base/check/point_control.py" "$2" \
    > "$base/check/$2.json" 2>"$base/check/$2.log"
}
run 0 population & a=$!
run 1 yaw & b=$!
p=0; q=0
wait "$a" || p=$?
wait "$b" || q=$?
echo "$p $q" > "$base/check/exit"
