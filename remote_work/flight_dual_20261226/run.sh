#!/usr/bin/env bash
set -euo pipefail
base=/workspace/flight_dual
finish() {
    status=$?
    if test -d "$base/evidence/result"; then
        (cd "$base/evidence" && find result -type f -print0 | sort -z | xargs -0 -r sha256sum) > "$base/evidence/SHA256SUMS"
    fi
    echo "$status" > "$base/worker.exit"
}
trap finish EXIT
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONFAULTHANDLER=1
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
cd "$base/incoming"
echo phase=bundle_verify
sha256sum --strict -c SHA256SUMS
mkdir -p "$base/project" "$base/evidence/result"
tar -xf flight_tm_vast_inputs_20261202.tar.gz -C "$base/project"
tar -xf flight_tm_vast_source_20261202.tar.gz -C "$base/project"
cp binocular_neck_yaw_capture.py binocular_neck_yaw_native.py binocular_population_contrast.py binocular_pitch_excursion_capture.py binocular_pitch_excursion_native.py binocular_reafference_check.py \
    right_pitch_pulse_check.py right_pitch_train_check.py binocular_native_on.py binocular_native_replay.py \
    binocular_native_graded.py binocular_off_population.py resident_ort_pilot.py vs_native_off_replay.py \
    "$base/project/simplified_flight/"
cp best_combined_cvt3.xml flymimic_manifest.json "$base/project/inputs/"
python -m zipfile -e stl.zip "$base/project/inputs/meshes"
cd "$base/project"
export PYTHONPATH="$base/project/remote_work/hige_order_20261106:$base/project"
echo phase=dependencies
timeout --kill-after=10s 220s python -m pip install --disable-pip-version-check -q \
    'numpy==2.1.3' 'scipy==1.17.1' 'pyarrow==26.0.1' 'mujoco==3.14.0'
nvidia-smi --query-gpu=index,uuid,name,compute_cap,memory.total,driver_version --format=csv
test "$(nvidia-smi --query-gpu=name --format=csv,noheader | grep -c 'NVIDIA GeForce RTX 3060')" = 2
free -m; df -h /workspace; nvcc --version
python -c 'import sys,torch,numpy,scipy,pyarrow,mujoco;print(sys.version,torch.__version__,torch.version.cuda,numpy.__version__,scipy.__version__,pyarrow.__version__,mujoco.__version__);assert torch.cuda.device_count()==2'
population() {
export CUDA_VISIBLE_DEVICES=0
echo "population $(date -u)"
timeout --kill-after=15s 1100s python -u -m simplified_flight.binocular_population_contrast \
    --graph-dir inputs/graph --pairs inputs/pairs.npz --library-dir inputs/libraries \
    --boundary-dir inputs/boundary --receptor-table inputs/receptor_path_status.csv \
    --l1-edges inputs/l1_direct_edges.csv --l2-edges inputs/l2_direct_edges.csv \
    --projector-reference "$base/incoming/result.json" --parents "$base/incoming" \
    --capture "$base/incoming/capture.json" --frames "$base/incoming/frames.npz" \
    --off-paths "$base/incoming/off_paths.json" --cuda-toolkit-bin /usr/local/cuda/bin \
    --output "$base/evidence/result/population"
}
yaw() {
export CUDA_VISIBLE_DEVICES=1
echo "yaw $(date -u)"
optics="$base/evidence/result/optics"
if ! test -f "$optics/result.json"; then
echo phase=stock_cabin_frames
timeout --kill-after=10s 190s python -u -m simplified_flight.binocular_neck_yaw_capture \
    --body inputs/best_combined_cvt3.xml --assets inputs/flymimic_manifest.json \
    --body-ids inputs/graph/body_ids.npy --receptor-table inputs/receptor_path_status.csv \
    --projector-reference "$base/incoming/result.json" --output "$optics"
fi
timeout --kill-after=15s 780s python -u -m simplified_flight.binocular_neck_yaw_native \
    --graph-dir inputs/graph --pairs inputs/pairs.npz --library-dir inputs/libraries \
    --boundary-dir inputs/boundary --receptor-table inputs/receptor_path_status.csv \
    --l1-edges inputs/l1_direct_edges.csv --l2-edges inputs/l2_direct_edges.csv \
    --projector-reference "$base/incoming/result.json" --parents "$base/incoming" \
    --capture "$optics/result.json" --frames "$optics/frames.npz" \
    --off-paths "$base/incoming/off_paths.json" --cuda-toolkit-bin /usr/local/cuda/bin \
    --output "$base/evidence/result/yaw"
}
case "${1:-both}" in
    both) branches=(population yaw) ;;
    population|yaw) branches=("$1") ;;
    *) exit 2 ;;
esac
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv -l 2 >> "$base/evidence/samples.csv" &
monitor=$!
pids=()
for br in "${branches[@]}"; do
    (set -e; "$br") > "$base/evidence/$br.log" 2>&1 &
    pids+=("$!")
done
ret=0
for i in "${!branches[@]}"; do
    rc=0
    wait "${pids[$i]}" || rc=$?
    echo "$rc" > "$base/evidence/${branches[$i]}.exit"
    echo "finished ${branches[$i]} exit=$rc $(date -u)"
    if ((rc)); then ret=$rc; fi
done
kill "$monitor" 2>/dev/null || true
exit "$ret"
