#!/bin/bash
# Headless SLIM-init evaluation on EuRoC (exhaustive protocol of the paper: a trial every 10 frames,
# 10 keyframes per window), for the full method ("slim") and the point-only ablation ("point":
# VP residual and all line residuals disabled, i.e. the DRT-VIO-Init loosely-coupled baseline the
# code is built on). Results: /out/<mode>_<seq>.log and /out/result_<mode>/slim_init_<seq>.txt
set -u
ROOT=/workspace/slim-init
DATA=${DATA:-/datasets/EuRoC}
OUT=${OUT:-/out}
SEQS=${SEQS:-$(ls "$DATA" 2>/dev/null | tr '\n' ' ')}
MODES=${MODES:-slim point}
JOBS=${JOBS:-3}
ACC_CHECK=${ACC_CHECK:-1}   # 0 disables the driver's accelerometer-excitation window gating
mkdir -p "$OUT"
echo "[demo] sequences: $SEQS | modes: $MODES | jobs: $JOBS | acc_check: $ACC_CHECK | host load: $(cut -d' ' -f1-3 /proc/loadavg)"
run_one() {
  local mode=$1 seq=$2
  local cfg="$OUT/cfg_${mode}_${seq}.yaml"
  sed -e "s|^data_path:.*|data_path: \"$DATA/$seq/mav0/\"|" \
      -e "s|^output_path:.*|output_path: \"$OUT/result_${mode}\"|" \
      -e "s|^show_track:.*|show_track: 0|" -e "s|^acc_check_enable:.*|acc_check_enable: $ACC_CHECK|" "$ROOT/config/euroc.yaml" > "$cfg"
  if [ "$mode" = point ]; then
    sed -i -e "s|^vp_use_residual:.*|vp_use_residual: 0|" -e "s|^line_residual_weight:.*|line_residual_weight: 0|" \
           -e "s|^line_use_normal_residual:.*|line_use_normal_residual: 0|" -e "s|^line_use_epipolar_residual:.*|line_use_epipolar_residual: 0|" "$cfg"
  fi
  local t0=$(date +%s)
  GLOG_minloglevel=1 "$ROOT/build/run_euroc" "$cfg" "$seq" > "$OUT/${mode}_${seq}.log" 2>&1
  echo "[demo] $mode $seq exit=$? wall=$(( $(date +%s) - t0 ))s load=$(cut -d' ' -f1 /proc/loadavg)"
}
n=0
for seq in $SEQS; do
  [ -s "$DATA/$seq/mav0/state_groundtruth_estimate0/data.csv" ] || { echo "[demo] missing $DATA/$seq"; continue; }
  for mode in $MODES; do
    run_one "$mode" "$seq" &
    n=$((n+1)); if [ $((n % JOBS)) -eq 0 ]; then wait; fi
  done
done
wait
echo "[demo] host load after: $(cut -d' ' -f1-3 /proc/loadavg)"
python3 -I "$ROOT/docker/demo/summarize.py" "$OUT" $SEQS
