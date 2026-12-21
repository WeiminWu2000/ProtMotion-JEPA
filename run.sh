#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p raw/hub/checkpoints cache demo runs
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
if [[ -f /etc/pki/tls/certs/ca-bundle.crt ]]; then export SSL_CERT_FILE=${SSL_CERT_FILE:-/etc/pki/tls/certs/ca-bundle.crt}; fi
if [[ ! -x .data/bin/python ]]; then
  uv venv --python 3.11.13 .data
  uv pip install --python .data/bin/python -r data.txt
fi
if [[ ! -x .model/bin/python ]]; then
  uv venv --python 3.10 .model
  uv pip install --python .model/bin/python --extra-index-url https://download.pytorch.org/whl/cu118 --index-strategy unsafe-best-match -r model.txt
fi
case "${1:-full}" in
  smoke) export SMOKE=1 ;;
  full|revision|benchmark|advance|history|innovation|temporal|readout|regional|stacking|nested|bridge|modes|axes) export SMOKE=0 ;;
  *) echo 'usage: ./run.sh [smoke|full|revision|benchmark|advance|history|innovation|temporal|readout|regional|stacking|nested|bridge|modes|axes]' >&2; exit 2 ;;
esac
model=esm_if1_gvp4_t16_142M_UR50.pt
if [[ ! -f raw/model.pt ]]; then
  curl -fLsS --retry 3 "https://dl.fbaipublicfiles.com/fair-esm/models/$model" -o raw/model.part
  mv raw/model.part raw/model.pt
fi
[[ -e raw/hub/checkpoints/$model ]] || ln -s ../../model.pt "raw/hub/checkpoints/$model"
if [[ ! -s manifest.json || ! -s reference.npy ]] || ! .data/bin/python -c 'from common import *; m=read("manifest.json"); assert sha("reference.npy")==m["reference"] and all(sha("cache/"+k+".npy")==p["aligned"] for k,p in m["paths"].items())'; then
  .data/bin/python prepare.py
fi
if ! .data/bin/python -c 'from common import *; import os; m=read("manifest.json"); keys=m["split"]["train"][:1] if os.getenv("SMOKE")=="1" else m["paths"]; assert all(Path("cache/"+k+".npz").exists() for k in keys)'; then
  .model/bin/python -u extract.py
fi
graph_gpu=${CUDA_VISIBLE_DEVICES:-}
export CUDA_VISIBLE_DEVICES=''
.model/bin/python -u tests.py
[[ "$SMOKE" == 1 ]] && exit 0
if [[ "${1:-full}" == axes ]]; then
  .data/bin/python -u predictive_axes.py
  .data/bin/python -u axes_eval.py
  .data/bin/python verify_axes.py
  MPLBACKEND=Agg .data/bin/python plot_axes.py
  exit 0
fi
if [[ "${1:-full}" == modes ]]; then
  mkdir -p runs/bridge
  .data/bin/python -u bridge_cache.py
  .data/bin/python -u bridge_modes.py
  exit 0
fi
if [[ "${1:-full}" == bridge ]]; then
  mkdir -p bridge
  .data/bin/python -u bridge.py
  .data/bin/python -u bridge_paired.py
  exit 0
fi
if [[ "${1:-full}" == nested ]]; then
  mkdir -p nested runs/nested
  .model/bin/python -u stack_features.py
  .model/bin/python -u nested_components.py
  .data/bin/python -u nested_fit.py
  exit 0
fi
if [[ "${1:-full}" == stacking ]]; then
  mkdir -p stacking runs/stacking
  .model/bin/python -u stack_features.py
  if [[ ! -s stacking/evaluation.json ]]; then
    .data/bin/python -u stacking_fit.py
    .data/bin/python -u stacking_check.py
  fi
  .model/bin/python -u stacking_eval.py
  .data/bin/python verify_regional.py stacking
  .data/bin/python plot_history.py stacking
  exit 0
fi
if [[ "${1:-full}" == regional ]]; then
  mkdir -p regional runs/regional
  .model/bin/python -u regional.py
  .model/bin/python -u regional_stack.py
  .model/bin/python -u regional_joint.py
  .model/bin/python -u regional_eval.py
  .data/bin/python verify_regional.py
  .data/bin/python plot_history.py regional
  exit 0
fi
if [[ "${1:-full}" == readout ]]; then
  mkdir -p readout runs/readout
  .model/bin/python -u latent_readout.py
  .model/bin/python -u cross_readout.py
  .model/bin/python -u domain_readout.py
  .model/bin/python -u readout_blend.py
  .model/bin/python -u eval_readout.py
  .data/bin/python verify_readout.py
  .data/bin/python readout_audit.py
  .data/bin/python plot_history.py readout
  exit 0
fi
if [[ "${1:-full}" == temporal ]]; then
  mkdir -p temporal runs/temporal
  .model/bin/python -u temporal_pool.py
  .data/bin/python verify_temporal.py
  if [[ -s temporal/evaluation.json ]]; then
    .model/bin/python -u temporal_eval.py
    .data/bin/python verify_history.py temporal
  fi
  exit 0
fi
if [[ "${1:-full}" == innovation ]]; then
  mkdir -p innovation runs/innovation
  if [[ ! -s runs/history/predictions.npz || ! -s history/lock.json ]]; then
    CUDA_VISIBLE_DEVICES="$graph_gpu" ./run.sh history
  fi
  if [[ ! -s innovation/lock.json ]]; then
    .model/bin/python -u innovation.py
    .model/bin/python -u joint_target.py
  fi
  .model/bin/python -u audit_innovation.py
  .data/bin/python verify_history.py innovation
  .data/bin/python plot_history.py innovation
  exit 0
fi
if [[ "${1:-full}" == history ]]; then
  mkdir -p history runs/history
  if [[ ! -s runs/advance/predictions.npz || ! -s advance/lock.json ]]; then
    CUDA_VISIBLE_DEVICES="$graph_gpu" ./run.sh advance
  fi
  if [[ ! -s history/lock.json ]]; then
    .model/bin/python -u history_jepa.py
    .model/bin/python -u history_stack.py
  fi
  .model/bin/python -u audit_history.py
  .data/bin/python verify_history.py
  .data/bin/python plot_history.py
  exit 0
fi
if [[ "${1:-full}" == advance ]]; then
  mkdir -p advance runs/advance
  if [[ ! -s runs/bench/predictions.npz || ! -s benchmark/lock.json ]]; then
    CUDA_VISIBLE_DEVICES="$graph_gpu" ./run.sh benchmark
  fi
  if [[ ! -s advance/lock.json ]]; then
    .model/bin/python -u motion.py
    .model/bin/python -u adaptive.py
    .model/bin/python -u paired_motion.py
  fi
  .model/bin/python -u audit_motion.py
  .data/bin/python verify_motion.py
  exit 0
fi
if [[ "${1:-full}" == benchmark ]]; then
  mkdir -p benchmark runs/bench
  if [[ ! -s revision/locked.json || ! -s runs/revised_predictions.npz ]]; then
    ./run.sh revision
  fi
  if [[ ! -s benchmark/lock.json ]]; then
    [[ -s benchmark/ridge.json && -s runs/bench/ridge.pt ]] || .model/bin/python -u ridge.py
    [[ -s benchmark/temporal_future.json && -s runs/bench/temporal_future.pt ]] || .model/bin/python -u temporal_ridge.py
    .model/bin/python -u cv_bench.py
    .model/bin/python -u verify_bench.py control
    .model/bin/python -u train_bench.py transformer_plain
    CUDA_VISIBLE_DEVICES="$graph_gpu" .model/bin/python -u train_bench.py egnn_plain gvp_plain
  fi
  .model/bin/python -u benchmark_eval.py
  .model/bin/python -u verify_bench.py
  .data/bin/python plot_bench.py
  exit 0
fi
if [[ "${1:-full}" == revision ]]; then
  mkdir -p revision
  if [[ ! -s runs/locked.json || ! -s runs/predictions.npz ]]; then
    .model/bin/python -u fit.py
  fi
  .model/bin/python -u diagnose.py
  .model/bin/python -u revise.py
  .model/bin/python -u compare.py
  .model/bin/python -u verify_revision.py
  exit 0
fi
.model/bin/python -u fit.py
.data/bin/python report.py
if [[ -f .browser/lib/libasound.so.2 ]]; then
  export LD_LIBRARY_PATH="$PWD/.browser/lib:$HOME/.conda/envs/genome3/lib:${LD_LIBRARY_PATH:-}"
  export CHROME=${CHROME:-$HOME/.cache/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-linux64/chrome-headless-shell}
elif [[ -z "${CHROME:-}" ]]; then
  .data/bin/playwright install chromium
fi
.data/bin/python -u verify_demo.py
