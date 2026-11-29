#!/usr/bin/env bash
set -euo pipefail
R=/SharedData/youhf/omni_tts/vllm-omni
W=/SharedData/youhf/omni_tts/wt/pr9105_rebase_retest
E=$(realpath "$(dirname "$0")")
cd "$R"; source .venv/bin/activate
cd "$W"; source .venv-pr9105/bin/activate
export CUDA_VISIBLE_DEVICES=$1 PORT=$2 LOCALE=$3 ITEMS=$4
export HF_HOME=/SharedData/youhf/cache/huggingface HF_HUB_OFFLINE=1 SEED_TTS_SIM_EVAL=1 SEED_TTS_WER_EVAL=1 SEED_TTS_UTMOS_EVAL=0 SEED_TTS_SIM_DEVICE=cpu OMP_NUM_THREADS=2 VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH="$PWD:$R/local_tests/pr9105_rebase_retest/scripts" NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1
export VIBEVOICE_MODEL=/SharedData/youhf/models/vibevoice_VibeVoice-1.5B-hf
nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.used,utilization.gpu --format=csv,noheader -i "$1" > "$E/$3.start.csv"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader > "$E/$3.start_apps.csv"
nvidia-smi pmon -i "$1" -s u -d 10 -o T > "$E/$3.pmon" & monitor=$!
finish() { rc=$?; kill "$monitor" 2>/dev/null || true; wait "$monitor" || true; nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader -i "$1" > "$E/$3.end.csv"; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader > "$E/$3.end_apps.csv"; echo "$rc" > "$E/$3.exit"; }
trap 'finish "$@"' EXIT
python -Bu "$E/claimed_eval.py" --model "$VIBEVOICE_MODEL" --dataset "/SharedData/youhf/dataset/Seed-TTS-Eval/$3" --items "$4" --warmup 3 --max-tokens 2048 --seed 0 --output "$E/$3"
