#!/usr/bin/env bash
set -euo pipefail
R=/SharedData/youhf/omni_tts/vllm-omni
E=$(realpath "$(dirname "$0")")
cd "$R"; source .venv/bin/activate
cd /SharedData/youhf/omni_tts/wt/pr9105_rebase_retest; source .venv-pr9105/bin/activate
export CUDA_VISIBLE_DEVICES=2 PORT=8093 HF_HOME=/SharedData/youhf/cache/huggingface HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 NO_PROXY=localhost,127.0.0.1,::1 no_proxy=localhost,127.0.0.1,::1
export PYTHONPATH="$PWD:$R/local_tests/pr9105_rebase_retest/scripts:$R/local_tests/vibevoice_pr2" VIBEVOICE_MODEL=/SharedData/youhf/models/vibevoice_VibeVoice-1.5B-hf
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader -i 2 > "$E/perf.start.csv"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader > "$E/perf.start_apps.csv"
nvidia-smi pmon -i 2 -s u -d 5 -o T > "$E/perf.pmon" & monitor=$!
finish() { rc=$?; kill "$monitor" 2>/dev/null || true; wait "$monitor" || true; nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader -i 2 > "$E/perf.end.csv"; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader > "$E/perf.end_apps.csv"; echo "$rc" > "$E/perf_mem.exit"; }
trap finish EXIT
python -Bu "$E/perf_job.py" perf > "$E/perf.log" 2>&1
python -Bu "$E/perf_job.py" --gpu-index 2 --output "$E/memory.json" > "$E/memory.log" 2>&1
