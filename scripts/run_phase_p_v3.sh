#!/usr/bin/env bash
# Clean "blind_v3" campaign of the 2026-12 revision (no defect.absent path, UC2 shown paused).
# Order: test frames first (primary 7B, then 3B, Gemma 3, Llama 3.2-Vision), a 7B repeat on the
# test frames (inference variance), the 7B on the training frames, and the 32B on the test frames.
set -u
cd "$(dirname "$0")/../XAIR_Runtime"
PY=.venv/bin/python
# 4k context: prompt + image use ~1.7k tokens; a smaller KV cache lets the model stay resident
# on the shared GPU next to other tenants instead of being evicted and reloaded per call.
export OLLAMA_NUM_CTX=${OLLAMA_NUM_CTX:-4096}
run() { $PY -u experiments/perception_cache.py --variants blind_v3 --variants-all-models "$@"; }
run --models qwen2.5vl:7b --tag phase_p_v3 --split test
run --models qwen2.5vl:7b --tag phase_p_v3_rep --split test --limit 200
run --models qwen2.5vl:3b --tag phase_p_v3 --split test
run --models llama3.2-vision:11b --tag phase_p_v3 --split test
run --models gemma3:12b --tag phase_p_v3 --split test
run --models qwen2.5vl:7b --tag phase_p_v3 --split train
run --models qwen2.5vl:32b --tag phase_p_v3 --split test
echo "[v3] campaign finished $(date -Is)"
