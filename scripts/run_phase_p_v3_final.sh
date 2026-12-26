#!/usr/bin/env bash
# Final part of the clean "blind_v3" campaign (2026-12 revision). Stream A: 7B repeat on the
# 200-frame stratified test subset (inference variance). Stream B: Gemma 3 and Llama 3.2-Vision
# on the same 200-frame subset. Stream C: the 7B with one known-good training exemplar
# per category (few-normal-shot, variant blind_v3_ref) on the same subset. 7B and 3B already cover all 612 test frames.
set -u
cd "$(dirname "$0")/../XAIR_Runtime"
PY=.venv/bin/python
export OLLAMA_NUM_CTX=${OLLAMA_NUM_CTX:-4096}
run() { $PY -u experiments/perception_cache.py --variants blind_v3 --variants-all-models "$@"; }
case "${1:-A}" in
  A) run --models qwen2.5vl:7b --tag phase_p_v3_rep --split test --limit 200 ;;
  B) run --models gemma3:12b --tag phase_p_v3 --split test --limit 200
     run --models llama3.2-vision:11b --tag phase_p_v3 --split test --limit 200 ;;
  C) $PY -u experiments/perception_cache.py --variants blind_v3_ref --variants-all-models \
       --models qwen2.5vl:7b --tag phase_p_v3_ref --split test --limit 200 ;;
esac
echo "[v3 final $1] finished $(date -Is)"
