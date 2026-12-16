#!/usr/bin/env bash
# Phase D: evaluate a trained Fahdon adapter against the base model, same suite, same judge.
#   bash finetune/run_phase_d.sh [run_dir] [eval_name]
# 1. convert the LoRA adapter to GGUF (llama.cpp's convert_lora_to_gguf.py, same build as llama-server)
# 2. start llama-server: base Qwen3-4B Q4_K_M + --lora (identical flags to the baseline run)
# 3. answer every eval item (resumable), grade with rules + the Haiku judge
# 4. compare with the base model (re-graded by the same Haiku judge)
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${1:-finetune/runs/fahdon-v2-qwen3-4b}
NAME=${2:-fahdon-v2}
PY_TRAIN=/d/AI/venvs/fahdon-train/Scripts/python.exe
LLAMA=/d/AI/llama.cpp/b13171/llama-server.exe
BASE_GGUF=/d/AI/models/Qwen3-4B-Q4_K_M.gguf
BASE_HF=/d/AI/hf-cache/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c
export PYTHONIOENCODING=utf-8

echo "[1/4] converting $RUN/adapter"
test -f "$RUN/adapter/adapter_model.safetensors" || { echo "no adapter in $RUN/adapter"; exit 1; }
if [ -f "$RUN/fahdon-lora.gguf" ] && [ "$RUN/fahdon-lora.gguf" -nt "$RUN/adapter/adapter_model.safetensors" ]; then
    echo "  already converted, skipping"
else
"$PY_TRAIN" /d/AI/llama.cpp-src/convert_lora_to_gguf.py "$RUN/adapter" --base "$BASE_HF" --outtype f16 \
    --outfile "$RUN/fahdon-lora.gguf" 2>&1 | tail -1
fi

echo "[2/4] starting llama-server with the adapter"
"$LLAMA" -m "$BASE_GGUF" --lora "$RUN/fahdon-lora.gguf" -ngl 99 -c 8192 -np 1 --jinja --port 8080 \
    > "$RUN/llama-server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for i in $(seq 1 120); do
    curl -sf http://127.0.0.1:8080/health >/dev/null && break
    kill -0 $SERVER 2>/dev/null || { echo "llama-server died:"; tail -5 "$RUN/llama-server.log"; exit 1; }
    sleep 2
done
curl -sf http://127.0.0.1:8080/health >/dev/null || { echo "llama-server not ready"; exit 1; }
grep -iE "lora" "$RUN/llama-server.log" | head -3 || true

echo "[3/4] eval suite: answers (local) + grades (rules + Haiku judge)"
python eval/suite/run_suite.py --name "$NAME" --judge haiku

echo "[4/4] comparison with the base model (same Haiku judge)"
python eval/suite/run_suite.py --compare qwen3-4b-base "$NAME" --judge haiku | tee "eval/suite/results/$NAME/compare_haiku.txt"
echo "PHASE D DONE"
