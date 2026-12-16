#!/usr/bin/env bash
# Free test: does llama.cpp's DRY sampler (penalises repeating earlier token sequences) fix ft2's repetition?
# Same model, same seed/temperature; only the sampler changes. Chat suites D and G only.
export PATH="/usr/bin:/mingw64/bin:/bin:$PATH"
cd "/d/Games/TES - Skyrim - Anniversary Edition/LLM-Companion" || exit 1
LLAMA=/d/AI/llama.cpp/b13171/llama-server.exe
BASE_GGUF=/d/AI/models/Qwen3-4B-Q4_K_M.gguf
LORA2=finetune/runs/fahdon-v3-qwen3-4b/fahdon-lora.gguf
R=eval/suite/results/v2; N=ft2-dry
export PYTHONIOENCODING=utf-8
retry() { for i in 1 2 3 4 5; do "$@" && return 0; echo "  (attempt $i failed; retrying in 60 s)"; sleep 60; done; return 1; }
answer() {
    mkdir -p "$R/$N"
    "$LLAMA" -m "$BASE_GGUF" --lora "$LORA2" -ngl 99 -c 8192 -np 1 --jinja --port 8080 \
        --dry-multiplier 0.8 --dry-base 1.75 --dry-allowed-length 2 --dry-penalty-last-n 8192 \
        > "$R/$N/llama-server.log" 2>&1 &
    local server=$!
    for i in $(seq 1 120); do curl -sf http://127.0.0.1:8080/health >/dev/null && break
        kill -0 $server 2>/dev/null || { echo "llama-server died"; return 1; }; sleep 2; done
    python eval/suite/run_suite.py --name $N --suites D,G --no-judge | tail -3
    local rc=${PIPESTATUS[0]}; kill $server 2>/dev/null; wait $server 2>/dev/null; return $rc
}
echo "[1/3] answering with DRY"; retry answer
echo "[2/3] grading (Haiku)"; retry python eval/suite/run_suite.py --name $N --suites D,G --judge haiku > "$R/$N/grade.log" 2>&1; tail -25 "$R/$N/grade.log"
echo "[3/3] compare + blind A/B"
python eval/suite/run_suite.py --compare ft2 $N --suites D,G --judge haiku | tee "$R/compare_ft2_dry.txt"
retry python eval/suite/run_suite.py --pairwise ft2 $N --suites D,G | tee "$R/pairwise_ft2_dry.txt"
echo "DRY TEST DONE"
