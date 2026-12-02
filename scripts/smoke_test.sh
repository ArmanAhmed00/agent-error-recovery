#!/usr/bin/env bash
# Friday smoke test (definition of done for week 1):
#   start the vLLM server with Qwen2.5-7B, play 20 games in normal and in forced-error
#   mode, validate both logs with validate_log, score them, print the summary table.
#
#   bash scripts/smoke_test.sh              # on Kaggle (2xT4), after the install cell
#   MOCK=1 bash scripts/smoke_test.sh       # CPU dry run with the scripted mock model
#
# Env: ALFWORLD_DATA (required), N_GAMES (default 20), TAG (default: date-time).
set -euo pipefail
cd "$(dirname "$0")/.."

: "${ALFWORLD_DATA:?set ALFWORLD_DATA to the alfworld-download folder}"
N_GAMES="${N_GAMES:-20}"
TAG="${TAG:-$(date +%Y%m%d-%H%M%S)}"
TASKS=data/tasks/eval_ood_40.json

if [ "${MOCK:-0}" = "1" ]; then
  MODEL_ARGS=(--mock)
  PREFIX="smoke_mock"
else
  python -m src.serve.server --model qwen2.5-7b
  # stop the server (and its worker processes) when the script ends
  trap 'kill -- -"$(cat server_logs/server.pid)" 2>/dev/null || true' EXIT
  MODEL_ARGS=(--model qwen2.5-7b)
  PREFIX="smoke_qwen25"
fi

LOGS=()
for SETTING in normal forced_error; do
  RUN_ID="${PREFIX}_${SETTING}_${TAG}"
  python -m src.harness.run "${MODEL_ARGS[@]}" --setting "$SETTING" --tasks "$TASKS" \
    --limit "$N_GAMES" --run-id "$RUN_ID"
  LOGS+=("logs/${RUN_ID}/steps.jsonl")
done

echo "== validate_log"
python -m src.schema "${LOGS[@]}"

echo "== scores"
python -m src.eval.score "${LOGS[@]}"
echo "smoke test passed: ${LOGS[*]}"
