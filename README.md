# agent-error-recovery
Which helps open LLM agents recover from their own mistakes most: a newer model generation, test-time thinking, or LoRA fine-tuning on self-correction trajectories? Step-level evaluation of Qwen and Llama (7–8B) on ALFWorld and BFCL multi-turn, with cost per solved task.

## Layout
| Path | What |
|---|---|
| `configs/` | YAML configs (models, paths, seeds) |
| `data/tasks/` | fixed task lists (JSON) |
| `src/schema.py` | step-log schema + `validate_log` (shared) |
| `src/prompt.py` | agent prompt, `build_messages`, `parse_action` (shared) |
| `src/harness/`, `src/serve/` | agent loop, vLLM server (Yahya) |
| `src/train/`, `src/eval/` | fine-tuning, evaluator (Arman) |
| `tests/` | pytest, one file per module; runs on CPU |
| `logs/<run_id>/steps.jsonl` | run outputs; a run_id is only ever appended to |

## Local setup (CPU parts)
```bash
uv venv && source .venv/bin/activate
uv pip install "pydantic>=2.5" pyyaml pytest
pytest
```
Validate a log: `python -m src.schema logs/<run_id>/steps.jsonl`
