# agent-error-recovery
Which helps open LLM agents recover from their own mistakes most: a newer model generation, test-time thinking, or LoRA fine-tuning on self-correction trajectories? Step-level evaluation of Qwen and Llama (7–8B) on ALFWorld and BFCL multi-turn, with cost per solved task.

Week 1 = the pipeline (no experiments yet). Benchmark: ALFWorld 0.4.2, text version.

## Layout
| Path | What | Owner |
|---|---|---|
| `configs/base.yaml` | seed, step limit, prompt window, forced-error action/range, paths | shared |
| `configs/models.yaml` | models + vLLM serving + sampling | Yahya |
| `configs/train_m1.yaml` | every QLoRA hyperparameter (M2/M3 reuse it unchanged) | Arman |
| `data/tasks/` | `eval_ood_134.json`, `eval_ood_40.json` (seed 42, forced step per game) | shared |
| `data/m1/data_card.*` | M1 data card (`train.jsonl` itself is regenerated, not committed) | Arman |
| `src/schema.py` | step-log schema, `validate_log`, `append_game` | shared |
| `src/prompt.py` | system prompt, `build_messages`, `parse_action` | shared |
| `src/tasks.py` | builds the task lists | shared |
| `src/harness/` | `env.py` (one ALFWorld game), `client.py` (vLLM / mock), `run.py` (agent loop), `timing.py` | Yahya |
| `src/serve/` | `server.py` (vLLM), `merge.py` (LoRA merge + vLLM check) | Yahya / Arman |
| `src/train/` | `build_m1.py`, `masking.py`, `train.py`, `timing.py` | Arman |
| `src/eval/score.py` | per-game / per-run tables, bootstrap CIs | Arman |
| `scripts/smoke_test.sh` | Friday smoke test | shared |
| `tests/` | pytest, one file per module, CPU only; `tests/fake_logs/` for the evaluator | |
| `logs/<run_id>/steps.jsonl` | run logs; append-only, one finished game at a time | |

## Local setup (CPU parts)
```bash
uv venv && source .venv/bin/activate          # skip if .venv already exists
uv pip install -r requirements.txt
pytest                                         # GPU never needed
```
Optional extras for more tests: `transformers` + `jinja2` (loss-masking tests download
the Qwen2.5 tokenizer, ~10 MB; transformers 5.x does not install jinja2 itself) and `alfworld` + `ALFWORLD_DATA` (real-game harness test). Tests that
need them are skipped otherwise.

ALFWorld needs x86_64 Linux: `textworld` has no aarch64 wheel and fails to build in
an Apple-silicon Linux VM. Use Kaggle (or any x86 machine):
```bash
pip install -r requirements-alfworld.txt
export ALFWORLD_DATA=$PWD/alfworld_data && alfworld-download     # ~2.3 GB
python -m src.harness.run --mock --setting normal --tasks data/tasks/eval_ood_40.json --run-id cpu_check --limit 1
```
The last command plays one real game on CPU with a scripted mock model.
`MOCK=1 bash scripts/smoke_test.sh` runs the whole smoke-test chain the same way.

## Kaggle
Use **two notebooks**: vLLM 0.34 pins `torch==2.14` and `transformers<5.23`, while
training uses Kaggle's torch and `transformers==5.25`. Settings: GPU T4 x2, Internet on.
If the repo is private, add a `GITHUB_TOKEN` secret and clone with it.

### Notebook A: serving, harness, smoke test (2xT4)
```python
!nvidia-smi
!git clone https://github.com/ArmanAhmed00/agent-error-recovery.git
%cd agent-error-recovery
!pip install -q -r requirements-serve.txt -r requirements-alfworld.txt -r requirements.txt
import os; os.environ["ALFWORLD_DATA"] = "/kaggle/working/alfworld_data"
!alfworld-download
```
```python
!bash scripts/smoke_test.sh                                    # definition of done
```
```python
# timing: tokens/s and minutes per game on 5 games
!python -m src.serve.server --model qwen2.5-7b
!python -m src.harness.timing --model qwen2.5-7b --games 5
!kill -- -$(cat server_logs/server.pid)
!python -m src.serve.server --model qwen3-8b
!python -m src.harness.timing --model qwen3-8b --thinking off --games 5
!python -m src.harness.timing --model qwen3-8b --thinking on --games 5
!kill -- -$(cat server_logs/server.pid)
```
Single T4 instead: add `--awq` to `src.serve.server` (AWQ checkpoints).

### Notebook B: M1 data, QLoRA training, merge (use ONE T4)
```python
!git clone https://github.com/ArmanAhmed00/agent-error-recovery.git
%cd agent-error-recovery
!pip install -q -r requirements-train.txt -r requirements-alfworld.txt -r requirements.txt
import os; os.environ["ALFWORLD_DATA"] = "/kaggle/working/alfworld_data"
!alfworld-download
!python -m src.train.build_m1 --workers 4          # ~35 min; data/m1/train.jsonl + data_card
```
```python
!CUDA_VISIBLE_DEVICES=0 python -m src.train.timing     # 200 steps, projected hours (+ max_length hint if > 8 h)
!CUDA_VISIBLE_DEVICES=0 python -m src.train.train      # resumes from the last checkpoint if rerun
!python -m src.serve.merge                            # fp16 merge -> outputs/m1-merged
```
Save `outputs/` as a Kaggle dataset between sessions: checkpoints only survive a 12 h
stop if they are persisted. Check the merged model in Notebook A with
`python -m src.serve.merge --out <path to m1-merged> --check-vllm` (tp=2, half).

## Decisions to know about
- **Prompt window**: the model sees the system prompt, the task and the last 11 turns;
  M1 examples are windows of up to 12 turns. The training prefix equals the inference
  prompt (tested in `tests/test_build_m1.py`).
- **Thinking** is part of the model label in logs (`qwen3-8b-think` / `qwen3-8b-nothink`),
  so the schema has no extra field. Sampling is greedy for every model and mode.
- **Format error**: nothing is sent to ALFWorld; the model sees "Invalid format…".
- **Forced error**: `go to nowhere 1` at the game's step (2–8, seed 42); the model's
  thought is kept, its action replaced; the harness checks ALFWorld rejects it.
- **ALFWorld facts checked on a live game**: placing is `move X to Y` (`put` fails),
  commands are case-sensitive, the env sets `done` on step 50, `extra.gamefile` is only
  set at `reset()`; the hand-coded expert sometimes issues `help` (dropped from M1 data).
- **Two ALFWorld traps fixed in our code**: (1) TextWorld loads a fresh 32 MB copy of
  the planner library for every game and never frees its disk space, which filled the
  disk after ~1,000 games; `src/harness/env.py` now loads it once per process (checked:
  identical games, one copy). (2) The hand-coded expert uses unseeded `random.choice`;
  `build_m1.py` seeds it per game, so M1 data is reproducible.
- **Training** uses the plain `transformers.Trainer` with our labels (TRL's SFTTrainer
  would rebuild them). `warmup_steps: 0.03` (3 %) is not in the spec; set 0 to disable.

## Not yet run on a GPU
vLLM serving, timing, QLoRA training, merge and the real smoke test need Kaggle. The
vLLM wheel has T4 (sm_75) kernels and the CLI flags were checked against its source,
but nothing here has been run on a T4 yet.
