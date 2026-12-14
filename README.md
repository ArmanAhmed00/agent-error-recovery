# agent-error-recovery
Which helps open LLM agents recover from their own mistakes most: a newer model generation, test-time thinking, or LoRA fine-tuning on self-correction trajectories? Step-level evaluation of Qwen and Llama (7–8B) on ALFWorld and BFCL multi-turn, with cost per solved task.

Week 1 = the pipeline. Modeling task 2 = correction data (M2/M3), thinking modes, the
experiment suite and the analysis (see "Experiments" below). Benchmark: ALFWorld 0.4.2, text version.

## Layout
| Path | What | Owner |
|---|---|---|
| `configs/base.yaml` | seed, step limit, prompt window, forced-error action/range, paths | shared |
| `configs/models.yaml` | base, fine-tuned and older-generation models + vLLM serving + sampling | Yahya |
| `configs/train_m1.yaml` | every QLoRA hyperparameter; `train_m2/m3.yaml` change only data + output | Arman |
| `configs/train_m*_qwen3.yaml` | the same three variants on Qwen3-8B (`masking: mode: inference`) | Arman |
| `configs/experiments.yaml` | conditions (model × thinking mode) and groups for the suite / comparisons | shared |
| `data/tasks/` | `eval_ood_134.json`, `eval_ood_40.json` (seed 42, forced step per game) | shared |
| `data/m1/data_card.*` | M1 data card (`train.jsonl` itself is regenerated, not committed) | Arman |
| `src/schema.py` | step-log schema, `validate_log`, `append_game` | shared |
| `src/prompt.py` | system prompt, `build_messages`, `parse_action` | shared |
| `src/tasks.py` | builds the task lists | shared |
| `src/harness/` | `env.py` (one ALFWorld game), `client.py` (vLLM / mock, thinking budget, think-after-error), `run.py` (agent loop), `timing.py` | Yahya |
| `src/serve/` | `server.py` (vLLM), `merge.py` (LoRA merge + vLLM check) | Yahya / Arman |
| `src/train/` | `build_m1.py`, `build_correction.py` (M2/M3), `masking.py`, `train.py`, `timing.py` | Arman |
| `src/eval/score.py` | per-game / per-run tables, bootstrap CIs | Arman |
| `src/eval/suite.py` | plays + scores a group of conditions (merge, serve, run, score, cleanup) | Arman |
| `src/eval/compare.py` | tables per setting, paired tests vs a reference, cost per solved task, error profile | Arman |
| `src/eval/dashboard.py` | self-contained HTML page that replays runs step by step, side by side | Arman |
| `scripts/smoke_test.sh` | Friday smoke test | shared |
| `scripts/kaggle_helpers.py` | stage / sh / restore helpers for notebooks C and D | |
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

## Experiments (after week 1)

Two more notebooks, built on `scripts/kaggle_helpers.py`. Both find inputs from earlier
sessions by their repo path, whatever the Kaggle output is called (*Add Input* → *Your Work*).

### Notebook C: data + training for one variant (`kaggle/notebook-c-train-variant/`, uses one T4)
Set `VARIANT` = `m1`, `m2`, `m3`, `m1_qwen3`, `m2_qwen3` or `m3_qwen3`, then *Save & Run All*.
- Data: reuses `data/<m1|m2|m3>/train.jsonl` from an attached output if there is one. Otherwise it is built:
  `python -m src.train.build_m1` (M1) or `python -m src.train.build_correction` (writes M2 and M3 together;
  attach a Notebook B output to reuse `data/m1/trajectories.jsonl` and skip the ~35 min expert replay).
- Training: `python -m src.train.train --config configs/train_<variant>.yaml`, which resumes from checkpoints
  if you attach this notebook's earlier output for the same variant. `TIMING_ONLY = True` runs the 200-step timing.
- The adapter is saved in the output as `agent-error-recovery/outputs/<variant>/final`. Order: M1, then M2 (its data run also
  builds M3's data), then M3. The Qwen3 variants after that, if there is time.

### Notebook D: evaluate a group (`kaggle/notebook-d-evaluate/`, 2×T4)
Set `GROUP` (from `configs/experiments.yaml`) and attach the Notebook C outputs of the fine-tuned variants in it:
| Group | Conditions | Question |
|---|---|---|
| `finetune` | Qwen2.5-7B (M0), M1, M2, M3 | does fine-tuning on corrections help, and does masking the error turns matter? |
| `thinking` | Qwen3-8B: off, budget 512, think only after an error, on (4096, 40 games) | when does thinking help recovery, at what token cost? |
| `finetune_qwen3` | the same on Qwen3-8B, plus M3 with thinking after an error / on | do the levers combine? |
| `generations` | Qwen1.5 / 2 / 2.5 / 3, Llama 2 / 3 / 3.1 | does recovery improve across generations, or only the error rate? |
| `levers` | one row per lever, same reference | the headline table |

`src.eval.suite` merges each adapter into `/tmp/merged/<variant>`, serves one model at a time, plays every condition
in the normal and forced-error settings (run ids `<condition>__<setting>__<task list>`), scores the runs, and deletes
weights that no later model needs. It stops starting runs after `MAX_HOURS`. Runs are resume-safe, so if you attach the
notebook's earlier output to a new run, it plays only the missing games. Then `src.eval.compare` writes
`compare_<group>/compare.md` (success, error, self-correction, recovery and repetition rates with CIs; Δ vs the reference
with a paired bootstrap CI and McNemar's p; tokens and model-seconds per solved game; natural errors by kind) and
`src.eval.dashboard` writes `replay_<group>.html`.

Locally (CPU), on logs you downloaded:
```bash
python -m src.eval.compare --group finetune --logs-dir path/to/results/logs
python -m src.eval.dashboard --group finetune --logs-dir path/to/results/logs --setting forced_error
python -m src.eval.suite --group thinking --dry-run        # what a notebook D run would do
```

### Budget (Kaggle: about 30 GPU h/week, 12 h/session)
Notebook A timing (one game at a time, 2×T4): Qwen2.5-7B 0.83 min/game, Qwen3-8B thinking off
1.09 min/game, thinking on 21.9 min/game (~780 thinking tokens per step, 24 tok/s). At one game at a time, one
condition (134 games × 2 settings) would take 3.7 h (Qwen2.5) or 4.9 h (Qwen3 off), and long thinking would be infeasible.
So the suite plays 8 games at once (`parallel: 8` in experiments.yaml) and lets vLLM batch them; long thinking stays on the
40-game subset. Set `LIMIT = 3` first for a quick end-to-end check of a new group, and read the min/game it reaches.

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
- **Correction data (M2/M3)**: one invalid command per expert trajectory: a non-existent
  receptacle or object id, taking an object from the wrong receptacle, `put` instead of
  `move`, or `examine X` before going to X (the base model's most common error in the
  week-1 smoke test). ALFWorld checks each one by replay ("Nothing happens."). The test command `go to nowhere 1` is
  never used. The next turn's thought gives a true reason ("That did not work; there is no
  cabinet 9 here. I go to the cabinet 2."). Windows must contain the error and end at the
  correction or later. M2 and M3 are the same 10,000 windows; M3 marks the error turn
  `"loss": false`. Same size, steps and hyperparameters as M1.
- **Qwen3 fine-tuning**: Qwen3's template renders the last assistant turn with an empty
  `<think></think>` when thinking is off, so examples are rendered as the exact inference
  prompt (`masking.mode: inference`, `enable_thinking: false`). For Qwen2.5 both modes are
  identical (tested).
- **Thinking modes**: `--thinking on|off|after_error` and `--thinking-budget N`. With a
  budget, an unfinished thought is closed after N tokens and the model answers in the
  same message (`continue_final_message`). `after_error` thinks only on the step after
  "Nothing happens." or a format error. Labels: `-think`, `-nothink`, `-think-after-error`, `-b<N>`.
- **Fine-tuned models are merged in the evaluation session** (into `/tmp`, CPU, about 16 GB
  RAM), not saved merged: 15 GB per model would not fit Kaggle's 20 GB output.

## Not yet run on a GPU
vLLM serving, timing, QLoRA training, merge and the real smoke test need Kaggle. The
vLLM wheel has T4 (sm_75) kernels and the CLI flags were checked against its source,
but nothing here has been run on a T4 yet. Everything added after week 1 (correction
data, M2/M3/Qwen3 training, thinking budget and after-error modes, suite, comparison,
dashboard, notebooks C and D) is untested too: run `pytest` first, then each notebook
with `LIMIT = 3` / `TIMING_ONLY = True` before a full run. The thinking budget relies on vLLM's
`continue_final_message`. The older-generation models (Qwen1.5/2, Llama) have not been
loaded in vLLM 0.34 on a T4.
Not covered by the code: BFCL multi-turn, correction data from the base model's own errors
with a teacher model, and the LLM judge for overthinking.
