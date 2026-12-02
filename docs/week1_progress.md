# Week 1 progress: agent-error-recovery

*Status on 2 December 2026. Team: Arman, Yahya.*

**Question.** Which helps open LLM agents recover from their own mistakes most: a newer model
generation, test-time thinking, or LoRA fine-tuning on self-correction trajectories?
**Benchmark.** ALFWorld 0.4.2 (text version), step-level logs, cost per solved task.
**Week 1 goal.** The pipeline only: no experiment results yet.

## What is built

| Part | What it does |
|---|---|
| Step-log schema (`src/schema.py`) | one JSON line per agent step; strict validation (`validate_log`); games are appended whole, so a crash never leaves half a game |
| Prompt and parser (`src/prompt.py`) | one system prompt, a 12-turn history window, a tolerant `Thought:/Action:` parser; the same code builds training data and inference prompts |
| Task lists (`data/tasks/`) | 134 unseen games (`eval_out_of_distribution`) and a fixed 40-game subset, seed 42, all six task types; one forced-error step per game, drawn in 2–8 |
| Harness (`src/harness/`) | ALFWorld game wrapper, vLLM client (thinking tokens counted separately), agent loop with `normal` and `forced_error` settings (`go to nowhere 1` replaces the model's action once per game), timing script |
| Serving (`src/serve/`) | vLLM launcher (fp16 on 2xT4, or AWQ on one T4), LoRA merge + vLLM load check |
| M1 training (`src/train/`) | M1 data from ALFWorld's hand-coded expert on the 3553 train games (target: 10,000 windowed examples), loss masking on agent turns only, QLoRA config (r 16, 4-bit NF4, fp16 for the T4), timing run that projects the full training time |
| Evaluator (`src/eval/score.py`) | per-game and per-run metrics (success, error, format-error, self-correction, recovery, repetition, loops, tokens), 95% bootstrap CIs over games |
| Smoke test (`scripts/smoke_test.sh`) | serve Qwen2.5-7B, play 20 games in each setting, validate both logs, score them |
| Kaggle notebooks (`kaggle/`) | A: serving + smoke test + timing (GPU T4 x2); B: M1 data + training timing, full training switched off until the timing is known |

## What was verified, and how

**Run in this session (MacBook, Apple silicon, Python 3.13, no GPU):**
- `pytest`: **135 passed, 4 skipped**. The 4 skips need ALFWorld, which does not install on macOS arm64 (no `textworld` wheel). The first run
  had 5 failures: transformers 5.25 does not install `jinja2`, which the loss-masking tests
  need. The fix (commit `2ada907`) makes those tests skip when `jinja2` is missing; with it
  installed they pass.
- Evaluator on hand-made logs (`tests/fake_logs/`, 6 + 4 games, step limit 8): runs and prints
  every metric with its CI and the side-by-side table. For example: success 0.500
  [0.167, 0.833] (normal) and 0.750 [0.250, 1.000] (forced error). These are **fake games**
  for testing the evaluator, not model results.
- Kaggle notebook helpers (stage bookkeeping, logging, clone, data-card checks): run locally
  against a scratch folder. The GPU parts cannot run on a Mac.

**Checked earlier on an x86 machine with ALFWorld (from the README; not re-run in this
session):** ALFWorld command format (`move X to Y`, case-sensitive commands, `done` at step 50),
the 134 / 3553 game counts, a fix for TextWorld leaking a 32 MB planner copy per game (filled the
disk after about 1,000 games), and seeding of the expert so M1 data is reproducible.

**Not run yet (needs a Kaggle GPU).** Nothing has run on a T4 yet:

| Check | Status | Result |
|---|---|---|
| a) Smoke test: Qwen2.5-7B, 20 games normal + forced_error, both logs pass `validate_log`, scores | not run | |
| b) Timing: qwen2.5-7b; qwen3-8b thinking off / on (5 games each) | not run | |
| c) M1 data card: 3553 train games, 10,000 examples, six task types | not run | |
| d) Training timing: projected hours for the full QLoRA run | not run | |

## Open decisions
- **Full M1 training**: start it only once the timing run (d) is known. If the projection is
  over 8 h, choose between the `max_length` the timing script suggests and splitting the run
  across Kaggle sessions (training resumes from checkpoints; `outputs/` has to be saved as a
  dataset between sessions).
- **Serving setup**: fp16 with tensor parallelism over 2xT4 is the default. If that fails on the
  T4 or is too slow, the fallback is AWQ on one T4, which changes the weights.
- **Thinking budget**: Qwen3 thinking may use up to 4096 tokens per step. Whether thinking mode can
  run on all 134 games depends on the timing in (b).
- **Warm-up**: `warmup_steps: 0.03` (3 %) is not in the spec; keep it or set it to 0.
- **Scope**: Llama (7–8B) and BFCL multi-turn are part of the research question but not yet in
  the week-1 pipeline (`configs/models.yaml` lists Qwen2.5-7B, Qwen3-8B and M1).

## Next steps
1. Push the week-1 code to GitHub (Kaggle clones it from there).
2. Run notebooks A and B on Kaggle and fill in the table above with the real numbers.
3. Commit the M1 data card from notebook B.
4. Decide on the full M1 training run from the timing, then train, merge and check the merged
   model in vLLM.
5. Baseline runs on the 134 unseen games, normal and forced-error, for each model and thinking mode.
