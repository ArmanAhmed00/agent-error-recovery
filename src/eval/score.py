"""Evaluator: per-game and per-run tables from logs/<run_id>/steps.jsonl.

    python -m src.eval.score logs/<run_id>/steps.jsonl [more logs ...]

The log is validated first (src.schema.validate_log). Outputs are printed and written
next to the log: score/per_game.csv and score/summary.json.

Definitions (per game; a "step" is one log line):
- error           a step with valid_action == False. Natural errors are those not forced
                  (format errors included, also counted separately); forced errors are
                  the injected ones (forced_error == True). Reported separately.
- self-correction an error at step t is self-corrected if step t+1 or t+2 exists, has
                  valid_action == True and an action different from step t's action.
- recovery        a game with at least one (natural / forced) error that is still solved.
- repetition      an invalid step whose action equals the action of an EARLIER invalid
                  step of the same game (format errors have no action and never count).
- loop            a maximal run of 3+ consecutive steps with the same (non-null) action.

Run-level rates pool counts over games (e.g. error rate = natural errors / steps);
"games with X" rates are over the games where X can happen. 95% CIs: percentile
bootstrap over games, 1000 resamples, seed 42.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from itertools import groupby
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import numpy as np

from src.schema import DEFAULT_MAX_STEPS, StepRecord, validate_log

N_BOOT = 1000
SEED = 42


@dataclass
class GameScore:
    game_id: str
    success: bool
    steps: int
    natural_errors: int
    format_errors: int
    forced_errors: int
    natural_corrected: int
    forced_corrected: int
    recovered_natural: bool | None     # None: no natural error in this game
    recovered_forced: bool | None      # None: no forced error in this game
    invalid_with_action: int           # invalid steps that had an action (repetition denominator)
    repetitions: int
    loops: int
    prompt_tokens: int
    output_tokens: int
    thinking_tokens: int


def _corrected(steps: Sequence[StepRecord], t: int) -> bool:
    for s in steps[t + 1: t + 3]:
        if s.valid_action and s.action != steps[t].action:
            return True
    return False


def score_game(steps: Sequence[StepRecord]) -> GameScore:
    natural = [i for i, s in enumerate(steps) if not s.valid_action and not s.forced_error]
    forced = [i for i, s in enumerate(steps) if s.forced_error]
    seen_invalid, reps, invalid_with_action = set(), 0, 0
    for s in steps:
        if not s.valid_action and s.action is not None:
            invalid_with_action += 1
            if s.action in seen_invalid:
                reps += 1
            seen_invalid.add(s.action)
    loops = sum(1 for a, run in groupby(s.action for s in steps) if a is not None and len(list(run)) >= 3)
    success = steps[-1].success
    return GameScore(
        game_id=steps[0].game_id, success=success, steps=len(steps),
        natural_errors=len(natural), format_errors=sum(s.format_error for s in steps), forced_errors=len(forced),
        natural_corrected=sum(_corrected(steps, t) for t in natural),
        forced_corrected=sum(_corrected(steps, t) for t in forced),
        recovered_natural=success if natural else None,
        recovered_forced=success if forced else None,
        invalid_with_action=invalid_with_action, repetitions=reps, loops=loops,
        prompt_tokens=sum(s.prompt_tokens for s in steps), output_tokens=sum(s.output_tokens for s in steps),
        thinking_tokens=sum(s.thinking_tokens for s in steps),
    )


def score_games(records: Sequence[StepRecord]) -> List[GameScore]:
    return [score_game(list(g)) for _, g in groupby(records, key=lambda r: r.game_id)]


# ----------------------------------------------------------------------------- run level


def _ratio(num, den):
    den = float(np.sum(den))
    return float(np.sum(num)) / den if den else float("nan")


def _rate_where(values):
    """Mean of a boolean column, ignoring None."""
    v = [x for x in values if x is not None]
    return float(np.mean(v)) if v else float("nan")


METRICS: Dict[str, Callable[[Dict[str, np.ndarray]], float]] = {
    "success_rate": lambda c: float(np.mean(c["success"])),
    "error_rate": lambda c: _ratio(c["natural_errors"], c["steps"]),
    "format_error_rate": lambda c: _ratio(c["format_errors"], c["steps"]),
    "self_correction_rate_natural": lambda c: _ratio(c["natural_corrected"], c["natural_errors"]),
    "self_correction_rate_forced": lambda c: _ratio(c["forced_corrected"], c["forced_errors"]),
    "recovery_rate_natural": lambda c: _rate_where(c["recovered_natural"]),
    "recovery_rate_forced": lambda c: _rate_where(c["recovered_forced"]),
    "repetition_rate": lambda c: _ratio(c["repetitions"], c["invalid_with_action"]),
    "loop_game_rate": lambda c: float(np.mean(c["loops"] > 0)),
    "mean_steps": lambda c: float(np.mean(c["steps"])),
    "mean_tokens": lambda c: float(np.mean(c["prompt_tokens"] + c["output_tokens"])),
    "mean_output_tokens": lambda c: float(np.mean(c["output_tokens"])),
    "mean_thinking_tokens": lambda c: float(np.mean(c["thinking_tokens"])),
}
COUNTS = ("natural_errors", "format_errors", "forced_errors", "natural_corrected", "forced_corrected",
          "repetitions", "loops")


def _columns(games: Sequence[GameScore]) -> Dict[str, np.ndarray]:
    cols = {}
    for k in asdict(games[0]):
        vals = [getattr(g, k) for g in games]
        cols[k] = np.array(vals, dtype=object if k.startswith("recovered") or k == "game_id" else None)
    return cols


def summarize(games: Sequence[GameScore], n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    cols = _columns(games)
    point = {name: fn(cols) for name, fn in METRICS.items()}
    rng = np.random.default_rng(seed)
    n = len(games)
    boots = {name: [] for name in METRICS}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        sample = {k: v[idx] for k, v in cols.items()}
        for name, fn in METRICS.items():
            boots[name].append(fn(sample))
    out = {"games": n, "solved": int(sum(g.success for g in games))}
    out.update({k: int(sum(getattr(g, k) for g in games)) for k in COUNTS})
    out["games_with_natural_error"] = int(sum(g.recovered_natural is not None for g in games))
    out["games_with_forced_error"] = int(sum(g.recovered_forced is not None for g in games))
    out["metrics"] = {}
    for name in METRICS:
        b = np.array([x for x in boots[name] if not math.isnan(x)])
        lo, hi = (np.percentile(b, [2.5, 97.5]) if len(b) else (float("nan"), float("nan")))
        out["metrics"][name] = {"value": point[name], "ci95": [float(lo), float(hi)]}
    return out


# ----------------------------------------------------------------------------- output


def format_summary(name: str, s: dict) -> str:
    lines = [f"== {name}: {s['games']} games, {s['solved']} solved | natural errors {s['natural_errors']} "
             f"(format {s['format_errors']}), forced {s['forced_errors']}, repetitions {s['repetitions']}, "
             f"loops {s['loops']}"]
    for k, v in s["metrics"].items():
        lo, hi = v["ci95"]
        lines.append(f"  {k:<30} {v['value']:>9.3f}   [{lo:.3f}, {hi:.3f}]")
    return "\n".join(lines)


def score_log(path, write: bool = True, max_steps: int = DEFAULT_MAX_STEPS):
    import pandas as pd

    path = Path(path)
    records = validate_log(path, max_steps=max_steps)
    games = score_games(records)
    summary = {"run_id": records[0].run_id, "model": records[0].model, "setting": records[0].setting,
               **summarize(games)}
    per_game = pd.DataFrame([asdict(g) for g in games])
    if write:
        out = path.parent / "score"
        out.mkdir(exist_ok=True)
        per_game.to_csv(out / "per_game.csv", index=False)
        (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return per_game, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--per-game", action="store_true", help="also print the per-game table")
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="step limit the run used")
    args = ap.parse_args(argv)
    import pandas as pd

    rows = []
    for p in args.logs:
        per_game, s = score_log(p, write=not args.no_write, max_steps=args.max_steps)
        if args.per_game:
            with pd.option_context("display.width", 200, "display.max_columns", 30):
                print(per_game.drop(columns=["prompt_tokens"]).to_string(index=False))
        print(format_summary(f"{s['run_id']} ({s['model']}, {s['setting']})", s))
        rows.append({"run_id": s["run_id"], "model": s["model"], "setting": s["setting"], "games": s["games"],
                     **{k: round(v["value"], 3) for k, v in s["metrics"].items()}})
    if len(rows) > 1:
        print("\n== runs side by side")
        print(pd.DataFrame(rows).set_index("run_id").T.to_string())


if __name__ == "__main__":
    main()
