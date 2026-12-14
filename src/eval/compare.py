"""Compare conditions: one table per setting, paired tests against a reference, cost, error profile.

    python -m src.eval.compare --group finetune            # conditions + reference from experiments.yaml
    python -m src.eval.compare --group levers --out results/levers
    python -m src.eval.compare --runs logs/a/steps.jsonl logs/b/steps.jsonl --reference a

For every condition and setting found in logs/ (run id <condition>__<setting>__<task list>):

- the metrics of src.eval.score with 95% bootstrap CIs (success, error rate, format
  errors, self-correction natural / forced, recovery natural / forced, repetition, loops);
- cost: tokens (prompt + output) and model seconds per SOLVED game, output and thinking
  tokens per step;
- paired with the reference on the games both runs played: the difference in success
  rate and in forced recovery with a paired bootstrap 95% CI, and McNemar's exact test
  on success (b = only the condition solved, c = only the reference solved);
- an error profile: natural errors per step by kind (format error, or the verb of the
  invalid command), to see which lever removes which errors.

Writes <out>/compare.md, compare.csv and compare.json (default out: results/compare_<group>).
A condition whose task list differs from the reference's (e.g. the 40-game subset) is
paired on the common games only; the table shows how many.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

from src.eval.score import METRICS, GameScore, _columns, score_games, summarize
from src.schema import DEFAULT_MAX_STEPS, StepRecord, validate_log
from src.tasks import REPO_ROOT

N_BOOT = 2000
SEED = 42
TABLE_METRICS = ("success_rate", "error_rate", "format_error_rate", "self_correction_rate_natural",
                 "self_correction_rate_forced", "recovery_rate_natural", "recovery_rate_forced",
                 "repetition_rate", "loop_game_rate", "mean_steps")
PAIRED_METRICS = ("success_rate", "recovery_rate_forced", "self_correction_rate_forced", "error_rate")


# ----------------------------------------------------------------------------- statistics


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pair counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap(a: Sequence[GameScore], r: Sequence[GameScore], fn: Callable[[Dict[str, np.ndarray]], float],
                     n_boot: int = N_BOOT, seed: int = SEED) -> Tuple[float, List[float]]:
    """Difference fn(a) - fn(r) on paired games (same order), with a percentile CI from
    resampling the games jointly."""
    ca, cr = _columns(a), _columns(r)
    point = fn(ca) - fn(cr)
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d = fn({k: v[idx] for k, v in ca.items()}) - fn({k: v[idx] for k, v in cr.items()})
        if not math.isnan(d):
            diffs.append(d)
    ci = [float(x) for x in np.percentile(diffs, [2.5, 97.5])] if diffs else [float("nan")] * 2
    return float(point), ci


def paired(a: List[GameScore], r: List[GameScore]) -> dict:
    ra = {g.game_id: g for g in a}
    rr = {g.game_id: g for g in r}
    common = sorted(set(ra) & set(rr))
    if not common:
        return {"common_games": 0}
    pa, pr = [ra[g] for g in common], [rr[g] for g in common]
    b = sum(x.success and not y.success for x, y in zip(pa, pr))
    c = sum(y.success and not x.success for x, y in zip(pa, pr))
    out = {"common_games": len(common), "only_this_solved": b, "only_reference_solved": c,
           "mcnemar_p": mcnemar_exact(b, c)}
    for name in PAIRED_METRICS:
        point, ci = paired_bootstrap(pa, pr, METRICS[name])
        out[f"diff_{name}"] = {"value": point, "ci95": ci}
    return out


# ----------------------------------------------------------------------------- per run


def error_profile(records: Sequence[StepRecord]) -> Dict[str, float]:
    """Natural errors per 100 steps by kind: 'format' or the invalid command's verb."""
    kinds = Counter()
    for r in records:
        if r.valid_action or r.forced_error:
            continue
        if r.format_error:
            kinds["format"] += 1
        else:
            words = (r.action or "").split()
            verb = "go to" if words[:2] == ["go", "to"] else (words[0] if words else "?")
            kinds[verb] += 1
    n = len(records)
    return {k: round(100 * v / n, 2) for k, v in kinds.most_common()}


def cost(records: Sequence[StepRecord], games: Sequence[GameScore]) -> dict:
    solved = sum(g.success for g in games)
    tokens = sum(r.prompt_tokens + r.output_tokens for r in records)
    seconds = sum(r.latency_s for r in records)
    n = len(records)
    return {
        "tokens_per_solved": tokens / solved if solved else float("nan"),
        "model_seconds_per_solved": seconds / solved if solved else float("nan"),
        "output_tokens_per_step": sum(r.output_tokens for r in records) / n,
        "thinking_tokens_per_step": sum(r.thinking_tokens for r in records) / n,
        "total_model_hours": seconds / 3600,
    }


def load_run(path: Path, max_steps: int = DEFAULT_MAX_STEPS) -> dict:
    records = validate_log(path, max_steps=max_steps)
    games = score_games(records)
    return {"path": str(path), "run_id": records[0].run_id, "model": records[0].model,
            "setting": records[0].setting, "records": records, "games": games,
            "summary": summarize(games), "cost": cost(records, games), "errors": error_profile(records)}


def find_runs(logs_dir: Path, conditions: Sequence[str]) -> Dict[Tuple[str, str], Path]:
    """(condition, setting) -> steps.jsonl for run ids <condition>__<setting>__<tasks>.
    If a condition has runs on several task lists, the one with more games wins."""
    found: Dict[Tuple[str, str], Path] = {}
    for p in sorted(logs_dir.glob("*__*__*/steps.jsonl")):
        cond, setting, _ = p.parent.name.split("__", 2)
        if cond not in conditions:
            continue
        key = (cond, setting)
        if key not in found or sum(1 for _ in p.open()) > sum(1 for _ in found[key].open()):
            found[key] = p
    return found


# ----------------------------------------------------------------------------- output


def _fmt(v: Optional[float], ci=None, pct=True) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    s = f"{100 * v:.1f}" if pct else f"{v:.3g}"
    if ci and not any(math.isnan(x) for x in ci):
        lo, hi = ci
        s += f" [{100 * lo:.1f}, {100 * hi:.1f}]" if pct else f" [{lo:.3g}, {hi:.3g}]"
    return s


def markdown(rows: List[dict], reference: Optional[str]) -> str:
    out = []
    for setting in ("normal", "forced_error"):
        rs = [r for r in rows if r["setting"] == setting]
        if not rs:
            continue
        out += [f"## Setting: {setting}", "",
                "Rates in %, 95% bootstrap CI over games in brackets. "
                f"Δ = condition − reference ({reference}) on the common games, paired bootstrap CI; "
                "p = exact McNemar on success.", ""]
        head = ["condition", "games", "success", "Δ success", "p", "error rate", "format err.",
                "self-corr. natural", "self-corr. forced", "recovery forced", "Δ recovery forced",
                "repetition", "loop games", "tokens / solved", "model s / solved", "think tok / step"]
        out.append("| " + " | ".join(head) + " |")
        out.append("|" + "---|" * len(head))
        for r in rs:
            m, p, c = r["summary"]["metrics"], r.get("paired") or {}, r["cost"]
            ds, dr = p.get("diff_success_rate"), p.get("diff_recovery_rate_forced")
            cells = [
                r["condition"] + (" (ref)" if r["condition"] == reference else ""),
                str(r["summary"]["games"]) + (f" ({p['common_games']} paired)" if p.get("common_games") else ""),
                _fmt(m["success_rate"]["value"], m["success_rate"]["ci95"]),
                _fmt(ds["value"], ds["ci95"]) if ds else "–",
                f"{p['mcnemar_p']:.3f}" if "mcnemar_p" in p else "–",
                _fmt(m["error_rate"]["value"]),
                _fmt(m["format_error_rate"]["value"]),
                _fmt(m["self_correction_rate_natural"]["value"]),
                _fmt(m["self_correction_rate_forced"]["value"]),
                _fmt(m["recovery_rate_forced"]["value"], m["recovery_rate_forced"]["ci95"]),
                _fmt(dr["value"], dr["ci95"]) if dr else "–",
                _fmt(m["repetition_rate"]["value"]),
                _fmt(m["loop_game_rate"]["value"]),
                f"{c['tokens_per_solved']:,.0f}" if not math.isnan(c["tokens_per_solved"]) else "–",
                f"{c['model_seconds_per_solved']:.0f}" if not math.isnan(c["model_seconds_per_solved"]) else "–",
                f"{c['thinking_tokens_per_step']:.0f}",
            ]
            out.append("| " + " | ".join(cells) + " |")
        out += ["", "Natural errors per 100 steps, by kind:", ""]
        kinds = sorted({k for r in rs for k in r["errors"]}, key=lambda k: -sum(r["errors"].get(k, 0) for r in rs))
        out.append("| condition | " + " | ".join(kinds) + " |")
        out.append("|" + "---|" * (len(kinds) + 1))
        for r in rs:
            out.append(f"| {r['condition']} | " + " | ".join(str(r["errors"].get(k, 0)) for k in kinds) + " |")
        out.append("")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", default=None, help="group in configs/experiments.yaml")
    ap.add_argument("--conditions", nargs="+", default=None, help="instead of --group")
    ap.add_argument("--reference", default=None, help="condition to pair against (default: the group's)")
    ap.add_argument("--runs", nargs="+", default=None, help="explicit steps.jsonl files (condition = run id)")
    ap.add_argument("--logs-dir", default=str(REPO_ROOT / "logs"))
    ap.add_argument("--experiments", default=str(REPO_ROOT / "configs" / "experiments.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    args = ap.parse_args(argv)

    reference = args.reference
    if args.runs:
        loaded = {}
        for p in args.runs:
            run = load_run(Path(p), args.max_steps)
            cond = run["run_id"].split("__")[0]
            loaded[(cond, run["setting"])] = run
        order = list(dict.fromkeys(c for c, _ in loaded))
        name = "runs"
    else:
        exp = yaml.safe_load(open(args.experiments))
        if args.group:
            g = exp["groups"][args.group]
            order, reference = g["conditions"], reference or g.get("reference")
            name = args.group
        elif args.conditions:
            order, name = args.conditions, "custom"
        else:
            raise SystemExit("pass --group, --conditions or --runs")
        paths = find_runs(Path(args.logs_dir), order)
        if not paths:
            raise SystemExit(f"no runs found in {args.logs_dir} for {order}")
        loaded = {k: load_run(p, args.max_steps) for k, p in paths.items()}

    rows = []
    for setting in ("normal", "forced_error"):
        ref = loaded.get((reference, setting)) if reference else None
        for cond in order:
            run = loaded.get((cond, setting))
            if run is None:
                continue
            row = {"condition": cond, "setting": setting, "run_id": run["run_id"], "model": run["model"],
                   "summary": run["summary"], "cost": run["cost"], "errors": run["errors"]}
            if ref is not None and cond != reference:
                row["paired"] = paired(run["games"], ref["games"])
            rows.append(row)

    out = Path(args.out) if args.out else REPO_ROOT / "results" / f"compare_{name}"
    out.mkdir(parents=True, exist_ok=True)
    md = f"# Comparison: {name}\n\n" + markdown(rows, reference)
    (out / "compare.md").write_text(md + "\n")
    (out / "compare.json").write_text(json.dumps(rows, indent=1) + "\n")
    import pandas as pd

    flat = []
    for r in rows:
        f = {"condition": r["condition"], "setting": r["setting"], "games": r["summary"]["games"]}
        for k in TABLE_METRICS:
            v = r["summary"]["metrics"][k]
            f[k], f[k + "_lo"], f[k + "_hi"] = v["value"], v["ci95"][0], v["ci95"][1]
        f.update(r["cost"])
        for k, v in (r.get("paired") or {}).items():
            if isinstance(v, dict):
                f[k], f[k + "_lo"], f[k + "_hi"] = v["value"], v["ci95"][0], v["ci95"][1]
            else:
                f[k] = v
        flat.append(f)
    pd.DataFrame(flat).to_csv(out / "compare.csv", index=False)
    print(md)
    print(f"\nwritten to {out}/compare.{{md,csv,json}}")


if __name__ == "__main__":
    main()
