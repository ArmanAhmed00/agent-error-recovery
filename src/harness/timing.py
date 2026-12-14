"""Timing: play N games (normal setting) against the running server and print
tokens/s and minutes per game.

    python -m src.harness.timing --model qwen2.5-7b --games 5
    python -m src.harness.timing --model qwen3-8b --thinking on --games 5

Games are logged under a fresh run_id (timing_<model>_<timestamp>) so they never mix
with experiment runs.
"""

from __future__ import annotations

import argparse
import time
from typing import List

import yaml

from src.harness.env import AlfWorldGame
from src.harness.run import GameStats, RunSpec, build_client, run
from src.tasks import REPO_ROOT, load_task_list


def timing_table(stats: List[GameStats]) -> str:
    head = f"{'game':<48} {'steps':>5} {'ok':>3} {'out_tok':>8} {'think':>7} {'model_s':>8} {'tok/s':>7} {'min':>6}"
    lines = [head, "-" * len(head)]
    for s in stats:
        tps = s.output_tokens / s.model_s if s.model_s > 0 else float("nan")
        name = s.game_id.split("/")[1][:48]
        lines.append(f"{name:<48} {s.steps:>5} {'y' if s.success else 'n':>3} {s.output_tokens:>8} "
                     f"{s.thinking_tokens:>7} {s.model_s:>8.1f} {tps:>7.1f} {s.wall_s / 60:>6.2f}")
    n = len(stats)
    if n:
        out = sum(s.output_tokens for s in stats)
        model_s = sum(s.model_s for s in stats)
        wall = sum(s.wall_s for s in stats)
        lines.append("-" * len(head))
        lines.append(f"{'TOTAL / mean per game':<48} {sum(s.steps for s in stats) / n:>5.1f} "
                     f"{sum(s.success for s in stats):>3} {out / n:>8.0f} "
                     f"{sum(s.thinking_tokens for s in stats) / n:>7.0f} {model_s / n:>8.1f} "
                     f"{(out / model_s if model_s else float('nan')):>7.1f} {wall / n / 60:>6.2f}")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen2.5-7b")
    ap.add_argument("--thinking", choices=["on", "off", "after_error"], default=None)
    ap.add_argument("--thinking-budget", type=int, default=None)
    ap.add_argument("--games", type=int, default=5)
    ap.add_argument("--tasks", default=str(REPO_ROOT / "data" / "tasks" / "eval_ood_40.json"))
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--served-name", default=None)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "base.yaml"))
    ap.add_argument("--models-config", default=str(REPO_ROOT / "configs" / "models.yaml"))
    ap.add_argument("--alfworld-data", default=None)
    args = ap.parse_args(argv)

    base_cfg = yaml.safe_load(open(args.config))
    models_cfg = yaml.safe_load(open(args.models_config))
    tasks = load_task_list(args.tasks)
    client, label, _ = build_client(args, models_cfg, base_cfg)
    run_id = f"timing_{label}_{time.strftime('%Y%m%d-%H%M%S')}"
    spec = RunSpec(run_id, label, "normal", base_cfg["max_steps"], base_cfg["window_turns"], tasks["forced_action"])

    def factory(game_id):
        return AlfWorldGame(game_id, base_cfg["max_steps"], data_root=args.alfworld_data)

    stats = run(spec, tasks["games"], client, REPO_ROOT / base_cfg["paths"]["logs_dir"], factory, limit=args.games)
    print()
    print(f"model={label}  games={len(stats)}  log=logs/{run_id}/steps.jsonl")
    print(timing_table(stats))
    est = sum(s.wall_s for s in stats) / max(1, len(stats))
    print(f"\nprojected: 40 games ~ {40 * est / 60:.0f} min, 134 games ~ {134 * est / 3600:.1f} h (per setting)")


if __name__ == "__main__":
    main()
