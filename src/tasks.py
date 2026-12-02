"""Fixed ALFWorld task lists.

Game ids are paths relative to ``$ALFWORLD_DATA/json_2.1.1``, e.g.
``valid_unseen/look_at_obj_in_light-Mug-None-DeskLamp-308/trial_T20190908_201444_037645``.
The filters match ``AlfredTWEnv.collect_game_files`` in alfworld 0.4.2 (checked: 134 games
in ``eval_out_of_distribution``, 3553 in ``train``).

Build the lists (once; the JSON files are committed):
    python -m src.tasks --alfworld-data $ALFWORLD_DATA
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import yaml

TASK_TYPES = (
    "pick_and_place_simple",
    "look_at_obj_in_light",
    "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep",
    "pick_two_obj_and_place",
)
SPLIT_DIRS = {
    "train": "train",
    "eval_in_distribution": "valid_seen",
    "eval_out_of_distribution": "valid_unseen",
}
REPO_ROOT = Path(__file__).resolve().parents[1]


def alfworld_data_root(path: Optional[str] = None) -> Path:
    root = path or os.environ.get("ALFWORLD_DATA")
    if not root:
        raise RuntimeError("Set ALFWORLD_DATA (the folder alfworld-download wrote to) or pass --alfworld-data")
    return Path(root).expanduser()


def task_type_of(game_id: str) -> str:
    name = game_id.split("/")[1]
    for t in TASK_TYPES:
        if name.startswith(t + "-"):
            return t
    raise ValueError(f"unknown task type in {game_id!r}")


def game_file(data_root: Path, game_id: str) -> Path:
    return Path(data_root) / "json_2.1.1" / game_id / "game.tw-pddl"


def list_games(data_root: Path, split: str) -> List[str]:
    """Solvable games of a split, sorted, using the same filters as AlfredTWEnv."""
    base = Path(data_root) / "json_2.1.1"
    split_dir = base / SPLIT_DIRS[split]
    games = []
    for traj in sorted(split_dir.glob("*/*/traj_data.json")):
        trial = traj.parent
        rel = trial.relative_to(base).as_posix()
        if "movable" in rel or "Sliced" in rel:
            continue
        with traj.open() as fh:
            if json.load(fh)["task_type"] not in TASK_TYPES:
                continue
        gf = trial / "game.tw-pddl"
        if not gf.exists():
            continue
        with gf.open() as fh:
            if not json.load(fh).get("solvable", False):
                continue
        games.append(rel)
    return games


def draw_forced_steps(game_ids: Sequence[str], seed: int, lo: int, hi: int) -> Dict[str, int]:
    """One forced-error step per game, uniform in [lo, hi], fixed by seed and sorted order."""
    rng = random.Random(seed)
    return {g: rng.randint(lo, hi) for g in sorted(game_ids)}


def stratified_subset(game_ids: Sequence[str], n: int, seed: int) -> List[str]:
    """n games with task types in proportion to the full list (largest remainder)."""
    by_type: Dict[str, List[str]] = defaultdict(list)
    for g in sorted(game_ids):
        by_type[task_type_of(g)].append(g)
    total = len(game_ids)
    quotas = {t: n * len(gs) / total for t, gs in by_type.items()}
    alloc = {t: int(q) for t, q in quotas.items()}
    for t in sorted(quotas, key=lambda t: (-(quotas[t] - alloc[t]), t))[: n - sum(alloc.values())]:
        alloc[t] += 1
    rng = random.Random(seed)
    chosen = []
    for t in sorted(by_type):
        chosen += rng.sample(by_type[t], alloc[t])
    return sorted(chosen)


def build_task_list(name, split, game_ids, forced, cfg) -> dict:
    return {
        "name": name,
        "split": split,
        "alfworld_version": "0.4.2",
        "seed": cfg["seed"],
        "forced_action": cfg["forced_error"]["action"],
        "forced_step_range": [cfg["forced_error"]["step_min"], cfg["forced_error"]["step_max"]],
        "n_games": len(game_ids),
        "games": [
            {"game_id": g, "task_type": task_type_of(g), "forced_step": forced[g]} for g in sorted(game_ids)
        ],
    }


def load_task_list(path) -> dict:
    with open(path) as fh:
        tasks = json.load(fh)
    if tasks["n_games"] != len(tasks["games"]):
        raise ValueError(f"{path}: n_games does not match the game list")
    return tasks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alfworld-data", default=None)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "base.yaml"))
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(open(args.config))
    root = alfworld_data_root(args.alfworld_data)
    out = Path(args.out_dir or REPO_ROOT / cfg["paths"]["tasks_dir"])
    out.mkdir(parents=True, exist_ok=True)

    split = cfg["alfworld"]["eval_split"]
    games = list_games(root, split)
    if len(games) != 134:
        raise RuntimeError(f"expected 134 games in {split}, found {len(games)}")
    fe = cfg["forced_error"]
    forced = draw_forced_steps(games, cfg["seed"], fe["step_min"], fe["step_max"])
    subset = stratified_subset(games, cfg["alfworld"]["subset_size"], cfg["seed"])

    for name, ids in [("eval_ood_134", games), (f"eval_ood_{len(subset)}", subset)]:
        path = out / f"{name}.json"
        path.write_text(json.dumps(build_task_list(name, split, ids, forced, cfg), indent=1) + "\n")
        counts = defaultdict(int)
        for g in ids:
            counts[task_type_of(g)] += 1
        print(f"wrote {path} ({len(ids)} games: {dict(sorted(counts.items()))})")


if __name__ == "__main__":
    main()
