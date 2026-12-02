"""M1 training data: hand-coded expert trajectories on ALFWorld TRAIN games.

    python -m src.train.build_m1 --workers 8                      # all 3553 train games
    python -m src.train.build_m1 --tokenizer Qwen/Qwen2.5-7B-Instruct

1. Play every train game with the hand-coded expert (``extra.expert_plan``), keep the
   solved ones. Raw trajectories are cached in data/m1/trajectories.jsonl.
2. Give every expert action a short templated thought (THOUGHT_TEMPLATES) and render
   with src.prompt, exactly as at inference.
3. One candidate example per (trajectory, target turn e): a window of the last
   ``window_turns`` turns ending at e (system prompt + task always kept, an
   "[n earlier steps omitted]" note when cut). Its prompt prefix is byte-identical to the
   harness prompt at step e. All agent turns in the window are trained on.
4. Drop candidates longer than max_length tokens, then sample exactly n_examples with
   the seed. Writes data/m1/train.jsonl and data/m1/data_card.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import List, Optional

import yaml

from src.prompt import History, Turn, build_messages, format_turn
from src.tasks import REPO_ROOT, alfworld_data_root, list_games, task_type_of

THOUGHT_TEMPLATES = [
    (r"look", "I look around."),
    (r"inventory", "I check what I am carrying."),
    (r"go to (.+)", "I go to the {0}."),
    (r"open (.+)", "I open the {0}."),
    (r"close (.+)", "I close the {0}."),
    (r"take (.+) from (.+)", "I take the {0} from the {1}."),
    (r"move (.+) to (.+)", "I put the {0} in/on the {1}."),
    (r"examine (.+)", "I examine the {0}."),
    (r"use (.+)", "I use the {0}."),
    (r"heat (.+) with (.+)", "I heat the {0} with the {1}."),
    (r"clean (.+) with (.+)", "I clean the {0} with the {1}."),
    (r"cool (.+) with (.+)", "I cool the {0} with the {1}."),
]
_COMPILED = [(re.compile(f"^{p}$"), t) for p, t in THOUGHT_TEMPLATES]


def templated_thought(action: str) -> str:
    for rx, tmpl in _COMPILED:
        m = rx.match(action)
        if m:
            return tmpl.format(*m.groups())
    raise ValueError(f"no thought template for expert action {action!r}")


# ----------------------------------------------------------------------------- collection


def play_expert(args) -> dict:
    game_id, max_steps, data_root, seed = args
    from src.harness.env import AlfWorldGame

    # ALFWorld's hand-coded expert explores with unseeded random.choice: seed it per
    # game (string seeds are hashed deterministically) so the data is reproducible and
    # independent of worker scheduling.
    random.seed(f"{seed}:{game_id}")

    out = {"game_id": game_id, "task_type": task_type_of(game_id), "seed": seed, "steps": [], "won": False,
           "error": None}
    try:
        with AlfWorldGame(game_id, max_steps, data_root=data_root, expert=True) as game:
            r = game.reset()
            out["initial_observation"] = r.observation
            while not r.done and len(out["steps"]) < max_steps:
                action = r.expert_plan[0]
                r = game.step(action)
                out["steps"].append({"action": action, "observation": r.observation})
            out["won"] = r.won
    except Exception as exc:  # expert timeout / failure on a game: record and skip it
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def check_alfworld_installed() -> None:
    try:
        import alfworld.agents.environment.alfred_tw_env  # noqa: F401
        import textworld  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            f"ALFWorld cannot be imported ({exc}). Install it with "
            "`pip install -r requirements-alfworld.txt` on x86_64 Linux (e.g. Kaggle); "
            "textworld does not install on Apple-silicon Macs."
        ) from None


def check_errors(trajs: List[dict], max_error_rate: float = 0.05) -> None:
    """Stops when too many games failed with an exception (not just unsolved)."""
    errors = [t["error"] for t in trajs if t["error"]]
    if len(errors) > max_error_rate * len(trajs):
        top = Counter(e[:200] for e in errors).most_common(3)
        raise SystemExit(f"{len(errors)}/{len(trajs)} games failed with an error; most common:\n"
                         + "\n".join(f"  {n}x {e}" for e, n in top))


def collect(game_ids, max_steps, data_root, workers, cache: Path, seed: int) -> List[dict]:
    if cache.exists():
        trajs = [json.loads(l) for l in cache.open()]
        if sorted(t["game_id"] for t in trajs) == sorted(game_ids) and not any(t["error"] for t in trajs) \
                and all(t.get("seed") == seed for t in trajs):
            print(f"using cached trajectories: {cache}")
            return trajs
        print(f"{cache} does not match the game list; recollecting")
    t0 = time.time()
    jobs = [(g, max_steps, data_root, seed) for g in game_ids]
    trajs = []
    # maxtasksperchild bounds anything a game leaves behind in a worker
    with Pool(workers, maxtasksperchild=200) as pool:
        for i, t in enumerate(pool.imap_unordered(play_expert, jobs, chunksize=4), 1):
            trajs.append(t)
            if i % 250 == 0 or i == len(jobs):
                print(f"  expert: {i}/{len(jobs)} games ({time.time() - t0:.0f}s)", flush=True)
    trajs.sort(key=lambda t: t["game_id"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("w") as fh:
        for t in trajs:
            fh.write(json.dumps(t) + "\n")
    return trajs


# ----------------------------------------------------------------------------- windows


# The hand-coded expert occasionally issues "help" (it changes nothing in the game). Those
# steps are dropped; the next turn then follows the previous observation, which is still
# the current state.
DROPPED_ACTIONS = {"help"}


def clean_steps(traj: dict) -> List[dict]:
    return [s for s in traj["steps"] if s["action"] not in DROPPED_ACTIONS]


def to_turns(traj: dict) -> List[Turn]:
    return [Turn(templated_thought(s["action"]), s["action"], s["observation"]) for s in clean_steps(traj)]


def window_messages(initial_observation: str, turns: List[Turn], target: int, window_turns: int):
    """Training example whose last (target) turn is `target`; up to window_turns turns."""
    last = turns[target]
    hist = History(initial_observation, turns[:target] + [Turn(last.thought, last.action, None)])
    return build_messages(hist, max_turns=window_turns)


def summarize(xs) -> dict:
    xs = sorted(xs)
    if not xs:
        return {}
    q = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]
    return {"n": len(xs), "min": xs[0], "mean": round(statistics.fmean(xs), 1), "p50": q(0.5),
            "p95": q(0.95), "max": xs[-1]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "base.yaml"))
    ap.add_argument("--train-config", default=str(REPO_ROOT / "configs" / "train_m1.yaml"))
    ap.add_argument("--alfworld-data", default=None)
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "data" / "m1"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tokenizer", default=None, help="default: base_model from the train config")
    ap.add_argument("--no-tokenizer", action="store_true", help="skip token stats and length filter (debug only)")
    ap.add_argument("--limit-games", type=int, default=None, help="debug: first N train games only")
    args = ap.parse_args(argv)

    base = yaml.safe_load(open(args.config))
    tcfg = yaml.safe_load(open(args.train_config))
    seed, window_turns = base["seed"], base["window_turns"]
    n_examples, max_length = tcfg["data"]["n_examples"], tcfg["max_length"]
    out = Path(args.out_dir)
    root = alfworld_data_root(args.alfworld_data)

    check_alfworld_installed()
    games = list_games(root, "train")
    if args.limit_games:
        games = games[: args.limit_games]
    trajs = collect(games, base["max_steps"], str(root), args.workers, out / "trajectories.jsonl", seed)
    check_errors(trajs)
    solved = [t for t in trajs if t["won"] and not t["error"]]

    tok = None
    if not args.no_tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer or tcfg["base_model"])

    turns_by_game = {t["game_id"]: to_turns(t) for t in solved}
    candidates = [(g, e) for g, turns in turns_by_game.items() for e in range(len(turns))]
    init = {t["game_id"]: t["initial_observation"] for t in solved}
    ttype = {t["game_id"]: t["task_type"] for t in solved}

    def render(c):
        g, e = c
        return window_messages(init[g], turns_by_game[g], e, window_turns)

    lengths = {}
    if tok is not None:
        t0 = time.time()
        for i, c in enumerate(candidates):
            text = tok.apply_chat_template(render(c), tokenize=False)
            lengths[c] = len(tok(text, add_special_tokens=False)["input_ids"])
        print(f"tokenized {len(candidates)} candidates in {time.time() - t0:.0f}s")
        eligible = [c for c in candidates if lengths[c] <= max_length]
    else:
        eligible = list(candidates)
    if len(eligible) < n_examples:
        raise SystemExit(f"only {len(eligible)} eligible windows < n_examples={n_examples}")
    sample = random.Random(seed).sample(eligible, n_examples)

    out.mkdir(parents=True, exist_ok=True)
    with (out / "train.jsonl").open("w") as fh:
        for g, e in sample:
            msgs = render((g, e))
            fh.write(json.dumps({
                "id": f"{g}#{e}", "game_id": g, "task_type": ttype[g], "target_turn": e,
                "n_agent_turns": sum(m["role"] == "assistant" for m in msgs),
                "n_tokens": lengths.get((g, e)), "messages": msgs,
            }) + "\n")

    card = {
        "seed": seed, "window_turns": window_turns, "max_length": max_length,
        "tokenizer": None if tok is None else (args.tokenizer or tcfg["base_model"]),
        "games": {"train_games": len(games), "expert_solved": len(solved),
                  "expert_failed": sum(1 for t in trajs if not t["won"] and not t["error"]),
                  "expert_errors": sum(1 for t in trajs if t["error"])},
        "trajectory_turns": summarize([len(v) for v in turns_by_game.values()]),
        "dropped_steps": dict(Counter(s["action"] for t in solved for s in t["steps"] if s["action"] in DROPPED_ACTIONS)),
        "windows": {"candidates": len(candidates), "over_max_length": len(candidates) - len(eligible),
                    "eligible": len(eligible), "sampled": len(sample)},
        "sampled_agent_turns_per_example": summarize(
            [min(e + 1, window_turns) for _, e in sample]),
        "sampled_task_types": dict(sorted(Counter(ttype[g] for g, _ in sample).items())),
        "sampled_distinct_games": len({g for g, _ in sample}),
        "sampled_tokens": summarize([lengths[c] for c in sample]) if lengths else "not computed (--no-tokenizer)",
        "all_candidate_tokens": summarize(list(lengths.values())) if lengths else "not computed",
        "actions_by_verb": dict(Counter(tr.action.split()[0] for v in turns_by_game.values() for tr in v).most_common()),
    }
    (out / "data_card.json").write_text(json.dumps(card, indent=1) + "\n")
    md = ["# M1 data card", "", "Expert (hand-coded) trajectories on ALFWorld train games, rendered with "
          "`src/prompt.py`, templated thoughts, windows of up to "
          f"{window_turns} agent turns. Built by `python -m src.train.build_m1`.", ""]
    for k, v in card.items():
        md.append(f"- **{k}**: `{json.dumps(v)}`")
    (out / "data_card.md").write_text("\n".join(md) + "\n")
    print(json.dumps(card, indent=1))


if __name__ == "__main__":
    main()
