"""M2 / M3 training data: expert trajectories with one injected invalid action and its correction.

    python -m src.train.build_correction --workers 4
    python -m src.train.build_correction --no-verify --limit-games 50 --no-tokenizer   # debug

Input: the expert trajectories that build_m1 caches in data/m1/trajectories.jsonl (they
are collected first if the file is missing: same games, same seed).

For every expert-solved train game (randomness seeded per game):

1. Draw an error type that this trajectory allows, then an expert step k and a wrong
   command of that type:
     wrong_id      the receptacle/object of the expert command with an instance number
                   that is not in the room ("go to cabinet 9" in a room with cabinets
                   1-6); for go to / open / close / examine / use
     wrong_source  "take X from Y" with Y replaced by another receptacle of the room (the
                   agent is at Y and X is there, so taking it from elsewhere fails)
     put_syntax    "move X to Y" written as "put X in/on Y" (not in ALFWorld's grammar)
     not_there     instead of "go to X", "examine X" from where the agent stands (X can only
                   be examined once you are at it); the most common error of the base model
   The forced-error test command ("go to nowhere 1") is never used, so the test stays
   unseen.
2. Verify in ALFWorld: replay the expert's commands up to step k, send the wrong command
   and keep it only if the game answers "Nothing happens." (an invalid command changes
   nothing, so the expert's step k is still the right next step). Up to MAX_TRIES
   candidates per game. --no-verify skips this (debug only; the card records it).
3. Insert the error turn before expert turn k (thought: the templated thought of the
   wrong command; observation: "Nothing happens."). The expert turn k that follows gets
   a correction thought: a short, true reason why the command failed + its templated
   thought, e.g. "That did not work; there is no cabinet 9 here. I go to the cabinet 2."
4. Candidate windows (rendered exactly like M1 / the harness, up to window_turns turns)
   whose target turn is the correction turn or later AND that still contain the error
   turn. Drop windows over max_length tokens, sample n_examples (= M1's) with the seed.

The SAME sampled windows are written twice:
  data/m2/train.jsonl   every agent turn carries loss, the error turn included
  data/m3/train.jsonl   the error turn has "loss": false (src.train.masking masks it)
so M2 and M3 differ only in the loss on error turns, and both match M1 in size and settings.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from src.prompt import History, Turn, build_messages, clean_initial_observation, format_turn
from src.tasks import REPO_ROOT, alfworld_data_root, list_games
from src.train.build_m1 import (
    DROPPED_ACTIONS,
    check_alfworld_installed,
    clean_steps,
    collect,
    summarize,
    templated_thought,
    to_turns,
)

# not_there mirrors the most common natural error of base Qwen2.5-7B in the week-1 smoke
# test: "examine <receptacle>" without going there first (297 of its 424 invalid commands).
ERROR_TYPES = ("wrong_id", "wrong_source", "put_syntax", "not_there")
INVALID_OBSERVATION = "Nothing happens."
MAX_TRIES = 6
# Receptacles you put things IN (the rest: ON). Only used for the wording of put_syntax.
IN_RECEPTACLES = {"fridge", "cabinet", "drawer", "microwave", "garbagecan", "safe", "box", "laundryhamper",
                  "bathtubbasin", "sinkbasin", "cart"}
FORBIDDEN_COMMANDS = {"go to nowhere 1"}  # the forced-error test command

_SEE = re.compile(r"you see (.*?)\.\s*(?:\n|$)", re.S)
_ENTITY = re.compile(r"^(.*\S)\s+(\d+)$")
_ID_VERBS = ("go to ", "open ", "close ", "examine ", "use ")
_TAKE = re.compile(r"^take (.+) from (.+)$")
_MOVE = re.compile(r"^move (.+) to (.+)$")


# ----------------------------------------------------------------------------- room parsing


def room_receptacles(initial_observation: str) -> List[str]:
    """Receptacles listed in the opening room description, e.g. ["cabinet 1", "fridge 1"]."""
    m = _SEE.search(clean_initial_observation(initial_observation))
    if not m:
        return []
    out = []
    for item in m.group(1).split(","):
        item = item.strip()
        for prefix in ("and ", "a ", "an "):
            if item.startswith(prefix):
                item = item[len(prefix):].strip()
        if _ENTITY.match(item):
            out.append(item)
    return out


def split_entity(name: str) -> Optional[Tuple[str, int]]:
    m = _ENTITY.match(name.strip())
    return (m.group(1), int(m.group(2))) if m else None


# ----------------------------------------------------------------------------- error drawing


def _wrong_id(action: str, receptacles: List[str], rng: random.Random) -> Optional[Tuple[str, str]]:
    """(wrong command, the non-existent entity) or None."""
    for verb in _ID_VERBS:
        if action.startswith(verb):
            ent = split_entity(action[len(verb):])
            if ent is None:
                return None
            kind, num = ent
            ids = [split_entity(r)[1] for r in receptacles if split_entity(r)[0] == kind]
            # a receptacle of the room: one past the highest id; an object: well past its id
            new = (max(ids) if ids else num + 5) + rng.randint(1, 3)
            bad = f"{kind} {new}"
            return f"{verb}{bad}", bad
    return None


def _wrong_source(action: str, receptacles: List[str], rng: random.Random) -> Optional[Tuple[str, str]]:
    m = _TAKE.match(action)
    if not m:
        return None
    obj, src = m.groups()
    others = [r for r in receptacles if r != src]
    if not others:
        return None
    bad = rng.choice(sorted(others))
    return f"take {obj} from {bad}", bad


def _put_syntax(action: str) -> Optional[Tuple[str, str]]:
    m = _MOVE.match(action)
    if not m:
        return None
    obj, dst = m.groups()
    kind = split_entity(dst)[0] if split_entity(dst) else dst
    prep = "in" if kind in IN_RECEPTACLES else "on"
    return f"put {obj} {prep} {dst}", prep


def make_error(error_type: str, action: str, receptacles: List[str], rng: random.Random) -> Optional[dict]:
    """The wrong command for `action`, with the thoughts of the error and correction turns."""
    if error_type == "wrong_id":
        r = _wrong_id(action, receptacles, rng)
        if r is None:
            return None
        bad_cmd, bad = r
        err_thought = templated_thought(bad_cmd)
        reason = f"there is no {bad} here"
    elif error_type == "wrong_source":
        r = _wrong_source(action, receptacles, rng)
        if r is None:
            return None
        bad_cmd, bad = r
        obj, src = _TAKE.match(action).groups()
        err_thought = templated_thought(bad_cmd)
        reason = f"the {obj} is at the {src}, not the {bad}"
    elif error_type == "not_there":
        if not action.startswith("go to "):
            return None
        target = action[len("go to "):]
        bad_cmd = f"examine {target}"
        err_thought = templated_thought(bad_cmd)
        reason = f"I am not at the {target} yet"
    elif error_type == "put_syntax":
        r = _put_syntax(action)
        if r is None:
            return None
        bad_cmd, prep = r
        obj, dst = _MOVE.match(action).groups()
        err_thought = f"I put the {obj} {prep} the {dst}."
        reason = "the command to place an object is move"
    else:
        raise ValueError(error_type)
    if bad_cmd in FORBIDDEN_COMMANDS or bad_cmd == action:
        return None
    return {"error_type": error_type, "bad_action": bad_cmd, "error_thought": err_thought,
            "correction_thought": f"That did not work; {reason}. {templated_thought(action)}"}


def candidate_errors(traj: dict, seed: int, max_steps: int, n: int = MAX_TRIES) -> List[dict]:
    """Up to n distinct (step, wrong command) candidates for a trajectory, in seeded order.

    The error type is drawn uniformly among the types the trajectory allows, then the
    step uniformly among the steps that allow it. `k` indexes clean_steps(traj).
    """
    steps = clean_steps(traj)
    if len(steps) + 1 > max_steps:  # the extra turn must fit in the step limit
        return []
    rng = random.Random(f"{seed}:correction:{traj['game_id']}")
    receptacles = room_receptacles(traj["initial_observation"])
    by_type: Dict[str, List[int]] = {}
    for t in ERROR_TYPES:
        probe = random.Random(0)
        ks = [k for k, s in enumerate(steps) if make_error(t, s["action"], receptacles, probe) is not None]
        if ks:
            by_type[t] = ks
    out, seen = [], set()
    for _ in range(n * 4):
        if not by_type or len(out) >= n:
            break
        t = rng.choice(sorted(by_type))
        k = rng.choice(by_type[t])
        err = make_error(t, steps[k]["action"], receptacles, rng)
        if err is None or (k, err["bad_action"]) in seen:
            continue
        seen.add((k, err["bad_action"]))
        out.append({"k": k, **err})
    return out


# ----------------------------------------------------------------------------- verification


def _raw_prefix(traj: dict, k: int) -> List[str]:
    """Raw expert commands sent before clean step k ("help" steps included, as played)."""
    out, clean_i = [], 0
    for s in traj["steps"]:
        if s["action"] in DROPPED_ACTIONS:
            out.append(s["action"])
            continue
        if clean_i == k:
            break
        out.append(s["action"])
        clean_i += 1
    return out


def verify_game(args) -> dict:
    """Tries the candidates in order; returns the first one ALFWorld rejects."""
    traj, candidates, max_steps, data_root, verify = args
    out = {"game_id": traj["game_id"], "chosen": None, "tries": 0, "verified": verify, "error": None}
    if not candidates:
        out["error"] = "no candidate"
        return out
    if not verify:
        out["chosen"], out["tries"] = candidates[0], 1
        return out
    from src.harness.env import AlfWorldGame, is_invalid

    try:
        with AlfWorldGame(traj["game_id"], max_steps, data_root=data_root) as game:
            for cand in candidates:
                out["tries"] += 1
                r = game.reset()
                prefix = _raw_prefix(traj, cand["k"])
                for i, cmd in enumerate(prefix):
                    r = game.step(cmd)
                if prefix and r.observation != traj["steps"][len(prefix) - 1]["observation"]:
                    out["error"] = "replay diverged from the cached expert trajectory"
                    return out
                res = game.step(cand["bad_action"])
                if is_invalid(res.observation) and not res.done:
                    out["chosen"] = cand
                    return out
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
        return out
    out["error"] = "every candidate was accepted by ALFWorld"
    return out


def verify_all(trajs: List[dict], seed: int, max_steps: int, data_root: Optional[str], workers: int,
               verify: bool, cache: Path) -> Dict[str, dict]:
    """game_id -> verification result; cached in `cache` (keyed by seed and verify flag)."""
    if cache.exists():
        rows = [json.loads(l) for l in cache.open()]
        ok = (sorted(r["game_id"] for r in rows) == sorted(t["game_id"] for t in trajs)
              and all(r.get("seed") == seed and r.get("verified") == verify for r in rows))
        if ok:
            print(f"using cached corrections: {cache}")
            return {r["game_id"]: r for r in rows}
        print(f"{cache} does not match; verifying again")
    jobs = [(t, candidate_errors(t, seed, max_steps), max_steps, data_root, verify) for t in trajs]
    results, t0 = [], time.time()
    if verify:
        with Pool(workers, maxtasksperchild=200) as pool:
            for i, r in enumerate(pool.imap_unordered(verify_game, jobs, chunksize=4), 1):
                results.append(r)
                if i % 250 == 0 or i == len(jobs):
                    print(f"  verify: {i}/{len(jobs)} games ({time.time() - t0:.0f}s)", flush=True)
    else:
        results = [verify_game(j) for j in jobs]
    for r in results:
        r["seed"] = seed
    results.sort(key=lambda r: r["game_id"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("w") as fh:
        for r in results:
            fh.write(json.dumps(r) + "\n")
    return {r["game_id"]: r for r in results}


# ----------------------------------------------------------------------------- windows


def corrected_turns(traj: dict, chosen: dict) -> List[Turn]:
    """Expert turns with the error turn inserted at index k (correction at k + 1)."""
    turns = to_turns(traj)
    k = chosen["k"]
    expert = turns[k]
    return (turns[:k]
            + [Turn(chosen["error_thought"], chosen["bad_action"], INVALID_OBSERVATION),
               Turn(chosen["correction_thought"], expert.action, expert.observation)]
            + turns[k + 1:])


def correction_targets(n_turns: int, k: int, window_turns: int) -> List[int]:
    """Target turns e whose window [e - window_turns + 1, e] contains the error turn k and
    that end at the correction turn (k + 1) or later."""
    return list(range(k + 1, min(n_turns - 1, k + window_turns - 1) + 1))


def window_with_mask(initial_observation: str, turns: List[Turn], target: int, window_turns: int,
                     error_turn: int, mask_error: bool) -> List[dict]:
    """Messages of the window ending at `target`; with mask_error the error turn's
    assistant message gets "loss": false."""
    last = turns[target]
    hist = History(initial_observation, turns[:target] + [Turn(last.thought, last.action, None)])
    msgs = build_messages(hist, max_turns=window_turns)
    start = max(0, target + 1 - window_turns)
    if not start <= error_turn <= target:
        raise ValueError("the window does not contain the error turn")
    assistant = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    i = assistant[error_turn - start]
    err = turns[error_turn]
    if msgs[i]["content"] != format_turn(err.thought, err.action):
        raise AssertionError("error turn is not where it was expected in the window")
    if mask_error:
        msgs[i] = {**msgs[i], "loss": False}
    return msgs


# ----------------------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "base.yaml"))
    ap.add_argument("--train-config", default=str(REPO_ROOT / "configs" / "train_m2.yaml"))
    ap.add_argument("--alfworld-data", default=None)
    ap.add_argument("--trajectories", default=str(REPO_ROOT / "data" / "m1" / "trajectories.jsonl"))
    ap.add_argument("--m2-dir", default=str(REPO_ROOT / "data" / "m2"))
    ap.add_argument("--m3-dir", default=str(REPO_ROOT / "data" / "m3"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tokenizer", default=None, help="default: base_model from the train config")
    ap.add_argument("--no-tokenizer", action="store_true", help="skip token stats and length filter (debug only)")
    ap.add_argument("--no-verify", action="store_true", help="do not check the wrong commands in ALFWorld (debug)")
    ap.add_argument("--limit-games", type=int, default=None, help="debug: first N train games only")
    args = ap.parse_args(argv)

    base = yaml.safe_load(open(args.config))
    tcfg = yaml.safe_load(open(args.train_config))
    seed, window_turns, max_steps = base["seed"], base["window_turns"], base["max_steps"]
    n_examples, max_length = tcfg["data"]["n_examples"], tcfg["max_length"]
    verify = not args.no_verify

    cache = Path(args.trajectories)
    if cache.exists():
        trajs = [json.loads(l) for l in cache.open()]
        if any(t.get("seed") != seed for t in trajs):
            raise SystemExit(f"{cache} was built with another seed; rebuild it with src.train.build_m1")
    else:
        check_alfworld_installed()
        root = alfworld_data_root(args.alfworld_data)
        games = list_games(root, "train")
        if args.limit_games:  # never overwrite the full cache with a debug subset
            games = games[: args.limit_games]
            cache = cache.with_name("trajectories_debug.jsonl")
        trajs = collect(games, max_steps, str(root), args.workers, cache, seed)
    if args.limit_games:
        trajs = trajs[: args.limit_games]
    data_root = None
    if verify:
        check_alfworld_installed()
        data_root = str(alfworld_data_root(args.alfworld_data))
    solved = [t for t in trajs if t["won"] and not t["error"]]
    print(f"{len(trajs)} expert trajectories, {len(solved)} solved")

    m2, m3 = Path(args.m2_dir), Path(args.m3_dir)
    results = verify_all(solved, seed, max_steps, data_root, args.workers, verify, m2 / "corrections.jsonl")
    chosen = {g: r["chosen"] for g, r in results.items() if r["chosen"]}
    if len(chosen) < 0.8 * len(solved):
        top = Counter(r["error"] for r in results.values() if r["error"]).most_common(3)
        raise SystemExit(f"only {len(chosen)}/{len(solved)} games got a verified error; most common: {top}")

    by_id = {t["game_id"]: t for t in solved}
    turns_by_game = {g: corrected_turns(by_id[g], c) for g, c in chosen.items()}
    candidates = [(g, e) for g, c in chosen.items()
                  for e in correction_targets(len(turns_by_game[g]), c["k"], window_turns)]

    def render(c, mask=False):
        g, e = c
        return window_with_mask(by_id[g]["initial_observation"], turns_by_game[g], e, window_turns,
                                chosen[g]["k"], mask)

    tok, lengths = None, {}
    if not args.no_tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer or tcfg["base_model"])
        t0 = time.time()
        for c in candidates:
            text = tok.apply_chat_template(render(c), tokenize=False)
            lengths[c] = len(tok(text, add_special_tokens=False)["input_ids"])
        print(f"tokenized {len(candidates)} candidates in {time.time() - t0:.0f}s")
        eligible = [c for c in candidates if lengths[c] <= max_length]
    else:
        eligible = list(candidates)
    if len(eligible) < n_examples:
        raise SystemExit(f"only {len(eligible)} eligible windows < n_examples={n_examples}")
    sample = random.Random(seed).sample(sorted(eligible), n_examples)

    for d, mask in ((m2, False), (m3, True)):
        d.mkdir(parents=True, exist_ok=True)
        with (d / "train.jsonl").open("w") as fh:
            for g, e in sample:
                msgs = render((g, e), mask)
                c = chosen[g]
                fh.write(json.dumps({
                    "id": f"{g}#{e}", "game_id": g, "task_type": by_id[g]["task_type"], "target_turn": e,
                    "error_turn": c["k"], "error_type": c["error_type"], "bad_action": c["bad_action"],
                    "n_agent_turns": sum(m["role"] == "assistant" for m in msgs),
                    "n_tokens": lengths.get((g, e)), "messages": msgs,
                }) + "\n")

    card = {
        "seed": seed, "window_turns": window_turns, "max_length": max_length, "verified_in_alfworld": verify,
        "tokenizer": None if tok is None else (args.tokenizer or tcfg["base_model"]),
        "games": {"expert_solved": len(solved), "with_error": len(chosen),
                  "no_error": {k: v for k, v in Counter(r["error"] for r in results.values()
                                                        if not r["chosen"]).items()}},
        "tries_per_game": summarize([r["tries"] for r in results.values() if r["chosen"]]),
        "error_types_games": dict(sorted(Counter(c["error_type"] for c in chosen.values()).items())),
        "error_types_sampled": dict(sorted(Counter(chosen[g]["error_type"] for g, _ in sample).items())),
        "error_step_in_game": summarize([c["k"] for c in chosen.values()]),
        "windows": {"candidates": len(candidates), "over_max_length": len(candidates) - len(eligible),
                    "eligible": len(eligible), "sampled": len(sample)},
        "target_minus_error_turn": summarize([e - chosen[g]["k"] for g, e in sample]),
        "sampled_agent_turns_per_example": summarize([min(e + 1, window_turns) for _, e in sample]),
        "sampled_task_types": dict(sorted(Counter(by_id[g]["task_type"] for g, _ in sample).items())),
        "sampled_distinct_games": len({g for g, _ in sample}),
        "sampled_tokens": summarize([lengths[c] for c in sample]) if lengths else "not computed (--no-tokenizer)",
        "examples": {t: next((chosen[g]["bad_action"] + "  ->  " + chosen[g]["correction_thought"]
                              for g in sorted(chosen) if chosen[g]["error_type"] == t), None)
                     for t in ERROR_TYPES},
    }
    for d, name, note in ((m2, "M2", "every agent turn is trained on, the error turn included"),
                          (m3, "M3", 'the error turn has "loss": false (masked); otherwise identical to M2')):
        (d / "data_card.json").write_text(json.dumps({"variant": name, **card}, indent=1) + "\n")
        md = [f"# {name} data card", "",
              "Expert trajectories on ALFWorld train games with one injected invalid command and its "
              f"correction ({note}). Built by `python -m src.train.build_correction`; the same windows "
              "are in data/m2 and data/m3.", ""]
        md += [f"- **{k}**: `{json.dumps(v)}`" for k, v in card.items()]
        (d / "data_card.md").write_text("\n".join(md) + "\n")
    print(json.dumps(card, indent=1))


if __name__ == "__main__":
    main()
