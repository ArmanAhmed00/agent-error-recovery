"""Agent loop: play a task list with one model and one setting, log every step.

    python -m src.harness.run --model qwen2.5-7b --setting normal \
        --tasks data/tasks/eval_ood_40.json --run-id qwen25_normal_40

    # Qwen3 with thinking on / off / only after a mistake, optionally with a thinking budget
    python -m src.harness.run --model qwen3-8b --thinking on  --setting forced_error ...
    python -m src.harness.run --model qwen3-8b --thinking after_error ...
    python -m src.harness.run --model qwen3-8b --thinking on --thinking-budget 512 ...

    # CPU dry run without a server (scripted mock model)
    python -m src.harness.run --mock --setting forced_error --limit 2 --run-id dryrun ...

--parallel N plays N games at once (one process each; vLLM batches the requests, which is
several times faster than one game at a time on a T4). Batched greedy decoding can differ
from single-request decoding in rare near-ties, so use the same N for runs you compare.

Every game is played with the same prompt (src.prompt), step limit and parser, and is
appended to logs/<run_id>/steps.jsonl only once it is finished, so the run is
resume-safe: rerunning the same command skips games already in the log. A run_id is
bound to its settings in logs/<run_id>/run_config.json and cannot be reused with
different ones.

Per step:
- format error (no parseable action): nothing is sent to ALFWorld, the model sees
  FORMAT_ERROR_OBSERVATION, valid_action=False, format_error=True.
- invalid action: ALFWorld answers "Nothing happens." -> valid_action=False.
- forced error (setting=forced_error, at the game's fixed step from the task list): the
  model is still called, but its action is replaced by the fixed invalid action; its
  thought is kept. The harness checks ALFWorld rejects the forced action.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

import yaml

from src.harness.client import AfterErrorThinkingClient, Completion, MockClient, OpenAIChatClient
from src.harness.env import AlfWorldGame, is_invalid
from src.prompt import (
    FORMAT_ERROR_OBSERVATION,
    PROMPT_VERSION,
    History,
    Turn,
    build_messages,
    format_turn,
    parse_turn,
)
from src.schema import SCHEMA_VERSION, StepRecord, append_game, completed_games, run_log_path
from src.tasks import REPO_ROOT, load_task_list


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    model: str            # label written to the log, e.g. "qwen3-8b-think"
    setting: str          # "normal" | "forced_error"
    max_steps: int
    window_turns: int
    forced_action: str


@dataclass
class GameStats:
    game_id: str
    steps: int
    success: bool
    wall_s: float
    model_s: float
    output_tokens: int
    thinking_tokens: int


def inference_messages(history: History, window_turns: int):
    """The prompt for the next turn: the last window_turns-1 completed turns."""
    return build_messages(history, max_turns=window_turns - 1)


def play_game(task: dict, client, spec: RunSpec, game_factory: Callable[[str], AlfWorldGame]):
    """Plays one game; returns (records, wall seconds)."""
    t0 = time.perf_counter()
    forced_step = task["forced_step"] if spec.setting == "forced_error" else None
    records: List[StepRecord] = []
    with game_factory(task["game_id"]) as game:
        first = game.reset()
        history = History(first.observation)
        for step in range(spec.max_steps):
            comp: Completion = client.complete(inference_messages(history, spec.window_turns))
            parsed = parse_turn(comp.raw)
            forced = step == forced_step
            thought = parsed.thought
            if forced:
                action, format_error = spec.forced_action, False
            else:
                action, format_error = parsed.action, parsed.action is None

            if action is None:
                observation, done, won, valid = FORMAT_ERROR_OBSERVATION, False, False, False
            else:
                res = game.step(action)
                observation, done, won = res.observation, res.done, res.won
                valid = not is_invalid(observation)
                if forced and valid:
                    raise RuntimeError(f"forced action {action!r} was accepted in {task['game_id']}")

            records.append(StepRecord(
                run_id=spec.run_id, model=spec.model, setting=spec.setting,
                game_id=task["game_id"], step=step,
                thought=thought, action=action, observation=observation, raw_output=comp.content,
                valid_action=valid, format_error=format_error, forced_error=forced,
                prompt_tokens=comp.prompt_tokens, output_tokens=comp.output_tokens,
                thinking_tokens=comp.thinking_tokens, latency_s=float(comp.latency_s),
                done=done, success=won,
            ))
            history.turns.append(Turn(thought, action, observation, raw_output=comp.raw))
            if done:
                break
    return records, time.perf_counter() - t0


def check_run_config(run_dir: Path, config: dict) -> None:
    """Writes run_config.json on first use; afterwards refuses any different settings."""
    path = run_dir / "run_config.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old != config:
            diff = {k: (old.get(k), config.get(k)) for k in set(old) | set(config) if old.get(k) != config.get(k)}
            raise SystemExit(f"run_id {config['run_id']!r} already exists with other settings: {diff}. "
                             "Use a new --run-id.")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=1, sort_keys=True) + "\n")


_WORKER: dict = {}  # (spec, client, factory) for forked worker processes


def _play_in_worker(task):
    records, wall = play_game(task, _WORKER["client"], _WORKER["spec"], _WORKER["factory"])
    return task, records, wall


def _results(todo, client, spec, game_factory, parallel: int):
    """(task, records, wall) per game as games finish. parallel > 1: that many games at
    once, each in its own forked process (ALFWorld allows one open game per process);
    the server batches their requests. Only this process writes the log."""
    if parallel <= 1 or len(todo) <= 1:
        for task in todo:
            yield (task, *play_game(task, client, spec, game_factory))
        return
    import multiprocessing as mp

    _WORKER.update(client=client, spec=spec, factory=game_factory)
    with mp.get_context("fork").Pool(min(parallel, len(todo)), maxtasksperchild=50) as pool:
        yield from pool.imap_unordered(_play_in_worker, todo)


def run(spec: RunSpec, tasks: List[dict], client, logs_dir: Path,
        game_factory: Callable[[str], AlfWorldGame], limit: Optional[int] = None,
        verbose: bool = True, parallel: int = 1) -> List[GameStats]:
    log_path = run_log_path(logs_dir, spec.run_id)
    done_ids = completed_games(log_path, max_steps=spec.max_steps)
    if limit is not None:
        tasks = tasks[:limit]
    todo = [t for t in tasks if t["game_id"] not in done_ids]
    if verbose:
        print(f"[{spec.run_id}] {len(done_ids)} games already logged, {len(todo)} to play"
              + (f", {parallel} at a time" if parallel > 1 else ""), flush=True)
    stats = []
    for i, (task, records, wall) in enumerate(_results(todo, client, spec, game_factory, parallel), 1):
        append_game(log_path, records, max_steps=spec.max_steps)
        s = GameStats(task["game_id"], len(records), records[-1].success, wall,
                      sum(r.latency_s for r in records), sum(r.output_tokens for r in records),
                      sum(r.thinking_tokens for r in records))
        stats.append(s)
        if verbose:
            print(f"[{spec.run_id}] {i}/{len(todo)} {task['game_id'].split('/')[1]} "
                  f"steps={s.steps} success={s.success} {wall:.1f}s", flush=True)
    return stats


# ----------------------------------------------------------------------------- mock model

_SEE = re.compile(r"you see (.*?)\.", re.S)


def mock_policy(messages) -> str:
    """Visits receptacles from the room description in order; every 7th turn it
    answers in a bad format and every 5th it issues an invalid command, so all harness
    paths are exercised. Deterministic."""
    first = messages[1]["content"]
    m = _SEE.search(first)
    receps = [r.strip().removeprefix("and ").removeprefix("a ").removeprefix("an ").strip()
              for r in (m.group(1).split(",") if m else [])]
    receps = [r for r in receps if r] or ["desk 1"]
    turn = sum(1 for x in messages if x["role"] == "assistant")
    omitted = re.search(r"\[(\d+) earlier steps omitted\]", first)
    turn += int(omitted.group(1)) if omitted else 0
    if turn % 7 == 6:
        return "I am not sure what to do."
    if turn % 5 == 4:
        return format_turn("I try something.", "take unicorn 1 from moon 1")
    return format_turn("I search the room.", f"go to {receps[turn % len(receps)]}")


# ----------------------------------------------------------------------------- CLI


THINKING_MODES = ("on", "off", "after_error")


def model_label(model_key: str, thinking, budget: Optional[int] = None) -> str:
    """Log label: qwen3-8b-think / -nothink / -think-after-error, plus -b<budget>."""
    if thinking is None:
        label = model_key
    elif thinking == "after_error":
        label = f"{model_key}-think-after-error"
    else:
        label = f"{model_key}-{'think' if thinking else 'nothink'}"
    return f"{label}-b{budget}" if budget is not None else label


def build_client(args, models_cfg: dict, base_cfg: dict):
    if args.mock:
        return MockClient(mock_policy), "mock", {"mock": True}
    m = models_cfg["models"][args.model]
    mode = getattr(args, "thinking", None)
    budget = getattr(args, "thinking_budget", None)
    if m.get("thinking_switch"):
        if mode is None:
            raise SystemExit(f"{args.model} has a thinking switch: pass --thinking on|off|after_error")
    elif mode is not None:
        raise SystemExit(f"{args.model} has no thinking switch; drop --thinking")
    if budget is not None and mode not in ("on", "after_error"):
        raise SystemExit("--thinking-budget needs --thinking on or after_error")
    thinking = None if mode is None else (mode == "on")   # client default; after_error switches per call
    s = models_cfg["sampling"]
    max_tokens = s["max_tokens_thinking"] if thinking else s["max_tokens"]
    served = args.served_name or m.get("served_name", args.model)
    client = OpenAIChatClient(
        base_url=args.base_url or f"http://localhost:{models_cfg['serving']['port']}/v1",
        model=served, max_tokens=s["max_tokens"], temperature=s["temperature"], top_p=s["top_p"],
        seed=base_cfg["seed"], enable_thinking=thinking, thinking_max_tokens=s["max_tokens_thinking"],
        thinking_budget=budget, answer_max_tokens=s["max_tokens"],
    )
    sampling = {"served_model": served, "max_tokens": max_tokens, "temperature": s["temperature"],
                "top_p": s["top_p"], "seed": base_cfg["seed"], "enable_thinking": thinking}
    if mode == "after_error":
        client = AfterErrorThinkingClient(client)
        sampling.update(thinking_mode="after_error", max_tokens_thinking=s["max_tokens_thinking"])
    if budget is not None:
        sampling["thinking_budget"] = budget
    label = model_label(args.model, "after_error" if mode == "after_error" else thinking, budget)
    return client, label, sampling


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen2.5-7b", help="key in configs/models.yaml")
    ap.add_argument("--thinking", choices=THINKING_MODES, default=None,
                    help="models with a thinking switch only; after_error = think only after a mistake")
    ap.add_argument("--thinking-budget", type=int, default=None,
                    help="max thinking tokens per step; then the block is closed and the model answers")
    ap.add_argument("--setting", choices=["normal", "forced_error"], required=True)
    ap.add_argument("--tasks", required=True, help="task list JSON (data/tasks/...)")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--limit", type=int, default=None, help="play only the first N games of the list")
    ap.add_argument("--parallel", type=int, default=1,
                    help="games played at once (separate processes; vLLM batches them). Not part of "
                         "run_config, so a run can be resumed with another value")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--served-name", default=None, help="model name the server uses (default from config)")
    ap.add_argument("--mock", action="store_true", help="scripted mock model, no server (CPU dry run)")
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "base.yaml"))
    ap.add_argument("--models-config", default=str(REPO_ROOT / "configs" / "models.yaml"))
    ap.add_argument("--alfworld-data", default=None)
    args = ap.parse_args(argv)

    base_cfg = yaml.safe_load(open(args.config))
    models_cfg = yaml.safe_load(open(args.models_config))
    tasks = load_task_list(args.tasks)
    client, label, sampling = build_client(args, models_cfg, base_cfg)
    spec = RunSpec(args.run_id, label, args.setting, base_cfg["max_steps"], base_cfg["window_turns"],
                   tasks["forced_action"])
    logs_dir = REPO_ROOT / base_cfg["paths"]["logs_dir"]
    check_run_config(logs_dir / args.run_id, {
        **asdict(spec), "tasks": Path(args.tasks).name, "task_list_name": tasks["name"],
        "sampling": sampling, "prompt_version": PROMPT_VERSION, "schema_version": SCHEMA_VERSION,
    })

    def factory(game_id):
        return AlfWorldGame(game_id, base_cfg["max_steps"], data_root=args.alfworld_data)

    stats = run(spec, tasks["games"], client, logs_dir, factory, limit=args.limit, parallel=args.parallel)
    if stats:
        n = len(stats)
        print(f"[{args.run_id}] played {n} games, solved {sum(s.success for s in stats)}, "
              f"{sum(s.wall_s for s in stats) / n / 60:.2f} min/game")


if __name__ == "__main__":
    sys.exit(main())
