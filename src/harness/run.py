"""Agent loop: play a task list with one model and one setting, log every step.

    python -m src.harness.run --model qwen2.5-7b --setting normal \
        --tasks data/tasks/eval_ood_40.json --run-id qwen25_normal_40

    # Qwen3 with thinking on / off
    python -m src.harness.run --model qwen3-8b --thinking on  --setting forced_error ...

    # CPU dry run without a server (scripted mock model)
    python -m src.harness.run --mock --setting forced_error --limit 2 --run-id dryrun ...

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

from src.harness.client import Completion, MockClient, OpenAIChatClient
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


def run(spec: RunSpec, tasks: List[dict], client, logs_dir: Path,
        game_factory: Callable[[str], AlfWorldGame], limit: Optional[int] = None,
        verbose: bool = True) -> List[GameStats]:
    log_path = run_log_path(logs_dir, spec.run_id)
    done_ids = completed_games(log_path, max_steps=spec.max_steps)
    if limit is not None:
        tasks = tasks[:limit]
    todo = [t for t in tasks if t["game_id"] not in done_ids]
    if verbose:
        print(f"[{spec.run_id}] {len(done_ids)} games already logged, {len(todo)} to play", flush=True)
    stats = []
    for i, task in enumerate(todo, 1):
        records, wall = play_game(task, client, spec, game_factory)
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


def model_label(model_key: str, thinking: Optional[bool]) -> str:
    if thinking is None:
        return model_key
    return f"{model_key}-{'think' if thinking else 'nothink'}"


def build_client(args, models_cfg: dict, base_cfg: dict):
    if args.mock:
        return MockClient(mock_policy), "mock", {"mock": True}
    m = models_cfg["models"][args.model]
    thinking = None
    if m.get("thinking_switch"):
        if args.thinking is None:
            raise SystemExit(f"{args.model} has a thinking switch: pass --thinking on|off")
        thinking = args.thinking == "on"
    elif args.thinking is not None:
        raise SystemExit(f"{args.model} has no thinking switch; drop --thinking")
    s = models_cfg["sampling"]
    max_tokens = s["max_tokens_thinking"] if thinking else s["max_tokens"]
    served = args.served_name or m.get("served_name", args.model)
    client = OpenAIChatClient(
        base_url=args.base_url or f"http://localhost:{models_cfg['serving']['port']}/v1",
        model=served, max_tokens=max_tokens, temperature=s["temperature"], top_p=s["top_p"],
        seed=base_cfg["seed"], enable_thinking=thinking,
    )
    sampling = {"served_model": served, "max_tokens": max_tokens, "temperature": s["temperature"],
                "top_p": s["top_p"], "seed": base_cfg["seed"], "enable_thinking": thinking}
    return client, model_label(args.model, thinking), sampling


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen2.5-7b", help="key in configs/models.yaml")
    ap.add_argument("--thinking", choices=["on", "off"], default=None, help="Qwen3 only")
    ap.add_argument("--setting", choices=["normal", "forced_error"], required=True)
    ap.add_argument("--tasks", required=True, help="task list JSON (data/tasks/...)")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--limit", type=int, default=None, help="play only the first N games of the list")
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

    stats = run(spec, tasks["games"], client, logs_dir, factory, limit=args.limit)
    if stats:
        n = len(stats)
        print(f"[{args.run_id}] played {n} games, solved {sum(s.success for s in stats)}, "
              f"{sum(s.wall_s for s in stats) / n / 60:.2f} min/game")


if __name__ == "__main__":
    sys.exit(main())
