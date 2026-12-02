"""Step-log schema shared by the harness (writer) and the evaluator (reader).

A run lives in ``logs/<run_id>/steps.jsonl``: one JSON object per line, one line per
agent step. Games are written whole (see ``append_game``), so a crash can never
leave a half-written game behind; resuming a run simply skips ``completed_games``.

Field semantics
---------------
step            0-based index of the agent turn within the game (0 .. max_steps-1).
thought         text after "Thought:" in the model output; None if missing.
action          the command actually sent to ALFWorld. On a forced-error step this
                is the injected command, not the model's. None only on a format error
                (nothing was sent to the env).
observation     what the agent saw next: the env feedback, or the fixed format-error
                message from ``src.prompt`` when nothing could be parsed.
raw_output      the model's full completion text for this step (content only; the
                hidden reasoning of thinking models is not stored, only counted).
valid_action    False if ALFWorld answered "Nothing happens.", on a format error, and
                on a forced-error step.
format_error    True if the model output had no parseable "Action:" line.
forced_error    True on the single step per game where the harness replaced the
                model's action with a fixed invalid one (setting == "forced_error").
prompt_tokens   prompt tokens for this call (as reported by the server).
output_tokens   all completion tokens, INCLUDING thinking tokens.
thinking_tokens completion tokens spent inside the thinking block (0 if none).
latency_s       wall-clock seconds for the model call.
done / success  ALFWorld's done / won flags after this step.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, List, Literal, Optional, Sequence, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

SCHEMA_VERSION = 1
DEFAULT_MAX_STEPS = 50

Setting = Literal["normal", "forced_error"]
PathLike = Union[str, os.PathLike]


class LogValidationError(ValueError):
    """Raised when a log line or a log file breaks the schema."""


class StepRecord(BaseModel):
    """One agent step. Strict: no extra fields, no type coercion (e.g. 0/1 for bools)."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    run_id: str = Field(min_length=1)
    model: str = Field(min_length=1)
    setting: Setting
    game_id: str = Field(min_length=1)
    step: int = Field(ge=0)

    thought: Optional[str]
    action: Optional[str]
    observation: str
    raw_output: str

    valid_action: bool
    format_error: bool
    forced_error: bool

    prompt_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    thinking_tokens: int = Field(ge=0)
    latency_s: float = Field(ge=0, allow_inf_nan=False)

    done: bool
    success: bool

    @model_validator(mode="after")
    def _consistent(self) -> "StepRecord":
        if self.format_error:
            if self.action is not None:
                raise ValueError("format_error=True requires action=None (nothing was sent)")
            if self.valid_action:
                raise ValueError("format_error=True requires valid_action=False")
            if self.forced_error:
                raise ValueError("a step cannot be both format_error and forced_error")
        elif self.action is None:
            raise ValueError("action=None is only allowed on a format error")
        if self.action is not None and not self.action.strip():
            raise ValueError("action must not be blank")

        if self.forced_error:
            if self.setting != "forced_error":
                raise ValueError("forced_error=True requires setting='forced_error'")
            if self.valid_action:
                raise ValueError("forced_error=True requires valid_action=False")

        if self.thinking_tokens > self.output_tokens:
            raise ValueError("thinking_tokens cannot exceed output_tokens (which include them)")
        if self.success and not self.done:
            raise ValueError("success=True requires done=True")
        return self

    def to_json(self) -> str:
        return self.model_dump_json()


# --------------------------------------------------------------------------- reading


def _parse_line(line: str, where: str) -> StepRecord:
    try:
        return StepRecord.model_validate_json(line)
    except ValidationError as exc:
        raise LogValidationError(f"{where}: {exc}") from None


def _check_game(records: Sequence[StepRecord], max_steps: int, where: str) -> None:
    """Checks that ``records`` are exactly one finished game, in order."""
    game_id = records[0].game_id
    for i, r in enumerate(records):
        if r.game_id != game_id:
            raise LogValidationError(f"{where}: mixed game_ids {game_id!r} and {r.game_id!r}")
        if r.step != i:
            raise LogValidationError(
                f"{where}: game {game_id!r} expected step {i}, got {r.step} "
                "(steps must be 0,1,2,... with no gaps or repeats)"
            )
        if r.done and i != len(records) - 1:
            raise LogValidationError(f"{where}: game {game_id!r} has steps after done=True (step {i})")
    if len(records) > max_steps:
        raise LogValidationError(f"{where}: game {game_id!r} has {len(records)} steps > max_steps={max_steps}")
    if not records[-1].done and len(records) != max_steps:
        raise LogValidationError(
            f"{where}: game {game_id!r} is unfinished: last step {records[-1].step} "
            f"is not done and the step limit ({max_steps}) was not reached"
        )
    n_forced = sum(r.forced_error for r in records)
    if n_forced > 1:
        raise LogValidationError(f"{where}: game {game_id!r} has {n_forced} forced errors (max 1)")


def validate_log(path: PathLike, max_steps: int = DEFAULT_MAX_STEPS) -> List[StepRecord]:
    """Validates a steps.jsonl file and returns its records.

    Raises LogValidationError (naming the line) on: a blank or non-JSON line, any
    schema violation, a run_id/model/setting that differs from the first line, a game
    whose lines are not contiguous, steps that are not 0..n-1, steps after done, an
    unfinished game, a game longer than ``max_steps``, or more than one forced error
    in a game. An empty file is an error too.
    """
    path = Path(path)
    records: List[StepRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            where = f"{path}:{lineno}"
            if not line.strip():
                raise LogValidationError(f"{where}: blank line")
            records.append(_parse_line(line, where))
    if not records:
        raise LogValidationError(f"{path}: empty log")

    first = records[0]
    for lineno, r in enumerate(records, start=1):
        for key in ("run_id", "model", "setting"):
            if getattr(r, key) != getattr(first, key):
                raise LogValidationError(
                    f"{path}:{lineno}: {key}={getattr(r, key)!r} differs from first line ({getattr(first, key)!r})"
                )

    seen: set = set()
    start = 0
    for i in range(1, len(records) + 1):
        if i == len(records) or records[i].game_id != records[start].game_id:
            gid = records[start].game_id
            if gid in seen:
                raise LogValidationError(f"{path}:{start + 1}: game {gid!r} appears in two separate blocks")
            seen.add(gid)
            _check_game(records[start:i], max_steps, f"{path}:{start + 1}")
            start = i
    return records


def completed_games(path: PathLike, max_steps: int = DEFAULT_MAX_STEPS) -> set:
    """game_ids already in the log (empty set if the log does not exist yet)."""
    path = Path(path)
    if not path.exists():
        return set()
    return {r.game_id for r in validate_log(path, max_steps=max_steps)}


# --------------------------------------------------------------------------- writing


def append_game(path: PathLike, records: Iterable[StepRecord], max_steps: int = DEFAULT_MAX_STEPS) -> None:
    """Appends one finished game to the log in a single write. Never truncates.

    Refuses a game that is already logged or whose run_id/model/setting does not
    match the existing file, so a run can only ever grow.
    """
    path = Path(path)
    records = list(records)
    if not records:
        raise LogValidationError("append_game: no records")
    _check_game(records, max_steps, "append_game")

    if path.exists() and path.stat().st_size > 0:
        existing = validate_log(path, max_steps=max_steps)
        head = existing[0]
        for key in ("run_id", "model", "setting"):
            if getattr(records[0], key) != getattr(head, key):
                raise LogValidationError(
                    f"append_game: {key}={getattr(records[0], key)!r} does not match log ({getattr(head, key)!r})"
                )
        if records[0].game_id in {r.game_id for r in existing}:
            raise LogValidationError(f"append_game: game {records[0].game_id!r} is already in {path}")
    else:
        for r in records[1:]:
            for key in ("run_id", "model", "setting"):
                if getattr(r, key) != getattr(records[0], key):
                    raise LogValidationError(f"append_game: records disagree on {key}")

    path.parent.mkdir(parents=True, exist_ok=True)
    blob = "".join(r.to_json() + "\n" for r in records)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(blob)
        fh.flush()
        os.fsync(fh.fileno())


def run_log_path(logs_dir: PathLike, run_id: str) -> Path:
    """logs/<run_id>/steps.jsonl"""
    return Path(logs_dir) / run_id / "steps.jsonl"


if __name__ == "__main__":  # python -m src.schema logs/<run_id>/steps.jsonl
    import sys

    for p in sys.argv[1:]:
        recs = validate_log(p)
        print(json.dumps({"path": p, "steps": len(recs), "games": len({r.game_id for r in recs})}))
