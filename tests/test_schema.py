import json

import pytest

from src.schema import (
    LogValidationError,
    StepRecord,
    append_game,
    completed_games,
    run_log_path,
    validate_log,
)


def rec(**kw):
    base = dict(
        run_id="r1", model="qwen2.5-7b", setting="normal", game_id="g1", step=0,
        thought="I look around.", action="look", observation="You are in the middle of a room.",
        raw_output="Thought: I look around.\nAction: look",
        valid_action=True, format_error=False, forced_error=False,
        prompt_tokens=100, output_tokens=12, thinking_tokens=0, latency_s=0.5,
        done=False, success=False,
    )
    base.update(kw)
    return StepRecord(**base)


def game(game_id="g1", n=3, solved=True, **kw):
    out = []
    for i in range(n):
        last = i == n - 1
        out.append(rec(game_id=game_id, step=i, done=last and solved, success=last and solved, **kw))
    return out


def write_lines(path, lines):
    path.write_text("".join(l + "\n" for l in lines), encoding="utf-8")


# ---------------------------------------------------------------- single record


def test_valid_record_roundtrip():
    r = rec()
    assert StepRecord.model_validate_json(r.to_json()) == r


def test_int_latency_accepted():
    assert rec(latency_s=1).latency_s == 1


@pytest.mark.parametrize(
    "kw",
    [
        dict(valid_action=1),                     # no bool coercion
        dict(step="0"),                           # no str->int coercion
        dict(step=-1),
        dict(prompt_tokens=-5),
        dict(latency_s=float("inf")),
        dict(latency_s=float("nan")),
        dict(setting="thinking"),                 # unknown setting
        dict(run_id=""),
        dict(format_error=True),                  # format error but action given
        dict(format_error=True, action=None),     # ... and valid_action still True
        dict(action=None),                        # no action without format error
        dict(action="   "),
        dict(forced_error=True, valid_action=False),                   # forced in normal setting
        dict(forced_error=True, setting="forced_error"),               # forced but valid
        dict(format_error=True, forced_error=True, action=None, valid_action=False, setting="forced_error"),
        dict(thinking_tokens=20, output_tokens=10),
        dict(success=True, done=False),
    ],
)
def test_invalid_record(kw):
    with pytest.raises(ValueError):
        rec(**kw)


def test_extra_field_rejected():
    d = json.loads(rec().to_json())
    d["notes"] = "x"
    with pytest.raises(ValueError):
        StepRecord.model_validate(d)


def test_valid_special_steps():
    rec(format_error=True, action=None, valid_action=False, observation="Invalid format.")
    rec(setting="forced_error", forced_error=True, valid_action=False, action="go to nowhere 1")
    rec(valid_action=False, observation="Nothing happens.")  # natural invalid action


# ---------------------------------------------------------------- validate_log


def test_validate_log_ok(tmp_path):
    p = tmp_path / "steps.jsonl"
    write_lines(p, [r.to_json() for r in game("g1") + game("g2", n=50, solved=False)])
    recs = validate_log(p)
    assert len(recs) == 53
    assert {r.game_id for r in recs} == {"g1", "g2"}


def _bad(tmp_path, lines, match):
    p = tmp_path / "steps.jsonl"
    write_lines(p, lines)
    with pytest.raises(LogValidationError, match=match):
        validate_log(p)


def test_bad_json_line_names_line(tmp_path):
    lines = [r.to_json() for r in game()]
    lines[1] = lines[1][:-10]  # truncated, e.g. crash mid-write
    _bad(tmp_path, lines, r"steps\.jsonl:2")


def test_blank_line(tmp_path):
    lines = [r.to_json() for r in game()]
    lines.insert(1, "")
    _bad(tmp_path, lines, "blank line")


def test_empty_file(tmp_path):
    p = tmp_path / "steps.jsonl"
    p.write_text("")
    with pytest.raises(LogValidationError, match="empty"):
        validate_log(p)


def test_mixed_model(tmp_path):
    lines = [r.to_json() for r in game("g1")] + [r.to_json() for r in game("g2", model="other")]
    _bad(tmp_path, lines, "model=")


def test_step_gap(tmp_path):
    g = game(n=3)
    g[1] = g[1].model_copy(update={"step": 2})
    _bad(tmp_path, [r.to_json() for r in g], "expected step 1")


def test_steps_after_done(tmp_path):
    g = game(n=3)
    g[0] = g[0].model_copy(update={"done": True})
    _bad(tmp_path, [r.to_json() for r in g], "after done")


def test_unfinished_game(tmp_path):
    _bad(tmp_path, [r.to_json() for r in game(n=5, solved=False)], "unfinished")


def test_too_many_steps(tmp_path):
    _bad(tmp_path, [r.to_json() for r in game(n=51)], "max_steps")


def test_interleaved_games(tmp_path):
    a, b = game("g1"), game("g2")
    lines = [a[0].to_json(), b[0].to_json()] + [r.to_json() for r in a[1:] + b[1:]]
    _bad(tmp_path, lines, "unfinished")


def test_game_logged_twice(tmp_path):
    lines = [r.to_json() for r in game("g1") + game("g2") + game("g1")]
    _bad(tmp_path, lines, "two separate blocks")


def test_two_forced_errors(tmp_path):
    g = game(n=3, setting="forced_error")
    for i in (0, 1):
        g[i] = g[i].model_copy(update={"forced_error": True, "valid_action": False})
    # model_copy skips validation; re-validate through JSON
    _bad(tmp_path, [r.to_json() for r in g], "forced errors")


# ---------------------------------------------------------------- append / resume


def test_append_and_resume(tmp_path):
    p = run_log_path(tmp_path / "logs", "r1")
    assert completed_games(p) == set()
    append_game(p, game("g1"))
    append_game(p, game("g2", n=50, solved=False))
    assert completed_games(p) == {"g1", "g2"}
    assert len(validate_log(p)) == 53


def test_append_refuses_duplicate_game(tmp_path):
    p = tmp_path / "steps.jsonl"
    append_game(p, game("g1"))
    before = p.read_text()
    with pytest.raises(LogValidationError, match="already"):
        append_game(p, game("g1"))
    assert p.read_text() == before


def test_append_refuses_other_run(tmp_path):
    p = tmp_path / "steps.jsonl"
    append_game(p, game("g1"))
    with pytest.raises(LogValidationError, match="run_id"):
        append_game(p, game("g2", run_id="r2"))


def test_append_refuses_unfinished_game(tmp_path):
    p = tmp_path / "steps.jsonl"
    with pytest.raises(LogValidationError, match="unfinished"):
        append_game(p, game("g1", n=4, solved=False))
    assert not p.exists()
