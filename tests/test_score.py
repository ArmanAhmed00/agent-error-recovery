"""Evaluator tests on hand-made logs (tests/fake_logs, step limit 8). Every expected
number below is worked out by hand from the step lists in make_fake_logs.py."""

import json
import math
from pathlib import Path

import pytest

from src.eval.score import score_games, score_log, summarize
from src.schema import validate_log

FAKE = Path(__file__).parent / "fake_logs"
NAN = float("nan")


def games(name):
    return {g.game_id: g for g in score_games(validate_log(FAKE / name, max_steps=8))}


def test_fake_logs_are_up_to_date():
    import subprocess, sys, tempfile, shutil
    with tempfile.TemporaryDirectory() as d:
        shutil.copy(FAKE / "make_fake_logs.py", d)
        # regenerate into a temp copy and compare
        src = (FAKE / "make_fake_logs.py").read_text().replace(
            "sys.path.insert(0, str(Path(__file__).resolve().parents[2]))",
            f"sys.path.insert(0, {str(FAKE.parents[1])!r})")
        Path(d, "make_fake_logs.py").write_text(src)
        subprocess.run([sys.executable, str(Path(d, "make_fake_logs.py"))], check=True, capture_output=True)
        for name in ("normal.jsonl", "forced.jsonl"):
            assert Path(d, name).read_text() == (FAKE / name).read_text(), f"rerun make_fake_logs.py ({name})"


# fields: success, steps, natural_errors, format_errors, forced_errors, natural_corrected, forced_corrected,
#         recovered_natural, recovered_forced, invalid_with_action, repetitions, loops
NORMAL_EXPECTED = {
    "g1_clean_win":                  (True, 3, 0, 0, 0, 0, 0, None, None, 0, 0, 0),
    "g2_error_corrected_win":        (True, 4, 1, 0, 0, 1, 0, True, None, 1, 0, 0),
    "g3_format_errors":              (False, 8, 2, 2, 0, 2, 0, False, None, 0, 0, 0),
    "g4_repeat_loop":                (False, 8, 3, 0, 0, 2, 0, False, None, 3, 2, 1),
    "g5_same_action_not_correction": (True, 5, 1, 0, 0, 0, 0, True, None, 1, 0, 1),
    "g6_error_last_step":            (False, 8, 1, 0, 0, 0, 0, False, None, 1, 0, 0),
}
FORCED_EXPECTED = {
    "f1_forced_corrected_win":  (True, 5, 0, 0, 1, 0, 1, None, True, 1, 0, 0),
    "f2_forced_repeated_fail":  (False, 8, 2, 0, 1, 2, 0, False, False, 3, 2, 1),
    "f3_won_before_forced":     (True, 2, 0, 0, 0, 0, 0, None, None, 0, 0, 0),
    "f4_forced_then_format":    (True, 7, 1, 1, 1, 1, 1, True, True, 1, 0, 0),
}
FIELDS = ("success", "steps", "natural_errors", "format_errors", "forced_errors", "natural_corrected",
          "forced_corrected", "recovered_natural", "recovered_forced", "invalid_with_action", "repetitions", "loops")


@pytest.mark.parametrize("log, expected", [("normal.jsonl", NORMAL_EXPECTED), ("forced.jsonl", FORCED_EXPECTED)])
def test_per_game_exact(log, expected):
    got = games(log)
    assert set(got) == set(expected)
    for gid, exp in expected.items():
        assert tuple(getattr(got[gid], f) for f in FIELDS) == exp, gid
        g = got[gid]
        assert (g.prompt_tokens, g.output_tokens, g.thinking_tokens) == (100 * g.steps, 10 * g.steps, 2 * g.steps)


def check(metrics, expected):
    for k, v in expected.items():
        got = metrics[k]["value"]
        if isinstance(v, float) and math.isnan(v):
            assert math.isnan(got), k
        else:
            assert got == pytest.approx(v), k


def test_run_metrics_normal():
    s = summarize(list(games("normal.jsonl").values()))
    assert (s["games"], s["solved"], s["natural_errors"], s["format_errors"], s["forced_errors"]) == (6, 3, 8, 2, 0)
    assert (s["natural_corrected"], s["repetitions"], s["loops"]) == (5, 2, 2)
    assert (s["games_with_natural_error"], s["games_with_forced_error"]) == (5, 0)
    check(s["metrics"], {
        "success_rate": 3 / 6, "error_rate": 8 / 36, "format_error_rate": 2 / 36,
        "self_correction_rate_natural": 5 / 8, "self_correction_rate_forced": NAN,
        "recovery_rate_natural": 2 / 5, "recovery_rate_forced": NAN,
        "repetition_rate": 2 / 6, "loop_game_rate": 2 / 6, "mean_steps": 36 / 6,
        "mean_tokens": 110 * 36 / 6, "mean_output_tokens": 10 * 36 / 6, "mean_thinking_tokens": 2 * 36 / 6,
    })


def test_run_metrics_forced():
    s = summarize(list(games("forced.jsonl").values()))
    assert (s["games"], s["solved"], s["natural_errors"], s["format_errors"], s["forced_errors"]) == (4, 3, 3, 1, 3)
    assert (s["natural_corrected"], s["forced_corrected"], s["repetitions"], s["loops"]) == (3, 2, 2, 1)
    assert (s["games_with_natural_error"], s["games_with_forced_error"]) == (2, 3)
    check(s["metrics"], {
        "success_rate": 3 / 4, "error_rate": 3 / 22, "format_error_rate": 1 / 22,
        "self_correction_rate_natural": 3 / 3, "self_correction_rate_forced": 2 / 3,
        "recovery_rate_natural": 1 / 2, "recovery_rate_forced": 2 / 3,
        "repetition_rate": 2 / 5, "loop_game_rate": 1 / 4, "mean_steps": 22 / 4,
    })


def test_bootstrap_cis():
    g = list(games("normal.jsonl").values())
    a, b = summarize(g), summarize(g)
    assert json.dumps(a) == json.dumps(b)  # seeded: identical (json, because NaN != NaN)
    for k, v in a["metrics"].items():
        lo, hi = v["ci95"]
        if not math.isnan(v["value"]):
            assert lo <= v["value"] + 1e-9 and v["value"] <= hi + 1e-9, k
    # identical games -> zero-width interval
    same = summarize([g[0]] * 10)
    assert same["metrics"]["success_rate"]["ci95"] == [1.0, 1.0]
    # interval width shrinks with more games
    wide = a["metrics"]["success_rate"]["ci95"]
    narrow = summarize(g * 20)["metrics"]["success_rate"]["ci95"]
    assert narrow[1] - narrow[0] < wide[1] - wide[0]


def test_score_log_writes_outputs(tmp_path):
    import shutil
    p = tmp_path / "run" / "steps.jsonl"
    p.parent.mkdir()
    shutil.copy(FAKE / "forced.jsonl", p)
    per_game, s = score_log(p, max_steps=8)
    assert len(per_game) == 4 and s["setting"] == "forced_error"
    assert json.loads((tmp_path / "run" / "score" / "summary.json").read_text())["games"] == 4
    assert (tmp_path / "run" / "score" / "per_game.csv").exists()
