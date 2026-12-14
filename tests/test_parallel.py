"""--parallel: several games at once in forked processes, one writer for the log (CPU, fake game)."""

from src.harness.client import MockClient
from src.harness.run import RunSpec, run
from src.schema import validate_log
from tests.test_harness import FORCED, SOLVE, FakeGame


def policy(messages):
    return SOLVE[sum(m["role"] == "assistant" for m in messages) % 4]


def test_parallel_run_logs_every_game_once_and_resumes(tmp_path):
    tasks = [{"game_id": f"g{i}", "forced_step": 1} for i in range(5)]
    spec = RunSpec("p", "fake-model", "forced_error", 50, 12, FORCED)
    stats = run(spec, tasks, MockClient(policy), tmp_path, FakeGame, verbose=False, parallel=3)
    recs = validate_log(tmp_path / "p" / "steps.jsonl")
    assert sorted({r.game_id for r in recs}) == [t["game_id"] for t in tasks]
    assert len(stats) == 5 and sum(r.forced_error for r in recs) == 5
    assert run(spec, tasks, MockClient(policy), tmp_path, FakeGame, verbose=False, parallel=3) == []


def test_parallel_and_sequential_give_the_same_games(tmp_path):
    tasks = [{"game_id": f"g{i}", "forced_step": 2} for i in range(4)]
    for name, par in (("seq", 1), ("par", 4)):
        run(RunSpec(name, "fake-model", "forced_error", 50, 12, FORCED), tasks, MockClient(policy), tmp_path,
            FakeGame, verbose=False, parallel=par)
    key = lambda r: (r.game_id, r.step, r.action, r.observation, r.success)
    seq = sorted(key(r) for r in validate_log(tmp_path / "seq" / "steps.jsonl"))
    par = sorted(key(r) for r in validate_log(tmp_path / "par" / "steps.jsonl"))
    assert seq == par
