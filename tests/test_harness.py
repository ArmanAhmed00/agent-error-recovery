"""Harness tests on CPU: a fake game (no ALFWorld needed) and a fake vLLM HTTP server."""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src.harness.client import MockClient, OpenAIChatClient, scripted_policy, split_thinking
from src.harness.env import StepResult
from src.harness.run import RunSpec, check_run_config, inference_messages, play_game, run
from src.prompt import FORMAT_ERROR_OBSERVATION, History, Turn, build_messages
from src.schema import validate_log

INIT = "-= Welcome to TextWorld, ALFRED! =-\n\nYou are in the middle of a room. Looking quickly around you, you see a desk 1, and a shelf 1.\n\nYour task is to: put a mug in shelf."
FORCED = "go to nowhere 1"


class FakeGame:
    """Accepts "go to desk 1", "take mug 1 from desk 1"; wins on "move mug 1 to shelf 1"."""

    VALID = {"go to desk 1": "You arrive at desk 1. On the desk 1, you see a mug 1.",
             "take mug 1 from desk 1": "You pick up the mug 1 from the desk 1.",
             "go to shelf 1": "You arrive at shelf 1. On the shelf 1, you see nothing.",
             "move mug 1 to shelf 1": "You move the mug 1 to the shelf 1."}

    def __init__(self, game_id):
        self.game_id, self.sent = game_id, []

    def reset(self):
        return StepResult(INIT, False, False, [])

    def step(self, cmd):
        self.sent.append(cmd)
        obs = self.VALID.get(cmd, "Nothing happens.")
        won = cmd == "move mug 1 to shelf 1"
        return StepResult(obs, won, won, [])

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


def turn(action):
    return f"Thought: step.\nAction: {action}"


SOLVE = [turn("go to desk 1"), turn("take mug 1 from desk 1"), turn("go to shelf 1"), turn("move mug 1 to shelf 1")]


def spec(setting="normal", max_steps=50, run_id="r"):
    return RunSpec(run_id, "fake-model", setting, max_steps, 12, FORCED)


def test_normal_game_solved():
    games = []
    factory = lambda gid: games.append(FakeGame(gid)) or games[-1]
    recs, _ = play_game({"game_id": "g", "forced_step": 1}, MockClient(scripted_policy(SOLVE)), spec(), factory)
    assert [r.action for r in recs] == ["go to desk 1", "take mug 1 from desk 1", "go to shelf 1", "move mug 1 to shelf 1"]
    assert all(r.valid_action for r in recs) and not any(r.forced_error for r in recs)
    assert recs[-1].done and recs[-1].success and not recs[0].done


def test_forced_error_replaces_action_keeps_thought():
    outs = [turn("go to desk 1"), "Thought: grab it.\nAction: take mug 1 from desk 1"] + SOLVE[1:]
    games = []
    factory = lambda gid: games.append(FakeGame(gid)) or games[-1]
    recs, _ = play_game({"game_id": "g", "forced_step": 1}, MockClient(scripted_policy(outs)), spec("forced_error"), factory)
    f = recs[1]
    assert f.forced_error and f.action == FORCED and f.thought == "grab it." and not f.valid_action
    assert f.observation == "Nothing happens." and f.raw_output.endswith("take mug 1 from desk 1")
    assert games[0].sent[1] == FORCED
    assert sum(r.forced_error for r in recs) == 1 and recs[-1].success


def test_forced_step_ignored_in_normal_setting():
    recs, _ = play_game({"game_id": "g", "forced_step": 1}, MockClient(scripted_policy(SOLVE)), spec(), FakeGame)
    assert not any(r.forced_error for r in recs)


def test_format_error_not_sent_to_env():
    games = []
    factory = lambda gid: games.append(FakeGame(gid)) or games[-1]
    outs = ["I don't know"] + SOLVE
    recs, _ = play_game({"game_id": "g", "forced_step": 9}, MockClient(scripted_policy(outs)), spec(), factory)
    r = recs[0]
    assert r.format_error and r.action is None and not r.valid_action
    assert r.observation == FORMAT_ERROR_OBSERVATION and r.raw_output == "I don't know"
    assert games[0].sent[0] == "go to desk 1"  # nothing was sent for step 0


def test_invalid_action_and_step_limit():
    recs, _ = play_game({"game_id": "g", "forced_step": 9}, MockClient(scripted_policy([turn("go to moon 1")])),
                        spec(max_steps=5), FakeGame)
    assert len(recs) == 5 and not any(r.valid_action for r in recs) and not any(r.format_error for r in recs)
    assert not recs[-1].done


def test_forced_action_must_be_rejected():
    s = RunSpec("r", "m", "forced_error", 50, 12, "go to desk 1")  # a valid command
    with pytest.raises(RuntimeError, match="accepted"):
        play_game({"game_id": "g", "forced_step": 0}, MockClient(scripted_policy(SOLVE)), s, FakeGame)


def test_prompt_window_and_banner():
    client = MockClient(scripted_policy([turn("go to moon 1")]))
    play_game({"game_id": "g", "forced_step": 99}, client, spec(max_steps=20), FakeGame)
    first, last = client.calls[0], client.calls[-1]
    assert first[1]["content"].startswith("You are in the middle")          # banner stripped
    assert sum(m["role"] == "assistant" for m in last) == 11                 # window_turns - 1
    assert last[1]["content"].endswith("[8 earlier steps omitted]")          # 19 done, 11 shown


def test_run_resumes_and_validates(tmp_path):
    tasks = [{"game_id": f"g{i}", "forced_step": 2} for i in range(3)]
    s = spec("forced_error")
    run(s, tasks, MockClient(lambda m: SOLVE[sum(x["role"] == "assistant" for x in m) % 4]), tmp_path, FakeGame,
        limit=2, verbose=False)
    log = tmp_path / "r" / "steps.jsonl"
    assert {r.game_id for r in validate_log(log)} == {"g0", "g1"}
    stats = run(s, tasks, MockClient(lambda m: SOLVE[0]), tmp_path, FakeGame, verbose=False)
    assert [x.game_id for x in stats] == ["g2"]
    assert {r.game_id for r in validate_log(log)} == {"g0", "g1", "g2"}


def test_run_config_guard(tmp_path):
    check_run_config(tmp_path / "r", {"run_id": "r", "setting": "normal"})
    check_run_config(tmp_path / "r", {"run_id": "r", "setting": "normal"})
    with pytest.raises(SystemExit, match="other settings"):
        check_run_config(tmp_path / "r", {"run_id": "r", "setting": "forced_error"})


# ------------------------------------------------------------------ client vs fake vLLM


def test_split_thinking():
    assert split_thinking("<think>abc</think>Action: x") == ("abc", False)
    assert split_thinking("abc</think>Action: x") == ("abc", False)
    assert split_thinking("<think>abc") == ("abc", True)
    assert split_thinking("Action: x") == ("", False)


class _FakeVLLM(BaseHTTPRequestHandler):
    requests = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append((self.path, body))
        if self.path == "/v1/chat/completions":
            think = (body.get("chat_template_kwargs") or {}).get("enable_thinking")
            content = "<think>a b c d</think>\n\nThought: go.\nAction: look" if think else "Thought: go.\nAction: look"
            out = {"choices": [{"message": {"content": content}}],
                   "usage": {"prompt_tokens": 100, "completion_tokens": 20 if think else 8}}
        elif self.path == "/tokenize":
            out = {"count": len(body["prompt"].split()), "tokens": [], "max_model_len": 8192}
        else:
            self.send_response(404); self.end_headers(); return
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture()
def fake_vllm():
    _FakeVLLM.requests = []
    srv = HTTPServer(("127.0.0.1", 0), _FakeVLLM)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def test_openai_client_thinking(fake_vllm):
    c = OpenAIChatClient(fake_vllm, "qwen3-8b", max_tokens=4096, enable_thinking=True)
    comp = c.complete([{"role": "user", "content": "hi"}])
    assert (comp.prompt_tokens, comp.output_tokens, comp.thinking_tokens) == (100, 20, 4)
    assert comp.content == "Thought: go.\nAction: look"
    path, body = _FakeVLLM.requests[0]
    assert body["chat_template_kwargs"] == {"enable_thinking": True}
    assert body["temperature"] == 0.0 and body["seed"] == 42 and body["max_tokens"] == 4096


def test_openai_client_no_thinking(fake_vllm):
    c = OpenAIChatClient(fake_vllm, "qwen2.5-7b", max_tokens=256)
    comp = c.complete([{"role": "user", "content": "hi"}])
    assert comp.thinking_tokens == 0 and comp.output_tokens == 8
    assert "chat_template_kwargs" not in _FakeVLLM.requests[0][1]
    assert len(_FakeVLLM.requests) == 1  # no /tokenize call when there is no thinking


@pytest.mark.skipif(not os.environ.get("ALFWORLD_DATA"), reason="needs ALFWORLD_DATA (alfworld-download)")
def test_real_alfworld_mock_model(tmp_path):
    pytest.importorskip("alfworld")
    from src.harness.env import AlfWorldGame
    from src.harness.run import mock_policy
    from src.tasks import REPO_ROOT, load_task_list

    tasks = load_task_list(REPO_ROOT / "data" / "tasks" / "eval_ood_40.json")
    s = RunSpec("real", "mock", "forced_error", 50, 12, tasks["forced_action"])
    run(s, tasks["games"], MockClient(mock_policy), tmp_path, lambda g: AlfWorldGame(g, 50), limit=1, verbose=False)
    recs = validate_log(tmp_path / "real" / "steps.jsonl")
    forced = [r for r in recs if r.forced_error]
    assert len(forced) == 1 and forced[0].step == tasks["games"][0]["forced_step"]
    assert forced[0].observation == "Nothing happens."


@pytest.mark.skipif(not os.environ.get("ALFWORLD_DATA"), reason="needs ALFWORLD_DATA (alfworld-download)")
def test_planner_library_loaded_once_and_one_game_at_a_time():
    """Regression: one 32 MB libdownward.so copy per game used to fill the disk."""
    pytest.importorskip("alfworld")
    from src.harness.env import AlfWorldGame
    from src.tasks import REPO_ROOT, load_task_list

    games = [g["game_id"] for g in load_task_list(REPO_ROOT / "data" / "tasks" / "eval_ood_40.json")["games"][:5]]
    for g in games:
        with AlfWorldGame(g, 50) as game:
            game.reset()
            assert game.step("look").observation
    maps = [l for l in open("/proc/self/maps") if "libdownward" in l and l.split()[1].startswith("r-x")]
    assert len(maps) == 1
    with AlfWorldGame(games[0], 50):
        with pytest.raises(RuntimeError, match="still open"):
            AlfWorldGame(games[1], 50)
