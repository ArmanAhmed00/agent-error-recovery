"""Thinking modes: per-call switch, thinking only after a mistake, thinking budget (CPU, fake server)."""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import yaml

from src.harness.client import AfterErrorThinkingClient, MockClient, OpenAIChatClient
from src.harness.run import build_client, model_label
from src.prompt import FORMAT_ERROR_OBSERVATION
from src.tasks import REPO_ROOT

SYSTEM = {"role": "system", "content": "s"}
TASK = {"role": "user", "content": "Your task is to: x"}


def turn(obs):
    return [{"role": "assistant", "content": "Thought: t\nAction: go to desk 1"}, {"role": "user", "content": obs}]


def test_after_error_switch():
    c = MockClient(lambda m: "Thought: t\nAction: look")
    agent = AfterErrorThinkingClient(c)
    agent.complete([SYSTEM, TASK])
    agent.complete([SYSTEM, TASK] + turn("You arrive at desk 1."))
    agent.complete([SYSTEM, TASK] + turn("Nothing happens."))
    agent.complete([SYSTEM, TASK] + turn(FORMAT_ERROR_OBSERVATION))
    agent.complete([SYSTEM, TASK] + turn("Nothing happens.") + turn("You arrive at desk 1."))
    assert c.thinking_flags == [False, False, True, True, False]


def test_model_labels():
    assert model_label("qwen2.5-7b", None) == "qwen2.5-7b"
    assert model_label("qwen3-8b", True) == "qwen3-8b-think"
    assert model_label("qwen3-8b", False) == "qwen3-8b-nothink"
    assert model_label("qwen3-8b", "after_error") == "qwen3-8b-think-after-error"
    assert model_label("qwen3-8b", True, 512) == "qwen3-8b-think-b512"


def args(**kw):
    d = dict(mock=False, model="qwen3-8b", thinking=None, thinking_budget=None, served_name=None, base_url=None)
    d.update(kw)
    return argparse.Namespace(**d)


MODELS = yaml.safe_load(open(REPO_ROOT / "configs" / "models.yaml"))
BASE = {"seed": 42}


def test_build_client_modes():
    c, label, sampling = build_client(args(thinking="off"), MODELS, BASE)
    assert label == "qwen3-8b-nothink" and c.enable_thinking is False and sampling["max_tokens"] == 256
    assert "thinking_mode" not in sampling and "thinking_budget" not in sampling   # unchanged run_config
    c, label, sampling = build_client(args(thinking="on"), MODELS, BASE)
    assert label == "qwen3-8b-think" and c.thinking_max_tokens == 4096 and sampling["max_tokens"] == 4096
    c, label, sampling = build_client(args(thinking="after_error"), MODELS, BASE)
    assert isinstance(c, AfterErrorThinkingClient) and c.client.enable_thinking is False
    assert label == "qwen3-8b-think-after-error" and sampling["thinking_mode"] == "after_error"
    c, label, sampling = build_client(args(thinking="on", thinking_budget=512), MODELS, BASE)
    assert label == "qwen3-8b-think-b512" and c.thinking_budget == 512 and sampling["thinking_budget"] == 512


def test_build_client_refuses_bad_combinations():
    with pytest.raises(SystemExit):
        build_client(args(), MODELS, BASE)                                    # qwen3 needs a mode
    with pytest.raises(SystemExit):
        build_client(args(model="qwen2.5-7b", thinking="on"), MODELS, BASE)   # no switch
    with pytest.raises(SystemExit):
        build_client(args(thinking="off", thinking_budget=512), MODELS, BASE)


class _FakeVLLM(BaseHTTPRequestHandler):
    requests = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append((self.path, body))
        if self.path == "/v1/chat/completions":
            if body.get("continue_final_message"):
                out = {"choices": [{"message": {"content": "Thought: go.\nAction: look"}}],
                       "usage": {"prompt_tokens": 150, "completion_tokens": 8}}
            else:  # thinking that runs out of budget: the block is still open
                out = {"choices": [{"message": {"content": "<think>\nhmm " + "x " * 50}}],
                       "usage": {"prompt_tokens": 100, "completion_tokens": body["max_tokens"]}}
        else:
            out = {"count": len(body["prompt"].split())}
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


def test_budget_closes_the_block_and_continues(fake_vllm):
    c = OpenAIChatClient(fake_vllm, "qwen3-8b", max_tokens=256, enable_thinking=True,
                         thinking_max_tokens=4096, thinking_budget=512, answer_max_tokens=256)
    msgs = [SYSTEM, TASK]
    comp = c.complete(msgs)
    assert comp.content == "Thought: go.\nAction: look"
    assert (comp.prompt_tokens, comp.output_tokens, comp.thinking_tokens) == (100, 520, 512)
    (p1, b1), (p2, b2) = _FakeVLLM.requests
    assert b1["max_tokens"] == 512 and b1["chat_template_kwargs"] == {"enable_thinking": True}
    assert "continue_final_message" not in b1
    assert b2["continue_final_message"] is True and b2["add_generation_prompt"] is False
    assert b2["max_tokens"] == 256 and b2["messages"][:-1] == msgs
    assert b2["messages"][-1]["role"] == "assistant" and b2["messages"][-1]["content"].endswith("\n</think>\n\n")


def test_per_call_override_and_no_budget_when_thinking_is_off(fake_vllm):
    c = OpenAIChatClient(fake_vllm, "qwen3-8b", max_tokens=256, enable_thinking=False,
                         thinking_max_tokens=4096, thinking_budget=512)
    c.complete([SYSTEM, TASK])
    assert _FakeVLLM.requests[0][1]["max_tokens"] == 256
    assert _FakeVLLM.requests[0][1]["chat_template_kwargs"] == {"enable_thinking": False}
