"""Model clients: an OpenAI-compatible HTTP client for vLLM, and a mock for CPU tests.

Thinking: the server runs WITHOUT a reasoning parser, so a Qwen3 completion in thinking
mode arrives as "<think>...</think>answer" in ``content``. Thinking tokens are counted
by sending the thinking text to vLLM's ``/tokenize`` endpoint; ``output_tokens`` is the
server's ``completion_tokens`` (thinking included). If the thinking block never closes
(max_tokens hit), every completion token is counted as thinking.
"""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

from src.prompt import strip_thinking


@dataclass
class Completion:
    raw: str                 # full completion text, thinking block included
    prompt_tokens: int
    output_tokens: int       # includes thinking tokens
    thinking_tokens: int
    latency_s: float

    @property
    def content(self) -> str:
        """What gets logged as raw_output: the completion without its thinking block."""
        return strip_thinking(self.raw)


def split_thinking(raw: str):
    """(thinking_text, has_open_block). thinking_text is '' when there is no thinking."""
    low = raw.lower()
    end = low.find("</think>")
    if end != -1:
        start = low.find("<think>")
        start = start + len("<think>") if start != -1 and start < end else 0
        return raw[start:end], False
    start = low.find("<think>")
    if start != -1:
        return raw[start + len("<think>"):], True
    return "", False


def _post(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


class OpenAIChatClient:
    """Chat completions against a vLLM OpenAI-compatible server (stdlib only)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        enable_thinking: Optional[bool] = None,
        timeout: float = 600.0,
        retries: int = 3,
    ):
        self.base_url = base_url.rstrip("/")
        self.root_url = self.base_url[: -len("/v1")] if self.base_url.endswith("/v1") else self.base_url
        self.model, self.max_tokens = model, max_tokens
        self.temperature, self.top_p, self.seed = temperature, top_p, seed
        self.enable_thinking, self.timeout, self.retries = enable_thinking, timeout, retries

    def _with_retries(self, fn):
        for attempt in range(self.retries):
            try:
                return fn()
            except OSError:  # connection reset, timeout, HTTP 5xx
                if attempt == self.retries - 1:
                    raise
                time.sleep(2 ** attempt)

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        payload = {"model": self.model, "prompt": text, "add_special_tokens": False}
        return int(self._with_retries(lambda: _post(f"{self.root_url}/tokenize", payload, self.timeout))["count"])

    def complete(self, messages: List[Dict[str, str]]) -> Completion:
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "seed": self.seed,
        }
        if self.enable_thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": self.enable_thinking}
        t0 = time.perf_counter()
        resp = self._with_retries(lambda: _post(f"{self.base_url}/chat/completions", payload, self.timeout))
        latency = time.perf_counter() - t0
        raw = resp["choices"][0]["message"].get("content") or ""
        usage = resp["usage"]
        output_tokens = int(usage["completion_tokens"])
        thinking_text, open_block = split_thinking(raw)
        if open_block:
            thinking_tokens = output_tokens
        else:
            thinking_tokens = min(self.count_tokens(thinking_text), output_tokens)
        return Completion(raw, int(usage["prompt_tokens"]), output_tokens, thinking_tokens, latency)


class MockClient:
    """Deterministic stand-in for a model, for CPU tests of the harness.

    ``policy(messages) -> str`` produces each completion. Token counts are word counts.
    """

    def __init__(self, policy: Callable[[List[Dict[str, str]]], str]):
        self.policy = policy
        self.calls: List[List[Dict[str, str]]] = []

    def complete(self, messages: List[Dict[str, str]]) -> Completion:
        self.calls.append(messages)
        raw = self.policy(messages)
        prompt_tokens = sum(len(m["content"].split()) for m in messages)
        output_tokens = len(raw.split())
        thinking_text, open_block = split_thinking(raw)
        thinking = output_tokens if open_block else min(len(thinking_text.split()), output_tokens)
        return Completion(raw, prompt_tokens, output_tokens, thinking, 0.0)


def scripted_policy(outputs: Sequence[str]):
    """Returns outputs in order, then repeats the last one."""
    outputs = list(outputs)
    state = {"i": 0}

    def policy(_messages):
        out = outputs[min(state["i"], len(outputs) - 1)]
        state["i"] += 1
        return out

    return policy
