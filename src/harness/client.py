"""Model clients: an OpenAI-compatible HTTP client for vLLM, and a mock for CPU tests.

Thinking: the server runs WITHOUT a reasoning parser, so a Qwen3 completion in thinking
mode arrives as "<think>...</think>answer" in ``content``. Thinking tokens are counted
by sending the thinking text to vLLM's ``/tokenize`` endpoint; ``output_tokens`` is the
server's ``completion_tokens`` (thinking included). If the thinking block never closes
(max_tokens hit), every completion token is counted as thinking.

Thinking budget (``thinking_budget=N``): the first request may think for at most N tokens.
If the block is still open, the client closes it ("\\n</think>\\n\\n") and asks the server
to continue that same assistant message (``continue_final_message``) for at most
``answer_max_tokens`` tokens, so every step still ends with an answer. Both requests'
completion tokens are counted; the N budget tokens count as thinking.

Thinking per call: ``complete(messages, enable_thinking=...)`` overrides the client's
default; ``AfterErrorThinkingClient`` uses that to think only on the step right after an
invalid action or a format error (the "think after a mistake" agent).
"""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

from src.prompt import strip_thinking

_UNSET = object()  # "use the client's default" for complete(enable_thinking=...)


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
        thinking_max_tokens: Optional[int] = None,
        thinking_budget: Optional[int] = None,
        answer_max_tokens: int = 256,
    ):
        """max_tokens applies to calls without thinking; thinking_max_tokens (default:
        max_tokens) to calls with thinking on; thinking_budget caps the thinking itself
        (see the module docstring) and answer_max_tokens the forced answer after it."""
        self.base_url = base_url.rstrip("/")
        self.root_url = self.base_url[: -len("/v1")] if self.base_url.endswith("/v1") else self.base_url
        self.model, self.max_tokens = model, max_tokens
        self.temperature, self.top_p, self.seed = temperature, top_p, seed
        self.enable_thinking, self.timeout, self.retries = enable_thinking, timeout, retries
        self.thinking_max_tokens = thinking_max_tokens or max_tokens
        self.thinking_budget, self.answer_max_tokens = thinking_budget, answer_max_tokens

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

    def _chat(self, payload: dict):
        t0 = time.perf_counter()
        resp = self._with_retries(lambda: _post(f"{self.base_url}/chat/completions", payload, self.timeout))
        return resp, time.perf_counter() - t0

    def complete(self, messages: List[Dict[str, str]], enable_thinking=_UNSET) -> Completion:
        thinking = self.enable_thinking if enable_thinking is _UNSET else enable_thinking
        budget = self.thinking_budget if thinking else None
        if budget is not None:
            max_tokens = budget
        else:
            max_tokens = self.thinking_max_tokens if thinking else self.max_tokens
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "seed": self.seed,
        }
        if thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": thinking}
        resp, latency = self._chat(payload)
        raw = resp["choices"][0]["message"].get("content") or ""
        usage = resp["usage"]
        prompt_tokens, output_tokens = int(usage["prompt_tokens"]), int(usage["completion_tokens"])
        thinking_text, open_block = split_thinking(raw)
        cut = resp["choices"][0].get("finish_reason") == "length"

        if budget is not None and (open_block or cut):
            # Budget spent: close the block if it is still open (or keep the closed thought
            # and the cut answer) and let the model finish its answer in the same message.
            closed = raw + "\n</think>\n\n" if open_block else raw
            cont = dict(payload, messages=list(messages) + [{"role": "assistant", "content": closed}],
                        max_tokens=self.answer_max_tokens, add_generation_prompt=False,
                        continue_final_message=True)
            resp2, latency2 = self._chat(cont)
            answer = resp2["choices"][0]["message"].get("content") or ""
            more = int(resp2["usage"]["completion_tokens"])
            thinking_tokens = output_tokens if open_block else min(self.count_tokens(thinking_text), output_tokens)
            return Completion(closed + answer, prompt_tokens, output_tokens + more, thinking_tokens,
                              latency + latency2)

        if open_block:
            thinking_tokens = output_tokens
        else:
            thinking_tokens = min(self.count_tokens(thinking_text), output_tokens)
        return Completion(raw, prompt_tokens, output_tokens, thinking_tokens, latency)


THINK_AFTER = ("Nothing happens.",)


class AfterErrorThinkingClient:
    """Thinks only on the step that follows an invalid action or a format error.

    Decides from the prompt itself: thinking is switched on when the last observation
    (the last user message) is ALFWorld's "Nothing happens." or the harness's
    format-error message; otherwise it is off. Forced errors count too (their
    observation is "Nothing happens.").
    """

    def __init__(self, client):
        self.client = client

    @staticmethod
    def after_error(messages: List[Dict[str, str]]) -> bool:
        from src.prompt import FORMAT_ERROR_OBSERVATION

        if len(messages) < 3 or messages[-1]["role"] != "user":  # the first step follows the task, not an error
            return False
        last = messages[-1]["content"].strip()
        return last in THINK_AFTER or last == FORMAT_ERROR_OBSERVATION

    def complete(self, messages: List[Dict[str, str]]) -> Completion:
        return self.client.complete(messages, enable_thinking=self.after_error(messages))


class MockClient:
    """Deterministic stand-in for a model, for CPU tests of the harness.

    ``policy(messages) -> str`` produces each completion. Token counts are word counts.
    """

    def __init__(self, policy: Callable[[List[Dict[str, str]]], str]):
        self.policy = policy
        self.calls: List[List[Dict[str, str]]] = []
        self.thinking_flags: List[Optional[bool]] = []   # enable_thinking per call (None: default)

    def complete(self, messages: List[Dict[str, str]], enable_thinking=None) -> Completion:
        self.calls.append(messages)
        self.thinking_flags.append(enable_thinking)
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
