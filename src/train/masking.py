"""Tokenization with manual loss masking for chat SFT.

``labels`` are -100 everywhere except on assistant (agent) turns: the system prompt, the
user/observation messages, the chat-template scaffolding ("<|im_start|>assistant\\n")
and padding are all masked. Each assistant turn is labelled from its first content token
through its end-of-turn token ("<|im_end|>"), so the model also learns to stop.

An assistant message with ``"loss": false`` is kept in the text but gets no loss (M3:
the injected error turns). Extra keys such as "loss" are removed before the chat
template is applied.

Two render modes (``mode``):

- "full" (default, Qwen2.5): the whole conversation is rendered with the chat template.
  Spans are found by rendering message prefixes and mapping character offsets to tokens,
  which works for any template in which earlier messages render the same whatever
  follows (true for Qwen2.5; checked below).
- "inference" (Qwen3, whose template renders the LAST assistant turn differently, with
  an empty <think></think> block when thinking is off): the text is exactly what the
  model sees at inference, i.e. the generation prompt for the history
  (``add_generation_prompt=True`` + ``template_kwargs`` such as enable_thinking=False)
  followed by the target turn and its end token. Earlier assistant turns are located
  in that text in order. For Qwen2.5 both modes give the same text and labels.

TRL's assistant_only_loss is not used: Qwen2.5's chat template has no {% generation %} tags.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

IGNORE_INDEX = -100
DEFAULT_TURN_END = "<|im_end|>"
MODES = ("full", "inference")


def _chat(messages: Sequence[dict]) -> List[Dict[str, str]]:
    """role/content only (drops "loss" and any other bookkeeping key)."""
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def assistant_char_spans(messages: Sequence[dict], tokenizer, turn_end: str = DEFAULT_TURN_END,
                         template_kwargs: Optional[dict] = None) -> Tuple[str, List[Tuple[int, int]]]:
    """(rendered text, [(start, end) of each assistant turn incl. its turn_end token])."""
    kw = template_kwargs or {}
    messages = _chat(messages)
    text = tokenizer.apply_chat_template(messages, tokenize=False, **kw)
    spans = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prefix = tokenizer.apply_chat_template(messages[:i], tokenize=False, add_generation_prompt=True, **kw)
        upto = tokenizer.apply_chat_template(messages[: i + 1], tokenize=False, **kw)
        if not text.startswith(upto) or not upto.startswith(prefix):
            raise ValueError("chat template renders earlier messages differently depending on later ones "
                             "(use mode='inference' for this model)")
        end = upto.rfind(turn_end)
        if end < len(prefix):
            raise ValueError(f"turn end {turn_end!r} not found after assistant message {i}")
        if upto[len(prefix): end] != m["content"]:
            raise ValueError(f"assistant message {i} is not rendered verbatim by the chat template")
        spans.append((len(prefix), end + len(turn_end)))
    return text, spans


def inference_char_spans(messages: Sequence[dict], tokenizer, turn_end: str = DEFAULT_TURN_END,
                         template_kwargs: Optional[dict] = None) -> Tuple[str, List[Tuple[int, int]]]:
    """Text = inference prompt for the history + target turn + turn_end + newline.

    The conversation must end with the assistant (target) turn.
    """
    messages = _chat(messages)
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("mode='inference' needs a conversation that ends with the assistant turn")
    prefix = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True,
                                           **(template_kwargs or {}))
    target = messages[-1]["content"]
    text = prefix + target + turn_end + "\n"
    spans, pos = [], 0
    for m in messages[:-1]:
        if m["role"] != "assistant":
            continue
        needle = m["content"] + turn_end
        at = text.find(needle, pos, len(prefix))
        if at < 0:
            raise ValueError("an earlier assistant turn is not rendered verbatim in the prompt")
        spans.append((at, at + len(needle)))
        pos = at + len(needle)
    spans.append((len(prefix), len(prefix) + len(target) + len(turn_end)))
    return text, spans


def tokenize_with_labels(messages: Sequence[dict], tokenizer, max_length: int,
                         turn_end: str = DEFAULT_TURN_END, mode: str = "full",
                         template_kwargs: Optional[dict] = None) -> Dict[str, List[int]]:
    """input_ids / attention_mask / labels for one conversation (no padding).

    Assistant messages with "loss": false are left unlabelled. Longer than max_length:
    the tail is cut (the caller should have filtered such examples; ``truncated`` tells
    you if it happened).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    spans_fn = assistant_char_spans if mode == "full" else inference_char_spans
    text, spans = spans_fn(messages, tokenizer, turn_end, template_kwargs)
    trainable = [m.get("loss", True) is not False for m in messages if m["role"] == "assistant"]
    if len(trainable) != len(spans):
        raise AssertionError("one span per assistant message expected")
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    labels = [IGNORE_INDEX] * len(ids)
    for (s, e), train in zip(spans, trainable):
        inside = [k for k, (a, b) in enumerate(offsets) if a >= s and b <= e and b > a]
        if not inside or tokenizer.decode([ids[k] for k in inside]) != text[s:e]:
            raise ValueError("assistant span does not fall on token boundaries")
        if not train:
            continue
        for k in inside:
            labels[k] = ids[k]
    truncated = len(ids) > max_length
    ids, labels = ids[:max_length], labels[:max_length]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels, "truncated": truncated}


def collate(batch: Sequence[dict], pad_token_id: int) -> Dict[str, list]:
    """Right-pads a batch: pad ids -> pad_token_id, attention 0, labels -100."""
    width = max(len(x["input_ids"]) for x in batch)
    out = {"input_ids": [], "attention_mask": [], "labels": []}
    for x in batch:
        pad = width - len(x["input_ids"])
        out["input_ids"].append(list(x["input_ids"]) + [pad_token_id] * pad)
        out["attention_mask"].append(list(x["attention_mask"]) + [0] * pad)
        out["labels"].append(list(x["labels"]) + [IGNORE_INDEX] * pad)
    return out
