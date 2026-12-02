"""Tokenization with manual loss masking for chat SFT.

``labels`` are -100 everywhere except on assistant (agent) turns: the system prompt, the
user/observation messages, the chat-template scaffolding ("<|im_start|>assistant\\n")
and padding are all masked. Each assistant turn is labelled from its first content token
through its end-of-turn token ("<|im_end|>"), so the model also learns to stop.

TRL's assistant_only_loss is not used: Qwen2.5's chat template has no {% generation %}
tags. Spans are found by rendering message prefixes with the tokenizer's own chat
template and mapping character offsets to tokens, so it works for any template in which
earlier messages render the same whatever follows (true for Qwen2.5; checked below).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

IGNORE_INDEX = -100
DEFAULT_TURN_END = "<|im_end|>"


def assistant_char_spans(messages: Sequence[dict], tokenizer, turn_end: str = DEFAULT_TURN_END) -> Tuple[str, List[Tuple[int, int]]]:
    """(rendered text, [(start, end) of each assistant turn incl. its turn_end token])."""
    text = tokenizer.apply_chat_template(list(messages), tokenize=False)
    spans = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prefix = tokenizer.apply_chat_template(list(messages[:i]), tokenize=False, add_generation_prompt=True)
        upto = tokenizer.apply_chat_template(list(messages[: i + 1]), tokenize=False)
        if not text.startswith(upto) or not upto.startswith(prefix):
            raise ValueError("chat template renders earlier messages differently depending on later ones")
        end = upto.rfind(turn_end)
        if end < len(prefix):
            raise ValueError(f"turn end {turn_end!r} not found after assistant message {i}")
        if upto[len(prefix): end] != m["content"]:
            raise ValueError(f"assistant message {i} is not rendered verbatim by the chat template")
        spans.append((len(prefix), end + len(turn_end)))
    return text, spans


def tokenize_with_labels(messages: Sequence[dict], tokenizer, max_length: int,
                         turn_end: str = DEFAULT_TURN_END) -> Dict[str, List[int]]:
    """input_ids / attention_mask / labels for one conversation (no padding).

    Longer than max_length: the tail is cut (the caller should have filtered such
    examples; ``truncated`` tells you if it happened).
    """
    text, spans = assistant_char_spans(messages, tokenizer, turn_end)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    labels = [IGNORE_INDEX] * len(ids)
    for s, e in spans:
        inside = [k for k, (a, b) in enumerate(offsets) if a >= s and b <= e and b > a]
        if not inside or tokenizer.decode([ids[k] for k in inside]) != text[s:e]:
            raise ValueError("assistant span does not fall on token boundaries")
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
