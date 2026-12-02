"""Loss-masking tests with the real Qwen2.5 tokenizer and chat template.

The tokenizer is loaded from $QWEN_TOKENIZER (a local folder or hub id), default
"Qwen/Qwen2.5-7B-Instruct" (downloads ~10 MB of tokenizer files once, no weights).
Skipped if transformers or jinja2 is missing or the tokenizer cannot be loaded (offline).
"""

import os

import pytest

transformers = pytest.importorskip("transformers")
# apply_chat_template needs jinja2, which transformers 5.x does not install itself
pytest.importorskip("jinja2")

from src.prompt import History, Turn, build_messages  # noqa: E402
from src.train.masking import IGNORE_INDEX, collate, tokenize_with_labels  # noqa: E402


@pytest.fixture(scope="module")
def tok():
    name = os.environ.get("QWEN_TOKENIZER", "Qwen/Qwen2.5-7B-Instruct")
    try:
        return transformers.AutoTokenizer.from_pretrained(name)
    except Exception as exc:  # offline, no access, ...
        pytest.skip(f"cannot load tokenizer {name!r}: {exc}")


INIT = "You are in the middle of a room. Looking quickly around you, you see a desk 1, and a shelf 1.\n\nYour task is to: put a mug in shelf."


def conversation():
    turns = [
        Turn("The mug may be on the desk.", "go to desk 1", "You arrive at desk 1. On the desk 1, you see a mug 1."),
        Turn("I take the mug.", "take mug 1 from desk 1", "You pick up the mug 1 from the desk 1."),
        Turn("I go to the shelf.", "go to shelf 1", "You arrive at shelf 1. On the shelf 1, you see nothing."),
        Turn("I put the mug on the shelf.", "move mug 1 to shelf 1", None),  # training target
    ]
    return build_messages(History(INIT, turns), max_turns=12)


def runs(labels):
    """Contiguous runs of unmasked positions."""
    out, cur = [], []
    for i, l in enumerate(labels):
        if l != IGNORE_INDEX:
            cur.append(i)
        elif cur:
            out.append(cur); cur = []
    if cur:
        out.append(cur)
    return out


def test_unmasked_tokens_are_exactly_the_agent_turns(tok):
    msgs = conversation()
    ex = tokenize_with_labels(msgs, tok, max_length=2048)
    agent = [m["content"] for m in msgs if m["role"] == "assistant"]
    got = [tok.decode([ex["input_ids"][i] for i in r]) for r in runs(ex["labels"])]
    assert got == [a + "<|im_end|>" for a in agent]
    # labels equal input ids wherever they are not masked
    assert all(l in (IGNORE_INDEX, i) for l, i in zip(ex["labels"], ex["input_ids"]))


def test_everything_else_is_masked(tok):
    msgs = conversation()
    ex = tokenize_with_labels(msgs, tok, max_length=2048)
    masked = tok.decode([i for i, l in zip(ex["input_ids"], ex["labels"]) if l == IGNORE_INDEX])
    for m in msgs:
        if m["role"] != "assistant":
            assert m["content"] in masked
    assert masked.count("<|im_start|>assistant\n") == 4  # the role header is never trained on
    labelled = tok.decode([i for i, l in zip(ex["input_ids"], ex["labels"]) if l != IGNORE_INDEX])
    assert "You arrive at" not in labelled and "household environment" not in labelled


def test_format_error_turn_is_labelled_verbatim(tok):
    h = History(INIT, [Turn(None, None, "Invalid format.", raw_output="hmm, not sure"), Turn("x", "look", None)])
    ex = tokenize_with_labels(build_messages(h), tok, max_length=2048)
    got = [tok.decode([ex["input_ids"][i] for i in r]) for r in runs(ex["labels"])]
    assert got == ["hmm, not sure<|im_end|>", "Thought: x\nAction: look<|im_end|>"]


def test_padding_is_masked(tok):
    a = tokenize_with_labels(conversation(), tok, 2048)
    b = tokenize_with_labels(conversation()[:4], tok, 2048)
    batch = collate([a, b], tok.pad_token_id)
    n = len(b["input_ids"])
    assert len(batch["input_ids"][1]) == len(a["input_ids"])
    assert batch["labels"][1][n:] == [IGNORE_INDEX] * (len(a["input_ids"]) - n)
    assert batch["attention_mask"][1][n:] == [0] * (len(a["input_ids"]) - n)
    assert batch["input_ids"][1][n:] == [tok.pad_token_id] * (len(a["input_ids"]) - n)


def test_truncation_flag(tok):
    ex = tokenize_with_labels(conversation(), tok, max_length=50)
    assert ex["truncated"] and len(ex["input_ids"]) == 50
    assert not tokenize_with_labels(conversation(), tok, 2048)["truncated"]
