"""Loss flags (M3) and the "inference" render mode (Qwen3), with real tokenizers.

Qwen2.5 tokenizer: $QWEN_TOKENIZER (default "Qwen/Qwen2.5-7B-Instruct");
Qwen3 tokenizer: $QWEN3_TOKENIZER (default "Qwen/Qwen3-8B"). Tokenizer files only (~10 MB).
Skipped if transformers/jinja2 are missing or a tokenizer cannot be loaded (offline).
"""

import os

import pytest

transformers = pytest.importorskip("transformers")
pytest.importorskip("jinja2")

from src.prompt import History, Turn, build_messages  # noqa: E402
from src.train.masking import IGNORE_INDEX, tokenize_with_labels  # noqa: E402

INIT = ("You are in the middle of a room. Looking quickly around you, you see a desk 1, and a shelf 1.\n\n"
        "Your task is to: put a mug in shelf.")


def load(env, default):
    name = os.environ.get(env, default)
    try:
        return transformers.AutoTokenizer.from_pretrained(name)
    except Exception as exc:
        pytest.skip(f"cannot load tokenizer {name!r}: {exc}")


@pytest.fixture(scope="module")
def tok():
    return load("QWEN_TOKENIZER", "Qwen/Qwen2.5-7B-Instruct")


@pytest.fixture(scope="module")
def tok3():
    return load("QWEN3_TOKENIZER", "Qwen/Qwen3-8B")


def conversation(mask_error=False):
    turns = [
        Turn("The mug may be on the desk.", "go to desk 1", "You arrive at desk 1. On the desk 1, you see a mug 1."),
        Turn("I go to the desk 9.", "go to desk 9", "Nothing happens."),                       # injected error
        Turn("That did not work; there is no desk 9 here. I take the mug.", "take mug 1 from desk 1",
             "You pick up the mug 1 from the desk 1."),
        Turn("I go to the shelf.", "go to shelf 1", None),                                    # target
    ]
    msgs = build_messages(History(INIT, turns), max_turns=12)
    if mask_error:
        i = [k for k, m in enumerate(msgs) if m["role"] == "assistant"][1]
        msgs[i] = {**msgs[i], "loss": False}
    return msgs


def runs(labels):
    out, cur = [], []
    for i, l in enumerate(labels):
        if l != IGNORE_INDEX:
            cur.append(i)
        elif cur:
            out.append(cur); cur = []
    if cur:
        out.append(cur)
    return out


def labelled(ex, tok):
    return [tok.decode([ex["input_ids"][i] for i in r]) for r in runs(ex["labels"])]


def test_loss_false_masks_only_that_turn(tok):
    m2 = tokenize_with_labels(conversation(False), tok, 2048)
    m3 = tokenize_with_labels(conversation(True), tok, 2048)
    assert m2["input_ids"] == m3["input_ids"]            # same text: the flag never reaches the template
    agent = [m["content"] for m in conversation() if m["role"] == "assistant"]
    assert labelled(m2, tok) == [a + "<|im_end|>" for a in agent]
    assert labelled(m3, tok) == [a + "<|im_end|>" for i, a in enumerate(agent) if i != 1]
    assert "desk 9" not in "".join(labelled(m3, tok)).replace("there is no desk 9 here", "")


def test_inference_mode_equals_full_mode_for_qwen25(tok):
    for mask in (False, True):
        a = tokenize_with_labels(conversation(mask), tok, 2048, mode="full")
        b = tokenize_with_labels(conversation(mask), tok, 2048, mode="inference")
        assert a == b


def test_qwen3_inference_mode_matches_the_thinking_off_prompt(tok3):
    msgs = conversation(True)
    ex = tokenize_with_labels(msgs, tok3, 2048, mode="inference", template_kwargs={"enable_thinking": False})
    prompt = tok3.apply_chat_template([{"role": m["role"], "content": m["content"]} for m in msgs[:-1]],
                                      tokenize=False, add_generation_prompt=True, enable_thinking=False)
    text = tok3.decode(ex["input_ids"])
    assert text.startswith(prompt) and prompt.endswith("<think>\n\n</think>\n\n")
    agent = [m["content"] for m in msgs if m["role"] == "assistant"]
    assert labelled(ex, tok3) == [a + "<|im_end|>" for i, a in enumerate(agent) if i != 1]


def test_qwen3_full_mode_is_refused(tok3):
    with pytest.raises(ValueError):
        tokenize_with_labels(conversation(), tok3, 2048, mode="full", template_kwargs={"enable_thinking": False})


def test_unknown_mode(tok):
    with pytest.raises(ValueError):
        tokenize_with_labels(conversation(), tok, 2048, mode="nope")
