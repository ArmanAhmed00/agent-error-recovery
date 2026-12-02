import pytest

from src.prompt import (
    FORMAT_ERROR_OBSERVATION,
    SYSTEM_PROMPT,
    History,
    Turn,
    build_messages,
    clean_initial_observation,
    format_turn,
    parse_action,
    parse_turn,
    strip_thinking,
)

INIT = "You are in the middle of a room. Looking quickly around you, you see a desk 1.\n\nYour task is to: put a mug in desk."


# ---------------------------------------------------------------- parse_action


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Thought: I should look.\nAction: look", "look"),
        ("Thought: go.\nAction: go to desk 1", "go to desk 1"),
        ("Action: go to desk 1", "go to desk 1"),
        ("Thought: x\nAction: Go To  Desk 1.", "go to desk 1"),                 # case, spaces, period
        ("Thought: x\nAction: `take mug 1 from desk 1`", "take mug 1 from desk 1"),
        ('Thought: x\nAction: "open drawer 1"', "open drawer 1"),
        ("**Thought:** x\n**Action:** open drawer 1", "open drawer 1"),
        ("Thought: x\n**Action**: open drawer 1", "open drawer 1"),
        ("  > Action: look", "look"),
        ("action: look", "look"),
        ("Sure! Here is my move.\nThought: x\nAction: look\nHope this helps.", "look"),
        ("Thought: x\nAction:\ngo to desk 1", "go to desk 1"),                 # command on next line
        # first action wins; hallucinated continuation ignored
        ("Thought: x\nAction: go to desk 1\nObservation: You see a mug.\nThought: y\nAction: take mug 1 from desk 1",
         "go to desk 1"),
        ("Thought: I go there. Action: go to desk 1", "go to desk 1"),          # same line
        ("I will do it. Action: look", "look"),                                 # inline fallback
        ("<think>\nmaybe the desk?\nAction: wrong\n</think>\nThought: x\nAction: go to desk 1", "go to desk 1"),
        ("hmm, the desk\n</think>\n\nThought: x\nAction: go to desk 1", "go to desk 1"),  # template opened <think>
        ("Action: move mug 1 to desk 1", "move mug 1 to desk 1"),
        ("Thought: x\nAction: go to desk 1 (to look for the mug)", "go to desk 1 (to look for the mug)"),  # kept: env decides
        ("Thought: x\nAction: look!", "look"),
        ("1. Action: look", "look"),
        # first action wins even when it is inline and a label line follows
        ("I will go. Action: go to desk 1\nAction: look", "go to desk 1"),
        ("Thought: a\nThought: b. Action: look", "look"),
    ],
)
def test_parse_action(text, expected):
    assert parse_action(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "   ",
        "Thought: I should look around.",
        "go to desk 1",                                       # bare command, no label
        "Thought: x\nAction:",
        "Thought: x\nAction:   ",
        "Thought: x\nAction:\nThought: y",                    # next line is another label
        "Thought: x\nAction:\nObservation: You see a mug 1.",  # hallucinated observation, not a command
        "<think>Action: go to desk 1 ... still thinking",      # thinking ran out of tokens
        "Thought: I need to take action: find the mug",       # lowercase 'action:' inside a thought
    ],
)
def test_parse_action_none(text):
    assert parse_action(text) is None


def test_parse_turn_thought():
    t = parse_turn("Thought: The mug is probably on the desk.\nAction: go to desk 1")
    assert t.thought == "The mug is probably on the desk."
    assert t.action == "go to desk 1"
    assert parse_turn("Action: look").thought is None
    assert parse_turn("Thought: a. Action: look").thought == "a."


def test_strip_thinking():
    assert strip_thinking("<think>a</think>b") == "b"
    assert strip_thinking("<THINK>a</THINK> b <think>c</think> d") == "b  d"
    assert strip_thinking("a</think>b") == "b"
    assert strip_thinking("b<think>a") == "b"
    assert strip_thinking("plain") == "plain"


def test_format_turn_roundtrips_through_parser():
    text = format_turn("I go to the desk.", "go to desk 1")
    assert text == "Thought: I go to the desk.\nAction: go to desk 1"
    assert parse_turn(text).thought == "I go to the desk."
    assert parse_action(text) == "go to desk 1"


# ---------------------------------------------------------------- system prompt


def test_system_prompt_lists_alfworld_commands():
    for cmd in ["go to (receptacle)", "take (object) from (receptacle)", "move (object) to (receptacle)",
                "heat (object) with (receptacle)", "use (object)", "inventory", "look"]:
        assert cmd in SYSTEM_PROMPT
    assert "put (object)" not in SYSTEM_PROMPT  # 0.4.2 grammar says "move"
    assert "Thought: <one short sentence>\nAction: <one command>" in SYSTEM_PROMPT


# ---------------------------------------------------------------- build_messages


def _history(n):
    return History(INIT, [Turn(f"t{i}", f"go to desk {i}", f"obs {i}") for i in range(n)])


def test_build_messages_inference_shape():
    msgs = build_messages(_history(2))
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert msgs[0]["content"] == SYSTEM_PROMPT
    assert msgs[1]["content"] == INIT
    assert msgs[2]["content"] == "Thought: t0\nAction: go to desk 0"
    assert msgs[-1]["content"] == "obs 1"


def test_welcome_banner_removed():
    raw = "-= Welcome to TextWorld, ALFRED! =-\n\n" + INIT  # exactly what env.reset() returns
    assert clean_initial_observation(raw) == INIT
    assert clean_initial_observation(INIT) == INIT
    assert build_messages(History(raw))[1]["content"] == INIT


def test_build_messages_empty_history():
    msgs = build_messages(History(INIT))
    assert [m["role"] for m in msgs] == ["system", "user"]


def test_build_messages_training_target_last():
    h = _history(2)
    h.turns.append(Turn("t2", "look", None))
    msgs = build_messages(h)
    assert msgs[-1] == {"role": "assistant", "content": "Thought: t2\nAction: look"}


def test_build_messages_none_observation_only_last():
    h = History(INIT, [Turn("a", "look", None), Turn("b", "look", "obs")])
    with pytest.raises(ValueError):
        build_messages(h)


def test_build_messages_window():
    msgs = build_messages(_history(5), max_turns=2)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert msgs[1]["content"].startswith(INIT)
    assert msgs[1]["content"].endswith("[3 earlier steps omitted]")
    assert msgs[2]["content"] == "Thought: t3\nAction: go to desk 3"
    assert build_messages(_history(2), max_turns=2) == build_messages(_history(2))
    with pytest.raises(ValueError):
        build_messages(_history(2), max_turns=0)


def test_history_renders_canonical_and_format_errors():
    h = History(INIT, [
        Turn("x", "go to desk 1", "obs"),                                        # parsed: canonical
        Turn(None, None, FORMAT_ERROR_OBSERVATION, raw_output="<think>hm</think>I am not sure."),
        Turn("oops", "go to nowhere 1", "Nothing happens."),                    # forced / invalid
    ])
    msgs = build_messages(h)
    assert msgs[4] == {"role": "assistant", "content": "I am not sure."}
    assert msgs[5]["content"] == FORMAT_ERROR_OBSERVATION
    assert msgs[6]["content"] == "Thought: oops\nAction: go to nowhere 1"
