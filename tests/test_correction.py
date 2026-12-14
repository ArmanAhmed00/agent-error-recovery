"""M2/M3 correction data (src.train.build_correction): CPU only, no ALFWorld needed."""

import random

import pytest

from src.harness.run import inference_messages
from src.prompt import History, format_turn, parse_turn
from src.train.build_correction import (
    ERROR_TYPES,
    FORBIDDEN_COMMANDS,
    INVALID_OBSERVATION,
    _raw_prefix,
    candidate_errors,
    corrected_turns,
    correction_targets,
    make_error,
    room_receptacles,
    verify_game,
    window_with_mask,
)

INIT = ("-= Welcome to TextWorld, ALFRED! =-\n\nYou are in the middle of a room. Looking quickly around you, "
        "you see a cabinet 2, a cabinet 1, a countertop 1, a fridge 1, and a sinkbasin 1.\n\n"
        "Your task is to: put a clean apple in fridge.")
ACTIONS = ["go to countertop 1", "take apple 1 from countertop 1", "go to sinkbasin 1",
           "clean apple 1 with sinkbasin 1", "go to fridge 1", "open fridge 1", "move apple 1 to fridge 1"]
ROOM = ["cabinet 2", "cabinet 1", "countertop 1", "fridge 1", "sinkbasin 1"]


def traj(actions=ACTIONS, game_id="train/pick_clean_then_place_in_recep-Apple-None-Fridge-1/trial_1"):
    return {"game_id": game_id, "task_type": "pick_clean_then_place_in_recep", "initial_observation": INIT,
            "won": True, "error": None, "seed": 42,
            "steps": [{"action": a, "observation": f"obs after {a}"} for a in actions]}


def test_room_receptacles():
    assert room_receptacles(INIT) == ROOM


@pytest.mark.parametrize("action", ["go to cabinet 1", "go to countertop 1", "open fridge 1", "close cabinet 2"])
def test_wrong_id_names_a_receptacle_that_is_not_in_the_room(action):
    for s in range(20):
        e = make_error("wrong_id", action, ROOM, random.Random(s))
        verb = action.rsplit(" ", 2)[0]
        assert e["bad_action"].startswith(verb + " ")
        assert e["bad_action"].split(" ", len(verb.split()))[-1] not in ROOM
        assert e["correction_thought"].startswith("That did not work; there is no ")


def test_wrong_id_on_an_object():
    e = make_error("wrong_id", "examine apple 1", ROOM, random.Random(0))
    assert e["bad_action"] in {"examine apple 7", "examine apple 8", "examine apple 9"}


def test_wrong_source():
    for s in range(20):
        e = make_error("wrong_source", "take apple 1 from countertop 1", ROOM, random.Random(s))
        obj, src = e["bad_action"][len("take "):].split(" from ")
        assert obj == "apple 1" and src in ROOM and src != "countertop 1"
        assert e["correction_thought"] == (f"That did not work; the apple 1 is at the countertop 1, not the {src}. "
                                           "I take the apple 1 from the countertop 1.")


def test_put_syntax():
    e = make_error("put_syntax", "move apple 1 to fridge 1", ROOM, random.Random(0))
    assert e["bad_action"] == "put apple 1 in fridge 1"
    assert e["error_thought"] == "I put the apple 1 in the fridge 1."
    assert make_error("put_syntax", "move apple 1 to countertop 1", ROOM, random.Random(0))["bad_action"] == \
        "put apple 1 on countertop 1"


def test_not_there():
    e = make_error("not_there", "go to shelf 1", ROOM, random.Random(0))
    assert e["bad_action"] == "examine shelf 1" and e["error_thought"] == "I examine the shelf 1."
    assert e["correction_thought"] == "That did not work; I am not at the shelf 1 yet. I go to the shelf 1."


def test_inapplicable_errors_return_none():
    r = random.Random(0)
    assert make_error("not_there", "open fridge 1", ROOM, r) is None
    assert make_error("put_syntax", "go to fridge 1", ROOM, r) is None
    assert make_error("wrong_source", "go to fridge 1", ROOM, r) is None
    assert make_error("wrong_id", "look", ROOM, r) is None
    assert make_error("wrong_id", "clean apple 1 with sinkbasin 1", ROOM, r) is None


def test_candidates_are_deterministic_distinct_and_never_the_test_command():
    t = traj()
    a, b = candidate_errors(t, 42, 50), candidate_errors(t, 42, 50)
    assert a == b and len(a) >= 3
    assert len({(c["k"], c["bad_action"]) for c in a}) == len(a)
    for c in a:
        assert c["error_type"] in ERROR_TYPES and c["bad_action"] not in FORBIDDEN_COMMANDS
        assert 0 <= c["k"] < len(ACTIONS) and c["bad_action"] != ACTIONS[c["k"]]


def test_no_candidates_when_the_extra_turn_would_exceed_the_step_limit():
    assert candidate_errors(traj(), 42, max_steps=len(ACTIONS)) == []


def test_raw_prefix_keeps_help_steps_as_played():
    t = traj(["go to fridge 1", "help", "open fridge 1", "go to sinkbasin 1"])
    assert _raw_prefix(t, 0) == []
    assert _raw_prefix(t, 1) == ["go to fridge 1", "help"]
    assert _raw_prefix(t, 2) == ["go to fridge 1", "help", "open fridge 1"]


def test_verify_without_alfworld_takes_the_first_candidate():
    t = traj()
    cands = candidate_errors(t, 42, 50)
    r = verify_game((t, cands, 50, None, False))
    assert r["chosen"] == cands[0] and r["tries"] == 1 and r["error"] is None
    assert verify_game((t, [], 50, None, False))["error"] == "no candidate"


def chosen_at(k, error_type="wrong_id"):
    for s in range(50):
        e = make_error(error_type, ACTIONS[k], ROOM, random.Random(s))
        if e:
            return {"k": k, **e}
    raise AssertionError


def test_corrected_turns():
    c = chosen_at(4)  # go to fridge 1
    turns = corrected_turns(traj(), c)
    assert len(turns) == len(ACTIONS) + 1
    err, fix = turns[4], turns[5]
    assert err.action == c["bad_action"] and err.observation == INVALID_OBSERVATION
    assert fix.action == "go to fridge 1" and fix.observation == "obs after go to fridge 1"
    assert fix.thought.startswith("That did not work; ") and fix.thought.endswith("I go to the fridge 1.")
    assert [t.action for t in turns[:4]] == ACTIONS[:4] and [t.action for t in turns[6:]] == ACTIONS[5:]
    # both turns render and parse back to their commands
    for t in (err, fix):
        p = parse_turn(format_turn(t.thought, t.action))
        assert (p.thought, p.action) == (t.thought, t.action)


def test_correction_targets():
    assert correction_targets(20, 3, 12) == list(range(4, 15))
    assert correction_targets(8, 6, 12) == [7]
    assert correction_targets(8, 7, 12) == []  # error on the last turn: no correction to learn


@pytest.mark.parametrize("k", [0, 2, 6])
def test_windows_contain_the_error_and_match_the_inference_prompt(k):
    c = chosen_at(k, "wrong_id" if ACTIONS[k].startswith(("go to", "open")) else
                  ("wrong_source" if ACTIONS[k].startswith("take") else "put_syntax"))
    turns = corrected_turns(traj(), c)
    for window in (12, 3):
        for e in correction_targets(len(turns), k, window):
            m2 = window_with_mask(INIT, turns, e, window, k, mask_error=False)
            m3 = window_with_mask(INIT, turns, e, window, k, mask_error=True)
            assert not any("loss" in m for m in m2)
            masked = [m for m in m3 if m.get("loss") is False]
            assert len(masked) == 1 and masked[0]["role"] == "assistant"
            assert masked[0]["content"] == format_turn(c["error_thought"], c["bad_action"])
            assert [{"role": m["role"], "content": m["content"]} for m in m3] == m2
            assert m2[:-1] == inference_messages(History(INIT, turns[:e]), window)


def test_window_without_the_error_is_refused():
    c = chosen_at(0)
    turns = corrected_turns(traj(), c)
    with pytest.raises(ValueError):
        window_with_mask(INIT, turns, 7, 3, 0, mask_error=True)  # window covers turns 5-7 only
