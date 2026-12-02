import pytest

from src.harness.run import inference_messages
from src.prompt import History, Turn, parse_turn
from src.train.build_m1 import THOUGHT_TEMPLATES, clean_steps, templated_thought, to_turns, window_messages

INIT = "-= Welcome to TextWorld, ALFRED! =-\n\nYou are in the middle of a room.\n\nYour task is to: put a mug in shelf."


def traj(n):
    return {"initial_observation": INIT,
            "steps": [{"action": f"go to shelf {i}", "observation": f"You arrive at shelf {i}."} for i in range(n)]}


@pytest.mark.parametrize("n_turns", [1, 5, 11, 12, 13, 30])
def test_training_prefix_equals_inference_prompt(n_turns):
    """The window ending at turn e, minus its target, is exactly the harness prompt at step e."""
    window = 12
    turns = to_turns(traj(n_turns))
    for e in range(n_turns):
        train = window_messages(INIT, turns, e, window)
        infer = inference_messages(History(INIT, turns[:e]), window)
        assert train[:-1] == infer
        assert train[-1] == {"role": "assistant", "content": f"Thought: I go to the shelf {e}.\nAction: go to shelf {e}"}
        assert sum(m["role"] == "assistant" for m in train) == min(e + 1, window)


@pytest.mark.parametrize("action, thought", [
    ("look", "I look around."),
    ("inventory", "I check what I am carrying."),
    ("go to countertop 1", "I go to the countertop 1."),
    ("open fridge 1", "I open the fridge 1."),
    ("close fridge 1", "I close the fridge 1."),
    ("take apple 1 from fridge 1", "I take the apple 1 from the fridge 1."),
    ("move apple 1 to countertop 1", "I put the apple 1 in/on the countertop 1."),
    ("examine mug 1", "I examine the mug 1."),
    ("use desklamp 1", "I use the desklamp 1."),
    ("heat apple 1 with microwave 1", "I heat the apple 1 with the microwave 1."),
    ("clean apple 1 with sinkbasin 1", "I clean the apple 1 with the sinkbasin 1."),
    ("cool apple 1 with fridge 1", "I cool the apple 1 with the fridge 1."),
])
def test_thought_templates(action, thought):
    assert templated_thought(action) == thought
    # the rendered turn parses back to the same action
    t = window_messages(INIT, [Turn(thought, action, None)], 0, 12)[-1]["content"]
    assert parse_turn(t).action == action and parse_turn(t).thought == thought


def test_every_template_covered():
    assert len(THOUGHT_TEMPLATES) == 12


def test_unknown_action_raises():
    with pytest.raises(ValueError):
        templated_thought("dance with mop 1")


def test_help_steps_dropped():
    t = traj(3)
    t["steps"].insert(1, {"action": "help", "observation": "Available commands: ..."})
    assert [s["action"] for s in clean_steps(t)] == ["go to shelf 0", "go to shelf 1", "go to shelf 2"]


@pytest.mark.skipif(not __import__("os").environ.get("ALFWORLD_DATA"), reason="needs ALFWORLD_DATA")
def test_expert_trajectories_are_seeded():
    """ALFWorld's expert uses unseeded random.choice; play_expert seeds it per game."""
    pytest.importorskip("alfworld")
    import random
    from src.tasks import alfworld_data_root, list_games
    from src.train.build_m1 import play_expert

    root = str(alfworld_data_root())
    g = next(x for x in list_games(root, "train") if "look_at_obj_in_light-TissueBox-None-DeskLamp-301" in x)
    a = play_expert((g, 50, root, 42))
    random.seed(123)  # global state before the call must not matter
    b = play_expert((g, 50, root, 42))
    assert a == b and a["won"] and not a["error"]


def test_stops_when_games_error():
    from src.train.build_m1 import check_errors
    ok = [{"error": None}] * 99
    check_errors(ok + [{"error": "boom"}])                     # 1 % errors: fine
    with pytest.raises(SystemExit, match="ModuleNotFoundError"):
        check_errors([{"error": "ModuleNotFoundError: No module named 'textworld'"}] * 10)
