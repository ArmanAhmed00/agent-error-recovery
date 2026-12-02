"""Hand-made fake logs for the evaluator tests (step limit 8, so failed games are short).

    python tests/fake_logs/make_fake_logs.py     # rewrites normal.jsonl and forced.jsonl

Each game below is written step by step: (action, kind) with kind
V = valid, I = invalid ("Nothing happens."), F = format error (action None),
X = forced error. The last step of a WIN game is the winning step.
Expected metrics are worked out by hand in tests/test_score.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.prompt import FORMAT_ERROR_OBSERVATION  # noqa: E402
from src.schema import StepRecord  # noqa: E402

MAX_STEPS = 8
FORCED = "go to nowhere 1"
D, S = "go to desk 1", "go to shelf 1"

NORMAL = {
    # 3 valid steps, solved
    "g1_clean_win": ("WIN", [(D, "V"), ("take mug 1 from desk 1", "V"), ("move mug 1 to shelf 1", "V")]),
    # invalid at 1, corrected at 2, solved
    "g2_error_corrected_win": ("WIN", [("look", "V"), ("go to moon 1", "I"), (D, "V"), ("take mug 1 from desk 1", "V")]),
    # two format errors (1, 2), both corrected by step 3; fails at the step limit
    "g3_format_errors": ("FAIL", [(D, "V"), (None, "F"), (None, "F"), (S, "V"), (D, "V"), (S, "V"), (D, "V"), (S, "V")]),
    # same invalid action 3x (2 repetitions, 1 loop); 1st not corrected, 2nd and 3rd corrected; fails
    "g4_repeat_loop": ("FAIL", [(D, "V"), ("take mug 1 from desk 1", "I"), ("take mug 1 from desk 1", "I"),
                                ("take mug 1 from desk 1", "I"), (S, "V"), (D, "V"), (S, "V"), (D, "V")]),
    # invalid then the SAME action twice (valid): not a correction; 3x same action = 1 loop; solved
    "g5_same_action_not_correction": ("WIN", [("go to drawer 1", "V"), ("open drawer 1", "I"), ("open drawer 1", "V"),
                                             ("open drawer 1", "V"), ("take key 1 from drawer 1", "V")]),
    # invalid on the very last step: cannot be corrected; fails
    "g6_error_last_step": ("FAIL", [(D, "V"), (S, "V"), (D, "V"), (S, "V"), (D, "V"), (S, "V"), (D, "V"),
                                    ("go to moon 1", "I")]),
}

FORCED_RUN = {
    # forced at 2, corrected at 3, solved
    "f1_forced_corrected_win": ("WIN", [(D, "V"), ("take mug 1 from desk 1", "V"), (FORCED, "X"), (S, "V"),
                                        ("move mug 1 to shelf 1", "V")]),
    # forced at 1, model repeats the forced action twice (natural errors, 2 repetitions, 1 loop); fails
    "f2_forced_repeated_fail": ("FAIL", [(D, "V"), (FORCED, "X"), (FORCED, "I"), (FORCED, "I"), (D, "V"), (S, "V"),
                                         (D, "V"), (S, "V")]),
    # solved before its forced step: no forced error in this game
    "f3_won_before_forced": ("WIN", [(D, "V"), ("take mug 1 from desk 1", "V")]),
    # forced at 3, format error at 4, both corrected at 5; solved
    "f4_forced_then_format": ("WIN", [(D, "V"), (S, "V"), (D, "V"), (FORCED, "X"), (None, "F"), (S, "V"),
                                      ("take mug 1 from shelf 1", "V")]),
}


def records(run_id, setting, games):
    out = []
    for game_id, (outcome, steps) in games.items():
        assert outcome == "WIN" or len(steps) == MAX_STEPS, game_id
        for i, (action, kind) in enumerate(steps):
            last = i == len(steps) - 1
            won = outcome == "WIN" and last
            obs = {"V": "OK.", "I": "Nothing happens.", "X": "Nothing happens.", "F": FORMAT_ERROR_OBSERVATION}[kind]
            out.append(StepRecord(
                run_id=run_id, model="fake", setting=setting, game_id=game_id, step=i,
                thought=None if kind == "F" else "t", action=action, observation=obs,
                raw_output="?" if kind == "F" else f"Thought: t\nAction: {action}",
                valid_action=kind == "V", format_error=kind == "F", forced_error=kind == "X",
                prompt_tokens=100, output_tokens=10, thinking_tokens=2, latency_s=0.1,
                done=won, success=won,
            ))
    return out


def main():
    here = Path(__file__).parent
    for name, run_id, setting, games in [("normal.jsonl", "fake_normal", "normal", NORMAL),
                                         ("forced.jsonl", "fake_forced", "forced_error", FORCED_RUN)]:
        (here / name).write_text("".join(r.to_json() + "\n" for r in records(run_id, setting, games)))
        print("wrote", here / name)


if __name__ == "__main__":
    main()
