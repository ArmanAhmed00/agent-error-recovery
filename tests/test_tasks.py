from collections import Counter

from src.tasks import REPO_ROOT, TASK_TYPES, draw_forced_steps, load_task_list, stratified_subset, task_type_of

FULL = load_task_list(REPO_ROOT / "data" / "tasks" / "eval_ood_134.json")
SUB = load_task_list(REPO_ROOT / "data" / "tasks" / "eval_ood_40.json")


def test_committed_lists():
    assert FULL["n_games"] == 134 and SUB["n_games"] == 40
    for t in (FULL, SUB):
        assert t["seed"] == 42 and t["split"] == "eval_out_of_distribution"
        ids = [g["game_id"] for g in t["games"]]
        assert ids == sorted(ids) and len(set(ids)) == len(ids)
        lo, hi = t["forced_step_range"]
        assert all(lo <= g["forced_step"] <= hi for g in t["games"])
        assert all(g["task_type"] == task_type_of(g["game_id"]) for g in t["games"])
    full = {g["game_id"]: g for g in FULL["games"]}
    assert all(full[g["game_id"]] == g for g in SUB["games"])  # subset, same forced steps


def test_forced_steps_reproducible():
    ids = [g["game_id"] for g in FULL["games"]]
    lo, hi = FULL["forced_step_range"]
    drawn = draw_forced_steps(ids, 42, lo, hi)
    assert drawn == {g["game_id"]: g["forced_step"] for g in FULL["games"]}
    assert draw_forced_steps(list(reversed(ids)), 42, lo, hi) == drawn  # order-independent


def test_subset_reproducible_and_stratified():
    ids = [g["game_id"] for g in FULL["games"]]
    assert stratified_subset(ids, 40, 42) == [g["game_id"] for g in SUB["games"]]
    full, sub = Counter(map(task_type_of, ids)), Counter(map(task_type_of, [g["game_id"] for g in SUB["games"]]))
    assert set(sub) == set(TASK_TYPES)
    for t in TASK_TYPES:
        assert abs(sub[t] - 40 * full[t] / 134) < 1
