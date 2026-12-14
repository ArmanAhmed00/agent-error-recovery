"""Comparison statistics, suite planning and the replay page, on the hand-made fake logs."""

import json
import math
import shutil
from pathlib import Path

import pytest
import yaml

from src.eval import compare, dashboard, suite
from src.tasks import REPO_ROOT

FAKE = Path(__file__).parent / "fake_logs"


def test_mcnemar_exact():
    assert compare.mcnemar_exact(0, 0) == 1.0
    assert compare.mcnemar_exact(0, 5) == pytest.approx(2 / 32)
    assert compare.mcnemar_exact(1, 9) == pytest.approx(2 * 11 / 1024)
    assert compare.mcnemar_exact(9, 1) == compare.mcnemar_exact(1, 9)
    assert compare.mcnemar_exact(5, 5) == 1.0


def test_run_summary_cost_and_error_profile():
    run = compare.load_run(FAKE / "normal.jsonl", max_steps=8)
    assert run["summary"]["games"] == 6 and run["summary"]["solved"] == 3
    c = run["cost"]
    assert c["tokens_per_solved"] == pytest.approx(36 * 110 / 3)
    assert c["model_seconds_per_solved"] == pytest.approx(36 * 0.1 / 3)
    assert c["thinking_tokens_per_step"] == pytest.approx(2)
    # natural errors: take x3, go to x2 (moon), format x2, open x1 over 36 steps
    assert run["errors"] == {"take": 8.33, "go to": 5.56, "format": 5.56, "open": 2.78}


def test_paired_with_itself_is_zero():
    run = compare.load_run(FAKE / "normal.jsonl", max_steps=8)
    p = compare.paired(run["games"], run["games"])
    assert p["common_games"] == 6 and p["only_this_solved"] == 0 and p["only_reference_solved"] == 0
    assert p["mcnemar_p"] == 1.0
    assert p["diff_success_rate"]["value"] == 0 and p["diff_success_rate"]["ci95"] == [0.0, 0.0]


def test_paired_counts_discordant_games():
    run = compare.load_run(FAKE / "normal.jsonl", max_steps=8)
    worse = [g for g in run["games"]]
    import dataclasses
    worse = [dataclasses.replace(g, success=False) if g.game_id == "g1_clean_win" else g for g in worse]
    p = compare.paired(run["games"], worse)
    assert (p["only_this_solved"], p["only_reference_solved"]) == (1, 0)
    assert p["diff_success_rate"]["value"] == pytest.approx(1 / 6)
    assert p["mcnemar_p"] == 1.0


def test_find_runs_by_condition_and_setting(tmp_path):
    for rid in ("m1__normal__eval_ood_134", "m1__forced_error__eval_ood_134", "m2__normal__eval_ood_40",
                "smoke_qwen25_normal_kaggle"):
        (tmp_path / rid).mkdir()
        shutil.copy(FAKE / "normal.jsonl", tmp_path / rid / "steps.jsonl")
    found = compare.find_runs(tmp_path, ["m1", "m2"])
    assert set(found) == {("m1", "normal"), ("m1", "forced_error"), ("m2", "normal")}


def test_markdown_table_has_one_row_per_condition():
    a = compare.load_run(FAKE / "normal.jsonl", max_steps=8)
    rows = [{"condition": c, "setting": "normal", "run_id": c, "model": "fake", "summary": a["summary"],
             "cost": a["cost"], "errors": a["errors"]} for c in ("ref", "x")]
    rows[1]["paired"] = compare.paired(a["games"], a["games"])
    md = compare.markdown(rows, "ref")
    assert "## Setting: normal" in md and "| ref (ref) |" in md and "| x |" in md
    assert "forced_error" not in md


def test_suite_plan_groups_models_and_names_runs(capsys):
    exp = yaml.safe_load(open(REPO_ROOT / "configs" / "experiments.yaml"))
    conds = suite.select(exp, "thinking", None)
    groups = suite.by_model(conds)
    assert len(groups) == 1 and groups[0][0].model == "qwen3-8b"   # one server for the whole group
    c = suite.load_conditions(exp)["qwen3-8b-think-b512"]
    rid = suite.run_id(c, "forced_error", suite.task_list_name(c.tasks_path))
    assert rid == "qwen3-8b-think-b512__forced_error__eval_ood_134"
    cmd = suite.harness_cmd(c, "forced_error", rid, 3)
    assert cmd[1:] == ["-m", "src.harness.run", "--model", "qwen3-8b", "--setting", "forced_error",
                       "--tasks", "data/tasks/eval_ood_134.json", "--run-id", rid,
                       "--thinking", "on", "--thinking-budget", "512", "--limit", "3"]
    suite.main(["--group", "finetune", "--dry-run"])
    out = capsys.readouterr().out
    assert "merge: python -m src.serve.merge --config configs/train_m1.yaml --out /tmp/merged/m1" in out
    assert "m3__forced_error__eval_ood_134" in out


def test_weights_needed_for_cleanup():
    models = yaml.safe_load(open(REPO_ROOT / "configs" / "models.yaml"))["models"]
    assert suite.weights_needed("qwen2.5-7b", models) == ["Qwen/Qwen2.5-7B-Instruct"]
    assert suite.weights_needed("m3", models) == ["Qwen/Qwen2.5-7B-Instruct", "/tmp/merged/m3"]
    assert suite.weights_needed("m2-qwen3", models) == ["Qwen/Qwen3-8B", "/tmp/merged/m2_qwen3"]


def test_dashboard_page(tmp_path):
    runs = [dashboard.run_payload(FAKE / name, 600, max_steps=8) for name in ("normal.jsonl", "forced.jsonl")]
    g = runs[1]["games"]["f1_forced_corrected_win"]
    assert g["ok"] == 1 and [s[1] for s in g["steps"]] == ["v", "v", "x", "v", "v"]
    assert g["steps"][2][6] == 1                      # forced error corrected at the next step
    assert runs[0]["games"]["g3_format_errors"]["steps"][1][2] == "?"   # format error shows the raw text
    html = dashboard.build_html(runs)
    assert html.count("</script>") == 2 and "__DATA__" not in html
    data = html.split('type="application/json">', 1)[1].split("</script>", 1)[0]
    assert json.loads(data)[0]["id"] == "fake_normal"
