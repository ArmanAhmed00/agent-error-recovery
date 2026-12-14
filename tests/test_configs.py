"""Consistency of the variant configs, models.yaml and experiments.yaml (CPU, no torch)."""

import pytest
import yaml

from src.eval.suite import load_conditions, select
from src.tasks import REPO_ROOT, load_task_list
from src.train.train import load_config, masking_options

CONFIGS = REPO_ROOT / "configs"
M1 = load_config(CONFIGS / "train_m1.yaml")
MODELS = yaml.safe_load(open(CONFIGS / "models.yaml"))["models"]
EXP = yaml.safe_load(open(CONFIGS / "experiments.yaml"))


def without(cfg, *keys):
    out = {k: v for k, v in cfg.items() if k not in keys}
    out["data"] = {k: v for k, v in cfg["data"].items() if k != "path"}
    return out


@pytest.mark.parametrize("variant", ["m2", "m3"])
def test_m2_m3_only_change_data_and_output(variant):
    cfg = load_config(CONFIGS / f"train_{variant}.yaml")
    assert without(cfg, "output_dir") == without(M1, "output_dir")
    assert cfg["data"]["path"] == f"data/{variant}/train.jsonl" and cfg["output_dir"] == f"outputs/{variant}"


@pytest.mark.parametrize("variant", ["m1", "m2", "m3"])
def test_qwen3_variants_match_their_qwen25_twin(variant):
    q3 = load_config(CONFIGS / f"train_{variant}_qwen3.yaml")
    twin = load_config(CONFIGS / f"train_{variant}.yaml")
    assert q3["base_model"] == "Qwen/Qwen3-8B" and q3["output_dir"] == f"outputs/{variant}_qwen3"
    assert q3["data"] == twin["data"]
    assert without(q3, "output_dir", "base_model", "masking") == without(twin, "output_dir", "base_model")
    assert masking_options(q3) == {"mode": "inference", "template_kwargs": {"enable_thinking": False}}
    assert masking_options(twin) == {"mode": "full", "template_kwargs": None}


def test_fine_tuned_models_point_at_their_configs():
    for key, m in MODELS.items():
        if m.get("train_config"):
            cfg = load_config(REPO_ROOT / m["train_config"])
            assert m["hf_id"].startswith("/tmp/merged/"), key
            assert m["thinking_switch"] == cfg["base_model"].startswith("Qwen/Qwen3"), key


def test_experiments_are_consistent():
    conds = load_conditions(EXP)
    names = set(conds)
    for c in conds.values():
        assert c.model in MODELS, c
        switch = MODELS[c.model]["thinking_switch"]
        assert (c.thinking is not None) == switch, f"{c.name}: thinking mode vs thinking_switch"
        assert c.budget is None or c.thinking in ("on", "after_error"), c.name
        assert load_task_list(REPO_ROOT / c.tasks_path)["n_games"] in (40, 134)
    for g, spec in EXP["groups"].items():
        assert set(spec["conditions"]) <= names, g
        assert spec["reference"] in spec["conditions"], g
        assert [c.name for c in select(EXP, g, None)] == spec["conditions"]


def test_yaml_on_off_are_read_as_modes():
    conds = load_conditions(EXP)
    assert conds["qwen3-8b-nothink"].thinking == "off" and conds["qwen3-8b-think"].thinking == "on"
    assert conds["qwen3-8b-think-after-error"].thinking == "after_error"
