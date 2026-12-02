"""CPU tests for the training config and timing maths (no GPU, no torch needed)."""

import pytest
import yaml

from src.tasks import REPO_ROOT
from src.train.timing import max_length_for_budget, projected_hours
from src.train.train import load_config, total_optimizer_steps

CFG = load_config(REPO_ROOT / "configs" / "train_m1.yaml")


def test_config_matches_spec():
    c = CFG
    assert c["base_model"] == "Qwen/Qwen2.5-7B-Instruct" and c["seed"] == 42 and c["max_length"] == 2048
    q, l, t = c["quantization"], c["lora"], c["training"]
    assert q["load_in_4bit"] and q["bnb_4bit_quant_type"] == "nf4" and q["bnb_4bit_compute_dtype"] == "float16"
    assert (l["r"], l["alpha"], l["dropout"], l["target_modules"]) == (16, 32, 0.05, "all-linear")
    assert t["per_device_train_batch_size"] == 1 and t["gradient_accumulation_steps"] == 16
    assert t["learning_rate"] == 2e-4 and t["lr_scheduler_type"] == "cosine" and t["num_train_epochs"] == 1
    assert t["gradient_checkpointing"] and t["save_steps"] == 500
    assert t["fp16"] and not t["bf16"]          # T4
    assert c["data"]["n_examples"] == 10000


def test_total_steps():
    assert total_optimizer_steps(10000, CFG) == 625   # ceil(10000 / 16)
    assert total_optimizer_steps(17, CFG) == 2


def test_projected_hours_skips_warmup():
    times = [0, 100] + [100 + 6 * i for i in range(1, 199)]  # slow first step, then 6 s/step
    assert projected_hours(times, 625, skip=1) == pytest.approx(6 * 625 / 3600)


def test_max_length_for_budget():
    lengths = [1000] * 50 + [2000] * 50
    assert max_length_for_budget(lengths, hours=7.9, budget_hours=8, current_max=2048) is None
    # 12 h -> need total tokens * 8/12: 50*1000 + 50*L <= (150000)*(2/3)=100000 -> L <= 1000
    assert max_length_for_budget(lengths, hours=12, budget_hours=8, current_max=2048) == 960
    assert max_length_for_budget(lengths, hours=1000, budget_hours=8, current_max=2048) == 0


def test_missing_key(tmp_path):
    bad = dict(CFG)
    bad.pop("lora")
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(bad))
    with pytest.raises(KeyError):
        load_config(p)
