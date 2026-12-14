"""QLoRA fine-tuning (transformers + peft + bitsandbytes), all settings from a YAML config.

    python -m src.train.train --config configs/train_m1.yaml
    python -m src.train.train --config configs/train_m3.yaml          # M2 / M3 / *_qwen3 alike

M1-M3 configs differ only in `data.path` and `output_dir`; the *_qwen3 configs also set
base_model and the `masking` block (render mode + chat-template kwargs, see
src.train.masking). Messages with "loss": false (M3 error turns) get no loss.

Qwen2.5-7B-Instruct in 4-bit NF4 with fp16 compute (T4: no bf16), LoRA on every linear
layer. Labels are built by src.train.masking (agent turns only), so the plain
transformers Trainer is used with our own collator: TRL's SFTTrainer would rebuild the
labels itself (and assistant_only_loss needs generation tags Qwen2.5's template lacks).

Checkpoints every save_steps into output_dir; rerunning the same command resumes from
the latest checkpoint (Kaggle sessions stop after 12 h). The final adapter goes to
<output_dir>/final. Run on ONE GPU (CUDA_VISIBLE_DEVICES=0): with 2 GPUs the Trainer
would use DataParallel/DDP and change the effective batch size.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import List, Optional

import yaml

from src.tasks import REPO_ROOT
from src.train.masking import collate, tokenize_with_labels


def load_config(path) -> dict:
    cfg = yaml.safe_load(open(path))
    for key in ("base_model", "seed", "max_length", "output_dir", "data", "quantization", "lora", "training"):
        if key not in cfg:
            raise KeyError(f"{path}: missing '{key}'")
    return cfg


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def total_optimizer_steps(n_examples: int, cfg: dict) -> int:
    t = cfg["training"]
    per_step = t["per_device_train_batch_size"] * t["gradient_accumulation_steps"]
    return math.ceil(n_examples / per_step) * int(t["num_train_epochs"])


def load_examples(path: Path) -> List[dict]:
    with path.open() as fh:
        return [json.loads(l) for l in fh]


def masking_options(cfg: dict) -> dict:
    """Render mode and chat-template kwargs from the optional `masking` block.

    Default ("full", no kwargs) is the Qwen2.5 behaviour; Qwen3 configs set
    mode: inference and template_kwargs: {enable_thinking: false}.
    """
    m = cfg.get("masking") or {}
    return {"mode": m.get("mode", "full"), "template_kwargs": m.get("template_kwargs") or None}


def tokenize_dataset(examples: List[dict], tokenizer, max_length: int, mode: str = "full",
                     template_kwargs: Optional[dict] = None):
    from datasets import Dataset

    rows, truncated, trained, total, masked_turns = [], 0, 0, 0, 0
    for ex in examples:
        t = tokenize_with_labels(ex["messages"], tokenizer, max_length, mode=mode, template_kwargs=template_kwargs)
        truncated += t.pop("truncated")
        trained += sum(l != -100 for l in t["labels"])
        total += len(t["input_ids"])
        masked_turns += sum(m.get("loss", True) is False for m in ex["messages"])
        rows.append(t)
    if truncated:
        print(f"WARNING: {truncated} examples truncated to max_length={max_length}")
    print(f"tokenized {len(rows)} examples: {total} tokens, {trained} with loss, "
          f"{masked_turns} agent turns masked (loss: false), mode={mode}")
    return Dataset.from_list(rows)


class Collator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        import torch

        out = collate(batch, self.pad_token_id)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in out.items()}


def build_model(cfg: dict):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    q = cfg["quantization"]
    bnb = BitsAndBytesConfig(
        load_in_4bit=q["load_in_4bit"],
        bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=getattr(torch, q["bnb_4bit_compute_dtype"]),
        bnb_4bit_use_double_quant=q["bnb_4bit_use_double_quant"],
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"], quantization_config=bnb, dtype=torch.float16,
        device_map={"": 0}, attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=cfg["training"]["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    l = cfg["lora"]
    model = get_peft_model(model, LoraConfig(
        r=l["r"], lora_alpha=l["alpha"], lora_dropout=l["dropout"],
        target_modules=l["target_modules"], bias=l["bias"], task_type="CAUSAL_LM",
    ))
    # fp16 AMP needs fp32 master weights for the trainable (LoRA) parameters
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    model.print_trainable_parameters()
    return model


def training_args(cfg: dict, output_dir: Path, max_steps: Optional[int]):
    from transformers import TrainingArguments

    t = dict(cfg["training"])
    return TrainingArguments(
        output_dir=str(output_dir),
        seed=cfg["seed"], data_seed=cfg["seed"],
        max_steps=max_steps if max_steps is not None else -1,
        report_to="none",
        remove_unused_columns=False,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        **t,
    )


def train(cfg: dict, max_steps: Optional[int] = None, output_dir: Optional[Path] = None,
          resume: bool = True, callbacks=()):
    import torch
    from transformers import AutoTokenizer, Trainer, set_seed
    from transformers.trainer_utils import get_last_checkpoint

    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU (run on Kaggle)")
    if cfg["training"].get("bf16") and not torch.cuda.is_bf16_supported():
        raise SystemExit("bf16 is not supported on this GPU (T4): keep bf16: false")
    set_seed(cfg["seed"])
    output_dir = output_dir or resolve(cfg["output_dir"])
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])
    examples = load_examples(resolve(cfg["data"]["path"]))
    if len(examples) != cfg["data"]["n_examples"]:
        raise SystemExit(f"expected {cfg['data']['n_examples']} examples, found {len(examples)}")
    ds = tokenize_dataset(examples, tok, cfg["max_length"], **masking_options(cfg))
    model = build_model(cfg)
    trainer = Trainer(
        model=model, args=training_args(cfg, output_dir, max_steps), train_dataset=ds,
        data_collator=Collator(tok.pad_token_id), callbacks=list(callbacks),
    )
    last = get_last_checkpoint(str(output_dir)) if resume and output_dir.exists() else None
    if last:
        print(f"resuming from {last}")
    trainer.train(resume_from_checkpoint=last)
    return trainer, tok, ds


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "train_m1.yaml"))
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    trainer, tok, _ = train(cfg)
    final = resolve(cfg["output_dir"]) / "final"
    trainer.save_model(str(final))
    tok.save_pretrained(str(final))
    (final / "train_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"adapter saved to {final}")


if __name__ == "__main__":
    main()
