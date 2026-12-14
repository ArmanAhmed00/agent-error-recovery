"""Merge a LoRA adapter into the base model (fp16, not 4-bit) and save it for vLLM.

    python -m src.serve.merge --adapter outputs/m1/final --out outputs/m1-merged
    python -m src.serve.merge --out outputs/m1-merged --check-vllm   # in the vLLM env
    python -m src.serve.merge --config configs/train_m3.yaml --out /tmp/merged/m3   # any variant
                                                       # (src.eval.suite does this per models.yaml)

The base is loaded in fp16 on CPU (needs ~16 GB RAM; Kaggle has 30 GB), so merging does
not depend on bitsandbytes and the merged weights are plain fp16. --check-vllm loads the
merged folder in vLLM with tensor_parallel_size=2, dtype=half and generates one agent
turn with the project prompt (run it in the serving notebook, where vLLM is installed).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.tasks import REPO_ROOT


def merge(adapter: Path, out: Path, base_model: str) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"loading {base_model} in fp16 on CPU")
    base = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch.float16, device_map="cpu",
                                                low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(base, str(adapter))
    model = model.merge_and_unload()
    if any(p.dtype != torch.float16 for p in model.parameters()):
        model = model.half()
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True, max_shard_size="2GB")
    AutoTokenizer.from_pretrained(str(adapter) if (adapter / "tokenizer_config.json").exists() else base_model) \
        .save_pretrained(str(out))
    print(f"merged model saved to {out}")


def check_vllm(out: Path) -> None:
    from vllm import LLM, SamplingParams

    from src.prompt import History, build_messages, parse_action

    llm = LLM(model=str(out), tensor_parallel_size=2, dtype="half", max_model_len=4096, seed=42)
    msgs = build_messages(History(
        "You are in the middle of a room. Looking quickly around you, you see a cabinet 1, a countertop 1, "
        "a fridge 1, and a sinkbasin 1.\n\nYour task is to: put a clean apple in fridge."))
    out_text = llm.chat(msgs, SamplingParams(temperature=0.0, max_tokens=64))[0].outputs[0].text
    print("vLLM output:", repr(out_text))
    print("parsed action:", parse_action(out_text))
    if parse_action(out_text) is None:
        raise SystemExit("merged model loaded, but its output has no parseable action")
    print("OK: merged model loads in vLLM (tp=2, half) and answers in the agent format")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", default=None, help="adapter folder (default: <output_dir>/final)")
    ap.add_argument("--out", default="outputs/m1-merged")
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "train_m1.yaml"))
    ap.add_argument("--check-vllm", action="store_true", help="only check that vLLM loads --out")
    args = ap.parse_args(argv)

    out = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
    if args.check_vllm:
        return check_vllm(out)
    cfg = yaml.safe_load(open(args.config))
    adapter = Path(args.adapter) if args.adapter else REPO_ROOT / cfg["output_dir"] / "final"
    merge(adapter, out, cfg["base_model"])


if __name__ == "__main__":
    main()
