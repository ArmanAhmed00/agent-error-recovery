"""Training timing run: train `timing.steps` optimizer steps (default 200) with the real
config, then project the full run.

    CUDA_VISIBLE_DEVICES=0 python -m src.train.timing --config configs/train_m1.yaml

Writes checkpoints to a separate folder (outputs/timing_<name>) so the real run is not
touched. If the projection exceeds the budget (8 h), prints the max_length that would
bring it under budget. It does NOT change the config.

Projection model: with batch size 1 there is no padding, so time per optimizer step is
roughly proportional to the tokens in it. Lowering max_length only shortens examples
longer than it, so the projected time scales with sum(min(len_i, L)) / sum(len_i).
"""

from __future__ import annotations

import argparse
import shutil
import time
from typing import Optional, Sequence

from src.tasks import REPO_ROOT
from src.train.train import load_config, resolve, total_optimizer_steps


def projected_hours(step_times: Sequence[float], total_steps: int, skip: int = 10) -> float:
    """Hours for total_steps from the wall-clock times at the end of each step.

    The first `skip` steps (CUDA warm-up, compilation) are ignored when possible.
    """
    if len(step_times) < 2:
        raise ValueError("need at least 2 step timestamps")
    skip = min(skip, len(step_times) - 2)
    t = step_times[skip:]
    per_step = (t[-1] - t[0]) / (len(t) - 1)
    return per_step * total_steps / 3600


def max_length_for_budget(lengths: Sequence[int], hours: float, budget_hours: float,
                          current_max: int, multiple: int = 64) -> Optional[int]:
    """Largest L (multiple of `multiple`, <= current_max) with projected time under budget.

    None if already under budget; 0 if no L works (the budget needs fewer examples or steps).
    """
    if hours <= budget_hours:
        return None
    lengths = [min(l, current_max) for l in lengths]
    base = sum(lengths)
    for L in range(current_max - current_max % multiple, 0, -multiple):
        if hours * sum(min(l, L) for l in lengths) / base <= budget_hours:
            return L
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "train_m1.yaml"))
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--keep", action="store_true", help="keep the timing checkpoints")
    args = ap.parse_args(argv)

    from transformers import TrainerCallback

    from src.train.train import train

    cfg = load_config(args.config)
    steps = args.steps or cfg["timing"]["steps"]
    budget = cfg["timing"]["budget_hours"]
    out = resolve(cfg["output_dir"]).parent / f"timing_{resolve(cfg['output_dir']).name}"
    if out.exists():
        shutil.rmtree(out)

    class Timer(TrainerCallback):
        times = []

        def on_step_end(self, args, state, control, **kw):
            self.times.append(time.perf_counter())

    timer = Timer()
    t0 = time.perf_counter()
    _, _, ds = train(cfg, max_steps=steps, output_dir=out, resume=False, callbacks=[timer])
    wall = time.perf_counter() - t0

    total = total_optimizer_steps(cfg["data"]["n_examples"], cfg)
    hours = projected_hours(timer.times, total)
    lengths = [len(x) for x in ds["input_ids"]]
    print(f"\ntiming run: {len(timer.times)} steps in {wall / 60:.1f} min (incl. loading)")
    print(f"sec/step: {hours * 3600 / total:.1f}   full run: {total} steps -> projected {hours:.2f} h")
    L = max_length_for_budget(lengths, hours, budget, cfg["max_length"])
    if L is None:
        print(f"under the {budget} h budget with max_length={cfg['max_length']}")
    elif L == 0:
        print(f"no max_length gets under {budget} h; reduce n_examples or run across sessions (auto-resume)")
    else:
        cut = sum(1 for l in lengths if l > L)
        print(f"over the {budget} h budget: max_length={L} would project to <= {budget} h "
              f"({cut}/{len(lengths)} examples would be truncated). Config NOT changed.")
    if not args.keep:
        shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    main()
