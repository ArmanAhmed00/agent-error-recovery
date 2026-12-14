"""Experiment suite: play and score a group of conditions from configs/experiments.yaml.

    python -m src.eval.suite --group finetune                 # M0 vs M1-M3 on Qwen2.5-7B
    python -m src.eval.suite --group thinking --max-hours 10  # stop starting runs after 10 h
    python -m src.eval.suite --group finetune --dry-run       # print the plan only
    python -m src.eval.suite --only m1 m3 --limit 5           # a quick check on 5 games

For each model in the group (one vLLM server per model, models in group order):
1. fine-tuned models (`train_config` in models.yaml): merge <output_dir>/final into the
   model's hf_id folder with src.serve.merge if it is not there yet;
2. start the server (src.serve.server), play every condition of that model in every
   setting with src.harness.run (run id <condition>__<setting>__<task list>), stop the
   server;
3. score each run with src.eval.score;
4. with --cleanup, delete merged weights and Hugging Face caches that no later model in
   the group needs (Kaggle disk).

Runs are resume-safe: rerunning skips finished games, so a group can be spread over
sessions (carry logs/ over). Each run gets at most the time left before --max-hours; a run
cut short keeps its finished games. Progress goes to results/suite_status.json.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from src.tasks import REPO_ROOT, load_task_list


@dataclass(frozen=True)
class Condition:
    name: str
    model: str
    thinking: Optional[str]    # None | "on" | "off" | "after_error"
    budget: Optional[int]
    tasks_path: str


def _thinking(v) -> Optional[str]:
    """YAML 1.1 reads bare on/off as booleans: accept both spellings."""
    if v is None:
        return None
    if v is True:
        return "on"
    if v is False:
        return "off"
    v = str(v)
    if v not in ("on", "off", "after_error"):
        raise ValueError(f"thinking must be on, off or after_error, got {v!r}")
    return v


def load_conditions(exp: dict) -> Dict[str, Condition]:
    out = {}
    for name, c in exp["conditions"].items():
        if "__" in name:
            raise ValueError(f"condition name {name!r} must not contain '__'")
        tasks = exp["task_lists"][c.get("tasks", exp["default_tasks"])]
        out[name] = Condition(name, c["model"], _thinking(c.get("thinking")), c.get("budget"), tasks)
    return out


def run_id(cond: Condition, setting: str, task_list_name: str) -> str:
    return f"{cond.name}__{setting}__{task_list_name}"


def task_list_name(path: str) -> str:
    return load_task_list(REPO_ROOT / path)["name"]


def select(exp: dict, group: Optional[str], only: Optional[List[str]]) -> List[Condition]:
    conds = load_conditions(exp)
    if only:
        missing = [n for n in only if n not in conds]
        if missing:
            raise SystemExit(f"unknown conditions: {missing}")
        names = only
    elif group:
        if group not in exp["groups"]:
            raise SystemExit(f"unknown group {group!r}; groups: {sorted(exp['groups'])}")
        names = exp["groups"][group]["conditions"]
    else:
        raise SystemExit("pass --group or --only")
    return [conds[n] for n in names]


def by_model(conds: List[Condition]) -> List[List[Condition]]:
    """Conditions grouped by model, models in first-appearance order."""
    order: Dict[str, List[Condition]] = {}
    for c in conds:
        order.setdefault(c.model, []).append(c)
    return list(order.values())


def harness_cmd(cond: Condition, setting: str, rid: str, limit: Optional[int],
                parallel: Optional[int] = None) -> List[str]:
    cmd = [sys.executable, "-m", "src.harness.run", "--model", cond.model, "--setting", setting,
           "--tasks", cond.tasks_path, "--run-id", rid]
    if cond.thinking is not None:
        cmd += ["--thinking", cond.thinking]
    if cond.budget is not None:
        cmd += ["--thinking-budget", str(cond.budget)]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    if parallel is not None and parallel > 1:
        cmd += ["--parallel", str(parallel)]
    return cmd


def hub_cache_dir(hf_id: str) -> Path:
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
    return Path(hub) / ("models--" + hf_id.replace("/", "--"))


def weights_needed(model_key: str, models: dict) -> List[str]:
    """Hub ids and local folders this model needs (base weights for a merge included)."""
    m = models[model_key]
    if m.get("train_config"):
        base = yaml.safe_load(open(REPO_ROOT / m["train_config"]))["base_model"]
        return [base, m["hf_id"]]
    return [m["hf_id"]]


# ----------------------------------------------------------------------------- processes


def sh(cmd: List[str], log: Path, timeout: Optional[float] = None) -> int:
    """Runs cmd in the repo, appending output to `log` and echoing it. Returns the exit
    code (-9 if killed on timeout)."""
    print("$ " + " ".join(cmd), flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a") as fh:
        fh.write("$ " + " ".join(cmd) + "\n")
        fh.flush()
        p = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             start_new_session=True)
        t0 = time.time()
        try:
            for line in p.stdout:
                sys.stdout.write(line)
                fh.write(line)
                if timeout is not None and time.time() - t0 > timeout:
                    raise subprocess.TimeoutExpired(cmd, timeout)
            return p.wait()
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            fh.write(f"[killed after {timeout:.0f}s: time budget]\n")
            return -9


def gpu_memory_used() -> List[int]:
    r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    return [int(x) for x in r.stdout.split()] if r.returncode == 0 else []


def stop_server(timeout_s: float = 180) -> bool:
    pid_file = REPO_ROOT / "server_logs" / "server.pid"
    if pid_file.exists():
        pid = int(pid_file.read_text())
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                pass
            t0 = time.time()
            while time.time() - t0 < timeout_s / 2 and max(gpu_memory_used() or [0]) > 1000:
                time.sleep(3)
            if max(gpu_memory_used() or [0]) <= 1000:
                break
        pid_file.unlink(missing_ok=True)
    return max(gpu_memory_used() or [0]) <= 1000


# ----------------------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", default=None)
    ap.add_argument("--only", nargs="+", default=None, help="condition names instead of a group")
    ap.add_argument("--settings", nargs="+", default=None, help="default: settings in experiments.yaml")
    ap.add_argument("--tasks", choices=["full", "subset"], default=None, help="override every condition's task list")
    ap.add_argument("--limit", type=int, default=None, help="first N games of each task list (quick check)")
    ap.add_argument("--parallel", type=int, default=None, help="games at once (default: experiments.yaml)")
    ap.add_argument("--max-hours", type=float, default=None, help="do not start or continue runs after this")
    ap.add_argument("--cleanup", action="store_true", help="delete weights no later model needs (disk)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--experiments", default=str(REPO_ROOT / "configs" / "experiments.yaml"))
    ap.add_argument("--models-config", default=str(REPO_ROOT / "configs" / "models.yaml"))
    ap.add_argument("--results", default=str(REPO_ROOT / "results"))
    args = ap.parse_args(argv)

    t_start = time.time()
    exp = yaml.safe_load(open(args.experiments))
    models = yaml.safe_load(open(args.models_config))["models"]
    conds = select(exp, args.group, args.only)
    if args.tasks:
        conds = [Condition(c.name, c.model, c.thinking, c.budget, exp["task_lists"][args.tasks]) for c in conds]
    settings = args.settings or exp["settings"]
    parallel = args.parallel if args.parallel is not None else exp.get("parallel", 1)
    for c in conds:
        if c.model not in models:
            raise SystemExit(f"condition {c.name}: model {c.model!r} is not in models.yaml")
    results = Path(args.results)
    logs = results / "suite_logs"
    status_path = results / "suite_status.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {}

    def save():
        results.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps(status, indent=1) + "\n")

    def hours_left():
        return None if args.max_hours is None else args.max_hours - (time.time() - t_start) / 3600

    groups = by_model(conds)
    plan = []
    for gi, model_conds in enumerate(groups):
        model = model_conds[0].model
        runs = [(c, s, run_id(c, s, task_list_name(c.tasks_path))) for c in model_conds for s in settings]
        plan.append((gi, model, runs))
        print(f"[{model}] " + ", ".join(r for _, _, r in runs))
    if args.dry_run:
        for gi, model, runs in plan:
            m = models[model]
            if m.get("train_config"):
                print("  merge: python -m src.serve.merge --config", m["train_config"], "--out", m["hf_id"])
            print("  server: python -m src.serve.server --model", model)
            for c, s, rid in runs:
                print("  " + " ".join(harness_cmd(c, s, rid, args.limit, parallel)[1:]))
        return

    for gi, model, runs in plan:
        left = hours_left()
        if left is not None and left <= 0.1:
            for _, _, rid in runs:
                status.setdefault(rid, "not started: time budget")
            save()
            continue
        m = models[model]
        key = f"model:{model}"
        if m.get("train_config") and not Path(m["hf_id"]).exists():
            rc = sh([sys.executable, "-m", "src.serve.merge", "--config", m["train_config"], "--out", m["hf_id"]],
                    logs / f"merge_{model}.log")
            if rc != 0:
                status[key] = f"merge FAILED (exit {rc}); see suite_logs/merge_{model}.log"
                save()
                continue
        if not stop_server():
            status[key] = "GPU memory still in use before starting vLLM"
            save()
            continue
        rc = sh([sys.executable, "-m", "src.serve.server", "--model", model], logs / f"server_{model}.log")
        if rc != 0:
            status[key] = f"server FAILED (exit {rc}); see server_logs/{model}.log"
            save()
            continue
        status[key] = "served"
        save()
        try:
            for c, s, rid in runs:
                left = hours_left()
                if left is not None and left <= 0.05:
                    status.setdefault(rid, "not started: time budget")
                    continue
                rc = sh(harness_cmd(c, s, rid, args.limit, parallel), logs / f"{rid}.log",
                        timeout=None if left is None else left * 3600)
                status[rid] = "complete" if rc == 0 else ("cut by time budget (resume later)" if rc == -9
                                                          else f"FAILED (exit {rc}); see suite_logs/{rid}.log")
                save()
        finally:
            stop_server()
        for c, s, rid in runs:
            log = REPO_ROOT / "logs" / rid / "steps.jsonl"
            if log.exists():
                sh([sys.executable, "-m", "src.eval.score", str(log)], logs / f"{rid}.score.log")
        if args.cleanup:
            later = {w for _, mk, _ in plan[gi + 1:] for w in weights_needed(mk, models)}
            for w in weights_needed(model, models):
                if w in later:
                    continue
                target = Path(w) if w.startswith("/") else hub_cache_dir(w)
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
                    print(f"cleanup: removed {target}")
        save()

    print(json.dumps(status, indent=1))
    bad = {k: v for k, v in status.items() if "FAILED" in v}
    if bad:
        raise SystemExit(f"failures: {bad}")


if __name__ == "__main__":
    main()
