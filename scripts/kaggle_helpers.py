"""Helpers shared by the Kaggle notebooks C (train a variant) and D (evaluate a group).

Imported by the notebooks after they clone the repo:

    sys.path.insert(0, f"{REPO}/scripts"); from kaggle_helpers import *

Every stage records "passed" / "FAILED ..." in /kaggle/working/results/status.json and
its output in results/<log>; only stages marked fatal stop the notebook. Inputs from
earlier sessions (data, adapters, checkpoints, run logs) are found under /kaggle/input
whatever the dataset or notebook-output name, by the path they had in the repo.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager

WORK = "/kaggle/working"
REPO = f"{WORK}/agent-error-recovery"
RESULTS = f"{WORK}/results"
ALFWORLD_DATA = "/tmp/alfworld_data"   # ~2.3 GB, kept out of the saved output
INPUT = "/kaggle/input"

os.makedirs(RESULTS, exist_ok=True)
os.environ["ALFWORLD_DATA"] = ALFWORLD_DATA
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"]
os.environ["TOKENIZERS_PARALLELISM"] = "false"
STATUS = {}

__all__ = ["WORK", "REPO", "RESULTS", "ALFWORLD_DATA", "STATUS", "save_status", "stage", "sh", "gpu_query",
           "find_inputs", "restore", "restore_run_logs", "use_secret", "setup_env", "collect_and_report"]


def save_status():
    with open(f"{RESULTS}/status.json", "w") as f:
        json.dump(STATUS, f, indent=1)


@contextmanager
def stage(name, fatal=False):
    """Records whether a stage passed. A failed stage does not stop later ones unless fatal."""
    print(f"\n===== {name}", flush=True)
    t0 = time.time()
    STATUS[name] = "running"
    save_status()
    try:
        yield
    except Exception as exc:
        STATUS[name] = f"FAILED after {(time.time() - t0) / 60:.1f} min: {exc}"
        save_status()
        print(f"!! {name}: {STATUS[name]}", flush=True)
        if fatal:
            raise
    else:
        STATUS[name] = f"passed in {(time.time() - t0) / 60:.1f} min"
        save_status()


def sh(cmd, log=None):
    """Runs a bash command in the repo, streams its output here and into results/<log>,
    and raises if it exits non-zero."""
    print(f"$ {cmd}", flush=True)
    fh = open(f"{RESULTS}/{log}", "a") if log else None
    if fh:
        fh.write(f"$ {cmd}\n")
    p = subprocess.Popen(["bash", "-o", "pipefail", "-c", cmd], cwd=REPO if os.path.isdir(REPO) else WORK,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        sys.stdout.write(line)
        if fh:
            fh.write(line)
            fh.flush()
    rc = p.wait()
    if fh:
        fh.write(f"[exit code {rc}]\n")
        fh.close()
    if rc != 0:
        raise RuntimeError(f"exit code {rc}: {cmd}")


def gpu_query(field):
    r = subprocess.run(["nvidia-smi", f"--query-gpu={field}", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True)
    return [x.strip() for x in r.stdout.splitlines() if x.strip()]


def find_inputs(repo_relative):
    """Paths under /kaggle/input that end with this repo-relative path (any dataset or
    notebook output that contains it), newest first."""
    hits = glob.glob(f"{INPUT}/**/{repo_relative}", recursive=True)
    return sorted(hits, key=os.path.getmtime, reverse=True)


def restore(repo_relative, required=False, all_hits=False):
    """Copies the newest input matching repo_relative (file or folder) into the repo; with
    all_hits, merges every match (oldest first, so newer files win). Returns the source
    path(s), or None if there is none (raises if required)."""
    hits = find_inputs(repo_relative)
    if not hits:
        if required:
            raise RuntimeError(f"{repo_relative} not found under {INPUT}: attach the output that has it")
        print(f"(no input for {repo_relative})")
        return None
    dst = os.path.join(REPO, repo_relative)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    sources = list(reversed(hits)) if all_hits else hits[:1]
    for src in sources:
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
        print(f"restored {repo_relative} from {src}")
    return sources if all_hits else sources[0]


def restore_run_logs():
    """Brings back run logs (logs/<run_id>/) from every attached input. When several
    inputs have the same run, the steps.jsonl with the most finished games wins, so
    rerunning only plays the games still missing."""
    best = {}
    for steps in glob.glob(f"{INPUT}/**/logs/*/steps.jsonl", recursive=True):
        run_dir = os.path.dirname(steps)
        n = sum(1 for _ in open(steps))
        rid = os.path.basename(run_dir)
        if rid not in best or n > best[rid][1]:
            best[rid] = (run_dir, n)
    for rid, (run_dir, n) in sorted(best.items()):
        dst = f"{REPO}/logs/{rid}"
        here = f"{dst}/steps.jsonl"
        if os.path.exists(here) and sum(1 for _ in open(here)) >= n:
            continue
        shutil.copytree(run_dir, dst, dirs_exist_ok=True)
        print(f"restored logs/{rid} ({n} steps) from {run_dir}")
    return len(best)


def use_secret(name):
    """Exports a Kaggle secret as an env var if it is attached (never printed)."""
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ[name] = UserSecretsClient().get_secret(name)
        print(f"secret {name}: attached")
        return True
    except Exception:
        print(f"secret {name}: not attached")
        return False


def setup_env(requirements, n_gpus, extra_pip=None, log="setup.log"):
    """GPU check, pip install, version print, ALFWorld data download."""
    sh("nvidia-smi", log=log)
    gpus = gpu_query("name")
    if len(gpus) < n_gpus or not all("T4" in g for g in gpus[:n_gpus]):
        raise RuntimeError(f"this notebook needs {n_gpus} T4 GPU(s) ('GPU T4 x2'), got {gpus}")
    sh("git log --oneline -1", log=log)
    sh("python -m pip install -q " + " ".join(f"-r {r}" for r in requirements), log=log)
    if extra_pip:
        sh(f"python -m pip install -q {extra_pip}", log=log)
    sh(f"python -m pip freeze > {RESULTS}/pip_freeze.txt")
    sh("python -c \"import sys, torch, transformers; print(sys.version.split()[0], torch.__version__, "
       "torch.version.cuda, transformers.__version__, torch.cuda.is_available())\"", log=log)
    sh("alfworld-download 2>&1 | tail -n 5", log=log)
    sh(f"du -sh {ALFWORLD_DATA}; df -h / /kaggle/working /tmp; free -g; nproc", log=log)


def collect_and_report(extra=()):
    """Copies run logs, scores, results and server logs into results/, prints the stage
    summary, and raises if a stage failed (so the Kaggle version shows as failed)."""
    for src, name in ((f"{REPO}/logs", "logs"), (f"{REPO}/server_logs", "server_logs"),
                      (f"{REPO}/results", "repo_results"), *extra):
        if os.path.isdir(src):
            shutil.copytree(src, f"{RESULTS}/{name}", dirs_exist_ok=True)
        elif os.path.isfile(src):
            shutil.copy2(src, f"{RESULTS}/{name}")
    save_status()
    print(json.dumps(STATUS, indent=1))
    failed = [k for k, v in STATUS.items() if not v.startswith(("passed", "not run"))]
    if failed:
        raise RuntimeError(f"stages that did not pass: {failed} (see results/*.log)")
