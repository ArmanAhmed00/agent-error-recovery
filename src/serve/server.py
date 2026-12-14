"""Start a vLLM OpenAI-compatible server for one model from configs/models.yaml.

    python -m src.serve.server --model qwen2.5-7b            # fp16, 2xT4 (tensor parallel)
    python -m src.serve.server --model qwen3-8b --awq        # AWQ, single T4
    python -m src.serve.server --model m1                    # merged fine-tuned model
    python -m src.serve.server --model qwen2.5-7b --print    # only print the command

Runs in the background, writes the server log to server_logs/<model>.log and waits until
/health answers. No reasoning parser is used: Qwen3 thinking text stays in `content`
and the harness splits it off (see src/harness/client.py). The thinking switch is
per request: chat_template_kwargs={"enable_thinking": true|false}.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import List

import yaml

from src.tasks import REPO_ROOT


def vllm_command(model_key: str, models_cfg: dict, awq: bool = False) -> List[str]:
    m = models_cfg["models"][model_key]
    s = models_cfg["serving"]
    if awq:
        if "awq_id" not in m:
            raise SystemExit(f"{model_key} has no AWQ checkpoint in the config")
        weights, tp, quant = m["awq_id"], 1, ["--quantization", "awq"]
    else:
        weights, tp, quant = m["hf_id"], s["tensor_parallel_size"], []
    if not weights.startswith("/") and (REPO_ROOT / weights).exists():
        weights = str(REPO_ROOT / weights)
    return [
        "vllm", "serve", weights,
        "--served-model-name", m["served_name"],
        "--dtype", s["dtype"],
        "--tensor-parallel-size", str(tp),
        "--max-model-len", str(m.get("max_model_len", s["max_model_len"])),
        "--gpu-memory-utilization", str(s["gpu_memory_utilization"]),
        "--port", str(s["port"]),
        "--seed", str(s["seed"]),
        # request logging is off by default; --disable-log-requests no longer exists in 0.34
        *quant,
    ]


def wait_healthy(port: int, proc: subprocess.Popen, timeout_s: float = 1200) -> None:
    url = f"http://localhost:{port}/health"
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise SystemExit(f"vLLM exited with code {proc.returncode}; see the server log")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    print(f"server ready after {time.time() - t0:.0f}s on port {port}")
                    return
        except OSError:
            pass
        time.sleep(5)
    raise SystemExit(f"server not healthy after {timeout_s:.0f}s")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--awq", action="store_true", help="AWQ checkpoint on a single T4")
    ap.add_argument("--print", action="store_true", help="print the command and exit")
    ap.add_argument("--models-config", default=str(REPO_ROOT / "configs" / "models.yaml"))
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(open(args.models_config))
    cmd = vllm_command(args.model, cfg, awq=args.awq)
    print(shlex.join(cmd))
    if args.print:
        return
    m = cfg["models"][args.model]
    if m.get("train_config") and not args.awq and not Path(cmd[2]).exists():
        raise SystemExit(f"{args.model}: merged weights {cmd[2]} not found. Merge the adapter first: "
                         f"python -m src.serve.merge --config {m['train_config']} --out {m['hf_id']}")
    log_dir = REPO_ROOT / "server_logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"{args.model}{'-awq' if args.awq else ''}.log"
    proc = subprocess.Popen(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    (log_dir / "server.pid").write_text(str(proc.pid))
    print(f"pid {proc.pid}, log {log_path}")
    wait_healthy(cfg["serving"]["port"], proc)


if __name__ == "__main__":
    sys.exit(main())
