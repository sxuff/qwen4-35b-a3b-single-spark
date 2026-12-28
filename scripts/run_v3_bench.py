#!/usr/bin/env python3
"""Launch a v3 Flare core, wait for /health, run bench_qwen4_v3.py, and stop cleanly."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path("/home/sxuf/qwen4-v3-dspine2")
FLARE_BIN = ROOT / "hyperflare/flare-cli/target/release/flare"
CORE_CFG = ROOT / "configs/qwen4-v3.toml"
TRUST = ROOT / "configs/trust.toml"
PUB_DEFAULT = ROOT / "configs/development-publisher.json"


def get_approval_flags(entry, flare_bin, pub_keys):
    meta = json.loads(
        subprocess.check_output(
            [
                str(flare_bin),
                "inspect",
                str(entry),
                "--json",
                "--publisher-keys",
                str(pub_keys),
                "--trust-store",
                str(TRUST),
            ],
            text=True,
        )
    )
    pub = meta["core"].get("publisher")
    if isinstance(pub, dict):
        fp = pub.get("fingerprint")
        ns = pub.get("namespace") or "local-development"
    else:
        fp = meta["core"].get("publisher_fingerprint") or meta["core"].get("signing_key_fingerprint")
        ns = pub or "local-development"
    flags = ["--publisher-keys", str(pub_keys), "--trust-store", str(TRUST)]
    if fp:
        flags += ["--dangerously-approve-key", fp, "--dangerously-accept-publisher", ns]
    return flags


def wait_health(url="http://127.0.0.1:8000/health", proc=None, timeout=240):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"flare exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(1)
    raise TimeoutError(f"flare not healthy after {timeout}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--entry", required=True)
    ap.add_argument("--flare-bin", default=str(FLARE_BIN))
    ap.add_argument("--serve-flags", default="--mtp-draft-tokens 7 --mtp-adaptive-verification --embedding-table-storage ram --prefix-cache-memory 16G --scheduler-policy throughput")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--suites", nargs="+", default=["functional", "decode", "longctx", "prefill", "agents", "needle"])
    ap.add_argument("--decode-runs", type=int, default=3)
    ap.add_argument("--longctx-sizes", nargs="+", type=int, default=[1024, 4096, 16384, 65536, 131072])
    ap.add_argument("--prefill-sizes", nargs="+", type=int, default=[8192, 32768, 65536])
    ap.add_argument("--agent-levels", nargs="+", type=int, default=[1, 4, 8])
    ap.add_argument("--needle-tokens", type=int, default=131072)
    args = ap.parse_args()

    approve = get_approval_flags(args.entry, args.flare_bin, PUB_DEFAULT)
    cmd = [
        str(args.flare_bin),
        "run",
        str(args.entry),
        "--config",
        str(CORE_CFG),
        "--gpus",
        "0",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--no-advertise",
        *approve,
        *shlex.split(args.serve_flags),
    ]
    env = os.environ.copy()
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    log_path = ROOT / "logs" / f"serve-{args.tag}.log"
    print(f"[runner] Launching: {' '.join(cmd)}", flush=True)
    log_f = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    try:
        dt = wait_health(proc=proc)
        print(f"[runner] Healthy in {dt:.1f}s (pid={proc.pid})", flush=True)
        bcmd = [
            sys.executable,
            str(ROOT / "scripts/bench_qwen4_v3.py"),
            "--tag",
            args.tag,
            "--suites",
            *args.suites,
            "--decode-runs",
            str(args.decode_runs),
            "--longctx-sizes",
            *[str(x) for x in args.longctx_sizes],
            "--prefill-sizes",
            *[str(x) for x in args.prefill_sizes],
            "--agent-levels",
            *[str(x) for x in args.agent_levels],
            "--needle-tokens",
            str(args.needle_tokens),
        ]
        rc = subprocess.call(bcmd)
        if rc != 0:
            raise SystemExit(rc)
    except Exception:
        print(f"[runner] FAILED — last 60 lines of {log_path}:", flush=True)
        try:
            lines = log_path.read_text(errors="replace").splitlines()[-60:]
            print("\n".join(lines), flush=True)
        except Exception:
            pass
        raise
    finally:
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=20)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
        log_f.close()
        time.sleep(2)
        print(f"[runner] Stopped flare ({args.tag})", flush=True)


if __name__ == "__main__":
    main()
