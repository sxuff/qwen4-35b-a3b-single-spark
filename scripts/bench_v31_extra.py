#!/usr/bin/env python3
"""Run 5-problem QA gate + 1-agent & 8x parallel live coding streams on v3.1 DSpine2 (nvfp4_tail + P16)."""
import concurrent.futures, json, os, shlex, signal, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, "/home/sxuf/qwen4-v3-dspine2/scripts")
import bench_qwen4_v3 as B
from run_v3_bench import FLARE_BIN, CORE_CFG, TRUST, PUB_DEFAULT, get_approval_flags, wait_health

ROOT = Path("/home/sxuf/qwen4-v3-dspine2")
ENTRY = (ROOT / "configs/v31-dspine2-nvfp4tail.entry").read_text().strip()
SERVE_FLAGS = "--mtp-draft-tokens 7 --mtp-adaptive-verification --embedding-table-storage ram --prefix-cache-memory 16G --scheduler-policy throughput"

QA_TASKS = [
    ("gsm8k_eggs", "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?", "18"),
    ("math_mod", "Compute 2^100 mod 7. Show the steps concisely and state the final integer.", "2"),
    ("code_bug", "What is the exact integer output of: print(sum(x*x for x in range(1, 10) if x % 2 == 1))?", "165"),
    ("math_combo", "In how many ways can 5 distinct books be arranged on a shelf if 2 specific books must always be next to each other? State the final integer.", "48"),
    ("logic_seq", "A snail is at the bottom of a 10-meter well. Each day it climbs 3 meters up, and each night it slides 2 meters down. On which day does it first reach the top (10 meters)? State the final integer.", "8"),
]

CODE_PROMPT = (
    "Write a complete, self-contained, production-ready Python module implementing an in-memory LSM-tree "
    "key-value store with MemTable, WAL append/recovery, SSTable flush, Bloom filter, leveled compaction, "
    "range scans, and unit tests. Include clean docstrings and type annotations."
)

approve = get_approval_flags(ENTRY, FLARE_BIN, PUB_DEFAULT)
cmd = [
    str(FLARE_BIN), "run", ENTRY,
    "--config", str(CORE_CFG),
    "--gpus", "0", "--host", "127.0.0.1", "--port", "8000", "--no-advertise",
    *approve, *shlex.split(SERVE_FLAGS),
]
env = os.environ.copy()
env["FLARE_PREFILL_PRIORITY"] = "16"
log_f = open(ROOT / "logs/v31-extra.log", "wb")
proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, start_new_session=True)

try:
    t_boot = wait_health(proc=proc, timeout=180)
    print(f"Booted v3.1 DSpine2 in {t_boot:.1f}s", flush=True)
    B.stream_chat([{"role": "user", "content": "Say hi."}], max_tokens=16, top_k=1)

    # 1. 5-Problem QA Gate (top_k=1)
    qa_out = {}
    qa_pass = 0
    for name, q, expected in QA_TASKS:
        r = B.stream_chat([{"role": "user", "content": q}], max_tokens=600, top_k=1)
        ok = expected in (r["content"] or "")
        qa_pass += int(ok)
        qa_out[name] = {
            "pass": ok, "expected": expected,
            "completion_tokens": r["completion_tokens"],
            "decode_tok_s": r["decode_tok_s"], "ttft_s": r["ttft_s"],
            "content_tail": r["content"][-120:],
        }
        print(f"  [qa:{name:12s}] pass={ok} tok={r['completion_tokens']:3d} dec={r['decode_tok_s']:6.1f} tok/s ttft={r['ttft_s']*1000:5.1f}ms", flush=True)
    print(f"  QA GATE: {qa_pass}/{len(QA_TASKS)} PASS", flush=True)

    # 2. Live 1-Agent Code Stream (~850 tok)
    m0 = B.fetch_metrics()
    r1 = B.stream_chat([{"role": "user", "content": CODE_PROMPT}], max_tokens=850, top_k=1)
    m1 = B.fetch_metrics()
    a1 = B.extract_acceptance_stats(B.metrics_delta(m0, m1))
    print(f"  [live 1-agent code] tok={r1['completion_tokens']} dec={r1['decode_tok_s']:.1f} tok/s ttft={r1['ttft_s']*1000:.1f}ms tau={a1['mean_tokens_per_step']} d1={a1['per_depth'].get('d1')}", flush=True)

    # 3. Live 8x Parallel Code Streams (8 x 460 tok = 3,680 tok)
    m0 = B.fetch_metrics()
    t0 = time.monotonic()
    def run_one(i):
        return B.stream_chat([{"role": "user", "content": f"[Worker {i}] " + CODE_PROMPT}], max_tokens=460, top_k=1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        rs = list(ex.map(run_one, range(8)))
    wall = time.monotonic() - t0
    m1 = B.fetch_metrics()
    a8 = B.extract_acceptance_stats(B.metrics_delta(m0, m1))
    tot_tok = sum(x["completion_tokens"] for x in rs)
    agg = round(tot_tok / wall, 2)
    per_s = [x["decode_tok_s"] for x in rs]
    print(f"  [live 8x parallel code] tot_tok={tot_tok} wall={wall:.2f}s agg={agg:.1f} tok/s (per-stream {min(per_s):.1f}-{max(per_s):.1f} tok/s) tau={a8['mean_tokens_per_step']}", flush=True)

    receipt = {
        "tag": "v31-dspine2-nvfp4tail-p16-extra",
        "entry": ENTRY,
        "qa_pass": qa_pass, "qa_total": len(QA_TASKS), "qa": qa_out,
        "live_1agent_code": {
            "completion_tokens": r1["completion_tokens"], "decode_tok_s": r1["decode_tok_s"],
            "e2e_tok_s": r1["e2e_tok_s"], "ttft_ms": round(r1["ttft_s"]*1000, 1), "acceptance": a1,
        },
        "live_8x_code": {
            "total_tokens": tot_tok, "wall_s": round(wall, 2), "agg_tok_s": agg,
            "per_stream_min_tok_s": min(per_s), "per_stream_max_tok_s": max(per_s), "acceptance": a8,
        },
    }
    out_p = ROOT / "receipts/v31-dspine2-nvfp4tail-p16-extra.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Saved {out_p}", flush=True)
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
