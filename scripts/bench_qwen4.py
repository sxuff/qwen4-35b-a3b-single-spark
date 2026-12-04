#!/usr/bin/env python3
"""Comprehensive, reproducible benchmark + parity + vision + needle suite for Qwen4-35B-A3B on HyperFlare."""
import argparse, base64, concurrent.futures, hashlib, io, json, os, re, shlex, signal
import statistics, struct, subprocess, sys, time, urllib.request, zlib
from pathlib import Path

ROOT = Path.home() / "hillclimb/qwen4-35b-opt"
BASE = "http://127.0.0.1:8000"
MODEL = "Qwen4-35B-A3B"

METRIC_RE = re.compile(
    r"(generated_tokens|prefill_tokens|active_requests|accepted|draft|rounds|step|duration|"
    r"graph_launches|requests_completed|cache_reused|snapshot|checkpoint|engram|prefix|evict|token|kv_)"
)

DECODE_PROMPTS = [
    ("code", "Write a complete, production-quality Python implementation of an async token-bucket rate limiter with per-key state, burst handling, jittered retry backoff, and unit tests. Include concise comments explaining every invariant."),
    ("math", "Prove that the sum of the reciprocals of the primes diverges using Euler's product formula and an elementary bound on the harmonic series. Show every algebraic step clearly without skipping intermediate inequalities."),
    ("prose", "Write a detailed technical postmortem of a distributed consensus split-brain incident caused by asymmetric network packet drops, clock drift on lease renewal, and a misconfigured fencing token verifier. Include timeline, root cause, and remediation."),
    ("structured", "Produce a valid JSON object containing an array named 'services' with 8 realistic microservice definitions for an inference platform. Each service must include name, port, protocol, slo_p99_ms, dependencies (array), health_endpoint, and failure_modes (array of 3 objects with symptom and mitigation). Output only valid JSON."),
]

def mem_info():
    d = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        if k in ("MemAvailable", "SwapTotal", "SwapFree"):
            d[k] = int(v.split()[0]) * 1024
    return d["MemAvailable"], d["SwapTotal"] - d["SwapFree"]

def gpu_info():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=clocks.gr,clocks.sm,temperature.gpu,power.draw",
         "--format=csv,noheader,nounits"], text=True
    ).strip().split(", ")
    return {"clock_gr_mhz": out[0], "clock_sm_mhz": out[1], "temp_c": out[2], "power_w": out[3]}

def fetch_metrics(base=BASE):
    try:
        txt = urllib.request.urlopen(base + "/metrics", timeout=5).read().decode()
    except Exception:
        return {}
    res = {}
    for line in txt.splitlines():
        if not line or line.startswith("#"):
            continue
        k, _, v = line.rpartition(" ")
        if METRIC_RE.search(k):
            try:
                res[k] = res.get(k, 0.0) + float(v)
            except ValueError:
                pass
    return res

def metrics_delta(m0, m1):
    out = {}
    for k in sorted(set(m0) | set(m1)):
        dv = m1.get(k, 0.0) - m0.get(k, 0.0)
        if abs(dv) > 1e-9:
            out[k] = round(dv, 4)
    return out

def stream_chat(messages, *, max_tokens=400, top_k=1, temperature=None, extra=None, base=BASE, model=MODEL, timeout=600):
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if top_k is not None:
        payload["top_k"] = top_k
    if temperature is not None:
        payload["temperature"] = temperature
    if extra:
        payload.update(extra)

    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    t_first = None
    content_parts = []
    reasoning_parts = []
    usage = {}
    finish_reason = None
    tool_calls = []

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                c = delta.get("content")
                r = delta.get("reasoning_content")
                tc = delta.get("tool_calls")
                if c:
                    if t_first is None:
                        t_first = time.monotonic()
                    content_parts.append(c)
                if r:
                    if t_first is None:
                        t_first = time.monotonic()
                    reasoning_parts.append(r)
                if tc:
                    if t_first is None:
                        t_first = time.monotonic()
                    tool_calls.extend(tc)

    t_end = time.monotonic()
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    total_s = t_end - t0
    decode_s = max(t_end - (t_first or t0), 1e-6)
    comp_toks = usage.get("completion_tokens", 0)
    prompt_toks = usage.get("prompt_tokens", 0)
    cached_toks = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    full_text = "".join(reasoning_parts) + "\n<<<SEP>>>\n" + "".join(content_parts)
    return {
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft, 4),
        "total_s": round(total_s, 4),
        "decode_s": round(decode_s, 4),
        "e2e_tok_s": round(comp_toks / total_s, 2) if total_s > 0 else 0.0,
        "decode_tok_s": round(max(comp_toks - 1, 1) / decode_s, 2) if comp_toks > 1 else 0.0,
        "prefill_tok_s": round(prompt_toks / ttft, 1) if ttft > 0 else 0.0,
        "finish_reason": finish_reason,
        "sha256": hashlib.sha256(full_text.encode()).hexdigest(),
        "content": "".join(content_parts),
        "reasoning_len": len("".join(reasoning_parts)),
        "tool_calls": tool_calls,
    }

def bench_decode(runs=3, max_tokens=400, top_k=1):
    # Warmup
    stream_chat([{"role": "user", "content": "Say hello in five words."}], max_tokens=32, top_k=top_k)
    m0 = fetch_metrics()
    per_prompt = {}
    medians_decode = []
    medians_e2e = []
    for name, prompt in DECODE_PROMPTS:
        trials = []
        for r in range(runs):
            res = stream_chat([{"role": "user", "content": prompt}], max_tokens=max_tokens, top_k=top_k)
            trials.append({k: res[k] for k in ("prompt_tokens", "completion_tokens", "ttft_s", "total_s", "decode_s", "decode_tok_s", "e2e_tok_s", "finish_reason", "sha256")})
            print(f"  [decode:{name} r{r+1}] {res['completion_tokens']} tok | decode={res['decode_tok_s']:.2f} e2e={res['e2e_tok_s']:.2f} tok/s | ttft={res['ttft_s']:.3f}s | sha={res['sha256'][:10]}", flush=True)
        med_d = round(statistics.median(t["decode_tok_s"] for t in trials), 2)
        med_e = round(statistics.median(t["e2e_tok_s"] for t in trials), 2)
        medians_decode.append(med_d)
        medians_e2e.append(med_e)
        per_prompt[name] = {"median_decode_tok_s": med_d, "median_e2e_tok_s": med_e, "sha256_unique": len({t["sha256"] for t in trials}), "sha256": trials[0]["sha256"], "trials": trials}
    m1 = fetch_metrics()
    return {
        "mean_median_decode_tok_s": round(statistics.mean(medians_decode), 2),
        "mean_median_e2e_tok_s": round(statistics.mean(medians_e2e), 2),
        "per_prompt": per_prompt,
        "metrics_delta": metrics_delta(m0, m1),
    }

def build_haystack(target_tokens, nonce, needles=None):
    block = (
        "Telemetry archive record: memory channels operating at nominal LPDDR5X frequency, "
        "coherent page table stride verified across unified address space without ECC faults, "
        "background thermal telemetry steady within specification margins across compute partitions.\n"
    )
    # ~38 tokens per block
    n_blocks = max(20, target_tokens // 38)
    parts = [f"Run nonce {nonce}. Read the following archive carefully and answer the question at the end.\n"]
    positions = {}
    if needles:
        for idx, frac in enumerate((0.15, 0.50, 0.85)):
            if idx < len(needles):
                positions[int(n_blocks * frac)] = needles[idx]
    for i in range(n_blocks):
        if i in positions:
            parts.append(f"[KEY ENTRY {i}]: {positions[i]}\n")
        parts.append(f"[{i:05d}] {block}")
    return "".join(parts)

def bench_prefill(sizes=(8192, 32768, 65536)):
    results = {}
    for sz in sizes:
        nonce = f"cold-{sz}-{int(time.time()*1000)}"
        text = build_haystack(sz, nonce) + "\nReply with the single word OK."
        m0 = fetch_metrics()
        res = stream_chat([{"role": "user", "content": text}], max_tokens=16, top_k=1, timeout=600)
        m1 = fetch_metrics()
        row = {
            "target_tokens": sz,
            "prompt_tokens": res["prompt_tokens"],
            "cached_tokens": res["cached_tokens"],
            "ttft_s": res["ttft_s"],
            "prefill_tok_s": res["prefill_tok_s"],
            "metrics_delta": metrics_delta(m0, m1),
        }
        results[str(sz)] = row
        print(f"  [prefill:{sz}] actual={res['prompt_tokens']} cached={res['cached_tokens']} ttft={res['ttft_s']:.3f}s -> {res['prefill_tok_s']:.1f} tok/s", flush=True)
    return results

def bench_agents(concurrency_levels=(1, 4, 8), turns=6, reply_tokens=256):
    sys_prompt = (
        "You are a senior systems engineer conducting a thorough multi-turn code review of a high-performance "
        "CUDA and Rust inference server. Be concise, precise, and concrete.\n\n"
        + ("Architecture context section: " + ("The scheduler separates prefill and verification rounds to bound tail latency while preserving prefix snapshots in unified host memory. " * 25) + "\n") * 8
    )
    turn_prompts = [
        "Summarize the primary memory-bandwidth bottleneck in unified-memory MoE decode and list 3 concrete mitigations.",
        "Given those mitigations, design a lock-free ring buffer layout for passing verification token IDs from Rust to CUDA.",
        "Identify two race conditions that could occur during prefix-cache eviction under concurrent agent sessions and fix them.",
        "Write a concise Rust unit test checking that speculative verification width degrades cleanly as batch size grows.",
        "Analyze how NVFP4 engram residency in RAM changes P90 TTFT when 8 sessions share a 4K-token system prompt.",
        "Produce a final 5-bullet checklist of invariants to verify before deploying this server configuration.",
    ][:turns]

    out = {}
    for level in concurrency_levels:
        nonce = f"ag-c{level}-{int(time.time()*1000)}"
        shared_sys = f"[SessionGroup {nonce}]\n" + sys_prompt
        m0 = fetch_metrics()
        t_wall0 = time.monotonic()

        def run_session(sid):
            msgs = [{"role": "system", "content": shared_sys}]
            recs = []
            for ti, tp in enumerate(turn_prompts):
                msgs.append({"role": "user", "content": f"[Agent {sid} Turn {ti+1}] {tp}"})
                r = stream_chat(msgs, max_tokens=reply_tokens, top_k=1, timeout=600)
                msgs.append({"role": "assistant", "content": r["content"] or "(done)"})
                recs.append({k: r[k] for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "ttft_s", "total_s", "decode_tok_s")})
            return recs

        all_turns = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=level) as ex:
            for recs in ex.map(run_session, range(level)):
                all_turns.extend(recs)
        wall_s = time.monotonic() - t_wall0
        m1 = fetch_metrics()

        ttfts = sorted(t["ttft_s"] for t in all_turns)
        p50 = round(statistics.median(ttfts), 3)
        p90 = round(ttfts[min(len(ttfts) - 1, int(0.9 * len(ttfts)))], 3)
        tot_prompt = sum(t["prompt_tokens"] for t in all_turns)
        tot_cached = sum(t["cached_tokens"] for t in all_turns)
        tot_comp = sum(t["completion_tokens"] for t in all_turns)
        cache_pct = round(100.0 * tot_cached / tot_prompt, 1) if tot_prompt else 0.0
        agg_tps = round(tot_comp / wall_s, 2) if wall_s > 0 else 0.0
        print(f"  [agents c={level}] turns={len(all_turns)} wall={wall_s:.2f}s agg={agg_tps:.1f} tok/s p50_ttft={p50:.3f}s p90_ttft={p90:.3f}s cached={cache_pct:.1f}%", flush=True)
        out[str(level)] = {
            "concurrency": level, "turns": len(all_turns), "wall_s": round(wall_s, 2),
            "agg_output_tok_s": agg_tps, "p50_ttft_s": p50, "p90_ttft_s": p90,
            "total_prompt_tokens": tot_prompt, "total_cached_tokens": tot_cached,
            "cached_pct": cache_pct, "total_completion_tokens": tot_comp,
            "metrics_delta": metrics_delta(m0, m1),
        }
    return out

def bench_needle(target_tokens=131072):
    needles = [
        "The orbital calibration code is COBALT-7491.",
        "The vault passphrase is AMBER-3829.",
        "The beacon frequency is 418.75 MHz.",
    ]
    nonce = f"needle-{target_tokens}-{int(time.time()*1000)}"
    text = build_haystack(target_tokens, nonce, needles) + (
        "\nExtract all three KEY ENTRY facts from the archive: "
        "1) orbital calibration code, 2) vault passphrase, 3) beacon frequency."
    )
    res = stream_chat([{"role": "user", "content": text}], max_tokens=256, top_k=1, timeout=600)
    ans = res["content"] + " " + str(res.get("reasoning_len", 0))
    hits = [code for code in ("COBALT-7491", "AMBER-3829", "418.75") if code in res["content"]]
    print(f"  [needle:{target_tokens}] actual={res['prompt_tokens']} ttft={res['ttft_s']:.2f}s ({res['prefill_tok_s']:.1f} tok/s) hits={len(hits)}/3 ({hits})", flush=True)
    return {
        "target_tokens": target_tokens, "prompt_tokens": res["prompt_tokens"],
        "ttft_s": res["ttft_s"], "prefill_tok_s": res["prefill_tok_s"],
        "hits": len(hits), "matched": hits, "content": res["content"][:500],
    }

def make_png(w, h, rgb_fn):
    raw = bytearray()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            raw.extend(rgb_fn(x, y))
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")

def bench_functional():
    # 1. Vision test (red top half, blue bottom half 256x256)
    png = make_png(256, 256, lambda x, y: (230, 20, 20) if y < 128 else (20, 40, 230))
    b64 = base64.b64encode(png).decode()
    vres = stream_chat([{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": "What two colors appear in the top half and bottom half of this image? Reply concisely."},
        ],
    }], max_tokens=256, top_k=1)
    v_ok = ("red" in vres["content"].lower() and "blue" in vres["content"].lower())
    print(f"  [vision] pass={v_ok} content={vres['content'][:160]!r}", flush=True)

    # 2. Tool call test
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }]
    tres = stream_chat(
        [{"role": "user", "content": "What is the current weather in Tokyo? Use the get_weather tool."}],
        max_tokens=256, top_k=1, extra={"tools": tools, "tool_choice": "auto"},
    )
    t_ok = bool(tres["tool_calls"]) and any("get_weather" in json.dumps(tc) for tc in tres["tool_calls"])
    print(f"  [tools]  pass={t_ok} tool_calls={tres['tool_calls']}", flush=True)
    return {"vision_pass": v_ok, "vision_content": vres["content"][:300], "tools_pass": t_ok, "tool_calls": tres["tool_calls"]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--suites", nargs="+", default=["decode", "prefill", "agents", "needle", "functional"])
    ap.add_argument("--decode-runs", type=int, default=3)
    ap.add_argument("--prefill-sizes", nargs="+", type=int, default=[8192, 32768, 65536])
    ap.add_argument("--agent-levels", nargs="+", type=int, default=[1, 4, 8])
    ap.add_argument("--needle-tokens", type=int, default=131072)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    mem_avail, swap_used = mem_info()
    receipt = {
        "tag": args.tag,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "gpu_start": gpu_info(),
        "mem_available_gib": round(mem_avail / (1 << 30), 2),
        "swap_used_mib": round(swap_used / (1 << 20), 2),
        "results": {},
    }
    print(f"=== BENCH {args.tag} (MemAvail={receipt['mem_available_gib']} GiB, Swap={receipt['swap_used_mib']} MiB) ===", flush=True)
    if "decode" in args.suites:
        receipt["results"]["decode"] = bench_decode(runs=args.decode_runs)
    if "prefill" in args.suites:
        receipt["results"]["prefill"] = bench_prefill(sizes=args.prefill_sizes)
    if "agents" in args.suites:
        receipt["results"]["agents"] = bench_agents(concurrency_levels=args.agent_levels)
    if "needle" in args.suites:
        receipt["results"]["needle"] = bench_needle(target_tokens=args.needle_tokens)
    if "functional" in args.suites:
        receipt["results"]["functional"] = bench_functional()

    mem_avail2, swap_used2 = mem_info()
    receipt["gpu_end"] = gpu_info()
    receipt["mem_available_end_gib"] = round(mem_avail2 / (1 << 30), 2)
    receipt["swap_used_end_mib"] = round(swap_used2 / (1 << 20), 2)

    out_path = Path(args.out) if args.out else (ROOT / "receipts" / f"{args.tag}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"=== SAVED RECEIPT: {out_path} ===", flush=True)

if __name__ == "__main__":
    main()

