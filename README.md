# Qwen4-35B-A3B Single-Spark Recipe (NVIDIA GB10 / SM121)

![Qwen4-35B-A3B Single-Spark Benchmark Card](assets/benchmark-card.png)

Optimized **HyperFlare + DFlash2** serving recipe for **`Qwen/Qwen4-35B-A3B`** on a single **NVIDIA DGX Spark / ASUS Ascent GX10** (GB10, SM121, 128 GiB unified LPDDR5X).

- **Model:** [`local-inference-lab/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4) (NVFP4 routed experts + MXFP8 attention + BF16 sensitive projections + in-place converted NVFP4 PLE table)
- **Drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (5-layer causal GQA block drafter, width 8, quantized at export to MXFP8 body + NVFP4 draft head while target verification stays full precision)
- **Context & Memory:** **5,066,752 KV tokens (51.9 GiB KV pool)** + **700 shared prefix snapshots** + **14 GiB warm prefix cache**, **18s cold boot**, **0 B swap**, verified up to **280,849-token (274K) needle retrieval (3/3 PASS)**.

---

## Measured Results on Single NVIDIA GB10 (DGX Spark / ASUS Ascent GX10, SM121)

All numbers below come directly from raw JSON receipts in [`results/`](results/).

### Headline Before vs. After

| Benchmark | Arm 0 Stock (No-MTP) | Arm 0 Stock (`dflash2-ram`) | **Final Optimized (`final-qwen4-35b-opt`)** | Gain vs. Arm 0 DFlash2 |
| --- | ---: | ---: | ---: | ---: |
| **4-Prompt Decode Mean** (3-run medians) | 50.66 tok/s | 60.67 tok/s | **74.00 tok/s** | **+22.0%** (+46.1% vs. No-MTP) |
| — `math` (prime proof, 400 tok) | 50.70 tok/s | 79.99 tok/s | **97.51 tok/s** (101.8 peak) | **+21.9%** |
| — `structured` (JSON arch, 400 tok) | 50.59 tok/s | 59.07 tok/s | **69.64 tok/s** (73.1 peak) | **+17.9%** |
| — `code` (Red-Black Tree, 400 tok) | 50.69 tok/s | 55.00 tok/s | **69.58 tok/s** (70.1 peak) | **+26.5%** |
| — `prose` (history essay, 400 tok) | 50.67 tok/s | 48.61 tok/s | **59.28 tok/s** (60.7 peak) | **+21.9%** |
| **Cold Prefill @ 10,386 tok** | 4,971 tok/s | 4,911 tok/s | **5,254 tok/s** (`5,323` no-MTP) | **+7.0%** |
| **Cold Prefill @ 41,443 tok** | 5,011 tok/s | 4,956 tok/s | **5,240 tok/s** (`5,335` no-MTP) | **+5.7%** |
| **Cold Prefill @ 82,819 tok** | — | 4,884 tok/s | **5,215 tok/s** (`5,255` no-MTP) | **+6.8%** |
| **Cold Prefill @ 165,620 tok** | — | 4,740 tok/s | **4,968–5,023 tok/s** (33.0s) | **+6.0%** |
| **Multi-Agent `c=1`** (6 turns, 83% cached) | — | 47.9 tok/s (32.04s) | **60.1 tok/s** (25.55s) | **+25.5%** |
| **Multi-Agent `c=2`** (12 turns, 83% cached) | — | — | **91.4 tok/s** (33.62s, p50 TTFT 0.166s) | — |
| **Multi-Agent `c=4`** (24 turns, 83% cached) | — | 119.9 tok/s (p50 TTFT 0.341s) | **135.3 tok/s** (p50 TTFT **0.188s**) | **+12.8%**, **-44.9% p50 TTFT** |
| **Multi-Agent `c=8`** (48 turns, 83% cached) | — | 173.4 tok/s (p50 TTFT 0.604s) | **192.7 tok/s** (p50 TTFT **0.218s**) | **+11.1%**, **-63.9% p50 TTFT** |
| **Live 1-Agent Code Stream** (850 tok, SSE) | — | — | **93.1 tok/s avg** (**132.0 peak**, 121 ms TTFT) | Verified |
| **Live 8× Parallel Code Streams** (3,680 tok) | — | — | **233.5 tok/s avg** (**321.3 peak**, 29–35 t/s each) | Verified |
| **165K Needle Retrieval** (165,710 tok) | — | 3/3 PASS (34.96s) | **3/3 PASS** (**32.99s**, 5,023 tok/s) | Faster + exact |
| **280K Needle Retrieval** (280,849 tok) | — | — | **3/3 PASS** (**59.64s**, 4,709 tok/s e2e) | Verified |
| **Native Vision & Tool Calling** | — | PASS / PASS | **PASS / PASS** | Verified |
| **5-Problem QA Gate** (`top_k=1`) | — | — | **5/5 PASS** (85.0–**132.3 tok/s**!) | Verified |

### Quality & Reasoning Throughput Gate (`results/final-qwen4-35b-opt-extra.json`)

| Task | Tokens | Speed | Result |
| --- | ---: | ---: | :---: |
| `code_bug` (Python sum of odd squares) | 414 | **132.3 tok/s** | PASS (`165`) |
| `math_mod` ($2^{100} \bmod 7$) | 231 | **114.2 tok/s** | PASS (`2`) |
| `math_combo` (5 books, 2 adjacent) | 196 | **99.6 tok/s** | PASS (`48`) |
| `logic_seq` (snail climbing 10m wall) | 441 | **94.3 tok/s** | PASS (`8`) |
| `gsm8k_eggs` (Janet's duck eggs) | 79 | **85.0 tok/s** | PASS (`18`) |
| **280,849-token Needle (3 facts @ 15/50/85%)** | 280,849 in | **4,709 tok/s e2e** (59.64s) | **3/3 PASS** |

---

## What Changed & Why Each Optimization Works

1. **In-Place FP8 → NVFP4 PLE Conversion ([`scripts/convert_ple_to_nvfp4.py`](scripts/convert_ple_to_nvfp4.py)):**
   - Converts the 4 FP8 PLE shards (`128 × 1,250,028 × 128`) from **20.48 GB → 11.52 GB** (`cosine_sim = 0.995543` against `b12x` reference dequantizer), unlocking native RAM-resident PLE (`--embedding-table-storage ram`) with 0 B swap and 51.9 GiB left for KV cache.
2. **Native DFlash2 Support for Qwen4-35B-A3B ([`patches/02-hyperflare-recipes-qwen4-dflash2-sm121.patch`](patches/02-hyperflare-recipes-qwen4-dflash2-sm121.patch)):**
   - Wires `RadixArk/Qwen4-35B-A3B-Dflash2` (`is_causal=True`, `target_layer_ids=[19,23,27,31,35]`, 4-stream mean capture, 2:1 GDN head ratio `16/32`) into `QWEN4_35B_RECIPE`, and adds `top_k: SamplingRange(1, 20)` so exact greedy (`top_k=1`) works.
3. **Export-Time Precision & Draft Acceleration:**
   - `--force-moe-decode-a16`: W4A16 routed experts for decode/verify + calibrated A4 prefill on SM121 (verified faster in the `b12x` tuning ledger across every shape).
   - `--online-mxfp8`: shrinks the 790 MB BF16 DFlash2 draft body → ~400 MB MXFP8.
   - `--draft-head-quantization nvfp4`: shrinks the 1,017 MB BF16 draft `lm_head` → 254 MB NVFP4 (**~5.1 ms → 1.2 ms per speculative round**), while target verification keeps full precision.
4. **SM121 (`(12, 1)`) `H=2048, R=256` Fused Triton Kernels ([`patches/02-hyperflare-recipes-qwen4-dflash2-sm121.patch`](patches/02-hyperflare-recipes-qwen4-dflash2-sm121.patch)):**
   - Unlocks `_hc_gate_bptr_4acc` for `(12, 1)`, `rank=256`, `M >= 1` (`BM=16` for decode/verify; 1.47×–2.33× faster, bit-exact `0.000000` diff at small M).
   - Adds `_combine_norm_4x512` (including `FUSE_MLP=True` fused routed + shared expert + HC combine + grouped RMSNorm) for `H=2048` on `(12, 1)` across prefill, decode, and verify (1.15×–3.01× faster).
   - Adds `_ple_gate_norm_4x512` and `_ple_combine_output_4x512` for `H=2048` on `(12, 1)`.
   - Together, these lift cold prefill by **+6–7%** across 10K–165K context and trim decode/verify step overhead across all 40 layers.
5. **Helios Scheduler Tuning ([`patches/01-hyperflare-helios-scheduler.patch`](patches/01-hyperflare-helios-scheduler.patch)):**
   - Env-var-gated (default behavior unchanged when unset):
     - `FLARE_PREFILL_PRIORITY=16` — lets waiting prompts outbid active decode batches, cutting multi-agent `p50 TTFT` by **-45% to -64%**.
     - `FLARE_COLD_CHECKPOINT_PRIOR=1` — enables prefix snapshot capture on the very first turn after boot.
     - `FLARE_SPEC_WIDTH_BY_BATCH=8:3` — keeps `batch=1, 2, 4, 6` fully adaptive (`--mtp-adaptive-verification` picks `width=4–5` for prose/code and `width=7–8` for math/structured), while capping saturated `batch=8` to `width=3` (`M=24` vs `M=64`, cutting MoE latency from 44 ms → 24 ms per step for **192.7–197.0 tok/s** aggregate throughput).

---

## Pinned Versions & Reproduction Steps

- **`NVIDIA/hyperflare-inference`:** commit `f705086b75c6cc5186dbbc867386cb905dc3a95a` + [`patches/01-hyperflare-helios-scheduler.patch`](patches/01-hyperflare-helios-scheduler.patch)
- **`local-inference-lab/hyperflare-recipes`:** commit `d248db654fd8661964e2b00eb61f4d62f3c2cb7d` + [`patches/02-hyperflare-recipes-qwen4-dflash2-sm121.patch`](patches/02-hyperflare-recipes-qwen4-dflash2-sm121.patch)
- **`flashinfer-python`:** `git+https://github.com/local-inference-lab/flashinfer.git@adb09a82` (adds `H=2048` HyperConnection and 2:1 GDN head ratio)
- **PyTorch / Triton / Transformers:** `torch==2.14.1+cu132`, `triton==3.8.0`, `transformers==5.23.0`

### Quick Start on GX10 / DGX Spark

1. Clone & patch `hyperflare` and `recipes`, build `flare-cli` (`cargo build --release`), sync `recipes/.venv`, and install `flashinfer@adb09a82` + local `ignition` & `flare-heliopause`.
2. Download `local-inference-lab/Qwen4-35B-A3B-NVFP4` and `RadixArk/Qwen4-35B-A3B-Dflash2`, then run `scripts/convert_ple_to_nvfp4.py` once on the target checkpoint.
3. Export the core once (wrap in `systemd-run` over SSH so `ulimit -l` is unlimited for `b12x` `io_uring`):
   ```bash
   ./run.sh export
   ```
4. Serve on `http://0.0.0.0:8000` (OpenAI-compatible `/v1/chat/completions`, model ID `Qwen4-35B-A3B`):
   ```bash
   ./run.sh serve
   ```
5. Optional: run the benchmark suite:
   ```bash
   ./run.sh bench
   ```

> **Tip for ultra-long multi-tenant sessions:** Add `--lossless-kv-compression gpu --prefix-cache-memory 24G` if you want extra host RAM headroom (~+1.5 GiB free) at the cost of ~10 ms extra cold TTFT.
