# Qwen4-35B-A3B Single-Spark Recipe (NVIDIA GB10 / SM121)

![Qwen4-35B-A3B Single-Spark Benchmark Card](assets/benchmark-card.png)

Optimized **HyperFlare + DFlash2** serving recipe (**v2**) for **`Qwen/Qwen4-35B-A3B`** on a single **NVIDIA DGX Spark / ASUS Ascent GX10** (GB10, SM121, 128 GiB unified LPDDR5X).

- **Model:** [`local-inference-lab/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4) (NVFP4 routed experts + MXFP8 attention + calibrated FP8 QSA KV scales + BF16 sensitive projections + in-place NVFP4 PLE table; lossless FP8 PLE is also natively supported upstream via `FP8_E4M3_GLOBAL`)
- **Drafter:** [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (5-layer causal GQA block drafter, width 8, with PR #167's mixed `attn_hc` hidden tap + `causal=True` fix, quantized at export to MXFP8 body + NVFP4 draft head while target verification stays full precision)
- **Context & Memory:** **5,066,752 KV tokens (51.9 GiB KV pool)** + **700 shared prefix snapshots** + **14 GiB warm prefix cache**, **18s cold boot**, **0 B swap**, verified up to **275K–280K needle retrieval (3/3 PASS)**.

---

## Measured Results on Single NVIDIA GB10 (DGX Spark / ASUS Ascent GX10, SM121)

All numbers below come directly from raw JSON receipts in [`results/`](results/).

### Headline Progression: Stock vs. v1 vs. v2

| Benchmark | Stock (No-MTP) | Stock (`dflash2`) | v1 Optimized (`final-qwen4-35b-opt`) | **v2 Optimized (`v2-a4tc-w83`)** | Gain vs. Stock DFlash2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **4-Prompt Decode Mean** (3-run medians) | 50.66 tok/s | 60.67 tok/s | 74.00 tok/s | **99.64 tok/s** | **+64.2%** (+96.7% vs. No-MTP) |
| — `math` (prime proof, 400 tok) | 50.70 tok/s | 79.99 tok/s | 97.51 tok/s | **132.97 tok/s** (139.4 peak) | **+66.2%** |
| — `structured` (JSON arch, 400 tok) | 50.59 tok/s | 59.07 tok/s | 69.64 tok/s | **106.55 tok/s** (111.8 peak) | **+80.4%** |
| — `code` (Red-Black Tree, 400 tok) | 50.69 tok/s | 55.00 tok/s | 69.58 tok/s | **83.80 tok/s** (95.7 peak) | **+52.4%** |
| — `prose` (history essay, 400 tok) | 50.67 tok/s | 48.61 tok/s | 59.28 tok/s | **75.08 tok/s** (81.0 peak) | **+54.5%** |
| **Cold Prefill @ 10,386 tok** | 4,971 tok/s | 4,911 tok/s | 5,254 tok/s | **5,285 tok/s** | **+7.6%** |
| **Cold Prefill @ 41,443 tok** | 5,011 tok/s | 4,956 tok/s | 5,240 tok/s | **5,319 tok/s** | **+7.3%** |
| **Cold Prefill @ 82,819 tok** | — | 4,884 tok/s | 5,215 tok/s | **5,205 tok/s** | **+6.6%** |
| **Cold Prefill @ 165,710 tok** | — | 4,740 tok/s | 5,023 tok/s (32.99s) | **5,050 tok/s** (32.82s) | **+6.5%** |
| **Multi-Agent `c=1`** (6 turns, 83% cached) | — | 47.9 tok/s (32.04s) | 60.1 tok/s (25.55s) | **72.2 tok/s** (21.28s) | **+50.7%** |
| **Multi-Agent `c=4`** (24 turns, 83% cached) | — | 119.9 tok/s (p50 0.341s) | 135.3 tok/s (p50 0.188s) | **161.7 tok/s** (p50 **0.185s**) | **+34.9%**, **-45.7% TTFT** |
| **Multi-Agent `c=8`** (48 turns, 83% cached) | — | 173.4 tok/s (p50 0.604s) | 192.7 tok/s (p50 0.218s) | **219.2 tok/s** (p50 **0.221s**) | **+26.4%**, **-63.4% TTFT** |
| **Live 1-Agent Code Stream** (850 tok, SSE) | — | — | 93.1 tok/s (121 ms TTFT) | **133.8 tok/s** (**74 ms** TTFT) | **+43.7% vs. v1** |
| **Live 8× Parallel Code Streams** (3,680 tok) | — | — | 233.5 tok/s (29–35 t/s ea) | **271.2 tok/s** (**36–44 t/s ea**) | **+16.1% vs. v1** |
| **165K Needle Retrieval** (165,710 tok) | — | 3/3 PASS (34.96s) | 3/3 PASS (32.99s) | **3/3 PASS** (**32.82s**, 5,050 tok/s) | Faster + exact |
| **275K–280K Needle Retrieval** | — | — | 3/3 PASS (59.64s, 280.8K) | **3/3 PASS** (**56.39s TTFT**, 4,878 tok/s @ 275K) | Verified |
| **Native Vision & Tool Calling** | — | PASS / PASS | PASS / PASS | **PASS / PASS** | Verified |
| **5-Problem QA Gate** (`top_k=1`) | — | — | 5/5 PASS (85.0–132.3 tok/s) | **5/5 PASS** (**132.6–168.4 tok/s**) | Verified |

### v2 Quality & Reasoning Throughput Gate (`results/v2-a4tc-w83-extra.json`)

| Task | Tokens | v1 Speed | **v2 Speed** | Result |
| --- | ---: | ---: | ---: | :---: |
| `gsm8k_eggs` (Janet's duck eggs) | 118 | 85.0 tok/s | **168.4 tok/s** | PASS (`18`) |
| `math_mod` ($2^{100} \bmod 7$) | 182 | 114.2 tok/s | **154.5 tok/s** | PASS (`2`) |
| `code_bug` (Python sum of odd squares) | 342 | 132.3 tok/s | **148.9 tok/s** | PASS (`165`) |
| `math_combo` (5 books, 2 adjacent) | 184 | 99.6 tok/s | **139.6 tok/s** | PASS (`48`) |
| `logic_seq` (snail climbing 10m wall) | 433 | 94.3 tok/s | **132.6 tok/s** | PASS (`8`) |
| **275,061-token Needle (3 facts @ 15/50/85%)** | 275,061 in | 4,709 tok/s (280.8K) | **4,878.2 tok/s** (56.39s TTFT) | **3/3 PASS** |

---

## What Changed & Why Each Optimization Works

1. **DFlash2 Hidden Tap + Causal Mask Fix (`hyperflare-recipes` PR #167):**
   - Captures `layers[i+1].attn_hc.mix_runtime(residual, normalized)` instead of 4-stream residual mean and enables `causal=True` in `DraftAttention`, lifting SM121 exact target-greedy acceptance length from ~4.0 to ~7.0 tokens/step and driving **+34.6% higher 4-prompt decode mean** (`74.0 → 99.6 tok/s`) and **+43.7% faster live coding** (`93.1 → 133.8 tok/s`).
2. **SM120/SM121 `b12x` Kernel Upgrades (`flashinfer@01e963d0`):**
   - **W4A16 decode MoE (`--force-moe-decode-a16` restored in `run.sh` on `01e963d0`):** `nvfp4_decode_tc` at `01e963d0` suffers from a sub-capacity (`m < plan_m`) OOB zeroing and scratch-overflow bug during DFlash2 speculative verification (`M = 5, 8, 10`), causing intermittent token/tool-call corruption and logit collapses even under greedy sampling (`top_k=1`). Fixed upstream in `local-inference-lab/flashinfer` PR #236 (`d7013292`); keep `--force-moe-decode-a16` until bumping `flashinfer` past `d7013292` (and `hyperflare-recipes` past PR #182 `37136329`).
   - **Parallel PDL scalar-GDN fused verify (PR #230)** across all 30 GDN layers (`25.0 → 15.6 µs/layer`, bit-exact).
   - **Low-SM GB10 MXFP8 large prefill `(128, 128) BK64` (PR #204)** + **4-warp FP8 QSA `QK^T` (PR #218)** + **calibrated per-layer `k_scale`/`v_scale`** loading for QSA FP8 KV cache.
3. **In-Place FP8 → NVFP4 PLE Conversion ([`scripts/convert_ple_to_nvfp4.py`](scripts/convert_ple_to_nvfp4.py)):**
   - Converts the 4 FP8 PLE shards (`128 × 1,250,028 × 128`) from **20.48 GB → 11.52 GB** (`cosine_sim = 0.995543` against `b12x` reference dequantizer), unlocking native RAM-resident PLE (`--embedding-table-storage ram`) with 0 B swap and 51.9 GiB left for KV cache. *(HyperFlare `#732` also supports serving the original 19.1 GiB FP8 PLE directly in RAM with ~43 GiB KV headroom if you prefer zero PLE conversion.)*
4. **SM121 (`(12, 1)`) `H=2048, R=256` Fused Triton Kernels ([`patches/02-hyperflare-recipes-qwen4-dflash2-sm121.patch`](patches/02-hyperflare-recipes-qwen4-dflash2-sm121.patch)):**
   - Unlocks `_hc_gate_bptr_4acc`, `_combine_norm_4x512` (with `FUSE_MLP=True`), `_ple_gate_norm_4x512`, and `_ple_combine_output_4x512` for `H=2048` on `(12, 1)` across prefill, decode, and verify, plus adds `top_k: SamplingRange(1, 20)` for exact greedy (`top_k=1`).
5. **Helios Scheduler Tuning ([`patches/01-hyperflare-helios-scheduler.patch`](patches/01-hyperflare-helios-scheduler.patch)):**
   - Env-var-gated (default behavior unchanged when unset):
     - `FLARE_PREFILL_PRIORITY=16` — cuts multi-agent `p50 TTFT` by **-46% to -63%**.
     - `FLARE_COLD_CHECKPOINT_PRIOR=1` — enables prefix snapshot capture on turn 1 after boot.
     - `FLARE_SPEC_WIDTH_BY_BATCH=8:3` — keeps `batch=1..6` fully adaptive (`--mtp-adaptive-verification`) while capping saturated `batch=8` to `width=3` (`219.2 tok/s` replay, `271.2 tok/s` live 8× parallel, lowest `c=8` p50 TTFT).

---

## Pinned Versions & Reproduction Steps (v2)

- **`NVIDIA/hyperflare-inference`:** commit `6de4d169` + [`patches/01-hyperflare-helios-scheduler.patch`](patches/01-hyperflare-helios-scheduler.patch)
- **`local-inference-lab/hyperflare-recipes`:** commit `31b3156c` (PR #167) + [`patches/02-hyperflare-recipes-qwen4-dflash2-sm121.patch`](patches/02-hyperflare-recipes-qwen4-dflash2-sm121.patch)
- **`flashinfer-python`:** `git+https://github.com/local-inference-lab/flashinfer.git@01e963d0`
- **PyTorch / Triton / Transformers:** `torch==2.14.1+cu132`, `triton==3.8.0`, `transformers==5.23.0`

### Quick Start on GX10 / DGX Spark

1. Clone & patch `hyperflare` (`6de4d169`) and `recipes` (`31b3156c`), build `flare-cli` (`cargo build --release`), sync `recipes/.venv`, and install `flashinfer@01e963d0` + local `ignition` & `flare-heliopause`.
2. Download `local-inference-lab/Qwen4-35B-A3B-NVFP4` (and optionally run `scripts/convert_ple_to_nvfp4.py` for 51.9 GiB KV headroom, or keep lossless FP8 PLE directly). `RadixArk/Qwen4-35B-A3B-Dflash2` is fetched automatically at export time.
3. Export the core once (uses `--autotune-effort default`; wrap in `systemd-run` over SSH so `ulimit -l` is unlimited for `b12x` `io_uring`):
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
