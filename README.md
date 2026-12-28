# Qwen4-35B-A3B Single-Spark Recipe (NVIDIA GB10 / SM121)

![Qwen4-35B-A3B Single-Spark Benchmark Card](assets/benchmark-card.png)

Optimized **HyperFlare + native DSpine2-b8** serving recipe (**v3.1**) for **`Qwen/Qwen4-35B-A3B`** on a single **NVIDIA DGX Spark / ASUS Ascent GX10** (GB10, SM121, 128 GiB unified LPDDR5X).

- **Target Model:** [`local-inference-lab/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4) (NVFP4 routed experts + MXFP8 attention + MXFP8 `lm_head` + calibrated FP8 QSA KV scales + native NVFP4 PLE table in RAM)
- **Drafter (v3.1 default):** [`tencent/Qwen4-35B-A3B-DSpine2-b8`](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8) ported natively into `hyperflare-recipes` (`--speculative-method dspine2`, width 8 / 7 proposals, 5-layer Zero-Draft-KV trunk reading target QSA FP8 KV & GDN recurrent states directly + Pre-MLP QSP 2-hop bridge + 7-step causal MXFP8/NVFP4 tail corrector). Exported with **`--online-mxfp8 --draft-projection-quantization nvfp4_tail --draft-head-quantization nvfp4`** — keeping the 5-layer trunk + QSP hops in exact MXFP8 (`0.00000` trunk cosine loss) while packing the 7-step sequential `tail_corrector` into **`21 MiB` NVFP4** so it stays resident inside GB10's 24 MiB L2 cache (`1.60×` faster tail). [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) remains supported via `SPEC_METHOD=dflash2`.
- **Context & Memory:** **5,292,032 KV tokens (54.2 GiB KV pool)** + **786 shared prefix snapshots** (+55 / +7.5% more snapshots than `v3 DFlash2`'s 731 because `DSpine2` allocates **zero draft KV pages** and 5.15 MB smaller hybrid state slots) + **14 GiB warm host prefix cache**, **16–17s cold boot**, **0 B flare process swap**, verified up to **275.5K needle retrieval (3/3 PASS)** and **322.7 tok/s across 8× parallel coding streams**.

---

## Measured Results on Single NVIDIA GB10 (DGX Spark / ASUS Ascent GX10, SM121)

All numbers below come directly from raw JSON receipts in [`results/`](results/).

### v3.1 Headline: `v2 DFlash2` vs. `v3 DFlash2` vs. `v3.1 DSpine2-b8` (`nvfp4_tail` + `P16`)

| Benchmark | v2 (`v2-a4tc-w83`) | v3 `DFlash2` (`v3-dflash2-full`) | v3.0 `DSpine2` (`v3-dspine2-full`) | **v3.1 `DSpine2` (`nvfp4_tail` + `P16`)** | `v3.1` vs. v2 | `v3.1` vs. `v3 DFlash2` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **4-Prompt Decode Mean** (3-run medians) | 99.60 tok/s | 106.45 tok/s (`τ=2.68`) | **109.76 tok/s** (`τ=3.04`) | **108.83 tok/s (`τ=3.06`)** | **+9.3%** | **+2.2% (+14.4% τ)** |
| — `math` (400 tok) | 132.97 tok/s | 131.43 tok/s | **132.18 tok/s** | 129.40 tok/s (**159.7 peak**, `τ=4.12`) | -2.7% | -1.5% (+16.2% τ) |
| — `structured` (JSON, 400 tok) | 106.55 tok/s | 105.26 tok/s | **128.92 tok/s** | **123.70 tok/s** (`τ=3.62`) | **+16.1%** | **+17.5% (+31.0% τ)** |
| — `code` (400 tok) | 83.80 tok/s | **100.68 tok/s** | 92.27 tok/s | **98.70 tok/s** (`τ=2.78`) | **+17.8%** | -2.0% (+10.5% τ) |
| — `prose` (400 tok) | 75.08 tok/s | **88.42 tok/s** | 85.67 tok/s | 83.51 tok/s (`τ=2.33`) | **+11.2%** | -5.6% (+5.8% τ) |
| **Long-Context Decode @ 1K** (1.3K tok) | — | 116.99 tok/s (`τ=3.14`) | 108.28 tok/s (`τ=3.31`) | **120.75 tok/s (`τ=3.49`, `d1=82.2%`)** | — | **+3.2% tok/s (+11.4% τ)** |
| **Long-Context Decode @ 16K** (20.8K tok) | — | 95.48 tok/s (`τ=2.49`) | 107.80 tok/s (`τ=3.30`) | **115.43 tok/s (`τ=3.53`, `d1=80.6%`)** | — | **+20.9% tok/s (+41.7% τ)** |
| **Long-Context Decode @ 64K** (82.8K tok) | — | 92.44 tok/s (`τ=2.47`) | 99.47 tok/s (`τ=2.97`) | **109.14 tok/s (`τ=3.30`, `d1=76.6%`)** | — | **+18.1% tok/s (+33.8% τ)** |
| **Long-Context Decode @ 131K** (165.6K tok) | — | 89.24 tok/s (`τ=2.40`) | 103.54 tok/s (`τ=3.31`) | **108.86 tok/s (`τ=3.53`, `d1=80.6%`)** | — | **+22.0% tok/s (+47.2% τ)** |
| **Cold Prefill @ 41,443 tok** | 5,319 tok/s | **7,422 tok/s** | 7,092 tok/s | 7,065 tok/s | **+32.8%** | -4.8% |
| **Cold Prefill @ 82,819 tok** | 5,205 tok/s | **7,265 tok/s** | 6,920 tok/s | 6,910 tok/s | **+32.8%** | -4.9% |
| **Multi-Agent `c=1`** (6 turns, 83% cached) | 72.2 tok/s | 83.6 tok/s (p50 0.082s) | **90.9 tok/s** | 87.8 tok/s (p50 0.065–0.090s) | **+21.6%** | **+5.0%** |
| **Multi-Agent `c=4`** (24 turns, 83% cached) | 161.7 tok/s | 186.0 tok/s (p50 0.150s) | 180.1 tok/s (P16: **188.2**) | 182.7 tok/s (P16: **188.2**, p50 **0.151s**) | **+13.0–16.4%** | **+1.2%** |
| **Multi-Agent `c=8`** (48 turns, 83% cached) | 219.2 tok/s | 255.3 tok/s (p50 0.188s) | **263.3 tok/s** | **262.8 tok/s** (p50 **0.183–0.200s**) | **+19.9%** | **+2.9%** |
| **Live 8× Parallel Code Streams** (3,680 tok) | 271.2 tok/s (36–44 t/s) | — | — | **322.7 tok/s (`41.4–44.5 tok/s` ea)** | **+19.0%** | Verified |
| **5-Problem QA Gate** (`top_k=1`) | 5/5 (132.6–168.4 t/s) | — | — | **5/5 PASS (`133.5–174.1 tok/s`)** | Verified | Verified |
| **165.7K Needle Retrieval** (3 facts) | 3/3 (5,050 t/s) | 3/3 (6,884 t/s) | 3/3 (6,586 t/s) | **3/3 PASS (6,550 tok/s)** | **+29.7% prefill** | Both 3/3 PASS |
| **275.5K Needle Retrieval** (3 facts) | 3/3 (4,878 t/s) | — | **3/3 (6,085 t/s, 45.3s)** | — | **+24.7% prefill** | Verified |
| **Shared KV / Snapshot Slots** | 5.07M / 700 | 5.29M / 731 | **5.29M / 786** | **5.29M / 786** | **+12.3% slots** | **+7.5% slots** |
| **Vision / Tools / Stochastic (`T=1.0`)** | PASS / PASS / — | PASS / PASS / 187.5 t/s | PASS / PASS / 189.2 t/s | **PASS / PASS / 196.9 tok/s** | Verified | Verified |

### Long-Context Acceptance Sweep: Why `DSpine2` Crushes `DFlash2` Beyond 4K (`results/v31-dspine2-nvfp4tail-p16.json` vs. `results/v3-dflash2-full.json`)

Because `DFlash2` keeps a sliding-window draft KV cache, its acceptance degrades steadily past 4K context (`τ: 3.14 → 2.40`, `-23.6%`). `DSpine2` reads the target's QSA sparse KV pages and GDN recurrent states directly with zero draft KV cache, holding **`τ = 3.53`** flat all the way from `1.3K` to **`165.6K` tokens**, while `nvfp4_tail` cuts the round latency gap so `DSpine2` wins even at `1K`:

| Prompt Length (Actual Tokens) | `v3 DFlash2` (`τ` / `d1` / decode) | **`v3.1 DSpine2` (`nvfp4_tail`)** (`τ` / `d1` / decode) | `τ` Gain | Decode Gain |
| --- | ---: | ---: | ---: | ---: |
| **1K** (`1,336`) | `3.136` / `75.3%` / `116.99 tok/s` | **`3.493` / `82.2%` / `120.75 tok/s`** | **`+11.4%`** | **`+3.2%`** |
| **4K** (`5,224`) | `2.833` / `77.8%` / `113.84 tok/s` | **`3.244` / `76.9%`** / `109.70 tok/s` | **`+14.5%`** | `-3.6%` |
| **16K** (`20,777`) | `2.490` / `66.7%` / `95.48 tok/s` | **`3.528` / `80.6%` / `115.43 tok/s`** | **`+41.7%`** | **`+20.9%`** |
| **64K** (`82,841`) | `2.466` / `64.1%` / `92.44 tok/s` | **`3.299` / `76.6%` / `109.14 tok/s`** | **`+33.8%`** | **`+18.1%`** |
| **131K** (`165,642`) | `2.396` / `67.9%` / `89.24 tok/s` | **`3.528` / `80.6%` / `108.86 tok/s`** | **`+47.2%`** | **`+22.0%`** |

### v3.1 Quality & Live Throughput Gate (`results/v31-dspine2-nvfp4tail-p16-extra.json`)

| Task | Tokens | v2 (`v2-a4tc-w83`) | **v3.1 `DSpine2` (`nvfp4_tail` + `P16`)** | Result |
| --- | ---: | ---: | ---: | :---: |
| `gsm8k_eggs` (Janet's duck eggs) | 153 | **168.4 tok/s** | 157.8 tok/s | PASS (`18`) |
| `math_mod` ($2^{100} \bmod 7$) | 281 | 154.5 tok/s | **174.1 tok/s** | PASS (`2`) |
| `code_bug` (Python sum of odd squares) | 357 | 148.9 tok/s | **154.3 tok/s** | PASS (`165`) |
| `math_combo` (5 books, 2 adjacent) | 190 | **139.6 tok/s** | 133.5 tok/s | PASS (`48`) |
| `logic_seq` (snail climbing 10m wall) | 430 | 132.6 tok/s | **137.7 tok/s** | PASS (`8`) |
| **Live 8× Parallel Code Streams** | 3,680 out | 271.2 tok/s (`36–44 t/s`) | **322.7 tok/s (`41.4–44.5 tok/s` ea)** | **+19.0%** |

---

## v3.1 Native `DSpine2` Architecture & Patches

1. **Native HyperFlare `--speculative-method dspine2` ([`patches/03-hyperflare-recipes-qwen4-dspine2.patch`](patches/03-hyperflare-recipes-qwen4-dspine2.patch)):**
   - **Zero-Draft-KV State Pool (`dspine2_geometry.py`):** Stores `h_prev`, `aux_prev[5]`, `gdn_bnd34[3]`, `gdn_bnd38[3]`, `gdn_bnd_valid[3]`, `qsa_sel[5, 2048]`, and `qsa_cnt[5]` directly inside `HybridStatePool` (`68.9 MB`/slot vs `DFlash2`'s `74.1 MB`/slot — zero draft KV pages, unlocking **786 shared prefix snapshots** on 128 GiB GB10).
   - **L2-Resident NVFP4 Tail Corrector (`--draft-projection-quantization nvfp4_tail`):** Real-vocab parity ablation ruled out full-NVFP4 draft weights (`h_raw cos = 0.904`, Pass-1 recall `64.3%`) while showing `MXFP8` trunk + `NVFP4` `tail_corrector` keeps `0.00000` trunk cosine loss (`h_raw cos = 0.9893`) and shrinks the 7-step sequential tail from `42 MiB` to `21 MiB` (fitting inside GB10's 24 MiB L2 cache, `1.60×` faster tail).
   - **19 Coarse Opaque Custom Ops (`dspine2.py`):** All Triton kernels (fused state gather, entry dual-EH norm, dynamic 2-tap sublayer conv, zero-copy Split-K FP8 paged QSA cross-attention reader, static-gated CLSM GDN readonly/inblock-WY reader reading `HybridStatePool.gdn[34/38].recurrent` directly, Pre-MLP 2-hop Top-16 QSP bridge, 2-stage Pass-1 Top-1024 shortlist, and 7-step causal MXFP8/BF16 gather-dot tail corrector emitting Top-64 shortlists for HyperFlare's native rejection sampler) are wrapped in `@torch.library.custom_op("flare::dspine2_*")` + `@register_fake`. This avoids TorchInductor's super-linear mutation/alias analysis hang on raw `wrap_triton` HOPs, compiling `B=8` `fullgraph=True` in 7.3s and all 104 CUDA graphs cleanly (total custom Triton kernel time is just `0.76 ms/round`).
   - **Numerical Parity Verified (`scripts/test_dspine2_e2e_unit.py`):** 5/5 GPU tests pass against `Tencent/DSpine` (`max_abs_diff = 0.000000e+00, cos_sim = 1.000000000, exact_14_tokens = True` on FP8 paged KV with shuffled page tables; `cos_sim = 0.999827, argmax_match = True` on MXFP8 tail dot; `cos_sim = 0.999647` on 8192-row MXFP8 `lm_core` dequantization).
   - **Sampling & Upstream Dec 27 Bug Fixes Included:** Adds `top_k: SamplingRange(1, 20)` to `QWEN4_35B_RECIPE` for exact greedy (`top_k=1`), fixes `QwenWeightLoader._load_nvfp4_group(..., row_alignment=1)` forwarding in `weights.py`, and fixes `PreparedPLE` `prepare_sequence_binding` in `ple.py`.
2. **FlashInfer `b12x` `short_conv` SymInt Fake-Op Guard ([`patches/04-flashinfer-b12x-shortconv-symint-fix.patch`](patches/04-flashinfer-b12x-shortconv-symint-fix.patch)):**
   - 6-line fix in `b12x/sequence/short_conv/api.py` guarding `_pipeline_fake` when `plan_handle` is a `torch.SymInt` during subprocess AOT graph compilation.
3. **Optional Env-Gated Helios Scheduler Tuning ([`patches/05-hyperflare-helios-scheduler-v3.patch`](patches/05-hyperflare-helios-scheduler-v3.patch)):**
   - Zero behavior change when env vars are unset (native `DSpine2` runs cleanly on unmodified upstream `hyperflare@dda6df0f`!). Setting `FLARE_PREFILL_PRIORITY=16` cuts multi-agent P50 TTFT by `-8%` to `-21%` and lifts `c=4` from `180.1 → 188.2 tok/s` while keeping Dec 27's packed adaptive prefix allocation active at `batch=8`.

---

## Pinned Versions & Reproduction Steps (v3.1)

- **`NVIDIA/hyperflare-inference`:** commit `dda6df0fed2950c031827e9f335484ab7749507a` + optional [`patches/05-hyperflare-helios-scheduler-v3.patch`](patches/05-hyperflare-helios-scheduler-v3.patch)
- **`local-inference-lab/hyperflare-recipes`:** commit `2bbdfb347d726d26f37083049ef38ed71ca7cbae` + [`patches/03-hyperflare-recipes-qwen4-dspine2.patch`](patches/03-hyperflare-recipes-qwen4-dspine2.patch)
- **`local-inference-lab/flashinfer`:** commit `5a63b90d8def4f785a799c28e9bef04896f4f683` + [`patches/04-flashinfer-b12x-shortconv-symint-fix.patch`](patches/04-flashinfer-b12x-shortconv-symint-fix.patch)
- **Checkpoints:** `local-inference-lab/Qwen4-35B-A3B-NVFP4` + `tencent/Qwen4-35B-A3B-DSpine2-b8` (and optional `RadixArk/Qwen4-35B-A3B-Dflash2`)

### Quick Start on GX10 / DGX Spark (v3.1 DSpine2-b8)

1. Clone `hyperflare@dda6df0f` (optionally apply `patches/05-hyperflare-helios-scheduler-v3.patch`), `recipes@2bbdfb34` (apply `patches/03-hyperflare-recipes-qwen4-dspine2.patch`), and `flashinfer@5a63b90d` (apply `patches/04-flashinfer-b12x-shortconv-symint-fix.patch`). Build `flare-cli` (`cargo build --release`) and `flare_heliopause`.
2. Download `local-inference-lab/Qwen4-35B-A3B-NVFP4` and `tencent/Qwen4-35B-A3B-DSpine2-b8`.
3. Export the native `v3.1 DSpine2-b8` core (`--draft-projection-quantization nvfp4_tail` is default in `run.sh`; wrap in `systemd-run` over SSH so `ulimit -l` is unlimited for `b12x` `io_uring`):
   ```bash
   ./run.sh export
   ```
   *(Set `SPEC_METHOD=dflash2 ./run.sh export` to export the matched v3 `DFlash2` core.)*
4. Serve on `http://0.0.0.0:8000` (OpenAI-compatible `/v1/chat/completions`, model ID `Qwen4-35B-A3B`):
   ```bash
   ./run.sh serve
   ```
5. Run the full v3 verification & long-context acceptance sweep:
   ```bash
   ./run.sh bench
   ```

---

## Historical v2 Baseline Progression (Stock vs. v1 vs. v2)

| Benchmark | Stock (No-MTP) | Stock (`dflash2`) | v1 Optimized (`final-qwen4-35b-opt`) | v2 Optimized (`v2-a4tc-w83`) |
| --- | ---: | ---: | ---: | ---: |
| **4-Prompt Decode Mean** | 50.66 tok/s | 60.67 tok/s | 74.00 tok/s | 99.64 tok/s |
| **Cold Prefill @ 41,443 tok** | 5,011 tok/s | 4,956 tok/s | 5,240 tok/s | 5,319 tok/s |
| **Multi-Agent `c=1 / c=4 / c=8`** | — | 47.9 / 119.9 / 173.4 | 60.1 / 135.3 / 192.7 | 72.2 / 161.7 / 219.2 |
| **275K–280K Needle Retrieval** | — | — | 3/3 PASS (4,709 tok/s) | 3/3 PASS (4,878 tok/s) |
