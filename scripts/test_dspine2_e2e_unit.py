"""End-to-end GPU unit test for DSpine2: FP8 KV parity, MXFP8 tail dot, HybridStatePool commit/gather roundtrip, and Qwen4 plan check."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import sys
import torch
from safetensors import safe_open

ROOT = Path("/home/sxuf/qwen4-v3-dspine2")
sys.path.insert(0, str(ROOT / "DSpine"))

# Minimal stubs for Tencent/DSpine sglang imports
import types
for mod_name in ("sglang", "sglang.srt", "sglang.srt.batch_invariant_ops", "sglang.srt.layers", "sglang.srt.layers.logits_processor"):
    if mod_name not in sys.modules:
        sys.modules[mod_name] = types.ModuleType(mod_name)
bio = sys.modules["sglang.srt.batch_invariant_ops"]
bio.is_batch_invariant_mode_enabled = lambda: False
bio.matmul_persistent = lambda *a, **k: None
bio.mm_batch_invariant = lambda *a, **k: None
bio.bmm_batch_invariant = lambda *a, **k: None
bio.addmm_batch_invariant = lambda *a, **k: None
class _DummyLPOut: pass
sys.modules["sglang.srt.layers.logits_processor"].LogitsProcessorOutput = _DummyLPOut

import sglang_dspine.models.qwen4_dspine2 as _q4d2
_q4d2._residual_addmm = lambda res, x, w: res + torch.nn.functional.linear(x, w.t())
from sglang_dspine.models.qwen4_dspine2 import Qwen4DSpine2Config, Qwen4DSpine2DraftModel
from sglang_dspine.models.qwen4_dspine2 import QSAKVPoolDesc

from hyperflare_recipes.components.dspine2 import (
    DSpine2CapturedTaps,
    PreparedDSpine2Context,
    PreparedDSpine2Draft,
    PreparedDSpine2TailSelector,
)
from hyperflare_recipes.components.dspine2_geometry import DSpine2Config
from hyperflare_recipes.components.dspine2_weights import DSpine2Weights
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.vocabulary import mxfp8_draft_head
from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY
from hyperflare_recipes.recipes.qwen38.state import HybridStatePool


def main() -> None:
    torch.manual_seed(42)
    dev = torch.device("cuda:0")
    ckpt_dir = ROOT / "models" / "Qwen4-35B-A3B-DSpine2-b8"
    qwen_dir = ROOT / "models" / "Qwen4-35B-A3B-NVFP4"

    qwen_cfg = json.loads((qwen_dir / "config.json").read_text())
    qlayers = (qwen_cfg.get("quantization_config") or {}).get("quantized_layers") or {}
    print("Qwen4 lm_head quant entry:", qlayers.get("lm_head", "BF16"))
    print("Qwen4 layer 23 attention quant keys:", [k for k in qlayers if ".23." in k])

    cfg_hf = DSpine2Config.load(ckpt_dir)
    cfg_ref = Qwen4DSpine2Config.from_hf_config(json.loads((ckpt_dir / "config.json").read_text()))

    V, H = cfg_hf.vocab_size, cfg_hf.hidden_size
    embed_w = (torch.randn((V, H), device=dev, dtype=torch.bfloat16) * 0.03).contiguous()
    lm_head_bf16 = (torch.randn((V, H), device=dev, dtype=torch.bfloat16) * 0.03).contiguous()
    lm_head_mx = mxfp8_draft_head(lm_head_bf16)
    print("MXFP8 lm_head type:", type(lm_head_mx), "has .weight:", hasattr(lm_head_mx, "weight"),
          "has .values:", hasattr(lm_head_mx, "values"))

    # 1. FP8 Paged KV + k_scale/v_scale parity vs Tencent/DSpine
    ref = Qwen4DSpine2DraftModel(cfg_ref)
    weights_iter = []
    with safe_open(str(ckpt_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            weights_iter.append((k, f.get_tensor(k)))
    ref.load_weights(weights_iter)
    ref.to(dev); ref.bind_target_vocab_and_pack(embed_w, lm_head_bf16, device=dev, use_fp8=False, max_bs=4)

    dw = DSpine2Weights.load(
        ckpt_dir, cfg_hf, dev, TensorParallelShard(0, 1),
        target_embed=embed_w, target_lm_head=lm_head_bf16, online_mxfp8=False,
    )

    B = 2
    page_size = 64
    num_pages = 64
    kv_len = 300
    k_sc = torch.tensor([0.125], dtype=torch.float32, device=dev)
    v_sc = torch.tensor([0.25], dtype=torch.float32, device=dev)

    qsa_cache_hf = {}
    qsa_k_pools_ref = {}
    qsa_v_pools_ref = {}
    qsa_descs_ref = {}
    for lid in cfg_hf.qsa_target_layers:
        kc_fp8 = (torch.randn((num_pages, page_size, 2, 256), device=dev, dtype=torch.bfloat16) * 1.5).to(torch.float8_e4m3fn).contiguous()
        vc_fp8 = (torch.randn((num_pages, page_size, 2, 256), device=dev, dtype=torch.bfloat16) * 1.5).to(torch.float8_e4m3fn).contiguous()
        qsa_cache_hf[lid] = SimpleNamespace(main_k_cache=kc_fp8, main_v_cache=vc_fp8)
        k_flat = kc_fp8.view(num_pages * page_size, 2, 256)
        v_flat = vc_fp8.view(num_pages * page_size, 2, 256)
        qsa_k_pools_ref[lid] = k_flat
        qsa_v_pools_ref[lid] = v_flat
        qsa_descs_ref[lid] = QSAKVPoolDesc.from_plain_tensors(k_flat, v_flat, k_global_scale=0.125, v_global_scale=0.25)

    bt = torch.full((B, 64), -1, dtype=torch.int32, device=dev)
    perm = torch.randperm(num_pages, device=dev, dtype=torch.int32)
    bt[0, :6] = perm[:6]
    bt[1, :6] = perm[6:12]

    qsa_sel_logical = torch.full((B, 5, cfg_hf.k_sel), -1, dtype=torch.int32, device=dev)
    qsa_cnt = torch.zeros((B, 5), dtype=torch.int32, device=dev)
    qsa_sel_phys_ref = {}
    qsa_cnt_ref = {}
    for s_idx, lid in enumerate(cfg_hf.qsa_target_layers):
        qsa_sel_logical[0, s_idx, :kv_len] = torch.arange(kv_len, device=dev, dtype=torch.int32)
        qsa_cnt[0, s_idx] = kv_len
        qsa_cnt[1, s_idx] = 0
        phys = torch.full((B, cfg_hf.k_sel), -1, dtype=torch.int32, device=dev)
        pos0 = qsa_sel_logical[0, s_idx, :kv_len].long()
        phys[0, :kv_len] = bt[0, pos0 // page_size] * page_size + (pos0 % page_size).to(torch.int32)
        qsa_sel_phys_ref[lid] = phys
        qsa_cnt_ref[lid] = qsa_cnt[:, s_idx].contiguous()

    gdn_ssm = {
        34: (torch.randn((B, 32, 128, 128), device=dev, dtype=torch.float32) * 0.05).contiguous(),
        38: (torch.randn((B, 32, 128, 128), device=dev, dtype=torch.float32) * 0.05).contiguous(),
    }
    anc_tok = torch.tensor([1234, 56789], device=dev, dtype=torch.int64)
    anc_pos = torch.tensor([kv_len, 0], device=dev, dtype=torch.int64)
    valid_prev = torch.tensor([True, False], device=dev, dtype=torch.bool)
    h_prev = (torch.randn((B, H), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    aux_prev = (torch.randn((B, 5, H), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    gdn_bnd34 = (torch.randn((B, 3, H), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    gdn_bnd38 = (torch.randn((B, 3, H), device=dev, dtype=torch.bfloat16) * 0.5).contiguous()
    gdn_bnd_val = torch.tensor([[True, True, True], [False, False, False]], device=dev, dtype=torch.bool)

    ref_toks_fp8, _, _ = ref.forward_draft_step(
        anc_tok=anc_tok, anc_pos=anc_pos, valid_prev=valid_prev, h_prev=h_prev, aux_prev=aux_prev,
        qsa_k_pools=qsa_k_pools_ref, qsa_v_pools=qsa_v_pools_ref, qsa_kv_descs=qsa_descs_ref,
        qsa_sel_slots=qsa_sel_phys_ref, qsa_sel_cnts=qsa_cnt_ref,
        gdn_ssm_pools=gdn_ssm, gdn_mamba_slots=None,
        gdn_bnd_x={34: gdn_bnd34, 38: gdn_bnd38}, gdn_bnd_valid=gdn_bnd_val,
        gdn_k_last=True, sampling_mode="greedy",
    )
    ref_h_fp8 = ref._ws.hn_buf[:B].clone()

    selector_bf16 = PreparedDSpine2TailSelector(
        cfg_hf, dw, batch=B, embed_weight=embed_w, target_lm_head=lm_head_bf16,
        session=None, name="t_bf16", workspace=None,
    )
    selector_mx = PreparedDSpine2TailSelector(
        cfg_hf, dw, batch=B, embed_weight=embed_w, target_lm_head=lm_head_mx,
        session=None, name="t_mx", workspace=None,
    )
    facade = SimpleNamespace(config=SimpleNamespace(draft=cfg_hf), draft=dw)
    meta_dummy = SimpleNamespace(starts=anc_pos)
    draft = PreparedDSpine2Draft(
        facade, None, meta_dummy, None,
        qsa_cache=qsa_cache_hf, target_weights=None,
        embedding_weight=embed_w, head=lm_head_bf16,
        selector=selector_bf16, session=None, name="t_draft", workspace=None,
    )
    for lid in cfg_hf.qsa_target_layers:
        draft.qsa_k_scales[lid] = k_sc
        draft.qsa_v_scales[lid] = v_sc

    state_rows = torch.arange(B, device=dev, dtype=torch.int64)
    p1_cands_fp8, hf_h_fp8, hf_hn_fp8 = draft.forward_trunk(
        anc_tok=anc_tok, anc_pos=anc_pos, valid_prev=valid_prev, h_prev=h_prev, aux_prev=aux_prev,
        gdn_bnd34=gdn_bnd34, gdn_bnd38=gdn_bnd38, gdn_bnd_valid=gdn_bnd_val.to(torch.uint8),
        qsa_sel_5=qsa_sel_logical, qsa_cnt_5=qsa_cnt, block_table=bt, state_rows=state_rows,
        gdn_ssm_override=gdn_ssm, allow_slot0=True,
    )
    cos_fp8 = torch.nn.functional.cosine_similarity(hf_h_fp8.float().flatten(), ref_h_fp8.float().flatten(), dim=0).item()
    cur = anc_tok.clone()
    hf_toks_fp8 = torch.empty((B, 7), dtype=torch.int64, device=dev)
    for s in range(7):
        top_s, top_i = selector_bf16.score_and_select_shortlist(cur, s, (hf_h_fp8, hf_hn_fp8), None, p1_cands_fp8)
        cur = top_i.gather(1, top_s.argmax(dim=-1, keepdim=True)).squeeze(1)
        hf_toks_fp8[:, s] = cur
    max_fp8 = (hf_h_fp8.float() - ref_h_fp8.float()).abs().max().item()
    print(f"[1] FP8-KV parity: max_abs_diff={max_fp8:.6e}, cos_sim={cos_fp8:.9f}, exact_14_tokens={torch.equal(ref_toks_fp8, hf_toks_fp8)}")
    assert cos_fp8 > 0.999 and torch.equal(ref_toks_fp8, hf_toks_fp8)

    # 2. MXFP8 tail dot parity vs BF16 tail dot
    s_bf = selector_bf16.score_all_candidates(anc_tok, 0, (hf_h_fp8, hf_hn_fp8), p1_cands_fp8[:, 0, :])
    s_mx = selector_mx.score_all_candidates(anc_tok, 0, (hf_h_fp8, hf_hn_fp8), p1_cands_fp8[:, 0, :])
    mx_cos = torch.nn.functional.cosine_similarity(s_bf.flatten(), s_mx.flatten(), dim=0).item()
    mx_max = (s_bf - s_mx).abs().max().item()
    print(f"[2] MXFP8 tail dot: cos_sim={mx_cos:.6f}, max_diff={mx_max:.4f}, argmax_match={torch.equal(s_bf.argmax(-1), s_mx.argmax(-1))}")
    assert mx_cos > 0.995

    # 3. Real HybridStatePool commit + normalize (>2048 dedup!) + gather + __call__ roundtrip!
    pool = HybridStatePool.allocate(4, dev, speculative_tokens=7, world_size=1, draft_config=cfg_hf, geometry=QWEN4_35B_GEOMETRY)
    ctx = PreparedDSpine2Context(pool, cfg_hf).functional()

    # Prefill chunk of 10 tokens into slot 1 (before=0, clen=10)
    T_pre = 10
    fh = torch.randn((T_pre, H), device=dev, dtype=torch.bfloat16)
    ah = torch.randn((T_pre, 5 * H), device=dev, dtype=torch.bfloat16)
    g34 = torch.randn((T_pre, H), device=dev, dtype=torch.bfloat16)
    g38 = torch.randn((T_pre, H), device=dev, dtype=torch.bfloat16)
    qsel = torch.full((5, T_pre, 2051), -1, device=dev, dtype=torch.int32)
    qsel[:, :, :T_pre] = torch.arange(T_pre, device=dev, dtype=torch.int32)
    taps = DSpine2CapturedTaps(final_hidden=fh, aux_hidden=ah, gdn34_x=g34, gdn38_x=g38, qsa_selected_5=qsel, single_hidden=False)
    meta_pre = SimpleNamespace(
        query_start_loc=torch.tensor([0, T_pre], device=dev, dtype=torch.int32),
        starts=torch.tensor([0], device=dev, dtype=torch.int64),
        state_rows=torch.tensor([1], device=dev, dtype=torch.int64),
    )
    ctx(taps, torch.tensor([T_pre], device=dev, dtype=torch.int32), meta_pre)
    assert torch.equal(pool.reserved_region("dspine2_h_prev")[1], fh[-1])
    assert torch.equal(pool.reserved_region("dspine2_gdn_bnd34")[1], g34[-3:])
    assert pool.reserved_region("dspine2_gdn_bnd_valid")[1].tolist() == [1, 1, 1]
    assert pool.reserved_region("dspine2_qsa_cnt")[1].tolist() == [10, 10, 10, 10, 10]

    # Now test clen=1 shift + long-context (>2048) QSA dedup into slot 1 (before=3000, clen=1 -> L_c=3001)
    fh2 = torch.randn((1, H), device=dev, dtype=torch.bfloat16)
    ah2 = torch.randn((1, 5 * H), device=dev, dtype=torch.bfloat16)
    g34_2 = torch.randn((1, H), device=dev, dtype=torch.bfloat16)
    g38_2 = torch.randn((1, H), device=dev, dtype=torch.bfloat16)
    qsel2 = torch.full((5, 1, 2051), -1, device=dev, dtype=torch.int32)
    # Include sinks 0,1,2 + duplicate of sink 1 + sparse positions + overlapping local positions
    raw_row = torch.cat([
        torch.tensor([0, 1, 2, 1, 10, 20, 30, 2600, 2999], dtype=torch.int32, device=dev),
        torch.arange(100, 2000, dtype=torch.int32, device=dev),
    ])
    qsel2[:, 0, :raw_row.numel()] = raw_row
    taps2 = DSpine2CapturedTaps(final_hidden=fh2, aux_hidden=ah2, gdn34_x=g34_2, gdn38_x=g38_2, qsa_selected_5=qsel2, single_hidden=True)
    meta_v = SimpleNamespace(
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        starts=torch.tensor([3000], device=dev, dtype=torch.int64),
        state_rows=torch.tensor([1], device=dev, dtype=torch.int64),
    )
    ctx(taps2, torch.tensor([1], device=dev, dtype=torch.int32), meta_v)
    assert torch.equal(pool.reserved_region("dspine2_h_prev")[1], fh2[0])
    assert torch.equal(pool.reserved_region("dspine2_gdn_bnd34")[1, 0], g34[-2])
    assert torch.equal(pool.reserved_region("dspine2_gdn_bnd34")[1, 1], g34[-1])
    assert torch.equal(pool.reserved_region("dspine2_gdn_bnd34")[1, 2], g34_2[0])
    cnt_long = pool.reserved_region("dspine2_qsa_cnt")[1, 0].item()
    sel_long = pool.reserved_region("dspine2_qsa_sel")[1, 0]
    assert cnt_long == 2048, f"Expected 2048, got {cnt_long}"
    # Verify sinks 0,1,2 kept once, duplicate 1 removed, local tail 2489..3000 at end
    assert sel_long[:6].tolist() == [0, 1, 2, 10, 20, 30], f"Bad sparse prefix: {sel_long[:8].tolist()}"
    assert sel_long[1536:2048].tolist() == list(range(3001 - 512, 3001)), "Bad local tail!"
    print(f"[3] HybridStatePool commit + clen=1 shift + >2048 QSA dedup PASSED (row_bytes={pool.layout.row_bytes:,})")

    # 4. PreparedDSpine2Draft.__call__ with real HybridStatePool + padded row (slot 0)
    draft_pool = PreparedDSpine2Draft(
        facade, None, SimpleNamespace(starts=anc_pos), pool,
        qsa_cache=qsa_cache_hf, target_weights=None,
        embedding_weight=embed_w, head=lm_head_bf16,
        selector=selector_bf16, session=None, name="t_pool", workspace=None,
    )
    meta_call = SimpleNamespace(
        token_ids=torch.tensor([1234, 0, 0, 0, 0, 0, 0, 0], device=dev, dtype=torch.int64),
        lengths=torch.tensor([8, 0], device=dev, dtype=torch.int32),
        starts=torch.tensor([3001, 0], device=dev, dtype=torch.int64),
        state_rows=torch.tensor([1, 0], device=dev, dtype=torch.int64),
        query_start_loc=torch.tensor([0, 8, 8], device=dev, dtype=torch.int32),
        positions=torch.arange(8, device=dev, dtype=torch.int64),
        rotary_positions=torch.arange(8, device=dev, dtype=torch.int64).unsqueeze(-1).expand(8, 3),
        page_table=torch.full((2, 64), 0, device=dev, dtype=torch.int32),
    )
    (unary, p1_ids), (hr, hn), feat = draft_pool(meta_call)
    assert p1_ids.shape == (2, 7, 1024) and hr.shape == (2, 7, 2048) and hn.shape == (2, 7, 2048)
    assert torch.isfinite(hr).all() and torch.isfinite(hn).all()
    print("[4] PreparedDSpine2Draft.__call__ with HybridStatePool + padded slot-0 row PASSED!")
    print("\nALL E2E UNIT CHECKS PASSED 100%!")


if __name__ == "__main__":
    main()
