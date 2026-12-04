import json, os, sys, time, torch, flashinfer
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
sys.path.insert(0, os.environ.get("HYPERFLARE_RECIPES_DIR", str(Path.home() / "hillclimb/qwen4-35b-opt/recipes")))
from b12x.sequence.ple_embedding.reference import _dequantize_selected_nvfp4

device = torch.device("cuda:0")
m = Path.home() / "hillclimb/qwen4-35b-opt/models/Qwen4-35B-A3B-NVFP4"
idx_path = m / "model.safetensors.index.json"
idx = json.loads(idx_path.read_text())
wmap = idx["weight_map"]
PLE_PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"

# 1. Inspect FP8 global weight_scale and sample shard statistics
scale_shard = m / wmap[f"{PLE_PREFIX}.weight_scale"]
with safe_open(scale_shard, framework="pt", device="cpu") as f:
    fp8_scale = f.get_tensor(f"{PLE_PREFIX}.weight_scale").float()
print(f"FP8 PLE weight_scale: {fp8_scale.item():.8f} (shape={tuple(fp8_scale.shape)})")

# Pass 1: Find exact global absmax across all 128 shards on GPU (~3 seconds!)
t0 = time.monotonic()
ple_shards = sorted({wmap[f"{PLE_PREFIX}.shard_{i}.weight"] for i in range(128)})
print("PLE shards:", ple_shards)
global_max = 0.0
for sname in ple_shards:
    with safe_open(m / sname, framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.endswith(".weight"):
                t = f.get_tensor(k).to(device=device, dtype=torch.float32) * fp8_scale.to(device)
                mx = t.abs().max().item()
                if mx > global_max:
                    global_max = mx
print(f"Global PLE absmax across 128 shards: {global_max:.6f} ({time.monotonic()-t0:.1f}s)")

# NVFP4 global scale_2: dequant = e2m1 * fp8_scale * scale_2
# Max representable e2m1 = 6.0, max normal fp8_e4m3 = 448.0
scale_2_val = max(global_max / (6.0 * 448.0), 1e-12)
scale_2 = torch.tensor([scale_2_val], dtype=torch.float32, device=device)
inv_scale_2 = (1.0 / scale_2).contiguous()
print(f"NVFP4 weight_scale_2={scale_2_val:.8e}, inv={inv_scale_2.item():.4f}")

# Self-test round-trip on first 4096 rows of shard_0 using b12x's exact _dequantize_selected_nvfp4!
with safe_open(m / wmap[f"{PLE_PREFIX}.shard_0.weight"], framework="pt", device="cpu") as f:
    sample_bf16 = (f.get_tensor(f"{PLE_PREFIX}.shard_0.weight")[:4096].to(device=device, dtype=torch.float32) * fp8_scale.to(device)).to(torch.bfloat16)
packed, sf = flashinfer.fp4_quantize(
    sample_bf16, global_scale=inv_scale_2, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=False
)
sf_e4m3 = sf.view(torch.float8_e4m3fn)
recon = _dequantize_selected_nvfp4(packed, sf_e4m3, scale_2, head_dim=128)
ref = sample_bf16.float()
cos = torch.nn.functional.cosine_similarity(recon.flatten(), ref.flatten(), dim=0).item()
rel_err = ((recon - ref).norm() / ref.norm()).item()
max_err = (recon - ref).abs().max().item()
print(f"ROUND-TRIP CHECK: packed={tuple(packed.shape)} {packed.dtype}, sf={tuple(sf_e4m3.shape)} {sf_e4m3.dtype}")
print(f"  cosine_sim={cos:.6f}, rel_l2_err={rel_err:.5f}, max_abs_err={max_err:.5f}, ref_rms={ref.pow(2).mean().sqrt().item():.5f}")
assert cos > 0.99, f"Round-trip cosine similarity too low: {cos}"

# Pass 2: Convert all 4 PLE shards in-place (write .tmp then atomically replace!)
t1 = time.monotonic()
new_wmap = {k: v for k, v in wmap.items() if not k.startswith(f"{PLE_PREFIX}.")}
scale_2_cpu = scale_2.cpu()
for si, sname in enumerate(ple_shards):
    out_tensors = {}
    if si == 0:
        out_tensors[f"{PLE_PREFIX}.weight_scale_2"] = scale_2_cpu
        new_wmap[f"{PLE_PREFIX}.weight_scale_2"] = sname
    with safe_open(m / sname, framework="pt", device="cpu") as f:
        keys = sorted(k for k in f.keys() if k.endswith(".weight"))
        for k in keys:
            x = (f.get_tensor(k).to(device=device, dtype=torch.float32) * fp8_scale.to(device)).to(torch.bfloat16)
            pk, sf = flashinfer.fp4_quantize(
                x, global_scale=inv_scale_2, sf_vec_size=16, sf_use_ue8m0=False, is_sf_swizzled_layout=False
            )
            prefix = k[:-len(".weight")]
            out_tensors[f"{prefix}.weight"] = pk.cpu().contiguous()
            out_tensors[f"{prefix}.weight_scale"] = sf.view(torch.float8_e4m3fn).cpu().contiguous()
            new_wmap[f"{prefix}.weight"] = sname
            new_wmap[f"{prefix}.weight_scale"] = sname
    tmp = m / (sname + ".nvfp4tmp")
    save_file(out_tensors, str(tmp))
    tmp.replace(m / sname)
    print(f"  [ok] converted {sname} ({len(keys)} planes, {(m/sname).stat().st_size/1e9:.2f} GB)", flush=True)

# Update model.safetensors.index.json, config.json, hf_quant_config.json
idx["weight_map"] = new_wmap
idx_path.write_text(json.dumps(idx, indent=2) + "\n")

cfg_path = m / "config.json"
cfg = json.loads(cfg_path.read_text())
cfg["text_config"]["ple_embedding_dtype"] = "nvfp4"
cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")

hqc_path = m / "hf_quant_config.json"
hqc = json.loads(hqc_path.read_text())
hqc["quantization"]["quantized_layers"][PLE_PREFIX] = {"quant_algo": "NVFP4", "group_size": 16}
hqc_path.write_text(json.dumps(hqc, indent=2) + "\n")

print(f"DONE converting 128 PLE shards to NVFP4 in {time.monotonic()-t1:.1f}s!")

