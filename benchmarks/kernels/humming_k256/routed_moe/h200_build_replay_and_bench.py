import json, os, hashlib, math
import torch
import torch.nn.functional as F
import vllm._custom_ops  # registers torch.ops._C.silu_and_mul_with_clamp
from safetensors import safe_open
import humming
from humming import dtypes
from humming.config import GemmType, InputQuantizationMode
from humming.schema import HummingInputSchema, HummingWeightSchema
from humming.transform import prepare_and_transform_humming_tensors, process_fused_e8m0_scale
from humming.tune import get_heuristics_config
from humming.forward import humming_forward, may_process_input

SNAP = "/mnt/vllm-ci/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/2cba9e42aa026125f3ed06c6d98c1db82f7ca027"
OUT_DIR = "/mnt/nvme/aoshen-s591/pr3_humming/moe_replay"
os.makedirs(OUT_DIR, exist_ok=True)

with open(os.path.join(SNAP, "model.safetensors.index.json")) as f:
    idx = json.load(f)["weight_map"]

print("GPU:", torch.cuda.get_device_name(0), "torch:", torch.__version__, "humming:", humming.__version__)

layer_id = 6
E_local = 48
E_global = 384
TOP_K = 6
H_DIM = 5120
INTER_DIM = 2304
SWIGLU_LIMIT = 10.0
ROUTED_SCALE = 1.5

open_files = {}
def load_t(key, device="cuda"):
    fn = os.path.join(SNAP, idx[key])
    if fn not in open_files:
        open_files[fn] = safe_open(fn, framework="pt", device=device)
    return open_files[fn].get_tensor(key)

gate_w = load_t(f"layers.{layer_id}.ffn.gate.weight") # [384, 5120]
gate_b = load_t(f"layers.{layer_id}.ffn.gate.bias")   # [384]
print("Real Layer-6 gate:", tuple(gate_w.shape), gate_w.dtype, "bias:", tuple(gate_b.shape), gate_b.dtype)

w13_w_list, w13_s_list, w2_w_list, w2_s_list = [], [], [], []
for e in range(E_local):
    w1 = load_t(f"layers.{layer_id}.ffn.experts.{e}.w1.weight")
    s1 = load_t(f"layers.{layer_id}.ffn.experts.{e}.w1.scale")
    w3 = load_t(f"layers.{layer_id}.ffn.experts.{e}.w3.weight")
    s3 = load_t(f"layers.{layer_id}.ffn.experts.{e}.w3.scale")
    w2 = load_t(f"layers.{layer_id}.ffn.experts.{e}.w2.weight")
    s2 = load_t(f"layers.{layer_id}.ffn.experts.{e}.w2.scale")
    w13_w_list.append(torch.cat([w1, w3], dim=0))
    w13_s_list.append(torch.cat([s1, s3], dim=0))
    w2_w_list.append(w2)
    w2_s_list.append(s2)

w13_w = torch.stack(w13_w_list, dim=0).contiguous() # [48, 4608, 2560] int8
w13_s = torch.stack(w13_s_list, dim=0).contiguous() # [48, 4608, 160] e8m0
w2_w = torch.stack(w2_w_list, dim=0).contiguous()   # [48, 5120, 1152] int8
w2_s = torch.stack(w2_s_list, dim=0).contiguous()   # [48, 5120, 72] e8m0

h_ws = HummingWeightSchema(b_dtype=dtypes.float4e2m1, bs_dtype=dtypes.float8e8m0, weight_scale_group_size=32)
in_schema = HummingInputSchema(
    a_dtype=dtypes.float8e4m3, input_scale_group_size=128,
    input_scale_dtype=dtypes.float32, input_quant_mode=InputQuantizationMode.DynamicGroup,
)

# Prepare production Humming tensors AND un-repacked fused_e8m0 tensors for our GB200 kernel
h13_in = {"weight": w13_w.view(torch.int32).clone(), "weight_scale": w13_s.view(torch.float8_e8m0fnu).clone()}
lcfg13, kt13 = prepare_and_transform_humming_tensors(
    h13_in, shape_n=2*INTER_DIM, shape_k=H_DIM, weight_schema=h_ws,
    input_schema=in_schema, num_experts=E_local, torch_dtype=torch.bfloat16,
)
w13_proc, eo13_proc, ws2_13 = process_fused_e8m0_scale(
    lcfg13, w13_w.view(torch.int32).clone(), w13_s.view(torch.float8_e8m0fnu).clone(),
)

h2_in = {"weight": w2_w.view(torch.int32).clone(), "weight_scale": w2_s.view(torch.float8_e8m0fnu).clone()}
lcfg2, kt2 = prepare_and_transform_humming_tensors(
    h2_in, shape_n=H_DIM, shape_k=INTER_DIM, weight_schema=h_ws,
    input_schema=in_schema, num_experts=E_local, torch_dtype=torch.bfloat16,
)
w2_proc, eo2_proc, ws2_2 = process_fused_e8m0_scale(
    lcfg2, w2_w.view(torch.int32).clone(), w2_s.view(torch.float8_e8m0fnu).clone(),
)

# Save weights bundle (~800 MB) if not already saved
wt_path = os.path.join(OUT_DIR, "weights_l6_e48.pt")
if not os.path.exists(wt_path):
    torch.save({
        "w13_raw": w13_w.view(torch.uint8).cpu(),
        "s13_raw": w13_s.view(torch.uint8).cpu(),
        "w13_proc": w13_proc.view(torch.uint8).cpu(),
        "eo13_proc": eo13_proc.view(torch.uint8).cpu(),
        "ws2_13": ws2_13.cpu(),
        "w2_raw": w2_w.view(torch.uint8).cpu(),
        "s2_raw": w2_s.view(torch.uint8).cpu(),
        "w2_proc": w2_proc.view(torch.uint8).cpu(),
        "eo2_proc": eo2_proc.view(torch.uint8).cpu(),
        "ws2_2": ws2_2.cpu(),
    }, wt_path)
    print("Saved weights_l6_e48.pt")
else:
    print("Reusing existing weights_l6_e48.pt")

tc13_bi0 = get_heuristics_config(lcfg13, use_f16_accum=False, use_batch_invariant=False, gemm_type=GemmType.GROUPED_CONTIGUOUS)
tc13_bi1 = get_heuristics_config(lcfg13, use_f16_accum=False, use_batch_invariant=True,  gemm_type=GemmType.GROUPED_CONTIGUOUS)
tc2_bi0  = get_heuristics_config(lcfg2,  use_f16_accum=False, use_batch_invariant=False, gemm_type=GemmType.GROUPED_CONTIGUOUS)
tc2_bi1  = get_heuristics_config(lcfg2,  use_f16_accum=False, use_batch_invariant=True,  gemm_type=GemmType.GROUPED_CONTIGUOUS)

# Exact deterministic cross-arch SwiGLU with clamp=10.0 (same FP32 polynomial or torch.ops._C? Check both!)
def swiglu_limit_torch(x_bf16: torch.Tensor) -> torch.Tensor:
    out = torch.empty((x_bf16.size(0), INTER_DIM), dtype=torch.bfloat16, device=x_bf16.device)
    torch.ops._C.silu_and_mul_with_clamp(out, x_bf16, SWIGLU_LIMIT, 1.0, 0.0)
    return out

def build_real_routed_workload(name: str, B_global: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    # Realistic hidden states matching RMSNorm'd Layer-6 input scale (~0.5 std)
    x_global = (torch.randn((B_global, H_DIM), generator=g, dtype=torch.float32, device="cuda") * 0.5).to(torch.bfloat16)
    # Real DeepSeek-V4.1-Flash Layer-6 router: logits = x @ gate_w.T; scores = sqrt(softplus(logits)); noaux_tc + bias
    logits = F.linear(x_global.float(), gate_w.float()) # [B_global, 384]
    scores = torch.sqrt(F.softplus(logits))
    sel_scores = scores + gate_b.float().unsqueeze(0)
    topk_idx = torch.topk(sel_scores, k=TOP_K, dim=-1).indices # [B_global, 6]
    topk_w = torch.gather(scores, 1, topk_idx)
    topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTED_SCALE # [B_global, 6] float32

    # Filter to EP8 rank-0 local experts [0..47]
    local_mask = topk_idx < E_local
    tok_ids_local, k_slots = torch.nonzero(local_mask, as_tuple=True)
    exp_ids_local = topk_idx[tok_ids_local, k_slots] # [M_routed] in 0..47
    weights_local = topk_w[tok_ids_local, k_slots]   # [M_routed] float32

    # Keep only tokens that have >=1 local expert (compact B_local)
    uniq_toks, inv_tok = torch.unique(tok_ids_local, sorted=True, return_inverse=True)
    x_local = x_global[uniq_toks].contiguous() # [B_local, 5120] bf16
    B_local = x_local.size(0)

    # Sort routed pairs by expert_id (stable sort preserves token order!)
    sort_order = torch.argsort(exp_ids_local, stable=True)
    sorted_exp = exp_ids_local[sort_order].to(torch.int32)
    sorted_tok = inv_tok[sort_order].to(torch.int32)       # maps routed row -> token in 0..B_local-1
    sorted_w   = weights_local[sort_order].to(torch.float32)

    counts = torch.bincount(sorted_exp, minlength=E_local).to(torch.int32)
    expert_layout = torch.zeros(E_local + 1, dtype=torch.int32, device="cuda")
    expert_layout[1:] = torch.cumsum(counts, dim=0)
    M_routed = int(expert_layout[-1].item())

    # Build deterministic combine table: for each local token t in [0..B_local-1], list its <=6 routed row indices + weights
    tok_slot_rows = torch.full((B_local, TOP_K), -1, dtype=torch.int32, device="cuda")
    tok_slot_w = torch.zeros((B_local, TOP_K), dtype=torch.float32, device="cuda")
    # Fill in ascending sorted_row order (100% deterministic!)
    st_cpu = sorted_tok.cpu().tolist()
    sw_cpu = sorted_w.cpu().tolist()
    fill_cnt = [0] * B_local
    rows_cpu = [[-1]*TOP_K for _ in range(B_local)]
    ws_cpu = [[0.0]*TOP_K for _ in range(B_local)]
    for r_idx, (t_id, wv) in enumerate(zip(st_cpu, sw_cpu)):
        c = fill_cnt[t_id]
        rows_cpu[t_id][c] = r_idx
        ws_cpu[t_id][c] = wv
        fill_cnt[t_id] = c + 1
    tok_slot_rows = torch.tensor(rows_cpu, dtype=torch.int32, device="cuda")
    tok_slot_w = torch.tensor(ws_cpu, dtype=torch.float32, device="cuda")

    counts_list = counts.cpu().tolist()
    nz_counts = [c for c in counts_list if c > 0]
    print(f"\n=== Workload {name} (B_global={B_global} -> B_local={B_local}, M_routed={M_routed}) ===")
    print(f"  active_experts={len(nz_counts)}/{E_local}, min_nz={min(nz_counts)}, "
          f"median_all={sorted(counts_list)[E_local//2]}, max={max(counts_list)}, sum={sum(counts_list)}")
    print(f"  per_expert_counts={counts_list}")

    return {
        "name": name, "B_global": B_global, "B_local": B_local, "M_routed": M_routed,
        "x_local": x_local, "sorted_tok": sorted_tok, "sorted_exp": sorted_exp,
        "sorted_w": sorted_w, "expert_layout": expert_layout,
        "counts": counts, "tok_slot_rows": tok_slot_rows, "tok_slot_w": tok_slot_w,
    }

def deterministic_combine(out_w2: torch.Tensor, tok_slot_rows: torch.Tensor, tok_slot_w: torch.Tensor) -> torch.Tensor:
    # Exact fixed-order k=0..TOP_K-1 FP32 weighted sum -> BF16
    B_local = tok_slot_rows.size(0)
    valid = tok_slot_rows >= 0
    safe_idx = tok_slot_rows.clamp(min=0)
    gathered = out_w2[safe_idx].float() # [B_local, TOP_K, H_DIM]
    w = (tok_slot_w * valid.float()).unsqueeze(-1) # [B_local, TOP_K, 1]
    acc = torch.zeros((B_local, H_DIM), dtype=torch.float32, device=out_w2.device)
    for k in range(TOP_K):
        acc = acc + gathered[:, k, :] * w[:, k, :]
    return acc.to(torch.bfloat16)

def bench_cuda(fn, use_graph: bool, warmup=15, reps=10, rounds=17):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        if use_graph:
            for _ in range(5):
                fn()
            stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                for _ in range(reps):
                    fn()
            stream.synchronize()
            for _ in range(3):
                g.replay()
            stream.synchronize()
            samples = []
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for _ in range(rounds):
                ev0.record(stream)
                g.replay()
                ev1.record(stream)
                stream.synchronize()
                samples.append(ev0.elapsed_time(ev1) * 1000.0 / reps)
        else:
            for _ in range(warmup):
                fn()
            stream.synchronize()
            samples = []
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for _ in range(rounds):
                ev0.record(stream)
                for _ in range(reps):
                    fn()
                ev1.record(stream)
                stream.synchronize()
                samples.append(ev0.elapsed_time(ev1) * 1000.0 / reps)
    samples.sort()
    return samples[rounds // 2]

def sha256_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

locks = torch.zeros(8192, dtype=torch.int32, device="cuda")
workloads_meta = {}
h200_results = {}

for wl_name, B_glob, seed in [("bs8", 64, 101), ("bs32", 256, 202), ("bs64", 512, 303), ("prefill", 2736, 404)]:
    wl = build_real_routed_workload(wl_name, B_glob, seed)
    M = wl["M_routed"]
    el = wl["expert_layout"]
    x_perm = wl["x_local"][wl["sorted_tok"]].contiguous()
    x13_q, x13_s, _ = may_process_input(lcfg13, x_perm)

    out13 = torch.empty((M, 2 * INTER_DIM), dtype=torch.bfloat16, device="cuda")
    act_mid = torch.empty((M, INTER_DIM), dtype=torch.bfloat16, device="cuda")
    out2 = torch.empty((M, H_DIM), dtype=torch.bfloat16, device="cuda")

    # Pre-check warp-union rem_mask stats on bs32 real Layer-6 w13 & w2!
    if wl_name == "bs32":
        # Check expert 0's active tokens on w13
        c0 = int(wl["counts"][0].item())
        if c0 > 0:
            w0_u8 = w13_proc[0].view(torch.uint8)
            eo0 = eo13_proc[0].view(torch.uint8).to(torch.int32)
            lo_n = (w0_u8 & 0x0F).to(torch.int32)
            hi_n = ((w0_u8 >> 4) & 0x0F).to(torch.int32)
            nib = torch.stack([lo_n, hi_n], dim=-1).view(2*INTER_DIM, H_DIM//32, 32)
            mag = nib & 7
            elut = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.int32, device="cuda")
            we = torch.where(mag == 0, torch.zeros_like(mag), eo0.unsqueeze(-1) + elut[mag]) # [4608, 160, 32]
            au8 = x13_q[:c0].view(torch.uint8).view(c0, H_DIM//32, 32)
            amag = au8 & 127
            aex = (amag >> 3).to(torch.int32)
            ae = torch.where(amag == 0, torch.zeros_like(aex), torch.clamp(aex, min=1)) # [c0, 160, 32]
            # Group rows in warps of 32: [144 warps, 32 rows, 160 slabs, 32 k]
            # Test first 32 warps (1024 rows) x all c0 tokens x 160 slabs
            we_w = we[:1024].view(32, 32, 160, 32).unsqueeze(2) # [32, 32, 1, 160, 32]
            ae_w = ae.view(1, 1, c0, 160, 32)
            nz = (we_w > 0) & (ae_w > 0)
            esum = torch.where(nz, we_w + ae_w, torch.full_like(we_w, -999))
            emax = esum.amax(dim=-1, keepdim=True)
            rem = nz & ((emax - esum) >= 8) # [32 warps, 32 rows, c0, 160, 32]
            warp_union = rem.any(dim=1) # [32 warps, c0, 160, 32]
            warp_popc = warp_union.sum(dim=-1).float()
            warp_skip = (warp_popc == 0).float().mean().item() * 100.0
            print(f"  [Layer-6 w13 WARP-32x1 stats (c0={c0})] warp_skip={warp_skip:.2f}%, "
                  f"avg_union_popc={warp_popc.mean().item():.2f}/32, max_union_popc={int(warp_popc.max().item())}/32")

    res_wl = {"M_routed": M, "B_local": wl["B_local"], "counts": wl["counts"].cpu().tolist()}
    for mode_tag, bi_flag, tc13, tc2 in [
        ("h200_bi0", False, tc13_bi0, tc2_bi0),
        ("h200_bi1", True,  tc13_bi1, tc2_bi1),
    ]:
        cc = {"use_batch_invariant": bi_flag, "use_f16_accum": False, "gemm_type": GemmType.GROUPED_CONTIGUOUS.value}
        def run_w13():
            humming_forward(config=lcfg13, inputs=x13_q, weight=kt13["weight"], weight_scale=kt13["weight_scale"],
                            weight_scale_2=kt13["weight_scale_2"], outputs=out13, input_scale=x13_s,
                            expert_layout=el, locks=locks, valid_shape_m=M, compute_config=cc, tuning_config=tc13)
        run_w13(); torch.cuda.synchronize()
        act_mid = swiglu_limit_torch(out13)
        x2_q, x2_s, _ = may_process_input(lcfg2, act_mid)
        def run_w2():
            humming_forward(config=lcfg2, inputs=x2_q, weight=kt2["weight"], weight_scale=kt2["weight_scale"],
                            weight_scale_2=kt2["weight_scale_2"], outputs=out2, input_scale=x2_s,
                            expert_layout=el, locks=locks, valid_shape_m=M, compute_config=cc, tuning_config=tc2)
        run_w2(); torch.cuda.synchronize()

        def run_e2e():
            xp = wl["x_local"][wl["sorted_tok"]]
            xq1, xs1, _ = may_process_input(lcfg13, xp)
            humming_forward(config=lcfg13, inputs=xq1, weight=kt13["weight"], weight_scale=kt13["weight_scale"],
                            weight_scale_2=kt13["weight_scale_2"], outputs=out13, input_scale=xs1,
                            expert_layout=el, locks=locks, valid_shape_m=M, compute_config=cc, tuning_config=tc13)
            torch.ops._C.silu_and_mul_with_clamp(act_mid, out13, SWIGLU_LIMIT, 1.0, 0.0)
            xq2, xs2, _ = may_process_input(lcfg2, act_mid)
            humming_forward(config=lcfg2, inputs=xq2, weight=kt2["weight"], weight_scale=kt2["weight_scale"],
                            weight_scale_2=kt2["weight_scale_2"], outputs=out2, input_scale=xs2,
                            expert_layout=el, locks=locks, valid_shape_m=M, compute_config=cc, tuning_config=tc2)
            return deterministic_combine(out2, wl["tok_slot_rows"], wl["tok_slot_w"])

        final_out = run_e2e(); torch.cuda.synchronize()
        w13_g = bench_cuda(run_w13, use_graph=True)
        w13_s = bench_cuda(run_w13, use_graph=False)
        w2_g  = bench_cuda(run_w2,  use_graph=True)
        w2_s  = bench_cuda(run_w2,  use_graph=False)
        e2e_g = bench_cuda(run_e2e, use_graph=True)
        e2e_s = bench_cuda(run_e2e, use_graph=False)
        res_wl[mode_tag] = {
            "w13_graph_us": round(w13_g, 2), "w13_stream_us": round(w13_s, 2),
            "w2_graph_us":  round(w2_g, 2),  "w2_stream_us":  round(w2_s, 2),
            "e2e_graph_us": round(e2e_g, 2), "e2e_stream_us": round(e2e_s, 2),
            "out13_sha": sha256_tensor(out13), "out2_sha": sha256_tensor(out2),
            "final_sha": sha256_tensor(final_out),
        }
        print(f"  [{wl_name} {mode_tag}] w13={w13_g:.1f}/{w13_s:.1f} us, w2={w2_g:.1f}/{w2_s:.1f} us, "
              f"e2e={e2e_g:.1f}/{e2e_s:.1f} us (graph/stream) | final_sha={res_wl[mode_tag]['final_sha'][:16]}")
        if bi_flag:
            workloads_meta[wl_name] = {
                "B_global": wl["B_global"], "B_local": wl["B_local"], "M_routed": M,
                "x_local": wl["x_local"].cpu(), "sorted_tok": wl["sorted_tok"].cpu(),
                "sorted_exp": wl["sorted_exp"].cpu(), "sorted_w": wl["sorted_w"].cpu(),
                "expert_layout": el.cpu(), "counts": wl["counts"].cpu(),
                "tok_slot_rows": wl["tok_slot_rows"].cpu(), "tok_slot_w": wl["tok_slot_w"].cpu(),
                "x13_q": x13_q.cpu(), "x13_s": x13_s.cpu(),
                "out13_bi1": out13.cpu(), "act_mid_bi1": act_mid.cpu(),
                "x2_q": x2_q.cpu(), "x2_s": x2_s.cpu(),
                "out2_bi1": out2.cpu(), "final_bi1": final_out.cpu(),
            }
    h200_results[wl_name] = res_wl

torch.save(workloads_meta, os.path.join(OUT_DIR, "workloads_and_h200_refs.pt"))
with open(os.path.join(OUT_DIR, "h200_bench_summary.json"), "w") as f:
    json.dump(h200_results, f, indent=2)
print("\nSAVED ALL REPLAY DATA & H200 BENCH SUMMARY TO", OUT_DIR)
