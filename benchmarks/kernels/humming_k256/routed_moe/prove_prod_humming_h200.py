import ctypes, json, os, subprocess
import torch
from safetensors import safe_open
import humming
from humming import dtypes
from humming.config import GemmType, InputQuantizationMode
from humming.schema import HummingInputSchema, HummingWeightSchema
from humming.transform import prepare_and_transform_humming_tensors, process_fused_e8m0_scale
from humming.tune import get_heuristics_config
from humming.forward import humming_forward, may_process_input

# Compile humming_exact_ref.cu -> libhumming_exact_ref.so
cu_path = "/mnt/nvme/aoshen-s591/pr3_humming/humming_exact_ref.cu"
so_path = "/mnt/nvme/aoshen-s591/pr3_humming/libhumming_exact_ref.so"
subprocess.run([
    "/usr/local/cuda/bin/nvcc", "-O3", "-std=c++17", "--shared", "-Xcompiler", "-fPIC",
    "-gencode", "arch=compute_90a,code=sm_90a", cu_path, "-o", so_path
], check=True)
lib = ctypes.CDLL(so_path)
lib.launch_humming_mxfp4_ref.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p
]

SNAP = "/mnt/vllm-ci/hub/models--deepseek-ai--DeepSeek-V4.1-Flash/snapshots/2cba9e42aa026125f3ed06c6d98c1db82f7ca027"
with open(os.path.join(SNAP, "model.safetensors.index.json")) as f:
    idx = json.load(f)["weight_map"]

layer_id = 6
E = 48
w13_w_list, w13_s_list, w2_w_list, w2_s_list = [], [], [], []
open_files = {}
def load_t(key):
    fn = os.path.join(SNAP, idx[key])
    if fn not in open_files:
        open_files[fn] = safe_open(fn, framework="pt", device="cuda")
    return open_files[fn].get_tensor(key)

for e in range(E):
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

w13_w = torch.stack(w13_w_list, dim=0).contiguous()
w13_s = torch.stack(w13_s_list, dim=0).contiguous()
w2_w = torch.stack(w2_w_list, dim=0).contiguous()
w2_s = torch.stack(w2_s_list, dim=0).contiguous()

h_ws = HummingWeightSchema(b_dtype=dtypes.float4e2m1, bs_dtype=dtypes.float8e8m0, weight_scale_group_size=32)
in_schema = HummingInputSchema(
    a_dtype=dtypes.float8e4m3, input_scale_group_size=128,
    input_scale_dtype=dtypes.float32, input_quant_mode=InputQuantizationMode.DynamicGroup,
)

counts = [17, 14, 12, 10, 9, 8, 8, 7, 7, 6, 6, 6, 5, 5, 5, 5,
          4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2,
          2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
expert_layout = torch.zeros(E + 1, dtype=torch.int32, device="cuda")
expert_layout[1:] = torch.cumsum(torch.tensor(counts, dtype=torch.int32, device="cuda"), dim=0)
M_total = int(expert_layout[-1].item())
locks = torch.zeros(4096, dtype=torch.int32, device="cuda")

torch.manual_seed(12345)
for name, (w_raw, s_raw, N, K) in [("w13", (w13_w, w13_s, 4608, 5120)), ("w2", (w2_w, w2_s, 5120, 2304))]:
    h_tensors = {"weight": w_raw.view(torch.int32).clone(), "weight_scale": s_raw.view(torch.float8_e8m0fnu).clone()}
    lcfg, k_tensors = prepare_and_transform_humming_tensors(
        h_tensors, shape_n=N, shape_k=K, weight_schema=h_ws,
        input_schema=in_schema, num_experts=E, torch_dtype=torch.bfloat16,
    )
    # Also run process_fused_e8m0_scale on un-repacked raw tensors to get exact raw w_mxfp4, w_exp_off, w_scale_2!
    w_proc, eo_proc, ws2_proc = process_fused_e8m0_scale(
        lcfg, w_raw.view(torch.int32).clone(), s_raw.view(torch.float8_e8m0fnu).clone(),
    )
    w_mxfp4_u8 = w_proc.view(torch.uint8).contiguous()
    w_eo_u8 = eo_proc.view(torch.uint8).contiguous()
    ws2_f32 = ws2_proc.contiguous()
    assert torch.equal(ws2_f32, k_tensors["weight_scale_2"]), "ws2 mismatch!"

    tc_bi1 = get_heuristics_config(lcfg, use_f16_accum=False, use_batch_invariant=True, gemm_type=GemmType.GROUPED_CONTIGUOUS)
    cc_bi1 = {"use_batch_invariant": True, "use_f16_accum": False, "gemm_type": GemmType.GROUPED_CONTIGUOUS.value}

    x_bf16 = torch.randn((M_total, K), dtype=torch.bfloat16, device="cuda") * 0.5
    x_q, x_s, _ = may_process_input(lcfg, x_bf16)

    # 1) Isolated single K128 group test (g=0 and g=last) to verify exact WGMMA bytes & K128 pre-scale partial sums!
    for g_test in [0, (K // 128) - 1]:
        x_q_iso = torch.zeros_like(x_q)
        x_q_iso[:, g_test*128:(g_test+1)*128] = x_q[:, g_test*128:(g_test+1)*128]
        x_s_iso = torch.zeros_like(x_s)
        x_s_iso[:, g_test] = 1.0
        out_prod_iso = torch.empty((M_total, N), dtype=torch.bfloat16, device="cuda")
        humming_forward(
            config=lcfg, inputs=x_q_iso, weight=k_tensors["weight"],
            weight_scale=k_tensors["weight_scale"], weight_scale_2=k_tensors["weight_scale_2"],
            outputs=out_prod_iso, input_scale=x_s_iso, expert_layout=expert_layout,
            locks=locks, valid_shape_m=M_total, compute_config=cc_bi1, tuning_config=tc_bi1,
        )
        out_ref_iso = torch.empty_like(out_prod_iso)
        lib.launch_humming_mxfp4_ref(
            x_q_iso.data_ptr(), x_s_iso.data_ptr(), w_mxfp4_u8.data_ptr(),
            w_eo_u8.data_ptr(), ws2_f32.data_ptr(), expert_layout.data_ptr(),
            out_ref_iso.data_ptr(), E, M_total, N, K, 0, 0
        )
        torch.cuda.synchronize()
        diff_iso = (out_prod_iso.view(torch.uint16) != out_ref_iso.view(torch.uint16)).sum().item()
        max_err = (out_prod_iso.float() - out_ref_iso.float()).abs().max().item()
        print(f"[{name}] ISOLATED K128 g={g_test:2d}: bit_diffs={diff_iso}/{out_prod_iso.numel()} max_abs={max_err}")
        if diff_iso > 0:
            bad = (out_prod_iso.view(torch.uint16) != out_ref_iso.view(torch.uint16)).nonzero()[0]
            bm, bn = int(bad[0]), int(bad[1])
            print(f"   first diff at (m={bm}, n={bn}): prod={out_prod_iso[bm,bn].item()} (0x{out_prod_iso.view(torch.uint16)[bm,bn].item():04x}) "
                  f"ref={out_ref_iso[bm,bn].item()} (0x{out_ref_iso.view(torch.uint16)[bm,bn].item():04x})")

    # 2) Full K production humming_forward (BI=1) vs our exact reference (both forward K and reverse K)!
    out_prod = torch.empty((M_total, N), dtype=torch.bfloat16, device="cuda")
    humming_forward(
        config=lcfg, inputs=x_q, weight=k_tensors["weight"],
        weight_scale=k_tensors["weight_scale"], weight_scale_2=k_tensors["weight_scale_2"],
        outputs=out_prod, input_scale=x_s, expert_layout=expert_layout,
        locks=locks, valid_shape_m=M_total, compute_config=cc_bi1, tuning_config=tc_bi1,
    )
    for rev in [0, 1]:
        out_ref = torch.empty_like(out_prod)
        lib.launch_humming_mxfp4_ref(
            x_q.data_ptr(), x_s.data_ptr(), w_mxfp4_u8.data_ptr(),
            w_eo_u8.data_ptr(), ws2_f32.data_ptr(), expert_layout.data_ptr(),
            out_ref.data_ptr(), E, M_total, N, K, rev, 0
        )
        torch.cuda.synchronize()
        diffs = (out_prod.view(torch.uint16) != out_ref.view(torch.uint16)).sum().item()
        max_err = (out_prod.float() - out_ref.float()).abs().max().item()
        print(f"[{name}] FULL K={K} (rev={rev}): bit_diffs={diffs}/{out_prod.numel()} max_abs={max_err}")
        if diffs > 0 and rev == 0:
            bad = (out_prod.view(torch.uint16) != out_ref.view(torch.uint16)).nonzero()[0]
            bm, bn = int(bad[0]), int(bad[1])
            print(f"   first diff at (m={bm}, n={bn}): prod={out_prod[bm,bn].item()} (0x{out_prod.view(torch.uint16)[bm,bn].item():04x}) "
                  f"ref={out_ref[bm,bn].item()} (0x{out_ref.view(torch.uint16)[bm,bn].item():04x})")
