import ctypes
import hashlib
import json
import os
import subprocess
import torch
import vllm._custom_ops
import humming
from humming import dtypes
from humming.config import GemmType, InputQuantizationMode
from humming.schema import HummingInputSchema, HummingWeightSchema
from humming.transform import prepare_and_transform_humming_tensors
from humming.tune import get_heuristics_config
from humming.forward import humming_forward, may_process_input

REPLAY_DIR = "/home/inf-aoshen/dual_track/pr3_humming/moe_replay"
SO_FINAL = "/home/inf-aoshen/dual_track/pr3_humming/libgb200_humming_moe_final.so"
SO_V0 = "/home/inf-aoshen/dual_track/pr3_humming/libgb200_humming_moe.so"

E_local = 48
TOP_K = 6
H_DIM = 5120
INTER_DIM = 2304
SWIGLU_LIMIT = 10.0

gpu_name = torch.cuda.get_device_name(0)
gpu_uuid = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader", "-i", "0"],
    text=True,
).strip()
print(f"GPU: {gpu_name} | {gpu_uuid} | torch: {torch.__version__} | humming: {humming.__version__}")

lib = ctypes.CDLL(SO_FINAL)
lib.launch_build_tiles_bm.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
lib.launch_prep_act_hmax2.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
for fn in ["f2i_stream_128x1_w13", "f2i_stream_128x2_w13", "f2i_stream_128x1_w2", "f2i_stream_128x2_w2"]:
    getattr(lib, fn).argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
for fn in ["utcmma_hmax2_w13", "utcmma_hmax2_w2"]:
    getattr(lib, fn).argtypes = [ctypes.c_void_p]*8 + [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]

lib_v0 = ctypes.CDLL(SO_V0)
lib_v0.launch_build_tiles.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
for fn in ["launch_gb200_utcmma_union_w13", "launch_gb200_utcmma_union_w2"]:
    getattr(lib_v0, fn).argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]

wt = torch.load(os.path.join(REPLAY_DIR, "weights_l6_e48.pt"), map_location="cuda", weights_only=True)
wls = torch.load(os.path.join(REPLAY_DIR, "workloads_and_h200_refs.pt"), map_location="cuda", weights_only=False)
with open(os.path.join(REPLAY_DIR, "h200_bench_summary.json")) as f:
    h200_summary = json.load(f)

w13_raw, s13_raw = wt["w13_raw"].contiguous(), wt["s13_raw"].contiguous()
w2_raw,  s2_raw  = wt["w2_raw"].contiguous(),  wt["s2_raw"].contiguous()
w13_proc, eo13_proc, ws2_13 = wt["w13_proc"].contiguous(), wt["eo13_proc"].contiguous(), wt["ws2_13"].contiguous()
w2_proc,  eo2_proc,  ws2_2  = wt["w2_proc"].contiguous(),  wt["eo2_proc"].contiguous(),  wt["ws2_2"].contiguous()

h_ws = HummingWeightSchema(b_dtype=dtypes.float4e2m1, bs_dtype=dtypes.float8e8m0, weight_scale_group_size=32)

# 1) GB200 Native UMMA (MXFP8-grp32 x MXFP4)
in_mxfp8 = HummingInputSchema(
    a_dtype=dtypes.float8e4m3, input_scale_group_size=32,
    input_scale_dtype=dtypes.float8e8m0, input_quant_mode=InputQuantizationMode.DynamicGroup,
)
lcfg13_umma, kt13_umma = prepare_and_transform_humming_tensors(
    {"weight": w13_raw.view(torch.int32).clone(), "weight_scale": s13_raw.view(torch.float8_e8m0fnu).clone()},
    shape_n=2*INTER_DIM, shape_k=H_DIM, weight_schema=h_ws, input_schema=in_mxfp8, num_experts=E_local, torch_dtype=torch.bfloat16,
)
lcfg2_umma, kt2_umma = prepare_and_transform_humming_tensors(
    {"weight": w2_raw.view(torch.int32).clone(), "weight_scale": s2_raw.view(torch.float8_e8m0fnu).clone()},
    shape_n=H_DIM, shape_k=INTER_DIM, weight_schema=h_ws, input_schema=in_mxfp8, num_experts=E_local, torch_dtype=torch.bfloat16,
)
tc13_umma = get_heuristics_config(lcfg13_umma, use_f16_accum=False, use_batch_invariant=False, use_m_major_input_scale=True, gemm_type=GemmType.GROUPED_CONTIGUOUS)
tc2_umma  = get_heuristics_config(lcfg2_umma,  use_f16_accum=False, use_batch_invariant=False, use_m_major_input_scale=True, gemm_type=GemmType.GROUPED_CONTIGUOUS)

# 2) GB200 Native FP8-grp128 (same schema as H200, native SM100 MMA)
in_fp8_128 = HummingInputSchema(
    a_dtype=dtypes.float8e4m3, input_scale_group_size=128,
    input_scale_dtype=dtypes.float32, input_quant_mode=InputQuantizationMode.DynamicGroup,
)
lcfg13_fp8, kt13_fp8 = prepare_and_transform_humming_tensors(
    {"weight": w13_raw.view(torch.int32).clone(), "weight_scale": s13_raw.view(torch.float8_e8m0fnu).clone()},
    shape_n=2*INTER_DIM, shape_k=H_DIM, weight_schema=h_ws, input_schema=in_fp8_128, num_experts=E_local, torch_dtype=torch.bfloat16,
)
lcfg2_fp8, kt2_fp8 = prepare_and_transform_humming_tensors(
    {"weight": w2_raw.view(torch.int32).clone(), "weight_scale": s2_raw.view(torch.float8_e8m0fnu).clone()},
    shape_n=H_DIM, shape_k=INTER_DIM, weight_schema=h_ws, input_schema=in_fp8_128, num_experts=E_local, torch_dtype=torch.bfloat16,
)
tc13_fp8 = get_heuristics_config(lcfg13_fp8, use_f16_accum=False, use_batch_invariant=False, gemm_type=GemmType.GROUPED_CONTIGUOUS)
tc2_fp8  = get_heuristics_config(lcfg2_fp8,  use_f16_accum=False, use_batch_invariant=False, gemm_type=GemmType.GROUPED_CONTIGUOUS)

def sha256_tensor(t: torch.Tensor) -> str:
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

def deterministic_combine(out_w2: torch.Tensor, tok_slot_rows: torch.Tensor, tok_slot_w: torch.Tensor) -> torch.Tensor:
    B_local = tok_slot_rows.size(0)
    valid = tok_slot_rows >= 0
    safe_idx = tok_slot_rows.clamp(min=0)
    gathered = out_w2[safe_idx].float()
    w = (tok_slot_w * valid.float()).unsqueeze(-1)
    acc = torch.zeros((B_local, H_DIM), dtype=torch.float32, device=out_w2.device)
    for k in range(TOP_K):
        acc = acc + gathered[:, k, :] * w[:, k, :]
    return acc.to(torch.bfloat16)

def bench_cuda(fn, use_graph: bool, warmup=10, reps=10, rounds=17):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        if use_graph:
            for _ in range(4):
                fn()
            stream.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                for _ in range(reps):
                    fn()
            stream.synchronize()
            for _ in range(2):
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

locks = torch.zeros(8192, dtype=torch.int32, device="cuda")
cc_gc = {"use_batch_invariant": False, "use_f16_accum": False, "gemm_type": GemmType.GROUPED_CONTIGUOUS.value}
cc_umma = {"use_batch_invariant": False, "use_f16_accum": False, "use_m_major_input_scale": True, "gemm_type": GemmType.GROUPED_CONTIGUOUS.value}

out_json = {
    "meta": {
        "gpu_name": gpu_name,
        "gpu_uuid_driver": gpu_uuid,
        "torch": torch.__version__,
        "humming": humming.__version__,
        "timing": {"rounds": 17, "reps": 10, "metric": "median_us"},
    },
    "workloads": {},
}

for wl_name in ["bs8", "bs32", "bs64", "prefill"]:
    wl = wls[wl_name]
    M = int(wl["M_routed"])
    B_local = int(wl["B_local"])
    x_local = wl["x_local"].cuda()
    sorted_tok = wl["sorted_tok"].cuda()
    el = wl["expert_layout"].cuda()
    counts = wl["counts"].cuda()
    tok_slot_rows = wl["tok_slot_rows"].cuda()
    tok_slot_w = wl["tok_slot_w"].cuda()

    h200_out13 = wl["out13_bi1"].cuda()
    h200_out2 = wl["out2_bi1"].cuda()
    h200_final = wl["final_bi1"].cuda()

    # Exact tile buffers per BM
    bm_f2i = 1 if M <= 64 else 2
    mt_f2i = int(((counts + bm_f2i - 1) // bm_f2i).sum().item())
    mt_ut8 = int(((counts + 7) // 8).sum().item())
    mt_v0  = int(((counts + 15) // 16).sum().item())
    tb_f2i = torch.empty((mt_f2i, 3), dtype=torch.int32, device="cuda")
    tb_ut8 = torch.empty((mt_ut8, 3), dtype=torch.int32, device="cuda")
    tb_v0  = torch.empty((mt_v0,  3), dtype=torch.int32, device="cuda")
    age13 = torch.empty((M, 160, 24), dtype=torch.uint32, device="cuda")
    ah213 = torch.empty((M, 160, 32), dtype=torch.float16, device="cuda")
    age2  = torch.empty((M,  72, 24), dtype=torch.uint32, device="cuda")
    ah22  = torch.empty((M,  72, 32), dtype=torch.float16, device="cuda")

    out13_tmp = torch.empty((M, 2 * INTER_DIM), dtype=torch.bfloat16, device="cuda")
    act_tmp   = torch.empty((M, INTER_DIM), dtype=torch.bfloat16, device="cuda")
    out2_tmp  = torch.empty((M, H_DIM), dtype=torch.bfloat16, device="cuda")

    x_perm = x_local[sorted_tok].contiguous()
    x13_q_gb, x13_s_gb, _ = may_process_input(lcfg13_fp8, x_perm)
    torch.ops._C.silu_and_mul_with_clamp(act_tmp, h200_out13, SWIGLU_LIMIT, 1.0, 0.0)
    x2_q_gb, x2_s_gb, _ = may_process_input(lcfg2_fp8, act_tmp)
    x13_q_um, x13_s_um, _ = may_process_input(lcfg13_umma, x_perm, m_major_scale=True)
    x2_q_um, x2_s_um, _ = may_process_input(lcfg2_umma, act_tmp, m_major_scale=True)

    f2i_w13_fn = lib.f2i_stream_128x1_w13 if bm_f2i == 1 else lib.f2i_stream_128x2_w13
    f2i_w2_fn  = lib.f2i_stream_128x1_w2  if bm_f2i == 1 else lib.f2i_stream_128x2_w2

    # --- Define all paths under IDENTICAL timing boundaries ---
    def run_umma_w13():
        humming_forward(config=lcfg13_umma, inputs=x13_q_um, weight=kt13_umma["weight"],
                        weight_scale=kt13_umma["weight_scale"], outputs=out13_tmp, input_scale=x13_s_um,
                        expert_layout=el, locks=locks, valid_shape_m=M, compute_config=cc_umma, tuning_config=tc13_umma)
    def run_umma_w2():
        humming_forward(config=lcfg2_umma, inputs=x2_q_um, weight=kt2_umma["weight"],
                        weight_scale=kt2_umma["weight_scale"], outputs=out2_tmp, input_scale=x2_s_um,
                        expert_layout=el, locks=locks, valid_shape_m=M, compute_config=cc_umma, tuning_config=tc2_umma)
    def run_umma_e2e():
        xp = x_local[sorted_tok]
        xq1, xs1, _ = may_process_input(lcfg13_umma, xp, m_major_scale=True)
        humming_forward(config=lcfg13_umma, inputs=xq1, weight=kt13_umma["weight"],
                        weight_scale=kt13_umma["weight_scale"], outputs=out13_tmp, input_scale=xs1,
                        expert_layout=el, locks=locks, valid_shape_m=M, compute_config=cc_umma, tuning_config=tc13_umma)
        torch.ops._C.silu_and_mul_with_clamp(act_tmp, out13_tmp, SWIGLU_LIMIT, 1.0, 0.0)
        xq2, xs2, _ = may_process_input(lcfg2_umma, act_tmp, m_major_scale=True)
        humming_forward(config=lcfg2_umma, inputs=xq2, weight=kt2_umma["weight"],
                        weight_scale=kt2_umma["weight_scale"], outputs=out2_tmp, input_scale=xs2,
                        expert_layout=el, locks=locks, valid_shape_m=M, compute_config=cc_umma, tuning_config=tc2_umma)
        return deterministic_combine(out2_tmp, tok_slot_rows, tok_slot_w)

    def run_fp8_w13():
        humming_forward(config=lcfg13_fp8, inputs=x13_q_gb, weight=kt13_fp8["weight"],
                        weight_scale=kt13_fp8["weight_scale"], weight_scale_2=kt13_fp8["weight_scale_2"],
                        outputs=out13_tmp, input_scale=x13_s_gb,
                        expert_layout=el, locks=locks, valid_shape_m=M, compute_config=cc_gc, tuning_config=tc13_fp8)
    def run_fp8_w2():
        humming_forward(config=lcfg2_fp8, inputs=x2_q_gb, weight=kt2_fp8["weight"],
                        weight_scale=kt2_fp8["weight_scale"], weight_scale_2=kt2_fp8["weight_scale_2"],
                        outputs=out2_tmp, input_scale=x2_s_gb,
                        expert_layout=el, locks=locks, valid_shape_m=M, compute_config=cc_gc, tuning_config=tc2_fp8)
    def run_fp8_e2e():
        xp = x_local[sorted_tok]
        xq1, xs1, _ = may_process_input(lcfg13_fp8, xp)
        humming_forward(config=lcfg13_fp8, inputs=xq1, weight=kt13_fp8["weight"],
                        weight_scale=kt13_fp8["weight_scale"], weight_scale_2=kt13_fp8["weight_scale_2"],
                        outputs=out13_tmp, input_scale=xs1,
                        expert_layout=el, locks=locks, valid_shape_m=M, compute_config=cc_gc, tuning_config=tc13_fp8)
        torch.ops._C.silu_and_mul_with_clamp(act_tmp, out13_tmp, SWIGLU_LIMIT, 1.0, 0.0)
        xq2, xs2, _ = may_process_input(lcfg2_fp8, act_tmp)
        humming_forward(config=lcfg2_fp8, inputs=xq2, weight=kt2_fp8["weight"],
                        weight_scale=kt2_fp8["weight_scale"], weight_scale_2=kt2_fp8["weight_scale_2"],
                        outputs=out2_tmp, input_scale=xs2,
                        expert_layout=el, locks=locks, valid_shape_m=M, compute_config=cc_gc, tuning_config=tc2_fp8)
        return deterministic_combine(out2_tmp, tok_slot_rows, tok_slot_w)

    def run_v0_w13():
        s = torch.cuda.current_stream().cuda_stream
        lib_v0.launch_build_tiles(el.data_ptr(), E_local, mt_v0, tb_v0.data_ptr(), s)
        lib_v0.launch_gb200_utcmma_union_w13(x13_q_gb.data_ptr(), x13_s_gb.data_ptr(), w13_proc.data_ptr(), eo13_proc.data_ptr(), ws2_13.data_ptr(), tb_v0.data_ptr(), mt_v0, out13_tmp.data_ptr(), s)
    def run_v0_w2():
        s = torch.cuda.current_stream().cuda_stream
        lib_v0.launch_build_tiles(el.data_ptr(), E_local, mt_v0, tb_v0.data_ptr(), s)
        lib_v0.launch_gb200_utcmma_union_w2(x2_q_gb.data_ptr(), x2_s_gb.data_ptr(), w2_proc.data_ptr(), eo2_proc.data_ptr(), ws2_2.data_ptr(), tb_v0.data_ptr(), mt_v0, out2_tmp.data_ptr(), s)
    def run_v0_e2e():
        s = torch.cuda.current_stream().cuda_stream
        xp = x_local[sorted_tok]
        xq1, xs1, _ = may_process_input(lcfg13_fp8, xp)
        lib_v0.launch_build_tiles(el.data_ptr(), E_local, mt_v0, tb_v0.data_ptr(), s)
        lib_v0.launch_gb200_utcmma_union_w13(xq1.data_ptr(), xs1.data_ptr(), w13_proc.data_ptr(), eo13_proc.data_ptr(), ws2_13.data_ptr(), tb_v0.data_ptr(), mt_v0, out13_tmp.data_ptr(), s)
        torch.ops._C.silu_and_mul_with_clamp(act_tmp, out13_tmp, SWIGLU_LIMIT, 1.0, 0.0)
        xq2, xs2, _ = may_process_input(lcfg2_fp8, act_tmp)
        lib_v0.launch_gb200_utcmma_union_w2(xq2.data_ptr(), xs2.data_ptr(), w2_proc.data_ptr(), eo2_proc.data_ptr(), ws2_2.data_ptr(), tb_v0.data_ptr(), mt_v0, out2_tmp.data_ptr(), s)
        return deterministic_combine(out2_tmp, tok_slot_rows, tok_slot_w)

    def run_ut_w13():
        s = torch.cuda.current_stream().cuda_stream
        lib.launch_prep_act_hmax2(x13_q_gb.data_ptr(), M, 160, age13.data_ptr(), ah213.data_ptr(), s)
        lib.launch_build_tiles_bm(el.data_ptr(), E_local, 8, mt_ut8, tb_ut8.data_ptr(), s)
        lib.utcmma_hmax2_w13(x13_q_gb.data_ptr(), x13_s_gb.data_ptr(), age13.data_ptr(), ah213.data_ptr(), w13_proc.data_ptr(), eo13_proc.data_ptr(), ws2_13.data_ptr(), tb_ut8.data_ptr(), mt_ut8, out13_tmp.data_ptr(), s)
    def run_ut_w2():
        s = torch.cuda.current_stream().cuda_stream
        lib.launch_prep_act_hmax2(x2_q_gb.data_ptr(), M, 72, age2.data_ptr(), ah22.data_ptr(), s)
        lib.launch_build_tiles_bm(el.data_ptr(), E_local, 8, mt_ut8, tb_ut8.data_ptr(), s)
        lib.utcmma_hmax2_w2(x2_q_gb.data_ptr(), x2_s_gb.data_ptr(), age2.data_ptr(), ah22.data_ptr(), w2_proc.data_ptr(), eo2_proc.data_ptr(), ws2_2.data_ptr(), tb_ut8.data_ptr(), mt_ut8, out2_tmp.data_ptr(), s)
    def run_ut_e2e():
        s = torch.cuda.current_stream().cuda_stream
        xp = x_local[sorted_tok]
        xq1, xs1, _ = may_process_input(lcfg13_fp8, xp)
        lib.launch_prep_act_hmax2(xq1.data_ptr(), M, 160, age13.data_ptr(), ah213.data_ptr(), s)
        lib.launch_build_tiles_bm(el.data_ptr(), E_local, 8, mt_ut8, tb_ut8.data_ptr(), s)
        lib.utcmma_hmax2_w13(xq1.data_ptr(), xs1.data_ptr(), age13.data_ptr(), ah213.data_ptr(), w13_proc.data_ptr(), eo13_proc.data_ptr(), ws2_13.data_ptr(), tb_ut8.data_ptr(), mt_ut8, out13_tmp.data_ptr(), s)
        torch.ops._C.silu_and_mul_with_clamp(act_tmp, out13_tmp, SWIGLU_LIMIT, 1.0, 0.0)
        xq2, xs2, _ = may_process_input(lcfg2_fp8, act_tmp)
        lib.launch_prep_act_hmax2(xq2.data_ptr(), M, 72, age2.data_ptr(), ah22.data_ptr(), s)
        lib.utcmma_hmax2_w2(xq2.data_ptr(), xs2.data_ptr(), age2.data_ptr(), ah22.data_ptr(), w2_proc.data_ptr(), eo2_proc.data_ptr(), ws2_2.data_ptr(), tb_ut8.data_ptr(), mt_ut8, out2_tmp.data_ptr(), s)
        return deterministic_combine(out2_tmp, tok_slot_rows, tok_slot_w)

    def run_f2i_w13():
        s = torch.cuda.current_stream().cuda_stream
        lib.launch_build_tiles_bm(el.data_ptr(), E_local, bm_f2i, mt_f2i, tb_f2i.data_ptr(), s)
        f2i_w13_fn(x13_q_gb.data_ptr(), x13_s_gb.data_ptr(), w13_proc.data_ptr(), eo13_proc.data_ptr(), ws2_13.data_ptr(), tb_f2i.data_ptr(), mt_f2i, out13_tmp.data_ptr(), s)
    def run_f2i_w2():
        s = torch.cuda.current_stream().cuda_stream
        lib.launch_build_tiles_bm(el.data_ptr(), E_local, bm_f2i, mt_f2i, tb_f2i.data_ptr(), s)
        f2i_w2_fn(x2_q_gb.data_ptr(), x2_s_gb.data_ptr(), w2_proc.data_ptr(), eo2_proc.data_ptr(), ws2_2.data_ptr(), tb_f2i.data_ptr(), mt_f2i, out2_tmp.data_ptr(), s)
    def run_f2i_e2e():
        s = torch.cuda.current_stream().cuda_stream
        xp = x_local[sorted_tok]
        xq1, xs1, _ = may_process_input(lcfg13_fp8, xp)
        lib.launch_build_tiles_bm(el.data_ptr(), E_local, bm_f2i, mt_f2i, tb_f2i.data_ptr(), s)
        f2i_w13_fn(xq1.data_ptr(), xs1.data_ptr(), w13_proc.data_ptr(), eo13_proc.data_ptr(), ws2_13.data_ptr(), tb_f2i.data_ptr(), mt_f2i, out13_tmp.data_ptr(), s)
        torch.ops._C.silu_and_mul_with_clamp(act_tmp, out13_tmp, SWIGLU_LIMIT, 1.0, 0.0)
        xq2, xs2, _ = may_process_input(lcfg2_fp8, act_tmp)
        f2i_w2_fn(xq2.data_ptr(), xs2.data_ptr(), w2_proc.data_ptr(), eo2_proc.data_ptr(), ws2_2.data_ptr(), tb_f2i.data_ptr(), mt_f2i, out2_tmp.data_ptr(), s)
        return deterministic_combine(out2_tmp, tok_slot_rows, tok_slot_w)

    # Hybrid best: f2i_stream for decode & w2, utcmma_hmax2 for prefill w13 (M >= 512)
    def run_hyb_w13():
        if M >= 512:
            run_ut_w13()
        else:
            run_f2i_w13()
    def run_hyb_w2():
        run_f2i_w2()
    def run_hyb_e2e():
        if M >= 512:
            s = torch.cuda.current_stream().cuda_stream
            xp = x_local[sorted_tok]
            xq1, xs1, _ = may_process_input(lcfg13_fp8, xp)
            lib.launch_prep_act_hmax2(xq1.data_ptr(), M, 160, age13.data_ptr(), ah213.data_ptr(), s)
            lib.launch_build_tiles_bm(el.data_ptr(), E_local, 8, mt_ut8, tb_ut8.data_ptr(), s)
            lib.utcmma_hmax2_w13(xq1.data_ptr(), xs1.data_ptr(), age13.data_ptr(), ah213.data_ptr(), w13_proc.data_ptr(), eo13_proc.data_ptr(), ws2_13.data_ptr(), tb_ut8.data_ptr(), mt_ut8, out13_tmp.data_ptr(), s)
            torch.ops._C.silu_and_mul_with_clamp(act_tmp, out13_tmp, SWIGLU_LIMIT, 1.0, 0.0)
            xq2, xs2, _ = may_process_input(lcfg2_fp8, act_tmp)
            lib.launch_build_tiles_bm(el.data_ptr(), E_local, bm_f2i, mt_f2i, tb_f2i.data_ptr(), s)
            f2i_w2_fn(xq2.data_ptr(), xs2.data_ptr(), w2_proc.data_ptr(), eo2_proc.data_ptr(), ws2_2.data_ptr(), tb_f2i.data_ptr(), mt_f2i, out2_tmp.data_ptr(), s)
            return deterministic_combine(out2_tmp, tok_slot_rows, tok_slot_w)
        else:
            return run_f2i_e2e()

    print(f"\n================ {wl_name} (B_local={B_local}, M_routed={M}, active_E={int((counts>0).sum().item())}/48, max_E={int(counts.max().item())}) ================", flush=True)

    wl_res = {
        "B_local": B_local, "M_routed": M,
        "active_experts": int((counts > 0).sum().item()),
        "max_tokens_per_expert": int(counts.max().item()),
        "counts": counts.cpu().tolist(),
        "h200_bi1_final_sha": h200_summary[wl_name]["h200_bi1"]["final_sha"],
        "variants": {},
    }

    for tag, f13, f2, fe2e, is_exact in [
        ("gb200_native_umma",     run_umma_w13, run_umma_w2, run_umma_e2e, False),
        ("gb200_native_fp8128",   run_fp8_w13,  run_fp8_w2,  run_fp8_e2e,  False),
        ("gb200_exact_v0_union",  run_v0_w13,   run_v0_w2,   run_v0_e2e,   True),
        ("gb200_exact_ut_hmax2",  run_ut_w13,   run_ut_w2,   run_ut_e2e,   True),
        ("gb200_exact_f2i_stream",run_f2i_w13,  run_f2i_w2,  run_f2i_e2e,  True),
        ("gb200_exact_hybrid",    run_hyb_w13,  run_hyb_w2,  run_hyb_e2e,  True),
    ]:
        out13_tmp.zero_(); out2_tmp.zero_()
        f13(); torch.cuda.synchronize()
        d13 = int((out13_tmp.view(torch.uint16) != h200_out13.view(torch.uint16)).sum().item())
        sha13 = sha256_tensor(out13_tmp)
        f2(); torch.cuda.synchronize()
        d2 = int((out2_tmp.view(torch.uint16) != h200_out2.view(torch.uint16)).sum().item())
        sha2 = sha256_tensor(out2_tmp)
        fin = fe2e(); torch.cuda.synchronize()
        dfin = int((fin.view(torch.uint16) != h200_final.view(torch.uint16)).sum().item())
        shafin = sha256_tensor(fin)

        if is_exact:
            assert d13 == 0, f"{wl_name}/{tag} w13 bit_diffs={d13}"
            assert d2 == 0, f"{wl_name}/{tag} w2 bit_diffs={d2}"
            assert dfin == 0, f"{wl_name}/{tag} final bit_diffs={dfin}"
            assert shafin == h200_summary[wl_name]["h200_bi1"]["final_sha"], f"{wl_name}/{tag} SHA mismatch!"

        w13_g = bench_cuda(f13, True);  w13_s = bench_cuda(f13, False)
        w2_g  = bench_cuda(f2,  True);  w2_s  = bench_cuda(f2,  False)
        e2e_g = bench_cuda(fe2e, True); e2e_s = bench_cuda(fe2e, False)
        wl_res["variants"][tag] = {
            "w13_bit_diffs": d13, "w2_bit_diffs": d2, "final_bit_diffs": dfin,
            "final_sha": shafin, "sha_match_h200_bi1": (shafin == h200_summary[wl_name]["h200_bi1"]["final_sha"]),
            "w13_graph_us": round(w13_g, 2), "w13_stream_us": round(w13_s, 2),
            "w2_graph_us":  round(w2_g, 2),  "w2_stream_us":  round(w2_s, 2),
            "e2e_graph_us": round(e2e_g, 2), "e2e_stream_us": round(e2e_s, 2),
        }
        print(f"  {tag:24s} | w13={w13_g:7.1f}/{w13_s:7.1f} | w2={w2_g:7.1f}/{w2_s:7.1f} | "
              f"e2e={e2e_g:7.1f}/{e2e_s:7.1f} us | diffs={d13}/{d2}/{dfin} | sha_ok={shafin == h200_summary[wl_name]['h200_bi1']['final_sha']}", flush=True)

    out_json["workloads"][wl_name] = wl_res

out_path = os.path.join(REPLAY_DIR, "gb200_final_acceptance.json")
with open(out_path, "w") as f:
    json.dump(out_json, f, indent=2)
print(f"\nALL BIT-EXACT ASSERTS PASSED (0 BIT DIFF ACROSS ALL 4 WORKLOADS)! Saved: {out_path}", flush=True)
