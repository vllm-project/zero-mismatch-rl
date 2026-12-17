# GB200 <-> H200 Reverse-Aligned Humming K256 & Full Routed MoE

This directory extends PR #3 (`c65c9314`, `benchmarks/kernels/humming_k256/`) with:

1. **K256 GB200 Optimization (`../gb200_opt_v11.cu`)** and Review Item #2 probe (`../probe_collision_s0.cu`):
   - `fp32_f2i_hw_lb5` (`cvt.rn.f16x2.e4m3x2` + bank-conflict-free SMEM + `eb4` peak + 4-way ILP `__float2int_rz`, zero skip assumptions): `5.294 / 19.036 us` graph (`5.684 / 19.378 us` stream) on `32 / 208` tiles — closing **85.5% / 76.7%** (graph) and **84.0% / 76.7%** (stream) of the gap to native UTCMMA with strict `0 bit diff` across all `5,111,808` checkpoints (`full.reference` SHA-256 `21cabc2a0fb289d2ee8856bfefd3928b2d9ddb5b172a84f1fbca0b2ba36d4aaa`).
   - `probe_collision_s0.cu`: confirms GB200 native `s=0` raw FP32 bits on `collision.input` are `0x43800400` for both cases (`[0][0]`, `[0][1]`, `[1][0]`).
2. **Probe-to-Production Humming Proof (`humming_exact_ref.cu`, `prove_prod_humming_h200.py`)**:
   - Proves `0 / 884,736` (`w13`) and `0 / 983,040` (`w2`) bit diffs between the exact K128 reference and production `humming_kernels 0.1.20` (`use_batch_invariant=True`) on real DeepSeek-V4.1-Flash Layer-6 MXFP4 weights (`g=0`, last `g`, and full `K`, with reversed-K control producing `89` and `73` bit diffs).
3. **Full Routed Layer-6 MoE End-to-End Replay (`h200_build_replay_and_bench.py`, `gb200_humming_moe_final.cu`, `run_gb200_final_acceptance.py`)**:
   - Replays identical real DeepSeek-V4.1-Flash Layer-6 (`layers.6`, `E_local=48`, `H=5120`, `I=2304`, `top_k=6`, `swiglu_limit=10.0`) routed activations, weights, and `expert_layout` on H200 and GB200 across `bs8`, `bs32`, `bs64`, and `prefill` (`8,581,120` final BF16 outputs).
   - Achieves **strict `0 bit diff` and identical SHA-256** between H200 production Humming (`BI=1`) and GB200 across all 4 workloads and all stages (`quant_w13`, `w13`, `silu_and_mul_with_clamp`, `quant_w2`, `w2`, `deterministic_combine`).

## Compile Commands

```bash
# K256 v11 benchmark (GB200 sm_100a, CUDA 13.2)
nvcc -O3 -std=c++20 --default-stream per-thread \
  -gencode arch=compute_100a,code=sm_100a \
  -I benchmarks/kernels/humming_k256 \
  benchmarks/kernels/humming_k256/gb200_opt_v11.cu -o bench_opt_v11

# Collision s=0 raw bits probe (GB200 sm_100a)
nvcc -O3 -std=c++20 -gencode arch=compute_100a,code=sm_100a \
  -I benchmarks/kernels/humming_k256 \
  benchmarks/kernels/humming_k256/probe_collision_s0.cu -o probe_collision_s0

# Full Routed MoE final library (GB200 sm_100a)
nvcc -O3 -std=c++20 --shared -Xcompiler -fPIC \
  -gencode arch=compute_100a,code=sm_100a \
  --ptxas-options=-v \
  benchmarks/kernels/humming_k256/routed_moe/gb200_humming_moe_final.cu \
  -o libgb200_humming_moe_final.so
```
