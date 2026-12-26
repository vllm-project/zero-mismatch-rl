#!/usr/bin/env python3
"""First-hour one-GPU checks for the MI355X trainer. Fail fast: each check prints PASS/FAIL, the first FAIL exits non-zero.

Run inside the trainer image on ONE GPU (HIP_VISIBLE_DEVICES=0), after the extension is built for this chip:
  python first_hour_checks.py --src-model <snapshot> --rope-dir proof/rope --mlm <#257 checkout>/experimental/lite [--only c3,c4]

  c1_env      arch gfx950, free HBM, host RAM
  c2_import   #257 impl=vllm imports with VLLM_XVENDOR_BI=1; patches (Hadamard guard, TE, out_dtype, RoPE files); extension ops
  c3_out_dtype torch.mm/bmm(out_dtype=float32) on the GPU against an FP32 reference
  c4_quant    canonical_fp8_block / canonical_mxfp4: CPU result == GPU result, bit for bit, incl. power-of-two edge blocks
  c5_rope     file RoPE tables == the repo's numpy builder for the first 8,192 positions (--full: whole table, counts)
  c6_block    cut of the real model (default 1 layer, EP1): forward twice (bitwise), alone vs packed (bitwise), backward,
              GRPO loss, AdamW step at 1e-4 (MOVE ONLY), release export + delta chain replay with SHA checks

c4 and c5 also run on the CPU (--cpu); the others need one GPU.
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("VLLM_XVENDOR_BI", "1")


def mlm_paths(p):
    """--mlm may be the checkout root or <root>/experimental/lite; megatron.core lives in the root, megatron.lite in experimental/lite
    (both are namespace packages named `megatron`, so BOTH directories must be on sys.path)."""
    p = Path(p).resolve()
    root = p if (p / "megatron" / "core").is_dir() else p.parent.parent
    return [str(root), str(root / "experimental" / "lite")]


def log(tag, ok, secs, detail=""):
    print(f"CHECK {tag:14s} {'PASS' if ok else 'FAIL'} ({secs:.1f}s) {detail}", flush=True)


# ------------------------------------------------------------------------------------------------------------------
def c1_env(a):
    import torch
    assert torch.cuda.is_available(), "torch.cuda not available"
    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, "gcnArchName", "?")
    free, total = torch.cuda.mem_get_info()
    meminfo = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo")}
    assert "gfx950" in arch or a.allow_arch, f"arch {arch}, expected gfx950 (use --allow-arch to override)"
    assert free > 0.9 * total, f"GPU 0 is not free: {free / 2**30:.0f} of {total / 2**30:.0f} GiB free"
    return (f"{props.name} {arch} torch {torch.__version__} hip {torch.version.hip}; HBM free {free / 2**30:.0f}/{total / 2**30:.0f} GiB; "
            f"host MemAvailable {meminfo['MemAvailable'] / 2**20:.0f} GiB of {meminfo['MemTotal'] / 2**20:.0f}")


def c2_import(a):
    sys.path[:0] = mlm_paths(a.mlm)
    import importlib
    import torch
    import zm_rl_lib as Z
    assert os.environ.get("VLLM_XVENDOR_EXT_SO"), "set VLLM_XVENDOR_EXT_SO to the built dsv41_xvendor_C*.so"
    for m in ("megatron.lite.model.deepseek_v41.vllm.protocol", "megatron.lite.model.deepseek_v41.vllm.model",
              "megatron.lite.model.deepseek_v41.vllm.xvendor_dispatch"):
        importlib.import_module(m)
    bad = [m for m in sys.modules if m.startswith(("deep_gemm", "flash_mla", "cudnn", "fast_hadamard_transform"))]
    rep = Z.install_amd_patches(a.rope_dir, log=lambda m: None)
    xd = importlib.import_module("megatron.lite.model.deepseek_v41.vllm.xvendor_dispatch")
    xv = xd.get_xv()
    need = ["rmsnorm_exact", "mxfp8_linear_bf16_raw_v2", "bf16_linear_exact", "mhc_pre_delayed_exact", "mhc_post_exact",
            "hc_collapse_exact", "engram_post_wkv_exact", "moe_route_sqrtsoftplus_topk", "moe_build_schedule",
            "moe_gather_mxfp8_raw_v2", "moe_mxfp4_grouped_mm_raw_v2", "moe_silu_mul_clamped_mxfp8_raw_v2",
            "moe_ep_pack_send_bf16", "moe_ep_finalize_bf16", "moe_finalize_bf16", "bf16_add_exact", "q_rope_pad_exact",
            "kv_rope_insert_v4_exact", "inv_rope_grouped_bf16_exact", "mxfp8_linear_bf16_grouped_raw_v2",
            "compressor_pool_norm_exact", "indexer_k_norm_rope_store_exact", "indexer_q_rope_quant_exact",
            "indexer_score_topk_exact", "sparse_mla_swa_v4_exact", "log_softmax_topk_exact", "silu_mul_clamped_exact"]
    missing = [n for n in need if not hasattr(xv, n)]
    assert not missing, f"extension lacks {missing}"
    assert not bad, f"CUDA-only modules got imported: {bad}"
    return json.dumps(rep)[:300]


def c3_out_dtype(a):
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    res = []
    for (m, k, n) in [(8192, 5120, 1280), (1024, 2304, 5120), (257, 5120, 384)]:
        x = torch.randn(m, k, device="cuda").bfloat16(); w = torch.randn(k, n, device="cuda").bfloat16()
        ref = torch.mm(x.float(), w.float())
        out = torch.mm(x, w, out_dtype=torch.float32)
        assert out.dtype == torch.float32
        rel = float((out - ref).abs().max() / ref.abs().max())
        assert rel < 1e-3, f"mm out_dtype differs from the FP32 reference: rel {rel:.2e} at {(m, k, n)}"
        res.append(f"mm{(m, k, n)} rel {rel:.1e}")
    x = torch.randn(8, 4096, 128, device="cuda").bfloat16(); w = torch.randn(8, 128, 1024, device="cuda").bfloat16()
    out = torch.bmm(x, w, out_dtype=torch.float32); ref = torch.bmm(x.float(), w.float())
    rel = float((out - ref).abs().max() / ref.abs().max()); assert rel < 1e-3, rel
    return "; ".join(res) + f"; bmm rel {rel:.1e}"


def c4_quant(a):
    import importlib
    import torch
    sys.path[:0] = mlm_paths(a.mlm)
    xd = importlib.import_module("megatron.lite.model.deepseek_v41.vllm.xvendor_dispatch")
    dev = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    g = torch.Generator().manual_seed(7)
    cases = {"randn": torch.randn(256, 512, generator=g) * 0.05, "wide": torch.randn(128, 256, generator=g) * torch.exp2(torch.randint(-12, 6, (128, 256), generator=g).float())}
    # blocks whose amax is exactly big * 2^j, and its bf16 neighbours: the ceil(log2(.)) edge of the scale rule
    def edge_values(big):
        vals = []
        for j in range(-6, 7):
            v = torch.tensor(big * 2.0 ** j, dtype=torch.bfloat16)
            vals += [v.item(), torch.nextafter(v, torch.tensor(0., dtype=torch.bfloat16)).item(),
                     torch.nextafter(v, torch.tensor(1e30, dtype=torch.bfloat16)).item()]
        return vals
    mv = edge_values(6.0)
    t = torch.zeros(-(-len(mv) // 32) * 32, 32)       # rows padded to a multiple of 32: both quantizers need it (FP8 blocks are 32 x 32)
    for r, v in enumerate(mv):
        t[r, 0] = v                                   # one MXFP4 block (1 x 32) per row
    cases["mxfp4_edge"] = t
    fv = edge_values(448.0)
    t = torch.zeros(len(fv) * 32, 32)
    for r, v in enumerate(fv):
        t[r * 32, 0] = v                              # one 32 x 32 FP8 block per 32-row slab
    cases["fp8_edge"] = t
    n = 0
    for name, t in cases.items():
        assert t.shape[-1] % 32 == 0 and t.shape[-2] % 32 == 0, f"test input {name} {tuple(t.shape)}: both dims must be multiples of 32"
        t = t.bfloat16()
        for fn, tag in ((xd.canonical_mxfp4, "mxfp4"), (xd.canonical_fp8_block, "fp8")):
            cc, cs = fn(t.cpu()); gc, gs = fn(t.to(dev))
            assert torch.equal(cc.view(torch.uint8), gc.cpu().view(torch.uint8)), f"{tag} codes differ CPU vs {dev} on {name}"
            assert torch.equal(cs.view(torch.uint8), gs.cpu().view(torch.uint8)), f"{tag} scales differ CPU vs {dev} on {name}"
            n += 1
    if dev == "cpu":
        return f"{n} (case x quantizer) CPU == CPU bitwise -- CPU-ONLY SELF-CHECK (runs the code, proves nothing about the GPU; the real CPU vs GPU check needs a GPU)"
    return f"{n} (case x quantizer) CPU == {dev} bitwise"


def c5_rope(a):
    import importlib
    import numpy as np
    import torch
    sys.path[:0] = mlm_paths(a.mlm)
    import zm_rl_lib as Z
    from megatron.lite.model.deepseek_v41.config import DeepseekV41Config
    xd = importlib.import_module("megatron.lite.model.deepseek_v41.vllm.xvendor_dispatch")
    cfg = DeepseekV41Config._from_hf_dict(json.load(open(Path(a.src_model) / "config.json")))
    tables = Z.load_rope_tables(a.rope_dir)
    n = int(cfg.max_position_embeddings) if a.full else 8192
    out = []
    for ratio in (0, 2):
        xd._ROPE_CACHE.clear()
        t = xd.build_exact_dsv4_cos_sin_cache_mlite(cfg, ratio, torch.device("cpu"), max_pos_override=n).numpy()
        f = np.asarray(Z.rope_table_for(tables, ratio, n))
        d = int((t != f).sum())
        out.append(f"ratio{ratio}: {d}/{t.size} entries differ from the file table over {n} positions")
        if not a.full:
            assert d == 0, out[-1]
    return "; ".join(out) + ("" if a.full else " (within 8K: must be 0)")


def text_docs(src_model, lengths, seed=3):
    """Realistic token ids: the proof's own chat prompts (rollout/make_prompts.py) followed by a worked answer, tokenized
    with the release tokenizer, cut to the given lengths. No tokenizer = FAIL (random tokens alone are not enough)."""
    import random
    from tokenizers import Tokenizer
    sys.path.insert(0, str(HERE / "rollout"))
    import make_prompts as MP
    tok = Tokenizer.from_file(str(Path(src_model) / "tokenizer.json"))
    rng = random.Random(seed)
    docs = []
    for want in lengths:
        ids = []
        while len(ids) < want:
            fam = rng.choice(sorted(MP.FAMILIES))
            q, ans = MP.FAMILIES[fam](rng, rng.randint(1, 5))
            text = MP.chat(q) + f"We work through it step by step. First we write down what is given, then we compute each part and check it. The result is {ans}.\nAnswer: {ans}"
            ids += tok.encode(text, add_special_tokens=False).ids
        docs.append(ids[:want])
    return docs


def c6_block(a):
    import torch
    import torch.distributed as dist
    sys.path[:0] = mlm_paths(a.mlm)
    import importlib
    import zm_rl_lib as Z
    import run_zm_rl as D
    from megatron.lite.model.deepseek_v41.lite.export import DeepseekV41WeightSpec
    from megatron.lite.model.deepseek_v41.vllm import protocol as P
    from megatron.lite.runtime.contracts import ParallelConfig

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "29511")
    torch.cuda.set_device(0); device = torch.device("cuda:0")
    if not dist.is_initialized():
        dist.init_process_group("nccl", rank=0, world_size=1)
    Z.install_amd_patches(a.rope_dir, log=lambda m: None)
    import zm_dense_route as DR
    DR.install(log=lambda m: None)
    cfg = Z.make_cut_config(P.build_model_config(a.src_model), a.layers)
    impl = P.ImplConfig(parallel=ParallelConfig(ep=1, cp=1, pp=1), device="cpu", dtype=torch.bfloat16, hf_path=a.src_model,
                        initialize_weights=False, prefetch_weights=True, shard_engram=True, recompute="full", optimizer=None,
                        deterministic_mode=True, attention_backend_override="none", attention_deterministic_backward=False,
                        attention_core="flashmla", head_dtype="float32")
    t0 = time.time()
    bundle = P.build_model(cfg, impl_cfg=impl)
    model, ps = bundle.chunks[0], bundle.parallel_state
    P.load_hf_weights(model, a.src_model, cfg, ps)
    model.embed.to(device); model.norm.to(device); model.head.to(device)
    if getattr(model, "hash", None) is not None:
        model.hash.to(device)
    D.move_engrams_to_cuda_keep_tables_cpu(model)
    for blk in model.layers.values():
        blk.to(device)
    resident = {int(k) for k in model.layers}
    load_s = time.time() - t0
    names = Z.select_trainable(model, Z.TrainableSpec(last_k_experts=1, freeze_head=True))
    trained = set(names["dense"]) | set(names["expert"])

    g = torch.Generator().manual_seed(11)
    A = torch.randint(1000, 100000, (300,), generator=g).tolist(); B = torch.randint(1000, 100000, (211,), generator=g).tolist()
    T1, T2 = text_docs(a.src_model, (300, 211))          # realistic text: the proof's own prompt format and maths

    def run(docs, grad=False):
        ids = torch.tensor([t for d in docs for t in d], device=device)
        # per document: rolling over the whole pack gives A's last token a label from B, which differs from A alone
        labels = torch.cat([torch.roll(torch.tensor(d, device=device), -1) for d in docs])
        psp = D.build_psp([len(d) for d in docs], ps, device)
        cb = (lambda *x: None) if grad else None
        if grad:
            out = D.streamed_forward(model, ids, psp, labels=labels, loss_mask=torch.ones(len(ids), device=device),
                                     train_bwd_callback=cb, resident_layers=resident)
        else:
            with torch.no_grad():
                out = D.streamed_forward(model, ids, psp, labels=labels, loss_mask=None, resident_layers=resident)
        return out["log_probs"].float()

    # the MoE forward the training path really calls (moe.py:428 imports it from xvendor_dispatch at call time)
    xd_mod = importlib.import_module("megatron.lite.model.deepseek_v41.vllm.xvendor_dispatch")
    moe_layers = sorted(int(k) for k, blk in model.layers.items()
                        if any(".experts." in n for n, _ in blk.named_parameters()))

    def recorded(fn):
        rec, orig = Z.RoutingRecorder(), xd_mod.xv_moe_forward_exact
        xd_mod.xv_moe_forward_exact = rec.wrap(orig)
        try:
            return fn(), rec
        finally:
            xd_mod.xv_moe_forward_exact = orig

    bits = lambda t: t.contiguous().view(torch.int32)  # noqa: E731
    sub = []                                              # every sub-check is printed as it finishes

    def subcheck(name, ok, detail=""):
        sub.append((name, bool(ok), detail))
        print(f"  SUB {name:34s} {'PASS' if ok else 'FAIL'} {detail}", flush=True)

    route_info = {}
    for tag, (X, Y) in (("random", (A, B)), ("text", (T1, T2))):
        (p1, rec), p2 = recorded(lambda: run([X, Y])), run([X, Y])
        subcheck(f"{tag}: finite log-probs", bool(torch.isfinite(p1).all()))
        subcheck(f"{tag}: deterministic run to run", torch.equal(bits(p1), bits(p2)))
        nd = (bits(run([X])) != bits(p1[:len(X)])).nonzero().flatten().tolist()
        subcheck(f"{tag}: doc alone == packed first", not nd, f"{len(nd)} of {len(X)} positions differ, first {nd[:10]}" if nd else "")
        sw = run([Y, X])
        subcheck(f"{tag}: packed second == packed first", torch.equal(bits(sw[len(Y):]), bits(p1[:len(X)])))
        r, probs = rec.by_layer(moe_layers)
        subcheck(f"{tag}: routing recorded (no-grad forward)", not probs and len(rec.calls) == len(moe_layers),
                 "; ".join(probs) or f"{len(rec.calls)} calls for {len(moe_layers)} MoE layers")
        route_info[tag] = {L: sum(c == 0 for c in cnt) for L, cnt in (r or {}).items()}
        print(f"  INFO {tag}: experts with 0 tokens per layer {route_info[tag]} ({len(X) + len(Y)} tokens, top-6)", flush=True)
    A, B = T1, T2                                          # gradient and update checks on realistic text
    p1 = run([A, B])

    torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    picked, rec = recorded(lambda: run([A, B], grad=True))
    old = picked.detach().clone()
    loss, st = Z.grpo_loss(picked, old, torch.ones_like(picked), torch.ones_like(picked), float(picked.numel()))
    rec_fwd = len(rec.calls)
    _, recb = recorded(lambda: loss.backward())
    rec.calls += recb.calls                               # forward + full-recompute replays
    torch.cuda.synchronize(); fb_s = time.time() - t0
    routed, rprobs = rec.by_layer(moe_layers)
    subcheck("training: routing calls = layers x (forward + recompute)", not rprobs,
             "; ".join(rprobs) or f"{rec_fwd} forward + {len(recb.calls)} backward calls, {len(moe_layers)} MoE layers")
    subcheck("training: ratio exactly 1 on policy", st["ratio_max_abs_dev"] == 0.0)
    train = [(n, p) for n, p in Z.iter_named_params(model) if n in trained]
    nongrad = [n for n, p in train if p.grad is None or not torch.isfinite(p.grad).all()]
    zero = [n for n, p in train if p.grad is not None and not bool(p.grad.abs().max() > 0)]
    subcheck("training: finite gradients", not [n for n, p in train if p.grad is not None and not torch.isfinite(p.grad).all()])
    ng_exp, ng_bad = Z.classify_no_grad(nongrad)
    for n, why in ng_exp:
        print(f"  INFO no gradient (expected): {n}: {why}", flush=True)
    subcheck("training: gradients present", not ng_bad,
             f"{len(nongrad)}/{len(train)} without, {len(ng_exp)} expected (indexer, no gradient path); unexpected: {ng_bad[:8]}")
    exp_layers = sorted({int(n.split(".")[1]) for n in names["expert"]})
    frozen = [L for L in moe_layers if L not in exp_layers]
    print(f"  INFO experts trainable in layers {exp_layers}; layers {frozen}: experts frozen, NOT checked by the zero-gradient rule", flush=True)
    peak = torch.cuda.max_memory_allocated() / 2**30
    pair = Z.expert_sets_match(zero)
    subcheck("training: fc1/fc2 zero-grad expert sets equal", not pair, "; ".join(pair))
    zexp, zbad = Z.classify_zero_grads(zero, [n for n, p in train if p.grad is not None], routed)
    zpath = Path(a.out_dir) / "zero_grads.json"
    zpath.write_text(json.dumps({"routed_calls": len(rec.calls), "moe_layers": moe_layers, "routed": routed,
                                 "zero_token_experts": route_info, "trainable_expert_layers": exp_layers,
                                 "frozen_not_checked": frozen, "no_grad_expected": ng_exp, "no_grad_unexpected": ng_bad, "expected": zexp, "unexpected": zbad,
                                 "sub_checks": sub}, indent=1))
    subcheck("training: zero-gradient rule", not zbad, f"{len(zexp)} expected (0 tokens), {len(zbad)} unexpected ({zpath})")
    failed = [n for n, ok, _ in sub if not ok]
    assert not failed, f"{len(failed)} sub-check(s) failed: {failed}; zero-grad details {zpath}"

    before = {n: p.detach().clone() for n, p in train}
    opt = Z.ZmAdamW(train, Z.Comm(), compute_device=device)
    info = opt.step(1e-4)   # MOVE ONLY: 1e-4 is not a learning rate, it makes FP4 codes move
    if DR.enabled():        # as in run_zm_rl.py: drop encodings and folds after the update
        importlib.import_module("megatron.lite.model.deepseek_v41.vllm.weights").clear()
        DR.new_step(1)
    moved = sum(int(not torch.equal(before[n], p.detach())) for n, p in train)
    assert moved > 0, "optimizer step moved nothing"

    spec = DeepseekV41WeightSpec(cfg)
    chain = Z.DeltaChain(a.src_model, 0)
    out_dir = Path(a.out_dir) / "first_hour_delta"
    if out_dir.exists():
        import shutil; shutil.rmtree(out_dir)
    exp = D.export_updated(model, trained, spec, ps, chain, out_dir, 1, device, "zstd", 0)
    state = Z.replay_chain(a.src_model, [out_dir])
    from sparse_delta import tensor_sha256
    for k, v in exp["tensors"].items():
        assert tensor_sha256(state[k]) == v["sha256"], f"replay SHA mismatch {k}"
    from sparse_delta import HFShardReader
    with HFShardReader(a.src_model) as rd:
        fp4_changed = sum(int((state[k].view(torch.uint8) != rd.get_tensor(k).view(torch.uint8)).sum())
                          for k in state if k.endswith(".weight") and state[k].dtype == torch.int8)
    after = run([A, B])
    moved_rows = int((bits(after) != bits(p1)).sum())
    if DR.enabled():
        st_ = DR.stats()
        assert st_["calls"]["dense"] > 0 and st_["calls"]["grouped"] > 0, f"dense route on but not used: {st_}"
    assert moved_rows > 0, "log-probs did not move after the update"
    return (f"{a.layers} layer(s): load {load_s:.0f}s, fwd+bwd {fb_s:.1f}s peak {peak:.1f} GiB; grads: {len(train) - len(nongrad)}/{len(train)} "
            f"present, {len(zero)} all-zero, all {len(zexp)} expected (zero_grads.json); opt moved {moved} tensors (gnorm {info['grad_norm']:.3g}); delta {len(exp['tensors'])} tensors "
            f"{exp['compressed_bytes'] / 2**20:.1f} MiB, replay SHA ok; FP4 code bytes changed {fp4_changed}; log-probs moved on {moved_rows}/{after.numel()} rows"
            + (f"; dense route bf16 {DR.stats()}" if DR.enabled() else ""))


def c7_dense_bf16(a):
    """BF16 dense route (VLLM_XVENDOR_DENSE=bf16): the trainer's op (through the proxy) gives the recorded run_bf16
    dense hashes on run_bf16's own inputs (16: 4 shapes x 2 modes x BF16/FP32... here the 8 BF16 outputs), plus the
    wq_b case: row-permuted codes with per-row scales give the permuted columns bit for bit; plus a planted stale fold."""
    import hashlib, importlib, importlib.util
    import torch
    sys.path[:0] = mlm_paths(a.mlm) + [a.bf16_dir]
    import zm_dense_route as DR
    assert DR.enabled(), "c7 needs VLLM_XVENDOR_DENSE=bf16"
    xd = importlib.import_module("megatron.lite.model.deepseek_v41.vllm.xvendor_dispatch")
    info = DR.install(xd=xd, log=lambda m: None)
    xv = xd.get_xv()
    ref = json.load(open(a.bf16_ref))
    want = {k: v for k, v in ref["hashes"].items() if k.startswith("dense_") and k.endswith("_bf16")}
    shas = {f: hashlib.sha256(open(os.path.join(a.bf16_dir, f), "rb").read()).hexdigest() for f in ("run_bf16.py", "zm_bf16_dense.py")}
    spec = importlib.util.spec_from_file_location("run_bf16", os.path.join(a.bf16_dir, "run_bf16.py"))
    rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)   # defines functions only (main() not called)
    # replay run_bf16.dense_part's use of the generator exactly (contract, extremes, then per shape/mode: W, X, randperm)
    g = torch.Generator().manual_seed(1234)
    rb.quant_fold_contract(xv, g)
    rb.gen_dense(256, 1024, "extremes", g)
    got, bad = {}, []
    for (N, K) in [(4096, 5120), (5120, 4096), (300, 2048), (33, 96)]:
        for mode in ("realistic", "adversarial"):
            tag = f"dense_n{N}_k{K}_{mode}"
            Wc, Ws = rb.gen_dense(N, K, mode, g)
            if mode == "adversarial":
                c = rb.mirror_cols(K)
                Wc[:, c:2 * c] = Wc[:, 0:c]
                Ws[:, c // 32:2 * c // 32] = Ws[:, 0:c // 32]
            X = rb.gen_act(4096 if N >= 300 else 257, K, mode, g)
            torch.randperm(X.shape[0], generator=g)
            y = xv.mxfp8_linear_bf16_raw_v2(X, Wc, Ws, 32)          # the trainer's call, through the proxy
            got[tag + "_bf16"] = rb.sha(y)
            if got[tag + "_bf16"] != want.get(tag + "_bf16"):
                bad.append(tag)
            if tag == "dense_n4096_k5120_realistic":                  # wq_b: rows permuted, per-row scales
                perm = torch.randperm(N, generator=torch.Generator().manual_seed(5)).to(Wc.device)
                rows = Ws.repeat_interleave(32, dim=0)[:N]
                yp = xv.mxfp8_linear_bf16_raw_v2(X, Wc.index_select(0, perm), rows.index_select(0, perm), 1)
                assert torch.equal(yp.view(torch.int16), y.index_select(1, perm).view(torch.int16)), "row-permuted wq_b path differs"
                # planted stale fold: same codes object modified in place after folding must be refused
                c2, s2 = Wc.clone(), Ws.clone()
                xv.mxfp8_linear_bf16_raw_v2(X[:8], c2, s2, 32)
                c2[0, 0] ^= 1
                try:
                    xv.mxfp8_linear_bf16_raw_v2(X[:8], c2, s2, 32); raise AssertionError("stale fold NOT caught")
                except DR.StaleFold:
                    pass
    Path(a.out_dir, "c7_dense_bf16.json").write_text(json.dumps({"route": info, "sources_sha256": shas, "ref": a.bf16_ref,
                                                                 "got": got, "want": want, "bad": bad}, indent=1))
    assert len(want) == 8, f"reference has {len(want)} dense BF16 hashes, expected 8"
    assert not bad, f"{len(bad)}/8 dense hashes differ from {a.bf16_ref}: {bad} (sources {shas})"
    return f"8/8 dense BF16 hashes equal {os.path.basename(a.bf16_ref)}; wq_b row-permuted path equal; stale fold caught; {info}"


CHECKS = [("c1_env", c1_env), ("c2_import", c2_import), ("c3_out_dtype", c3_out_dtype), ("c4_quant", c4_quant),
          ("c5_rope", c5_rope), ("c6_block", c6_block), ("c7_dense_bf16", c7_dense_bf16)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-model", required=True)
    ap.add_argument("--rope-dir", default=str(HERE / "rope"))
    ap.add_argument("--mlm", required=True, help="#257 checkout root (or its experimental/lite), patched with mlite_xvendor.patch")
    ap.add_argument("--only", default="")
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--out-dir", default="/tmp/zm_first_hour")
    ap.add_argument("--allow-arch", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="run the CPU-capable parts on the CPU (c4, c5)")
    ap.add_argument("--full", action="store_true", help="c5: whole 2^20-position table")
    ap.add_argument("--bf16-dir", default="/bf16", help="c7: folder with zm_bf16_dense.py and run_bf16.py")
    ap.add_argument("--bf16-ref", default="/bf16/recorded/bf16_gfx950.json", help="c7: run_bf16 output to compare with")
    a = ap.parse_args()
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    only = [x for x in a.only.split(",") if x]
    for name, fn in CHECKS:
        if only and name.split("_")[0] not in only and name not in only:
            continue
        t0 = time.time()
        try:
            detail = fn(a)
            log(name, True, time.time() - t0, detail)
        except Exception as e:  # fail fast
            log(name, False, time.time() - t0, f"{type(e).__name__}: {e}")
            traceback.print_exc()
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
