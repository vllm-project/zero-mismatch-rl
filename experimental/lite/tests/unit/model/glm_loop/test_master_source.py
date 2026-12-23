# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import contextlib
import functools
import gc
import hashlib
import json
import weakref
from types import SimpleNamespace

import pytest
import torch

from megatron.lite.model.glm_loop.vllm import master_source as MS
from megatron.lite.model.glm_loop.vllm import payload as P

FINITE = [c for c in range(256) if c not in (0x7F, 0xFF)]
SEED = 20261120
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
L0 = "model.language_model.layers.0."
L1 = "model.language_model.layers.1."


def _mix(x):
    m = (1 << 64) - 1
    z = (x + 0x9E3779B97F4A7C15) & m
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m
    return z ^ (z >> 31)


def _u_ref(seed, name, i):
    key = int.from_bytes(hashlib.blake2b(name.encode(), key=seed.to_bytes(8, "little"), digest_size=8).digest(),
                         "little")
    return (_mix(_mix(i) ^ key) >> 40) / 2.0**24


def _codes(rows, cols, gen, with_every_code=True):
    c = torch.randint(0, 256, (rows, cols), generator=gen, dtype=torch.int64)
    c[(c == 0x7F) | (c == 0xFF)] = 0x00
    if with_every_code:
        c.view(-1)[: len(FINITE)] = torch.tensor(FINITE)
    return c.to(torch.uint8).view(torch.float8_e4m3fn)


def _scale(rows, cols, gen):
    return torch.randint(105, 125, (rows, cols // 32), generator=gen, dtype=torch.uint8)  # UE8M0 bytes


def _bytes(t):
    return t.view(torch.uint8)


def _old_merge(codes, scale, a, b, s):
    """``merge_target`` before this change (numerical reference for the grid master)."""
    deq = codes.float() * P.expand_scale(scale)
    delta = s * (b.float() @ a.float())
    return P.requantize_keep(torch.where(delta != 0, deq + delta, deq), scale)


class TestCells:
    def test_cell_edges_round_to_the_code(self):
        vals, lo, hi = MS._CELLS
        for c in FINITE:
            q0 = vals[c]
            for edge in (lo[c], hi[c]):
                if edge == q0:  # the closed side of a signed zero or of ±448: no jitter that way
                    continue
                inside = q0 + (edge - q0) * MS.SHRINK
                assert int(_bytes(inside.reshape(1).to(torch.float8_e4m3fn))) == c, (hex(c), float(edge))
            assert lo[c] <= q0 <= hi[c]

    @pytest.mark.parametrize("code,lo,hi", [(0x00, 0.0, 2.0**-10), (0x80, -(2.0**-10), 0.0), (0x7E, 432.0, 448.0),
                                            (0xFE, -448.0, -432.0)], ids=["+0", "-0", "+448", "-448"])
    def test_signed_zero_and_448(self, code, lo, hi):
        _, lo_t, hi_t = MS._CELLS
        assert (float(lo_t[code]), float(hi_t[code])) == (lo, hi)

    def test_cells_are_half_way_to_the_neighbours(self):
        vals, lo, hi = MS._CELLS
        grid = sorted({float(vals[c]) for c in FINITE})
        for c in FINITE:
            v = float(vals[c])
            k = grid.index(v)
            if 0 < k < len(grid) - 1 and v != 0.0:
                assert float(hi[c]) == (v + grid[k + 1]) / 2 and float(lo[c]) == (v + grid[k - 1]) / 2


class TestGenerator:
    @pytest.mark.parametrize("seed", [SEED, (1 << 32) + 5, (1 << 63) - 1])
    def test_matches_an_independent_reference(self, seed):
        name = "model.language_model.layers.3.mlp.experts.7.up_proj.weight"
        got = MS.JitterMaster(seed).uniform(name, 1000, 8, "cpu").tolist()
        assert got == [_u_ref(seed, name, 1000 + i) for i in range(8)]

    def test_pinned_values(self):  # catches drift of torch int64 arithmetic or casts against this file's literals
        u = MS.JitterMaster(SEED).uniform("w", 0, 4, "cpu").tolist()
        assert u == [_u_ref(SEED, "w", i) for i in range(4)] == GOLDEN_U

    def test_range_and_spread(self):
        u = MS.JitterMaster(SEED).uniform("t", 0, 1 << 20, "cpu")
        assert u.dtype == torch.float32 and float(u.min()) >= 0.0 and float(u.max()) < 1.0
        hist = torch.histc(u, bins=16, min=0.0, max=1.0)
        assert float((hist - (1 << 16)).abs().max()) < 0.02 * (1 << 16)

    @pytest.mark.parametrize("other", [dict(seed=SEED + 1), dict(name="u"),
                                       dict(name="model.language_model.layers.0.self_attn.proj_1v8pxjl.weight")],
                             ids=["seed", "name", "crc32-twin-name"])
    def test_seed_and_name_change_the_stream(self, other):
        base = "model.language_model.layers.0.self_attn.proj_16wtkpz.weight" if "name" in other else "t"
        a = MS.JitterMaster(SEED).uniform(base, 0, 4096, "cpu")
        b = MS.JitterMaster(other.get("seed", SEED)).uniform(other.get("name", base), 0, 4096, "cpu")
        assert float((a == b).float().mean()) < 0.01
        assert abs(float(torch.corrcoef(torch.stack([a, b]))[0, 1])) < 0.1

    @pytest.mark.parametrize("other", [lambda k: k + 1, lambda k: k ^ 1], ids=["k+1", "k^1"])
    def test_adjacent_keys_share_no_shifted_copy(self, monkeypatch, other):
        k = MS.JitterMaster(SEED).key("a")
        monkeypatch.setattr(MS.JitterMaster, "key", lambda self, name: k if name == "a" else other(k))
        a = MS.JitterMaster(SEED).uniform("a", 0, 4096, "cpu")
        b = MS.JitterMaster(SEED).uniform("b", 0, 4096, "cpu")
        assert not any(torch.equal(a[64:80], b[j:j + 16]) for j in range(4096 - 16))
        i = torch.arange(4096)
        for m in range(1, 64):  # no index-xor relation either
            assert float((a == b[i ^ m]).float().mean()) < 0.01, m
        assert abs(float(torch.corrcoef(torch.stack([a, b]))[0, 1])) < 0.1

    def test_keys_distinct_over_a_large_name_set(self):
        names = [f"model.language_model.layers.{i}.mlp.experts.{e}.{p}.weight"
                 for i in range(80) for e in range(256) for p in ("gate_proj", "up_proj", "down_proj")]
        assert len({MS.JitterMaster(SEED).key(n) for n in names}) == len(names)


class TestJitterBase:
    @pytest.mark.parametrize("shape", [(300, 256), (128, 128), (1, 32)], ids=["odd-rows", "square", "one-group"])
    def test_theta0_identity_through_the_export_quantizer(self, shape):
        gen = torch.Generator().manual_seed(1)
        codes, scale = _codes(*shape, gen, shape[0] * shape[1] >= 256), _scale(*shape, gen)
        q, s = P.requantize_keep(MS.JitterMaster(SEED).base("w", codes, scale), scale)
        assert torch.equal(_bytes(q), _bytes(codes)) and torch.equal(s, scale)

    @pytest.mark.parametrize("u", [0.0, 1.0 - 2.0**-24], ids=["u=0", "u=max"])
    def test_theta0_identity_at_the_cell_edges(self, monkeypatch, u):
        gen = torch.Generator().manual_seed(2)
        codes, scale = _codes(64, 256, gen), _scale(64, 256, gen)
        monkeypatch.setattr(MS.JitterMaster, "uniform", lambda self, name, start, n, device: torch.full((n,), u))
        w0 = MS.JitterMaster(SEED).base("w", codes, scale)
        assert torch.equal(_bytes(P.requantize_keep(w0, scale)[0]), _bytes(codes))
        assert torch.equal(torch.signbit(w0), torch.signbit(codes.float()))
        assert float((w0 / P.expand_scale(scale)).abs().max()) <= 448.0 * (1 + 2.0**-22)

    def test_formula_and_pinned_bytes(self):
        gen = torch.Generator().manual_seed(3)
        codes, scale = _codes(130, 192, gen), _scale(130, 192, gen)
        w0 = MS.JitterMaster(SEED).base("w", codes, scale)
        vals, lo, hi = MS._CELLS
        c = _bytes(codes).long()
        s = P.expand_scale(scale)
        u = torch.tensor([_u_ref(SEED, "w", i) for i in range(c.numel())], dtype=torch.float32).view(c.shape)
        j = ((lo[c] - vals[c]) + u * (hi[c] - lo[c])) * torch.tensor(0.9998)
        assert torch.equal(w0, vals[c] * s + j * s)
        assert float(((w0 - vals[c] * s) != 0).float().mean()) > 0.99  # off the grid
        one = MS.JitterMaster(SEED).base("w", torch.tensor([[0x38, 0x80, 0x7E, 0x01] + [0] * 28], dtype=torch.uint8).view(
            torch.float8_e4m3fn), torch.tensor([[120]], dtype=torch.uint8))
        assert one.view(torch.int32)[0, :4].tolist() == GOLDEN_W0

    @pytest.mark.parametrize("chunk", [1000, 128 * 256 + 7])
    def test_chunking_does_not_change_bytes(self, monkeypatch, chunk):
        gen = torch.Generator().manual_seed(4)
        codes, scale = _codes(300, 256, gen), _scale(300, 256, gen)
        whole = MS.JitterMaster(SEED).base("w", codes, scale)
        monkeypatch.setattr(MS, "_CHUNK", chunk)
        got = MS.JitterMaster(SEED).base("w", codes, scale)
        assert torch.equal(got, whole)
        assert torch.equal(_bytes(P.requantize_keep(got, scale)[0]), _bytes(codes))

    @pytest.mark.parametrize("code,sign,u", [(0x7E, 1.0, 1 - 2.0**-24), (0xFE, -1.0, 0.0)], ids=["+448", "-448"])
    def test_outward_update_at_448_does_not_rescale(self, monkeypatch, code, sign, u):
        monkeypatch.setattr(MS.JitterMaster, "uniform", lambda self, name, start, n, device: torch.full((n,), u))
        codes = torch.full((128, 128), code, dtype=torch.uint8).view(torch.float8_e4m3fn)
        scale = torch.full((128, 4), 115, dtype=torch.uint8)
        w0 = MS.JitterMaster(SEED).base("w", codes, scale)
        _, s = P.requantize_keep(w0 + sign * 15.0 * P.scale_fp32(scale)[0, 0], scale)
        assert torch.equal(s, scale)

    def test_int64_temporaries_are_chunk_sized(self, monkeypatch):
        gen = torch.Generator().manual_seed(5)
        codes, scale = _codes(64, 992, gen), _scale(64, 992, gen)
        sizes, real, arange = [], torch.Tensor.long, torch.arange
        monkeypatch.setattr(torch.Tensor, "long", lambda self, *a, **k: sizes.append(self.numel()) or real(self))
        monkeypatch.setattr(torch, "arange", lambda *a, **k: (lambda t: sizes.append(t.numel()) or t)(arange(*a, **k)))
        monkeypatch.setattr(MS, "_CHUNK", 4000)
        MS.JitterMaster(SEED).base("w", codes, scale)
        assert len(sizes) >= 2 * 16 and max(sizes) <= 4000

    @pytest.mark.parametrize("f", [0.1, 0.3])
    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_a_fraction_of_a_step_flips_that_fraction(self, f, sign):
        """The purpose: a Δ of a fraction f of a code step moves about f of the codes (grid: none)."""
        gen = torch.Generator().manual_seed(6)
        c = torch.randint(0x41, 0x47, (256, 512), generator=gen, dtype=torch.int64)  # q0 in [2.25, 3.75]: step 0.25
        codes = c.to(torch.uint8).view(torch.float8_e4m3fn)
        scale = torch.full((256, 16), 115, dtype=torch.uint8)
        delta = sign * f * 0.25 * P.expand_scale(scale)
        moved = {}
        for master in (MS.GridMaster(), MS.JitterMaster(SEED)):
            q, _ = P.requantize_keep(master.base("w", codes, scale) + delta, scale)
            moved[master.name] = float((_bytes(q) != _bytes(codes)).float().mean())
        assert moved["grid"] == 0.0 and abs(moved["jitter"] - f) < 0.01

    def test_regenerated_identically(self):
        gen = torch.Generator().manual_seed(7)
        codes, scale = _codes(40, 64, gen), _scale(40, 64, gen)
        assert torch.equal(MS.JitterMaster(SEED).base("w", codes, scale), MS.JitterMaster(SEED).base("w", codes, scale))


class TestGridBase:
    def test_grid_is_the_old_merge(self):
        gen = torch.Generator().manual_seed(8)
        codes, scale = _codes(200, 288, gen), _scale(200, 288, gen)
        a, b = torch.rand(4, 288, generator=gen) * 1e-3, torch.rand(200, 4, generator=gen) * 1e-3
        b[::3] = 0.0
        ref = _old_merge(codes, scale, a, b, 2.0)
        for w0 in (None, MS.GridMaster().base("w", codes, scale)):
            got = P.merge_target(codes, scale, a, b, 2.0, w0)
            assert torch.equal(_bytes(got[0]), _bytes(ref[0])) and torch.equal(got[1], ref[1])


class TestMakeMaster:
    @pytest.mark.parametrize("source,seed", [("grid", 1), ("jitter", None), ("jitter", True), ("jitter", -1),
                                             ("jitter", 1 << 63), ("jitter", 1.0), ("bf16", None)])
    def test_rejects(self, source, seed):
        with pytest.raises(ValueError):
            MS.make_master(source, seed)

    def test_builds(self):
        assert MS.make_master("grid").provenance() == {"source": "grid"}
        assert MS.make_master("jitter", 7).provenance() == {
            "source": "jitter", "seed": 7, "shrink": 0.9998, "generator": "blake2b-splitmix64-v3",
            "cells": "e4m3-half-v1"}


TARGETS = {f"{L0}self_attn.q_b_proj": (256, 128), f"{L0}self_attn.o_proj": (128, 256),
           f"{L1}mlp.experts.2.down_proj": (128, 128), f"{L1}mlp.experts.3.up_proj": (128, 128)}


def _checkpoint(tmp_path, gen):
    from safetensors.torch import save_file

    json.dump({"text_config": dict(n_routed_experts=4, num_hidden_layers=2)}, open(tmp_path / "config.json", "w"))
    t = {}
    for name, shape in TARGETS.items():
        t[f"{name}.weight"] = _codes(*shape, gen)
        t[f"{name}.weight_scale_inv"] = _scale(*shape, gen)
    for e in (0, 1):  # EP rank 0's experts
        t[f"{L1}mlp.experts.{e}.down_proj.weight"] = _codes(128, 128, gen)
        t[f"{L1}mlp.experts.{e}.down_proj.weight_scale_inv"] = _scale(128, 128, gen)
    t[f"{L0}input_layernorm.weight"] = torch.rand(128, dtype=torch.bfloat16)
    save_file(t, tmp_path / "m.safetensors")
    json.dump({"weight_map": {n: "m.safetensors" for n in t}}, open(tmp_path / "model.safetensors.index.json", "w"))
    P._RESIDENT.clear()
    return t


def _key(name):
    return P.lora_key(name + ".weight")


def _no_pin(monkeypatch):
    """W_base without page-locking (no CUDA on the CPU runs): ``resident_base`` loads through ``load_pinned``."""
    from megatron.lite.primitive.ckpt import pinned_host

    load = pinned_host.load_pinned
    monkeypatch.setattr(pinned_host, "load_pinned", lambda files, device_index=None, pin=True: load(files, pin=False))


class TestPayload:
    @pytest.fixture(autouse=True)
    def no_pin(self, monkeypatch):
        _no_pin(monkeypatch)

    @pytest.mark.parametrize("source", ["grid", "jitter"])
    def test_merges_every_target_on_the_master(self, tmp_path, source):
        gen = torch.Generator().manual_seed(9)
        t = _checkpoint(tmp_path, gen)
        fac = {}
        for name, (r, c) in TARGETS.items():
            fac[_key(name)] = (torch.rand(4, c, generator=gen) * 1e-3, torch.rand(r, 4, generator=gen) * 1e-3)
        adapter = SimpleNamespace(scale=2.0, factors=fac.get)
        master = MS.make_master(source, SEED if source == "jitter" else None)
        out = dict(P.iter_rank_payload(str(tmp_path), adapter, 1, 2, device="cpu", master=master))
        assert not any(".experts.0." in n or ".experts.1." in n for n in out)
        for name in TARGETS:
            codes, scale = t[f"{name}.weight"], t[f"{name}.weight_scale_inv"]
            a, b = fac[_key(name)]
            ref, _ = P.merge_target(codes, scale, a, b, 2.0, master.base(f"{name}.weight", codes, scale))
            grid, _ = _old_merge(codes, scale, a, b, 2.0)
            assert torch.equal(_bytes(out[f"{name}.weight"]), _bytes(ref)), name
            assert torch.equal(_bytes(out[f"{name}.weight"]), _bytes(grid)) == (source == "grid"), name

    @pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=CUDA)])
    def test_zero_delta_serves_the_checkpoint(self, tmp_path, device):
        gen = torch.Generator().manual_seed(18)
        t = _checkpoint(tmp_path, gen)
        zero = {_key(n): (torch.rand(4, c, generator=gen).to(device), torch.zeros(r, 4, device=device))
                for n, (r, c) in TARGETS.items()}
        adapter = SimpleNamespace(scale=2.0, factors=zero.get)
        master = MS.JitterMaster(SEED)
        assert P.check_theta0(str(tmp_path), adapter, master, 1, 2, device=device)["tensors"] == len(TARGETS)
        outs = [dict(P.iter_rank_payload(str(tmp_path), adapter, r, 2, device=device, master=master)) for r in (0, 1)]
        def raw(x):
            return x.cpu().contiguous().view(torch.uint8)

        for name in TARGETS:
            for n in (name + ".weight", name + ".weight_scale_inv"):
                ranks = (1,) if ".experts." in name else (0, 1)  # non-expert targets: both ranks, same bytes
                assert all(torch.equal(raw(outs[r][n]), raw(t[n])) for r in ranks), n

    def test_master_tensor_is_not_held_across_yields(self, tmp_path):
        gen = torch.Generator().manual_seed(15)
        _checkpoint(tmp_path, gen)
        refs, real = [], MS.JitterMaster(SEED)

        class Tracked:
            name = "jitter"

            def base(self, name, codes, scale):
                w = real.base(name, codes, scale)
                refs.append(weakref.ref(w))
                return w

        fac = {_key(n): (torch.rand(4, c, generator=gen) * 1e-3, torch.rand(r, 4, generator=gen) * 1e-3)
               for n, (r, c) in TARGETS.items()}
        stream = P.iter_rank_payload(str(tmp_path), SimpleNamespace(scale=2.0, factors=fac.get), 1, 2, device="cpu",
                                     master=Tracked())
        for name, _ in stream:
            if name.endswith(".weight") and refs:
                gc.collect()
                assert refs[-1]() is None, name

    @pytest.mark.parametrize("source", ["grid", "jitter"])
    def test_check_without_targets(self, tmp_path, source):
        _checkpoint(tmp_path, torch.Generator().manual_seed(16))
        master = MS.make_master(source, SEED if source == "jitter" else None)
        if source == "grid":
            assert P.check_theta0(str(tmp_path), None, master, 1, 2, device="cpu")["tensors"] == 0
        else:
            with pytest.raises(RuntimeError, match="no merged target"):
                P.check_theta0(str(tmp_path), None, master, 1, 2, device="cpu")

    def test_theta0_check_covers_every_target(self, tmp_path, monkeypatch):
        gen = torch.Generator().manual_seed(10)
        _checkpoint(tmp_path, gen)
        adapter = SimpleNamespace(scale=2.0, factors=lambda key: (None, None) if key in map(_key, TARGETS) else None)
        rep = P.check_theta0(str(tmp_path), adapter, MS.JitterMaster(SEED), 1, 2, device="cpu")
        assert (rep["tensors"], rep["mismatched"], rep["rank"]) == (4, 0, 1)
        assert rep["codes"] == 2 * 256 * 128 + 2 * 128 * 128
        last = f"{L1}mlp.experts.3.up_proj.weight"
        real = MS.JitterMaster.base

        def off_in_last(self, name, c, s):  # one element of the last target moved to the code of 3.0
            w = real(self, name, c, s)
            if name == last:
                w[0, 0] = 3.0 * P.scale_fp32(s)[0, 0] if float(c.float()[0, 0]) != 3.0 else 0.0
            return w

        monkeypatch.setattr(MS.JitterMaster, "base", off_in_last)
        with pytest.raises(RuntimeError, match=r"on 1 codes \(first: .*experts\.3\.up_proj"):
            P.check_theta0(str(tmp_path), adapter, MS.JitterMaster(SEED), 1, 2, device="cpu")


class _Export:
    """``export_rank_payload`` with the vLLM reload stubbed; records the order of events."""

    def __init__(self, monkeypatch, check):
        import vllm.config
        import vllm.model_executor.model_loader.reload as reload

        self.events = []
        monkeypatch.setattr(P, "check_theta0", lambda *a, **k: self.events.append(("check", a)) or check(*a, **k))
        monkeypatch.setattr(P, "iter_rank_payload", lambda *a, **k: self.events.append(("stream", k)) or iter(()))
        monkeypatch.setattr(vllm.config, "set_current_vllm_config", lambda vc: contextlib.nullcontext())
        monkeypatch.setattr(reload, "start_reload", lambda w: self.events.append(("start_reload",)))
        monkeypatch.setattr(reload, "finish_reload", lambda *a: None)
        w = torch.nn.Module()
        w.embed_tokens, w.lm_head, w.loop_damp_gates, w.layers = None, None, [], []
        w.norm = SimpleNamespace(weight=None)
        self.model = SimpleNamespace(master=MS.JitterMaster(SEED), base_path="b", lora="l", ep_size=2,
                                     weights=w, vllm_config=SimpleNamespace(model_config=None), modules=lambda: [])

    def run(self, rank):
        return list(P.export_rank_payload(self.model, rank))


class TestExport:
    def test_checks_once_per_rank_base_and_master_then_streams_on_the_master(self, monkeypatch):
        ex = _Export(monkeypatch, lambda *a, **k: {"mismatched": 0})
        m = ex.model
        for rank in (0, 0, 1, 0):
            assert ex.run(rank) == []
        kinds = [e[0] for e in ex.events]
        assert kinds == ["check", "start_reload", "stream", "start_reload", "stream", "check", "start_reload", "stream",
                         "start_reload", "stream"]
        assert [e[1] for e in ex.events if e[0] == "check"] == [("b", "l", m.master, r, 2) for r in (0, 1)]
        assert all(e[1]["master"] is m.master for e in ex.events if e[0] == "stream")
        m.master = MS.JitterMaster(SEED + 1)
        ex.run(0)
        m.base_path = "c"
        ex.run(0)
        m.ep_size = 4
        ex.run(0)
        later = [e[1] for e in ex.events if e[0] == "check"][2:]
        assert later == [("b", "l", m.master, 0, 2), ("c", "l", m.master, 0, 2), ("c", "l", m.master, 0, 4)]

    def test_failed_check_stops_before_loading(self, monkeypatch):
        def fail(*a, **k):
            raise RuntimeError("theta0 mismatch")

        ex = _Export(monkeypatch, fail)
        for _ in range(2):
            with pytest.raises(RuntimeError, match="theta0 mismatch"):
                ex.run(0)
        assert [e[0] for e in ex.events] == ["check", "check"] and ex.model.theta0 == {}

    def test_real_check_mismatch_stops_the_export(self, monkeypatch, tmp_path):
        _no_pin(monkeypatch)
        _checkpoint(tmp_path, torch.Generator().manual_seed(17))
        real_check = functools.partial(P.check_theta0, device="cpu")
        ex = _Export(monkeypatch, lambda *a, **k: real_check(*a, **k))
        ex.model.base_path = str(tmp_path)
        keys = set(map(_key, TARGETS))
        ex.model.lora = SimpleNamespace(scale=2.0, factors=lambda key: (None, None) if key in keys else None)
        real = MS.JitterMaster.base

        def off(self, name, c, s):
            w = real(self, name, c, s)
            w[0, 0] = 3.0 * P.scale_fp32(s)[0, 0] if float(c.float()[0, 0]) != 3.0 else 0.0
            return w

        monkeypatch.setattr(MS.JitterMaster, "base", off)
        with pytest.raises(RuntimeError, match="differs from the checkpoint"):
            ex.run(1)
        assert [e[0] for e in ex.events] == ["check"]


class TestConfig:
    def _build(self, monkeypatch, **kw):
        from megatron.lite.model.glm_loop.vllm import model as M
        from megatron.lite.model.glm_loop.vllm import protocol

        monkeypatch.setattr(M, "GlmLoopModel", lambda cfg, **k: SimpleNamespace())
        return protocol._build(None, protocol.ImplConfig(hf_path="x", base_path="b", **kw))

    def test_build_sets_the_master(self, monkeypatch):
        built = self._build(monkeypatch, master_source="jitter", master_seed=3, full_weight=True, lora_rank=8)
        assert built.master.provenance()["seed"] == 3
        assert self._build(monkeypatch).master.name == "grid"

    @pytest.mark.parametrize("kw", [dict(master_seed=3), dict(master_seed=3, full_weight=True),
                                    dict(master_seed=3, lora_rank=8), dict(full_weight=True, lora_rank=8)],
                             ids=["no-full-weight-no-lora", "no-lora", "no-full-weight", "no-seed"])
    def test_rejects_jitter_without_its_preconditions(self, monkeypatch, kw):
        with pytest.raises(ValueError):
            self._build(monkeypatch, master_source="jitter", **kw)

    def test_master_identity_separates_sources_and_seeds(self, monkeypatch):
        from megatron.lite.model.glm_loop.vllm import protocol

        monkeypatch.setattr(P, "base_identity", lambda path: "ckpt")
        models = [SimpleNamespace(base_path="b", master=m) for m in (MS.GridMaster(), MS.JitterMaster(1),
                                                                     MS.JitterMaster(2))]
        assert {protocol.base_identity(m) for m in models} == {"ckpt"}
        ids = [protocol.master_identity(m) for m in models]
        assert len(set(ids)) == 3 and json.loads(ids[2]) == models[2].master.provenance()


@CUDA
class TestOnGpu:
    def test_cpu_equals_gpu(self):
        gen = torch.Generator().manual_seed(11)
        codes, scale = _codes(1000, 768, gen), _scale(1000, 768, gen)
        cpu = MS.JitterMaster(SEED).base("w", codes, scale)
        gpu = MS.JitterMaster(SEED).base("w", codes.cuda(), scale.cuda())
        assert torch.equal(gpu.cpu().view(torch.int32), cpu.view(torch.int32))

    @pytest.mark.parametrize("u", [None, 0.0, 1.0 - 2.0**-24], ids=["generated", "u=0", "u=max"])
    def test_theta0_identity_on_gpu(self, monkeypatch, u):
        if u is not None:
            monkeypatch.setattr(MS.JitterMaster, "uniform",
                                lambda self, name, start, n, device: torch.full((n,), u, device=device))
        gen = torch.Generator().manual_seed(12)
        codes, scale = _codes(300, 256, gen).cuda(), _scale(300, 256, gen).cuda()
        q, s = P.requantize_keep(MS.JitterMaster(SEED).base("w", codes, scale), scale)
        assert torch.equal(_bytes(q), _bytes(codes)) and torch.equal(s, scale)

    NAMES = [f"{L1}mlp.experts.{e}.{p}.weight" for e in range(8) for p in ("gate_proj", "up_proj", "down_proj")]
    STARTS = [0, 1, 2, (1 << 22) - 1, 1 << 22, (1 << 31) + 5, 1 << 40, (1 << 62) + 3]

    def test_compiled_uniform_at_every_start_and_key(self, monkeypatch):
        keys = [MS.JitterMaster(SEED).key(n) for n in self.NAMES]
        assert min(keys) < 0 < max(keys)  # both key signs
        torch._dynamo.reset()
        monkeypatch.setattr(MS, "_UNIFORM", None)
        stats = torch._dynamo.utils.counters["stats"]
        master, before = MS.JitterMaster(SEED), stats["unique_graphs"]
        master.uniform("warm", 0, 4097, "cuda")
        graphs = stats["unique_graphs"]
        assert graphs > before  # the hash is compiled
        for n in (4097, 771, 49152):  # one graph for every key, start and length
            for name in self.NAMES:
                for start in self.STARTS:
                    gpu = master.uniform(name, start, n, "cuda").cpu()
                    assert torch.equal(gpu, master.uniform(name, start, n, "cpu")), (name, start, n)
                    ref = [_u_ref(SEED, name, start + i) for i in (0, n - 1)]
                    assert [float(gpu[i]) for i in (0, n - 1)] == ref
        assert stats["unique_graphs"] == graphs

    @pytest.mark.parametrize("n", [1 << 22, 4190208, 49152], ids=["chunk", "chunk-6144", "tail"])
    def test_compiled_uniform_production_lengths(self, n):
        master = MS.JitterMaster(SEED)
        for name, start in ((self.NAMES[0], 7 << 22), (self.NAMES[1], (1 << 40) + 6144)):
            assert torch.equal(master.uniform(name, start, n, "cuda").cpu(), master.uniform(name, start, n, "cpu"))

    def test_compiled_hash_differing_from_eager_stops(self, monkeypatch):
        monkeypatch.setattr(MS, "_UNIFORM", None)
        real = torch.compile

        def off_by_one(fn, **kw):
            compiled = real(fn, **kw)
            return lambda *a: compiled(*a) + 2.0**-24
        monkeypatch.setattr(torch, "compile", off_by_one)
        with pytest.raises(RuntimeError, match="differs from the eager hash"):
            MS.JitterMaster(SEED).uniform("w", 0, 10, "cuda")
        assert MS._UNIFORM is None

    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_compiled_uniform_short_lengths(self, n):
        for start in self.STARTS:
            gpu = MS.JitterMaster(SEED).uniform(self.NAMES[0], start, n, "cuda").cpu()
            assert gpu.tolist() == [_u_ref(SEED, self.NAMES[0], start + i) for i in range(n)]

    def test_multi_chunk_w0_cpu_equals_gpu(self, monkeypatch):
        gen = torch.Generator().manual_seed(14)
        codes, scale = _codes(300, 256, gen), _scale(300, 256, gen)
        cpu = {n: MS.JitterMaster(SEED).base(n, codes, scale) for n in self.NAMES[:6]}
        monkeypatch.setattr(MS, "_CHUNK", 1000)  # ~80 chunks per tensor, starts far from 0
        for name, ref in cpu.items():
            gpu = MS.JitterMaster(SEED).base(name, codes.cuda(), scale.cuda())
            assert torch.equal(gpu.cpu().view(torch.int32), ref.view(torch.int32)), name

    def test_merged_bytes_cpu_equal_gpu(self):
        gen = torch.Generator().manual_seed(13)
        codes, scale = _codes(256, 384, gen), _scale(256, 384, gen)
        a, b = torch.rand(1, 384, generator=gen) * 1e-3, torch.rand(256, 1, generator=gen) * 1e-3  # rank 1: exact
        gpu = P.merge_target(codes.cuda(), scale.cuda(), a.cuda(), b.cuda(), 2.0,
                             MS.JitterMaster(SEED).base("w", codes.cuda(), scale.cuda()))
        cpu = P.merge_target(codes, scale, a, b, 2.0, MS.JitterMaster(SEED).base("w", codes, scale))
        assert torch.equal(_bytes(gpu[0]).cpu(), _bytes(cpu[0])) and torch.equal(gpu[1].cpu(), cpu[1])


GOLDEN_U = [0.22475337982177734, 0.6847589612007141, 0.6221361756324768, 0.5878141522407532]
GOLDEN_W0 = [1006462213, -1239326973, 1079835210, 931871979]  # codes 0x38 0x80 0x7E 0x01, scale 2**-7
