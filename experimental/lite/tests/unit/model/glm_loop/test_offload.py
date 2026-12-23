# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Exact-size page-locked checkpoint offload (primitive/offload.py)."""
import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch

from megatron.lite.model.glm_loop.vllm.primitive import offload as O

CUDA = torch.cuda.is_available()


class _FakeBlock:
    def __init__(self, n, log):
        self.nbytes, self.buf = n, torch.empty(n, dtype=torch.uint8)
        log.append(n)


class _Ev:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def synchronize(self):
        self.log.append(("sync", self.name))


class TestPool:
    def _pool(self):
        made = []
        return O.ExactPinnedPool(new_block=lambda n: _FakeBlock(n, made)), made

    @pytest.mark.parametrize("sizes", [[3 * 2**20 + 4096], [1711276032, 1711276032], [5, 7, 5, 4097]],
                             ids=["odd-size", "block-input-x2", "mixed"])
    def test_blocks_have_exact_sizes(self, sizes):
        pool, made = self._pool()
        blocks = [pool.take(n) for n in sizes]
        assert made == sizes and [b.nbytes for b in blocks] == sizes
        assert pool.held_bytes == pool.in_use_bytes == pool.peak_in_use_bytes == sum(sizes)

    def test_reuse_same_size_only_after_its_event(self):
        pool, made = self._pool()
        log = []
        a, b = pool.take(100), pool.take(200)
        pool.give(a, _Ev(log, "a"))
        assert log == []
        again = pool.take(100)
        assert again is a and made == [100, 200] and log == [("sync", "a")]
        assert pool.held_bytes == 300 and pool.in_use_bytes == 300

    def test_a_new_size_releases_idle_blocks_of_other_sizes_after_their_event(self):
        pool, made = self._pool()
        log = []
        a, b = pool.take(100), pool.take(200)
        pool.give(a, _Ev(log, "a"))
        c = pool.take(300)  # no free 300: the idle 100 goes (after its H2D event), the 200 in use stays
        assert log == [("sync", "a")] and made == [100, 200, 300] and pool._free.get(100) is None
        assert pool.held_bytes == 500 and pool.in_use_bytes == 500 and c is not a and b is not a

    @pytest.mark.parametrize("order", [[1, 2, 1, 2, 3, 1], [3, 1, 3, 2, 2, 1]], ids=["growing", "shrinking"])
    def test_alternating_lengths_hold_no_more_than_the_largest(self, order):
        """Steps at several row lengths in one process: the saved sizes follow the length (k block inputs of the
        length's size plus one small fixed-size tensor); held bytes never exceed the largest length's step."""
        pool, made = self._pool()
        step = {n: [1000 * n] * 4 + [7] for n in (1, 2, 3)}
        need = {n: sum(s) for n, s in step.items()}
        for n in order:
            blocks = [pool.take(s) for s in step[n]]
            assert pool.held_bytes <= max(need.values())
            for blk in blocks:
                pool.give(blk, None)
        assert pool.in_use_bytes == 0 and pool.held_bytes == need[order[-1]]

    def test_same_length_steps_release_nothing(self):
        pool, made = self._pool()
        for _ in range(3):
            bs = [pool.take(s) for s in (500, 500, 7, 500)]
            for b in bs:
                pool.give(b, None)
        assert made == [500, 500, 7, 500] and pool.held_bytes == 1507

    def test_steady_state_holds_one_step(self):
        """Step after step with the same saves: no new blocks, held bytes = one step's saves."""
        pool, made = self._pool()
        for _ in range(3):
            bs = [pool.take(n) for n in (10, 10, 30)]
            for b in bs:
                pool.give(b, None)
        assert made == [10, 10, 30] and pool.held_bytes == 50 and pool.in_use_bytes == 0

    def test_saved_value_returns_its_block_when_dropped(self, monkeypatch):
        pool, made = self._pool()
        t = SimpleNamespace(shape=(4, 3), dtype=torch.float32, device="cpu", numel=lambda: 12, element_size=lambda: 4)
        monkeypatch.setattr(torch.Tensor, "copy_", lambda self, src: self)  # no real D2H on CPU
        s = O._Saved(pool, t)
        assert made == [48] and pool.in_use_bytes == 48 and s.host.shape == (4, 3)
        del s
        assert pool.in_use_bytes == 0 and len(pool._free[48]) == 1

    @staticmethod
    def _in_thread(fn, timeout=10.0):
        """Run ``fn`` on a daemon thread; True when it returned within ``timeout`` (False: it is blocked)."""
        import threading

        t = threading.Thread(target=fn, daemon=True)
        t.start()
        t.join(timeout)
        return not t.is_alive()

    def test_gc_finalizer_inside_take_does_not_deadlock(self):
        """The collector runs a dropped saved value's finalizer (``give``) on the thread that is inside ``take`` with
        the lock held: the give must not wait for that lock."""
        import gc
        import weakref
        from collections import defaultdict

        pool, made = self._pool()
        orphan = pool.take(64)

        class Cycle:  # a saved value only the collector frees
            def __init__(self):
                self.me = self
                weakref.finalize(self, pool.give, orphan)

        class CollectingFree(defaultdict):  # the collector runs while take holds the lock
            def get(self, key, default=None):
                gc.collect()
                return super().get(key, default)

        pool._free = CollectingFree(list, pool._free)
        Cycle()
        got = []
        assert self._in_thread(lambda: got.append(pool.take(32))), "take deadlocked in a finalizer's give"
        assert got[0] is not orphan and pool.in_use_bytes == 32 and len(pool._free[64]) == 1
        assert pool.take(64) is orphan and made == [64, 32]

    def test_give_never_waits_for_the_lock(self):
        pool, made = self._pool()
        a = pool.take(16)
        with pool._lock:  # another thread inside take
            assert self._in_thread(lambda: pool.give(a, None)), "give waited for the lock"
        assert pool.in_use_bytes == 0 and pool.take(16) is a and made == [16]


@pytest.mark.skipif(not CUDA, reason="needs CUDA")
class TestOffloadGPU:
    def _run(self, ctx):
        g = torch.Generator(device="cuda").manual_seed(5)
        x = torch.randn(3000, 517, device="cuda", generator=g, dtype=torch.bfloat16).requires_grad_(True)
        w = torch.randn(517, 300, device="cuda", generator=g, dtype=torch.bfloat16).requires_grad_(True)
        with ctx:
            y = torch.tanh(x @ w).float().sin().sum()
        y.backward()
        return x.grad.clone(), w.grad.clone()

    def test_gradients_bitwise_equal(self):
        import contextlib

        ref = self._run(contextlib.nullcontext())
        old = self._run(torch.autograd.graph.save_on_cpu(pin_memory=True))
        pool = O.ExactPinnedPool()
        new = self._run(O.save_on_cpu_exact(pool))
        for a, b, c in zip(ref, old, new):
            assert torch.equal(a, b) and torch.equal(a, c)
        assert pool.held_bytes > 0 and pool.in_use_bytes == 0  # every saved block came back

    @pytest.mark.parametrize("exact", ["1", pytest.param("0", marks=pytest.mark.xfail(
        strict=True, reason="control: torch's save_on_cpu rounds every block to a power of two"))],
        ids=["exact", "save_on_cpu-control"])
    def test_host_bytes_per_block_are_exact(self, exact):
        """Through the model's offload context, in a fresh process: page-locked host bytes added by K saved block
        inputs == K x their exact size (RSS). torch's save_on_cpu rounds each to 2^k: the control must fail."""
        code = textwrap.dedent("""
            import os, sys, torch
            from megatron.lite.model.glm_loop.vllm import model as M
            def rss():
                return int([l for l in open("/proc/self/status") if l.startswith("VmRSS")][0].split()[1]) * 1024
            K, ROWS = 6, 4100  # 4100 x 6144 bf16 = 50.4 MB: 2^k rounding -> 64 MiB
            torch.cuda.init(); torch.zeros(1, device="cuda")
            xs = [torch.randn(ROWS, 6144, device="cuda", dtype=torch.bfloat16).requires_grad_(True) for _ in range(K)]
            w = torch.randn(8, 8, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
            with M._ckpt_offload_context():  # warm-up: kernels, imports and the context's own setup, tiny saves
                w.sin().sum().backward()
            torch.cuda.synchronize(); r0 = rss()
            with M._ckpt_offload_context():
                ys = [x.sin() for x in xs]
            torch.cuda.synchronize(); r1 = rss()
            print("DELTA", r1 - r0, K * ROWS * 6144 * 2)
        """)
        env = {**os.environ, "MLITE_GLM_OFFLOAD_EXACT": exact}
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
        assert out.returncode == 0, out.stderr[-3000:]
        print(out.stdout)
        delta, exact_bytes = (int(v) for v in out.stdout.split("DELTA")[1].split())
        assert exact_bytes <= delta <= exact_bytes * 1.03 + (8 << 20), (delta, exact_bytes)
