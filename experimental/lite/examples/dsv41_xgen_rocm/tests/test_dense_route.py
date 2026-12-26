"""zm_dense_route (VLLM_XVENDOR_DENSE=bf16), CPU only: a fake zm_bf16_dense and a fake extension stand in for the GPU."""
import os, types
import pytest, torch
import zm_dense_route as DR

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fake_zd():
    zd = types.SimpleNamespace(DENSE_ROUTE_VERSION=1, __file__=os.path.join(HERE, "zm_dense_route.py"), folds=0)
    def fold_weight(W, Ws, w_scale_rows=32):
        zd.folds += 1
        return W.float() * Ws.float().repeat_interleave(w_scale_rows, 0)[:W.shape[0]].repeat_interleave(32, 1)
    zd.fold_weight = fold_weight
    zd.dense_forward = lambda x, w: x.float() @ w.t()
    zd._gemm_kernel = lambda: (None, "vendored")
    return zd


class RealXv:
    def mxfp8_linear_bf16_raw_v2(self, *a): raise AssertionError("INT8 op used although the route is bf16")
    def mxfp8_linear_bf16_grouped_raw_v2(self, *a): raise AssertionError("INT8 op used although the route is bf16")
    def other_op(self): return "real"


@pytest.fixture
def route(monkeypatch):
    monkeypatch.setenv("VLLM_XVENDOR_DENSE", "bf16")
    DR._STATE.update(step=0, cache={}, calls={"dense": 0, "grouped": 0}, folds=0, installed=False)
    xd = types.SimpleNamespace(_XV_EXT=RealXv())
    xd.get_xv = lambda: xd._XV_EXT
    zd = fake_zd()
    monkeypatch.setitem(__import__("sys").modules, "triton", types.SimpleNamespace(__version__="3.8.0"))
    DR.install(xd=xd, zd=zd, log=lambda m: None)
    return xd.get_xv(), zd


def data(N=64, K=64, M=4):
    g = torch.Generator().manual_seed(0)
    return torch.randn(M, K, generator=g), torch.randint(0, 4, (N, K), generator=g).float(), torch.randint(1, 3, (N // 32, K // 32), generator=g).float()


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_XVENDOR_DENSE", raising=False)
    assert not DR.enabled() and DR.route_info() == {"dense": "int8"}
    monkeypatch.setenv("VLLM_XVENDOR_DENSE", "fast")
    with pytest.raises(ValueError):
        DR.enabled()


def test_proxy_routes_only_the_two_ops_and_caches_per_forward(route):
    xv, zd = route
    x, W, Ws = data()
    y1 = xv.mxfp8_linear_bf16_raw_v2(x, W, Ws, 32); y2 = xv.mxfp8_linear_bf16_raw_v2(x, W, Ws, 32)
    assert torch.equal(y1, y2) and zd.folds == 1 and xv.other_op() == "real"
    Wg, Wsg = torch.stack([W, W * 2]), torch.stack([Ws, Ws])
    yg = xv.mxfp8_linear_bf16_grouped_raw_v2(torch.stack([x, x]), Wg, Wsg, 32)
    assert torch.equal(yg, torch.cat([y1, 2 * y1], dim=1))                    # group-major columns


def test_requantize_after_step_then_fold_again(route):
    xv, zd = route
    x, W, Ws = data()
    xv.mxfp8_linear_bf16_raw_v2(x, W, Ws, 32)
    DR.new_step(1)                                                            # after the optimizer step
    W2 = W.clone(); W2[0, 0] += 1                                             # the re-quantized codes (new object)
    y = xv.mxfp8_linear_bf16_raw_v2(x, W2, Ws, 32)
    assert zd.folds == 2 and torch.equal(y, x @ zd.fold_weight(W2, Ws).t())


def test_planted_stale_fold_in_place_is_caught(route):
    xv, _ = route
    x, W, Ws = data()
    xv.mxfp8_linear_bf16_raw_v2(x, W, Ws, 32)
    W[0, 0] += 1                                                              # codes changed in place, no refold
    with pytest.raises(DR.StaleFold):
        xv.mxfp8_linear_bf16_raw_v2(x, W, Ws, 32)


def test_planted_stale_fold_from_older_step_is_caught(route):
    xv, _ = route
    x, W, Ws = data()
    xv.mxfp8_linear_bf16_raw_v2(x, W, Ws, 32)
    DR._STATE["step"] = 1                                                     # a step began without new_step() clearing
    with pytest.raises(DR.StaleFold):
        xv.mxfp8_linear_bf16_raw_v2(x, W, Ws, 32)
    with pytest.raises(ValueError):
        DR.new_step(1)                                                        # steps only go forward


def test_route_record_and_compare(route):
    t = DR.route_info()
    assert t["dense"] == "bf16" and t["dense_route_version"] == 1 and t["triton"] == "3.8.0" and len(t["module_sha256"]) == 64
    assert DR.compare_route(t, dict(t)) == []
    assert any("triton" in p for p in DR.compare_route(t, dict(t, triton="3.6.0")))
    assert any("dense_route_version" in p for p in DR.compare_route(t, dict(t, dense_route_version=2)))
    assert DR.compare_route(t, None)                                          # bf16 trainer, batch without a record
    assert DR.compare_route({"dense": "int8"}, None) == []                    # default: old batches still accepted
    assert DR.compare_route({"dense": "int8"}, t)                             # rollout bf16, trainer int8


def test_driver_wiring():
    src = open(os.path.join(HERE, "run_zm_rl.py")).read()
    assert "DR.compare_route(dense_info, obj.get(\"dense_route\"))" in src
    i_opt, i_new = src.index("info = opt.step(lr)"), src.index("DR.new_step(k + 1)")
    assert i_opt < i_new < src.index("dense_agree(k, \"after the update\")")
    assert '"dense_route": dense_info' in src and "weights\").clear()" in src
    fh = open(os.path.join(HERE, "first_hour_checks.py")).read()
    assert "c7_dense_bf16" in fh and "DR.new_step(1)" in fh and "stale fold NOT caught" in fh
