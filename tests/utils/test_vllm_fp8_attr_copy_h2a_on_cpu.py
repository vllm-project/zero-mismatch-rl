"""H2a (design 2b): the fp8 parameter-rebuild attribute copy uses a frozenset of base Parameter names built once, and
a parameter copied onto itself skips the attribute loop (keeping the subclass_type normalization). With the switch
off the old code path runs; on and off must leave identical parameters."""

import inspect
import types

import pytest
import torch

pytest.importorskip("vllm")

from vllm.model_executor.parameter import (  # noqa: E402
    BlockQuantScaleParameter,
    ModelWeightParameter,
    PerTensorScaleParameter,
)

from verl.utils.vllm import vllm_fp8_utils as fu  # noqa: E402


def _loader(*args, **kwargs):
    return None


def _params():
    """One fresh parameter of every class the fp8 rebuild sees, by id."""
    return {
        "model-weight": lambda: ModelWeightParameter(
            data=torch.zeros(4, 4), input_dim=1, output_dim=0, weight_loader=_loader
        ),
        "block-scale": lambda: BlockQuantScaleParameter(
            data=torch.ones(2, 2), input_dim=1, output_dim=0, weight_loader=_loader
        ),
        "per-tensor-scale": lambda: PerTensorScaleParameter(data=torch.ones(2), weight_loader=_loader),
        "plain": lambda: torch.nn.Parameter(torch.zeros(3), requires_grad=False),
        "plain-with-attrs": lambda: _plain_with_attrs(),
    }


def _plain_with_attrs():
    p = torch.nn.Parameter(torch.zeros(3), requires_grad=False)
    p.output_dim = 0
    p.weight_loader = _loader
    p.subclass_type = ModelWeightParameter
    return p


PARAMS = _params()


def _same(a, b, pa=None, pb=None):
    """Type-safe equality of two attribute values of parameters pa and pb (built the same way in two runs): tensors
    and the selves of bound methods must be the owning parameter in both or equal tensors / the same function."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        if a is pa or b is pb:
            return a is pa and b is pb
        return (
            isinstance(a, torch.Tensor)
            and isinstance(b, torch.Tensor)
            and type(a) is type(b)
            and a.dtype == b.dtype
            and torch.equal(a, b)
        )
    if inspect.ismethod(a) or inspect.ismethod(b):
        return (
            inspect.ismethod(a)
            and inspect.ismethod(b)
            and a.__func__ is b.__func__
            and _same(a.__self__, b.__self__, pa, pb)
        )
    return type(a) is type(b) and a == b


def _assert_same_state(a, b):
    assert list(a.__dict__) == list(b.__dict__)
    bad = [k for k in a.__dict__ if not _same(a.__dict__[k], b.__dict__[k], a, b)]
    assert not bad, bad
    assert getattr(a, "subclass_type", None) is getattr(b, "subclass_type", None)


@pytest.fixture(autouse=True)
def _no_tp_group(monkeypatch):
    """vLLM parameters read the TP rank and size at construction: a single-rank CPU test."""
    import vllm.model_executor.parameter as vp

    monkeypatch.setattr(vp, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(vp, "get_tensor_model_parallel_world_size", lambda: 1)


def _stray_loader(self, *args, **kwargs):
    return None


@pytest.fixture
def h2a(monkeypatch):
    monkeypatch.delenv(fu._H2A_ENV, raising=False)

    def set_on(on: bool):
        monkeypatch.setenv(fu._H2A_ENV, "0-0")
        fu.set_weight_sync_index(0 if on else 1)

    yield set_on
    fu.set_weight_sync_index(0)
    monkeypatch.delenv(fu._H2A_ENV, raising=False)
    fu.set_weight_sync_index(0)


class TestIteratorEquivalence:
    @pytest.mark.parametrize("make", list(PARAMS.values()), ids=list(PARAMS))
    def test_iterator_yields_the_same_pairs(self, h2a, make):
        p = make()
        h2a(False)
        old = list(fu._iter_transferable_param_attrs(p))
        h2a(True)
        new = list(fu._iter_transferable_param_attrs(p))
        assert [k for k, _ in old] == [k for k, _ in new]
        assert all(_same(a, b, p, p) for (_, a), (_, b) in zip(old, new))

    def test_base_names_built_once(self, h2a):
        h2a(True)
        first = fu._base_attrs()
        assert isinstance(first, frozenset) and fu._base_attrs() is first
        assert first == frozenset(dir(torch.nn.Parameter))


class TestSelfCopy:
    @pytest.mark.parametrize("make", list(PARAMS.values()), ids=list(PARAMS))
    def test_self_copy_leaves_the_same_parameter(self, h2a, make):
        """A parameter copied onto itself ends with the same instance dict and subclass_type, on or off."""
        h2a(False)
        old = make()
        fu._copy_param_subclass_attrs(old, old)
        fu._copy_param_subclass_attrs(old, old)
        h2a(True)
        new = make()
        fu._copy_param_subclass_attrs(new, new)
        fu._copy_param_subclass_attrs(new, new)
        _assert_same_state(old, new)

    def test_self_copy_does_not_walk_attributes(self, h2a):
        """H2a: the self-copy does no dir() walk (the cost the trace found)."""
        calls = []

        class Counting(torch.nn.Parameter):
            def __dir__(self):
                calls.append(1)
                return super().__dir__()

        p = Counting(torch.zeros(2), requires_grad=False)
        h2a(True)
        fu._copy_param_subclass_attrs(p, p)
        assert calls == []
        assert p.subclass_type is Counting
        h2a(False)
        fu._copy_param_subclass_attrs(p, p)
        assert calls == [1]


class TestRebuild:
    @pytest.mark.parametrize("make", list(PARAMS.values()), ids=list(PARAMS))
    def test_double_rebuild_and_restore(self, h2a, make):
        """Two rebuilds through replace_parameter_preserve_subclass plus the restore walk over unchanged and
        rebuilt parameters leave the same state on and off; no tensor-bound method lands in an instance dict."""
        states = []
        for on in (False, True):
            h2a(on)
            layer = torch.nn.Module()
            layer.weight = make()
            layer.other = make()
            # shadowing case: a loader bound to another tensor in the instance dict
            stray = make()
            layer.weight.__dict__["load_column_parallel_weight"] = types.MethodType(_stray_loader, stray)
            for _ in range(2):
                old = {"weight": layer.weight, "other": layer.other}
                fu.replace_parameter_preserve_subclass(layer, "weight", torch.ones_like(layer.weight.data))
                fu._restore_layer_param_subclass_attrs(layer, old)
            for p in (layer.weight, layer.other):
                for v in p.__dict__.values():
                    assert not (inspect.ismethod(v) and isinstance(v.__self__, torch.Tensor))
            states.append(layer)
        _assert_same_state(states[0].weight, states[1].weight)
        _assert_same_state(states[0].other, states[1].other)


class TestSwitch:
    @pytest.mark.parametrize(
        "spec,sync,on", [(None, 5, True), ("3-4", 2, False), ("3-4", 3, True), ("3-4", 5, False), ("7", 7, True)]
    )
    def test_switch_by_sync(self, monkeypatch, spec, sync, on):
        if spec is None:
            monkeypatch.delenv(fu._H2A_ENV, raising=False)
        else:
            monkeypatch.setenv(fu._H2A_ENV, spec)
        assert fu.set_weight_sync_index(sync) is on
        monkeypatch.delenv(fu._H2A_ENV, raising=False)
        fu.set_weight_sync_index(0)
