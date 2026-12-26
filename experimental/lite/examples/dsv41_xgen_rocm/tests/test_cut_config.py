import json, pathlib, sys
import pytest
import zm_rl_lib as Z

import os
WT = pathlib.Path(os.environ.get("MLM_ROOT", "/nonexistent")) / "experimental" / "lite"   # a full 5f14c7ef6 checkout
HF = pathlib.Path(os.environ.get("MODEL_DIR", "/nonexistent")) / "config.json"           # the release snapshot
pytestmark = pytest.mark.skipif(not (WT.exists() and HF.exists()), reason="#257 checkout or HF config not present")


@pytest.fixture(scope="module")
def cfg():
    sys.path.insert(0, str(WT))
    from megatron.lite.model.deepseek_v41.config import DeepseekV41Config
    return DeepseekV41Config._from_hf_dict(json.load(open(HF)))


@pytest.mark.parametrize("n", [1, 2, 3, 4, 8, 20])
def test_prefix_cuts_validate_with_the_real_topology_check(cfg, n):
    from megatron.lite.model.deepseek_v41.topology import layer_sources
    c = Z.make_cut_config(cfg, n)
    assert len(layer_sources(c)) == n and c.num_hidden_layers == n and len(c.compress_ratios) == n
    assert c.engram_layer_ids == tuple(i for i in (1, 14) if i < n) and len(c.engram_num_embeddings) == len(c.engram_layer_ids)


def test_cut_does_not_mutate_the_original_and_full_cut_equals_original(cfg):
    from megatron.lite.model.deepseek_v41.topology import layer_sources
    Z.make_cut_config(cfg, 3)
    assert cfg.num_hidden_layers == 40 and cfg.kv_source_layer_ids == (2, 8, 14, 20)
    c = Z.make_cut_config(cfg, 40)
    assert layer_sources(c) == layer_sources(cfg)


def test_cut_into_ratio_one_without_publisher_is_refused(cfg):
    with pytest.raises(ValueError, match="layer 20"):
        # layers 20.. are ratio 1; a 21-layer cut contains layer 20 (publisher) so it is fine; planted: drop the publisher
        c = Z.make_cut_config(cfg, 21); assert c.candidate_source_layer_id == 20
        cfg2 = type(cfg)(**{**cfg.__dict__}); cfg2.candidate_source_layer_id = 40
        Z.make_cut_config(cfg2, 21)
