# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
import pytest

from megatron.lite.model.glm_loop.layout import Layout, index_pattern, slot_table


def _table(P, L, K, C, physical):
    layout = Layout(P, L, K, C)
    kinds = ["full" if c == "F" else "shared" for c in physical]
    return [(s.physical, s.indexer, s.group, s.prefix_source)
            for s in slot_table(index_pattern(kinds, layout), layout)]


@pytest.mark.parametrize(
    "P,L,K,C,physical,expected",
    [
        (2, 2, 2, 1, "FSFSF",
         [(0, True, 0, None), (1, False, 0, None), (2, True, 1, None), (3, False, 1, None),
          (2, False, 1, 2), (3, False, 1, 3), (4, True, 2, None)]),
        (1, 2, 2, 1, "FFSS",  # coda starts with S: resumes the group cycle 0 ended with
         [(0, True, 0, None), (1, True, 1, None), (2, False, 1, None),
          (1, False, 1, 1), (2, False, 1, 2), (3, False, 1, None)]),
        (1, 1, 3, 0, "FF",
         [(0, True, 0, None), (1, True, 1, None), (1, False, 1, 1), (1, False, 1, 1)]),
    ],
    ids=["slice-p2l2c1", "coda-resume", "three-cycles-no-coda"],
)
def test_slot_table(P, L, K, C, physical, expected):
    assert _table(P, L, K, C, physical) == expected
