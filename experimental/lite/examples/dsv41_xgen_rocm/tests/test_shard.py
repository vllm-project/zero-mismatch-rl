import pytest, random
import zm_rl_lib as Z


def verify_partition(shards, n):
    flat = sorted(i for s in shards for i in s)
    return flat == list(range(n))


@pytest.mark.parametrize("seed", range(5))
def test_partition_balance_determinism(seed):
    rnd = random.Random(seed)
    lengths = [rnd.randint(10, 8000) for _ in range(rnd.randint(1, 40))]
    for world in (1, 2, 8):
        sh = Z.shard_sequences(lengths, world)
        assert verify_partition(sh, len(lengths)) and sh == Z.shard_sequences(lengths, world)
        loads = [sum(lengths[i] for i in s) for s in sh]
        assert max(loads) - min(loads) <= max(lengths)  # LPT bound


def test_planted_dropped_and_duplicated_sequence_detected():
    sh = Z.shard_sequences([5, 6, 7, 8], 2)
    assert not verify_partition([sh[0][1:], sh[1]], 4)           # dropped
    assert not verify_partition([sh[0] + [sh[1][0]], sh[1]], 4)  # duplicated


def test_empty_rank_possible_and_microbatches_equalised():
    sh = Z.shard_sequences([100, 90], 8)
    assert sum(1 for s in sh if not s) == 6
    mbs = Z.equalize_microbatch_count([Z.make_microbatches(s, [100, 90], 4096) for s in sh])
    assert all(len(m) == 1 for m in mbs) and mbs[2] == [[]]  # empty rank runs one dummy micro-batch


def test_microbatch_split_never_splits_a_sequence_and_respects_limit():
    lengths = [3000, 3000, 3000, 100]
    mbs = Z.make_microbatches([0, 1, 2, 3], lengths, 6000)
    assert mbs == [[0, 1], [2, 3]]
    assert all(sum(lengths[i] for i in m) <= 6000 for m in mbs)
    per = Z.equalize_microbatch_count([mbs, [[0]], []])
    assert [len(x) for x in per] == [2, 2, 2]


def test_cap_8k():
    Z.check_cap([8192, 10])
    with pytest.raises(ValueError):
        Z.check_cap([8193])
