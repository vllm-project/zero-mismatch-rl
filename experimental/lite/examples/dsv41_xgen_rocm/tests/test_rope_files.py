import json, shutil
from pathlib import Path
import numpy as np, pytest
import zm_rl_lib as Z

ROPE = Path(__file__).resolve().parents[1] / "rope"


def fake_dir(tmp):
    exp = {}
    for fn in Z.ROPE_FILES.values():
        np.save(tmp / fn, np.random.default_rng(1).standard_normal((16, 64)).astype(np.float32))
        exp[fn] = Z.file_sha256(tmp / fn)
    (tmp / "ROPE_SHA256.json").write_text(json.dumps(exp))
    return exp


def test_load_and_select(tmp_path):
    fake_dir(tmp_path)
    t = Z.load_rope_tables(tmp_path)
    assert Z.rope_table_for(t, 0).shape == (16, 64) and Z.rope_table_for(t, 2, 8).shape == (8, 64)


def test_planted_flipped_byte_is_refused(tmp_path):
    fake_dir(tmp_path)
    p = tmp_path / Z.ROPE_FILES["yarn"]
    b = bytearray(p.read_bytes()); b[-1] ^= 1; p.write_bytes(bytes(b))
    with pytest.raises(ValueError, match="sha256"):
        Z.load_rope_tables(tmp_path)


@pytest.mark.skipif(not all((ROPE / f).exists() for f in Z.ROPE_FILES.values()), reason="tables not generated (python3 tools/rope_cr.py dump)")
def test_real_tables_verified_and_match_independent_cr_rows():
    import sys; sys.path.insert(0, str(ROPE.parent / "tools"))
    import rope_cr
    t = Z.load_rope_tables(ROPE)
    for key, name in (("plain", "plain_theta1e4"), ("yarn", "yarn_theta1.6e5")):
        base, scaling = rope_cr.TABLES[name]
        inv, _, _ = rope_cr.inv_freq_cr(base, scaling)
        rows, _ = rope_cr.cr_rows((inv, 19540, 19560))          # straddles the first numpy/CR difference (19,548)
        assert np.array_equal(np.asarray(t[key][19540:19560]), rows)
