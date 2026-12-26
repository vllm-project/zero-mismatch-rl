#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare contract digest JSONs by name.

usage: compare.py NEW.json REF.json [REF2.json ...]
Exit 0 only if NEW has exactly the same contract names as every REF and every
digest is equal. Reports each missing, extra and mismatched name.
"""
import json
import sys


def load(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    h = d.get("hashes")
    if not isinstance(h, dict) or not h:
        sys.exit(f"{path}: no 'hashes' object")
    n = d.get("num_contracts")
    if n is not None and n != len(h):
        sys.exit(f"{path}: num_contracts={n} but {len(h)} hashes")
    return d, h


def main(argv):
    if len(argv) < 3:
        sys.exit(__doc__)
    new_d, new = load(argv[1])
    print(f"NEW {argv[1]}: device={new_d.get('device')} torch={new_d.get('torch')} n={len(new)}")
    bad = 0
    for ref_path in argv[2:]:
        ref_d, ref = load(ref_path)
        print(f"REF {ref_path}: device={ref_d.get('device')} torch={ref_d.get('torch')} n={len(ref)}")
        missing = sorted(set(ref) - set(new))
        extra = sorted(set(new) - set(ref))
        common = sorted(set(ref) & set(new))
        mism = [k for k in common if new[k] != ref[k]]
        for k in missing:
            print(f"  MISSING  {k}")
        for k in extra:
            print(f"  EXTRA    {k}")
        for k in mism:
            print(f"  MISMATCH {k}: new={new[k][:16]} ref={ref[k][:16]}")
        ok = len(common) - len(mism)
        print(f"  => {ok}/{len(ref)} equal, {len(mism)} mismatch, "
              f"{len(missing)} missing, {len(extra)} extra")
        bad += len(missing) + len(extra) + len(mism)
    print("RESULT:", "PASS" if bad == 0 else f"FAIL ({bad} problems)")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
