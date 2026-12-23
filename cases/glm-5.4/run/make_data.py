"""DAPO-Math-17K for verl's RLHFDataset, shuffled once with random.Random(808); AIME-2024 as val."""
import hashlib
import json
import os
import random
import sys

import pandas as pd

src, aime, out = sys.argv[1:4]
print("sha256", hashlib.sha256(open(src, "rb").read()).hexdigest()[:16],
      hashlib.sha256(open(aime, "rb").read()).hexdigest()[:16])
data = [json.loads(l) for l in open(src)]
random.Random(808).shuffle(data)


def row(r, i, split):
    return dict(data_source="math_dapo", prompt=[{"role": m["role"], "content": m["content"]} for m in r["prompt"]],
                ability="math", reward_model={"style": "rule", "ground_truth": str(r["label"])},
                extra_info={"index": i, "split": split})


os.makedirs(out, exist_ok=True)
pd.DataFrame([row(r, i, "train") for i, r in enumerate(data)]).to_parquet(os.path.join(out, "train.parquet"))
pd.DataFrame([row(json.loads(l), i, "test") for i, l in enumerate(open(aime))]).to_parquet(
    os.path.join(out, "val.parquet"))
print("DATA_OK", len(data), "first label", data[0]["label"])
