import os
import pandas as pd
from collections import Counter

INPUT = "biasly_dataset.csv"
OUTPUT = "processed/biasly_binary.csv"

def map_label(x):
    if isinstance(x, str):
        val = x.strip().lower()
        if val == "yes": return 1
        if val == "no":  return 0
    return None

def majority_vote(values):
    c = Counter(v for v in values if v in (0, 1))
    if not c:
        return None
    if c[1] > c[0]:
        return 1
    if c[0] > c[1]:
        return 0
    return None

def main(inp=INPUT, out=OUTPUT):
    os.makedirs(os.path.dirname(out), exist_ok=True)

    df = pd.read_csv(inp)

    required = {"datapoint_id", "datapoint", "is_misogynistic"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns {missing}")

    df["mapped"] = df["is_misogynistic"].apply(map_label)

    agg = (
        df.groupby(["datapoint_id", "datapoint"], as_index=False)["mapped"]
          .apply(lambda s: majority_vote(s.tolist()))
          .rename(columns={"datapoint": "text", "mapped": "label"})
    )

    agg = agg.dropna(subset=["label"])
    agg["label"] = agg["label"].astype(int)

    out_df = agg[["text", "label"]].drop_duplicates()

    out_df.to_csv(out, index=False)
    print(out_df.head())
    print("\nLabel distribution:\n", out_df["label"].value_counts())
    print(f"\nSaved to: {out}")

if __name__ == "__main__":
    main()