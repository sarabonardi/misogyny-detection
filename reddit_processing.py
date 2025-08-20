import pandas as pd
import os

def process_reddit_binary(input_csv="reddit/final_labels.csv", output_csv="processed/reddit_binary.csv"):
    df = pd.read_csv(input_csv)

    df["label"] = df["level_1"].map({
        "Misogynistic": 1,
        "Nonmisogynistic": 0
    })

    out = df[["body", "label"]].rename(columns={"body": "text"})

    out = out.dropna(subset=["text", "label"])

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    out.to_csv(output_csv, index=False)

    print(f"Saved {len(out)} rows to {output_csv}")
    print(out["label"].value_counts())

process_reddit_binary()
