import os
import json
from collections import Counter
import pandas as pd

DATASET_JSON = "twitter_gab/Data/dataset.json"
OUTPUT_CSV   = "processed/twitter_gab_binary.csv"

POSITIVE_LABELS = {"hatespeech", "offensive"}
MAJORITY_THRESHOLD = 0.5
REQUIRED_TARGET = "Women"

def join_tokens(tokens):
    return " ".join(tokens) if isinstance(tokens, (list, tuple)) else str(tokens)

def majority_vote(labels, positive_labels, threshold=0.5):
    labs = [str(x).lower() for x in labels]
    pos_count = sum(1 for lab in labs if lab in positive_labels)
    return (pos_count / len(labs)) >= threshold if labs else False

def has_required_target(target_lists, required_target):
    for t in target_lists:
        if t == required_target:
            return True
    return False

def main():
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

    with open(DATASET_JSON, "r") as f:
        data = json.load(f)

    rows = []
    total_examined = 0
    total_positive = 0

    for post_id, item in data.items():
        total_examined += 1

        anns = item.get("annotators", [])
        labels = [a.get("label", "") for a in anns]
        all_targets = [t for ann in anns for t in (ann.get("target", []) or [])]

        if has_required_target(all_targets, REQUIRED_TARGET) and \
           majority_vote(labels, POSITIVE_LABELS, MAJORITY_THRESHOLD):
            y = 1
            total_positive += 1
        else:
            y = 0

        text = join_tokens(item.get("post_tokens", []))
        rows.append({"text": text, "label": y})

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUTPUT_CSV, index=False)

    print(out_df.head())
    print(f"\nsaved in {OUTPUT_CSV}")
    print(f"total examined: {total_examined}")
    print(f"positives: {total_positive}")
    print("label distribution:\n", out_df["label"].value_counts())

if __name__ == "__main__":
    main()
