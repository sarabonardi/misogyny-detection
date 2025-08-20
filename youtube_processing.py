import pandas as pd
import os

INPUT = "youtube_data.pd"
OUTPUT = "processed/youtube_binary.csv"

def main():
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

    df = pd.read_pickle(INPUT)

    text_col = "text_clean" if "text_clean" in df.columns else "text"

    out_df = pd.DataFrame({
        "text": df[text_col].astype(str),
        "label": df["sexism_cls"].map({True: 1, False: 0})
    })

    out_df.to_csv(OUTPUT, index=False)
    print(out_df.head())
    print("\nlabel distribution:\n", out_df["label"].value_counts())
    print(f"\nsaved in {OUTPUT}")

if __name__ == "__main__":
    main()
