
import pandas as pd
import numpy as np

train = pd.read_csv("data/training_data.csv")
test = pd.read_csv("data/test_data.csv")

for name, df in [
    ("TRAINING", train),
    ("TESTING", test)
]:
    df["word_count"] = df["text"].fillna("").apply(
        lambda x: len(str(x).split())
    )

    print(f"\n========== {name} ==========")

    for label in sorted(df["label"].unique()):
        values = df.loc[
            df["label"] == label, "word_count"
        ]

        print(f"\nLabel {label}")
        print("Count:", len(values))
        print("Mean:", round(values.mean(), 2))
        print("Median:", round(values.median(), 2))
        print("25th percentile:", np.percentile(values, 25))
        print("75th percentile:", np.percentile(values, 75))

    print("\nLength distribution comparison:")
    print(
        pd.crosstab(
            pd.cut(
                df["word_count"],
                bins=[0, 50, 100, 200, 400, 10000],
                labels=["1-50", "51-100", "101-200",
                        "201-400", "400+"]
            ),
            df["label"],
            normalize="index"
        ).round(3)
    )
