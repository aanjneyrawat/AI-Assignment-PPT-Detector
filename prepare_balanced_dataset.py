
import pandas as pd
from pathlib import Path

df = pd.read_csv("data/training_data.csv")

df["word_count"] = df["text"].fillna("").apply(
    lambda x: len(str(x).split())
)

df["length_group"] = pd.cut(
    df["word_count"],
    bins=[0, 50, 100, 200, 400, float("inf")],
    labels=["1-50", "51-100", "101-200", "201-400", "400+"]
)

balanced_parts = []

for group in df["length_group"].dropna().unique():

    group_df = df[df["length_group"] == group]

    counts = group_df["label"].value_counts()

    if 0 not in counts or 1 not in counts:
        continue

    sample_size = min(counts[0], counts[1])

    for label in [0, 1]:
        sample = group_df[
            group_df["label"] == label
        ].sample(
            n=sample_size,
            random_state=42
        )

        balanced_parts.append(sample)

balanced_df = pd.concat(
    balanced_parts,
    ignore_index=True
)

balanced_df = balanced_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

output_dir = Path("data")
output_dir.mkdir(exist_ok=True)

balanced_df[["text", "label"]].to_csv(
    output_dir / "balanced_training_data.csv",
    index=False
)

print("Balanced dataset created!")
print("\nDataset size:", len(balanced_df))

print("\nLabel distribution:")
print(balanced_df["label"].value_counts())

print("\nLength group distribution:")
print(
    pd.crosstab(
        balanced_df["length_group"],
        balanced_df["label"]
    )
)
