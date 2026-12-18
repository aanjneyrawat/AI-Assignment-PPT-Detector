
import pandas as pd

df = pd.read_csv("data/training_data.csv")

print("AVERAGE WORD COUNT BY LABEL")
df["word_count"] = df["text"].fillna("").apply(
    lambda x: len(str(x).split())
)

print(df.groupby("label")["word_count"].describe())

print("\nAVERAGE CHARACTER COUNT BY LABEL")
df["char_count"] = df["text"].fillna("").apply(
    lambda x: len(str(x))
)

print(df.groupby("label")["char_count"].mean())

print("\nEMPTY TEXT COUNT")
print(df["text"].isna().sum())

print("\nDUPLICATE TEXT COUNT")
print(df["text"].duplicated().sum())

print("\nRANDOM EXAMPLES WITH WORD COUNTS")

for label in sorted(df["label"].unique()):
    print(f"\nLABEL {label}")

    samples = df[df["label"] == label].sample(
        5, random_state=10
    )

    for _, row in samples.iterrows():
        print(
            f"Words: {row['word_count']} | "
            f"Text: {str(row['text'])[:250]}"
        )
        print("-" * 50)
