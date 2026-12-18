
import pandas as pd

df = pd.read_csv("data/training_data.csv")

print("DATASET SHAPE:")
print(df.shape)

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nLABEL DISTRIBUTION:")
print(df["label"].value_counts())

print("\nSAMPLE TEXT FROM EACH LABEL:")

for label in sorted(df["label"].unique()):
    print(f"\n========== LABEL {label} ==========")

    samples = df[df["label"] == label].sample(
        min(3, len(df[df["label"] == label])),
        random_state=42
    )

    for i, (_, row) in enumerate(samples.iterrows(), 1):
        print(f"\nSample {i}:")
        print(str(row["text"])[:500])
