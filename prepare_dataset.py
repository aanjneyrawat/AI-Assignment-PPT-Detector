
from datasets import load_dataset
from pathlib import Path

print("Downloading AI detection dataset...")

# Load the public dataset
dataset = load_dataset(
    "inokusan/human_ai_text_classification"
)

# Convert existing train and test splits
train_df = dataset["train"].to_pandas()
test_df = dataset["test"].to_pandas()

# Keep a manageable, balanced sample
train_sample = (
    train_df.groupby("label", group_keys=False)
    .sample(n=15000, random_state=42)
    .reset_index(drop=True)
)

test_sample = (
    test_df.groupby("label", group_keys=False)
    .sample(n=4000, random_state=42)
    .reset_index(drop=True)
)

# Create data directory
data_dir = Path("data")
data_dir.mkdir(exist_ok=True)

# Save datasets
train_sample.to_csv(
    data_dir / "training_data.csv",
    index=False
)

test_sample.to_csv(
    data_dir / "test_data.csv",
    index=False
)

print("\nDataset preparation completed!")

print("\nTraining dataset:")
print(train_sample["label"].value_counts())

print("\nTesting dataset:")
print(test_sample["label"].value_counts())

print("\nTotal training samples:", len(train_sample))
print("Total testing samples:", len(test_sample))
