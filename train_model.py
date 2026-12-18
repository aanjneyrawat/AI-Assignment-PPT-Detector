
from pathlib import Path

import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

print("Loading training and testing datasets...")

# Load datasets
train_df = pd.read_csv("data/training_data.csv")
test_df = pd.read_csv("data/test_data.csv")

# Check required columns
required_columns = {"text", "label"}

if not required_columns.issubset(train_df.columns):
    raise ValueError("Training CSV must contain text and label columns.")

if not required_columns.issubset(test_df.columns):
    raise ValueError("Testing CSV must contain text and label columns.")

# Remove missing and empty text
train_df = train_df.dropna(subset=["text", "label"])
test_df = test_df.dropna(subset=["text", "label"])

train_df["text"] = train_df["text"].astype(str)
test_df["text"] = test_df["text"].astype(str)

train_df = train_df[train_df["text"].str.strip() != ""]
test_df = test_df[test_df["text"].str.strip() != ""]

X_train = train_df["text"]
y_train = train_df["label"].astype(int)

X_test = test_df["text"]
y_test = test_df["label"].astype(int)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# Create ML pipeline
model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=50000,
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        )
    )
])

print("\nTraining Logistic Regression model...")
model.fit(X_train, y_train)

print("\nTraining completed!")

# Evaluate model
print("\nEvaluating model...")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
balanced_accuracy = balanced_accuracy_score(
    y_test, predictions
)

print("\n========== MODEL RESULTS ==========")

print(f"Accuracy: {accuracy * 100:.2f}%")

print(
    f"Balanced Accuracy: "
    f"{balanced_accuracy * 100:.2f}%"
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        target_names=["Human-labelled", "AI-labelled"]
    )
)

print("\nConfusion Matrix:")

print(confusion_matrix(y_test, predictions))

# Save model
model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

model_path = model_dir / "logistic_tfidf.joblib"

joblib.dump(model, model_path)

print("\nModel saved successfully!")
print("Location:", model_path)
