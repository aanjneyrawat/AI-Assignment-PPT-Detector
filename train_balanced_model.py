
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

print("Loading balanced training dataset...")

train_df = pd.read_csv(
    "data/balanced_training_data.csv"
)

test_df = pd.read_csv(
    "data/test_data.csv"
)

X_train = train_df["text"].astype(str)
y_train = train_df["label"].astype(int)

X_test = test_df["text"].astype(str)
y_test = test_df["label"].astype(int)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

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

print("\nTraining balanced experimental model...")

model.fit(X_train, y_train)

print("\nTraining completed!")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

balanced_accuracy = balanced_accuracy_score(
    y_test,
    predictions
)

print("\n========== EXPERIMENTAL RESULTS ==========")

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

model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

model_path = model_dir / "logistic_tfidf_balanced.joblib"

joblib.dump(model, model_path)

print("\nExperimental model saved!")
print("Location:", model_path)
