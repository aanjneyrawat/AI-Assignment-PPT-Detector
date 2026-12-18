
import re
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

# Extract measurable text features
def extract_features(text):

    text = str(text)

    words = re.findall(r"\b\w+\b", text.lower())
    sentences = [
        s.strip()
        for s in re.split(r"[.!?]+", text)
        if s.strip()
    ]

    word_count = len(words)

    sentence_lengths = [
        len(re.findall(r"\b\w+\b", s))
        for s in sentences
    ]

    if word_count > 0:
        avg_word_length = np.mean(
            [len(word) for word in words]
        )

        vocabulary_diversity = (
            len(set(words)) / word_count
        )
    else:
        avg_word_length = 0
        vocabulary_diversity = 0

    if sentence_lengths:
        avg_sentence_length = np.mean(sentence_lengths)
        sentence_length_std = np.std(sentence_lengths)
    else:
        avg_sentence_length = 0
        sentence_length_std = 0

    char_count = max(len(text), 1)

    punctuation_ratio = (
        sum(1 for c in text if c in ".,!?;:")
        / char_count
    )

    uppercase_ratio = (
        sum(1 for c in text if c.isupper())
        / char_count
    )

    digit_ratio = (
        sum(1 for c in text if c.isdigit())
        / char_count
    )

    paragraph_count = len([
        p for p in text.split("\n")
        if p.strip()
    ])

    return [
        word_count,
        len(sentences),
        avg_word_length,
        vocabulary_diversity,
        avg_sentence_length,
        sentence_length_std,
        punctuation_ratio,
        uppercase_ratio,
        digit_ratio,
        paragraph_count
    ]


print("Loading datasets...")

train_df = pd.read_csv("data/training_data.csv")
test_df = pd.read_csv("data/test_data.csv")

train_df = train_df.dropna(subset=["text", "label"])
test_df = test_df.dropna(subset=["text", "label"])

print("Extracting training features...")

X_train = np.array([
    extract_features(text)
    for text in train_df["text"]
])

y_train = train_df["label"].astype(int)

print("Extracting testing features...")

X_test = np.array([
    extract_features(text)
    for text in test_df["text"]
])

y_test = test_df["label"].astype(int)

print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("\nTraining completed!")

print("\nEvaluating model...")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
balanced_accuracy = balanced_accuracy_score(
    y_test, predictions
)

print("\n========== RANDOM FOREST RESULTS ==========")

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

joblib.dump(
    model,
    model_dir / "random_forest_features.joblib"
)

print("\nRandom Forest model saved successfully!")
