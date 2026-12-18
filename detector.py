
import joblib
from pathlib import Path


MODEL_PATH = Path("models/logistic_tfidf.joblib")

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. "
            "Please run train_model.py first."
        )

    return joblib.load(MODEL_PATH)


# Load the trained model
model = load_model()


def analyze_text(text):

    if not isinstance(text, str) or not text.strip():
        raise ValueError("No readable text was provided.")

    word_count = len(text.split())

    if word_count < 100:
        return {
            "status": "insufficient_text",
            "word_count": word_count,
            "message": (
                "At least 100 words are recommended "
                "for this experimental analysis."
            )
        }

    # Get model prediction
    probabilities = model.predict_proba([text])[0]

    classes = list(model.classes_)

    human_index = classes.index(0)
    ai_index = classes.index(1)

    human_score = float(probabilities[human_index]) * 100
    ai_score = float(probabilities[ai_index]) * 100

    # This is a model indicator, not proof of authorship.
    if ai_score >= 50:
        result = "AI-associated patterns detected"
    else:
        result = "Human-like patterns detected"

    return {
        "status": "success",
        "word_count": word_count,
        "ai_score": round(ai_score, 2),
        "human_score": round(human_score, 2),
        "result": result,
        "notice": (
            "Experimental model estimate only. "
            "This result cannot establish who wrote the text."
        )
    }
