from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from day4 import get_cls_embeddings, tokenize_texts
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoModel, AutoTokenizer

MODEL_NAME = "distilbert-base-uncased"
DATASET_PATH = Path("data/twitter_training.csv")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
model.eval()


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATASET_PATH, header=None, names=["id", "topic", "sentiment", "text"])
    df = df.dropna(subset=["text", "sentiment"])
    return df


def train_logreg(
    X: np.ndarray,
    y: np.ndarray,
):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    classifier = LogisticRegression(
        max_iter=1000,
        n_jobs=-1,
    )

    classifier.fit(X_train, y_train)

    y_pred = classifier.predict(X_test)

    report = classification_report(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")

    print(report)
    print(f"Macro F1: {f1:.4f}")

    return classifier, report, f1


def save_results(report: str, f1: float):
    path = Path("reports/baseline_results.txt")

    path.write_text(
        f"Model: {MODEL_NAME}\n"
        f"Classifier: LogisticRegression\n"
        f"Macro F1: {f1:.4f}\n\n"
        f"Classification report:\n{report}",
        encoding="utf-8",
    )


def save_model(classifier: LogisticRegression):
    path = Path("models/baseline_model.joblib")
    path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(classifier, path)

    print(f"Model saved to {path}")


def main():
    print(f"Device: {DEVICE}")

    examples = [
        "This movie was absolutely amazing!",
        "Terrible movie, waste of time.",
        "Pretty good, I liked it.",
        "Boring and too long.",
    ]

    tokens = tokenize_texts(examples)
    print("Tokenized texts:")
    print(tokens)

    embeddings = get_cls_embeddings(examples)
    print("Embeddings shape:", embeddings.shape)

    df = load_dataset()

    texts = df["text"].astype(str).tolist()
    y = df["sentiment"].to_numpy()

    print(f"Dataset size: {len(texts)}")
    print("Class distribution:")
    print(df["sentiment"].value_counts())

    X = get_cls_embeddings(texts)

    print("Features shape:", X.shape)
    print("Labels shape:", y.shape)

    classifier, report, f1 = train_logreg(X, y)

    save_results(report, f1)

    save_model(classifier)


if __name__ == "__main__":
    main()
