from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from src.predict import predict_fine_tuned, predict_baseline

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = Path("./fine_tuned_model")
BASELINE_PATH = Path("models/baseline_model.joblib")
DATASET_PATH = Path("data/twitter_validation.csv")

MAX_LENGTH = 128
BATCH_SIZE = 32


def load_fine_tuned_model():
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(DEVICE)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    model.eval()

    return model, tokenizer


def load_baseline_model():
    return joblib.load(BASELINE_PATH)


def load_dataset():
    df = pd.read_csv(
        DATASET_PATH,
        header=None,
        names=["id", "topic", "sentiment", "text"],
    )

    df = df.dropna(subset=["text", "sentiment"])

    df["text"] = df["text"].astype(str).str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.strip()

    df = df[(df["text"] != "") & (df["sentiment"] != "")]

    return df.reset_index(drop=True)


def extract_predictions(predictions):
    return [prediction["prediction"] for prediction in predictions]


def print_probabilities(probabilities):
    for label, probability in probabilities.items():
        print(f"  {label}: {probability:.4f}")


def compare_predictions(preds_ft, preds_baseline):
    if len(preds_ft) != len(preds_baseline):
        raise ValueError("Prediction lengths do not match")

    if not preds_ft:
        return

    matches = 0

    for ft, baseline in zip(preds_ft, preds_baseline):
        match = ft["prediction"] == baseline["prediction"]
        matches += int(match)

        print(f'\nТекст: {ft["text"]}')

        print(f'\nFine-tuned: {ft["prediction"]}')
        print_probabilities(ft["probabilities"])

        print(f'\nBaseline: {baseline["prediction"]}')
        print_probabilities(baseline["probabilities"])

        print(f"\nСовпадают: {match}")
        print("-" * 60)

    print(f"\nСовпадение предсказаний: " f"{matches}/{len(preds_ft)} " f"({matches / len(preds_ft):.2%})")


def demonstrate_predictions(
    model_ft,
    tokenizer,
    baseline_model,
):
    texts = [
        "This movie was absolutely fantastic!",
        "Terrible, waste of my time.",
        "It was okay, nothing special.",
        "Best film I've seen this year!",
        "Boring and too long.",
    ]

    preds_ft = predict_fine_tuned(
        texts,
        model_ft,
        tokenizer,
    )

    preds_baseline = predict_baseline(
        texts,
        baseline_model,
    )

    compare_predictions(
        preds_ft,
        preds_baseline,
    )


def calculate_metrics(y_true, y_pred, labels):
    return {
        "f1": f1_score(
            y_true,
            y_pred,
            labels=labels,
            average="macro",
            zero_division=0,
        ),
        "accuracy": accuracy_score(
            y_true,
            y_pred,
        ),
        "report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            zero_division=0,
        ),
    }


def print_metrics(model_name, metrics):
    print(f"\n=== {model_name} ===")
    print(metrics["report"])
    print(f'Macro F1: {metrics["f1"]:.4f}')
    print(f'Accuracy: {metrics["accuracy"]:.4f}')


def plot_confusion_matrix(
    y_true,
    y_pred,
    labels,
    model_name,
    output_path,
):
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )

    plt.title(f"Confusion Matrix - {model_name}")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def calculate_improvement(metrics_ft, metrics_baseline):
    f1_ft = metrics_ft["f1"]
    f1_base = metrics_baseline["f1"]

    acc_ft = metrics_ft["accuracy"]
    acc_base = metrics_baseline["accuracy"]

    return {
        "f1_difference": f1_ft - f1_base,
        "accuracy_difference": acc_ft - acc_base,
        "f1_improvement": ((f1_ft - f1_base) / f1_base * 100 if f1_base != 0 else None),
        "accuracy_improvement": ((acc_ft - acc_base) / acc_base * 100 if acc_base != 0 else None),
    }


def format_percentage(value):
    return f"{value:+.2f}%" if value is not None else "N/A"


def format_comparison(metrics_ft, metrics_baseline):
    improvement = calculate_improvement(
        metrics_ft,
        metrics_baseline,
    )

    return (
        "=== Сравнение моделей ===\n\n"
        "Fine-tuned Model:\n"
        f'  Macro F1: {metrics_ft["f1"]:.4f}\n'
        f'  Accuracy: {metrics_ft["accuracy"]:.4f}\n\n'
        "Baseline Model:\n"
        f'  Macro F1: {metrics_baseline["f1"]:.4f}\n'
        f'  Accuracy: {metrics_baseline["accuracy"]:.4f}\n\n'
        "Изменение метрик:\n"
        f'  F1 difference: {improvement["f1_difference"]:+.4f}\n'
        f'  Accuracy difference: {improvement["accuracy_difference"]:+.4f}\n'
        f'  F1 improvement: {format_percentage(improvement["f1_improvement"])}\n'
        f'  Accuracy improvement: {format_percentage(improvement["accuracy_improvement"])}\n'
    )


def save_comparison_results(
    metrics_ft,
    metrics_baseline,
    output_path="reports/comparison_results.txt",
):
    comparison = format_comparison(
        metrics_ft,
        metrics_baseline,
    )

    content = (
        comparison
        + "\n=== Fine-tuned Classification Report ===\n\n"
        + metrics_ft["report"]
        + "\n=== Baseline Classification Report ===\n\n"
        + metrics_baseline["report"]
    )

    Path(output_path).write_text(
        content,
        encoding="utf-8",
    )


def save_predictions(
    texts,
    true_labels,
    preds_ft,
    preds_baseline,
    output_path="reports/predictions.csv",
):
    df = pd.DataFrame(
        {
            "text": texts,
            "true_label": true_labels,
            "pred_label": extract_predictions(preds_ft),
            "baseline_pred_label": extract_predictions(preds_baseline),
        }
    )

    df["ft_confidence"] = [max(pred["probabilities"].values()) for pred in preds_ft]

    df["baseline_confidence"] = [max(pred["probabilities"].values()) for pred in preds_baseline]

    df["is_correct"] = df["true_label"] == df["pred_label"]

    df["baseline_is_correct"] = df["true_label"] == df["baseline_pred_label"]

    df["predictions_match"] = df["pred_label"] == df["baseline_pred_label"]

    df.to_csv(output_path, index=False, encoding="utf-8")

    return df


def evaluate_models(
    texts,
    true_labels,
    model_ft,
    tokenizer,
    baseline_model,
):
    preds_ft = predict_fine_tuned(
        texts,
        model_ft,
        tokenizer,
    )

    preds_baseline = predict_baseline(
        texts,
        baseline_model,
    )

    y_pred_ft = extract_predictions(preds_ft)
    y_pred_baseline = extract_predictions(preds_baseline)

    labels = sorted(set(true_labels) | set(y_pred_ft) | set(y_pred_baseline))

    metrics_ft = calculate_metrics(
        true_labels,
        y_pred_ft,
        labels,
    )

    metrics_baseline = calculate_metrics(
        true_labels,
        y_pred_baseline,
        labels,
    )

    return {
        "labels": labels,
        "preds_ft": preds_ft,
        "preds_baseline": preds_baseline,
        "y_pred_ft": y_pred_ft,
        "y_pred_baseline": y_pred_baseline,
        "metrics_ft": metrics_ft,
        "metrics_baseline": metrics_baseline,
    }


def main():
    print(f"Device: {DEVICE}")

    model_ft, tokenizer = load_fine_tuned_model()
    baseline_model = load_baseline_model()

    demonstrate_predictions(
        model_ft,
        tokenizer,
        baseline_model,
    )

    df = load_dataset()

    test_texts = df["text"].tolist()
    test_labels = df["sentiment"].tolist()

    print(f"\nРазмер тестового датасета: {len(df)}")
    print(df["sentiment"].value_counts())

    results = evaluate_models(
        test_texts,
        test_labels,
        model_ft,
        tokenizer,
        baseline_model,
    )

    print_metrics(
        "Fine-tuned Model",
        results["metrics_ft"],
    )

    print_metrics(
        "Baseline Model",
        results["metrics_baseline"],
    )

    print(
        format_comparison(
            results["metrics_ft"],
            results["metrics_baseline"],
        )
    )

    plot_confusion_matrix(
        y_true=test_labels,
        y_pred=results["y_pred_ft"],
        labels=results["labels"],
        model_name="Fine-tuned Model",
        output_path="reports/confusion_matrix_finetuned.png",
    )

    plot_confusion_matrix(
        y_true=test_labels,
        y_pred=results["y_pred_baseline"],
        labels=results["labels"],
        model_name="Baseline Model",
        output_path="reports/confusion_matrix_baseline.png",
    )

    save_comparison_results(
        results["metrics_ft"],
        results["metrics_baseline"],
    )

    save_predictions(
        texts=test_texts,
        true_labels=test_labels,
        preds_ft=results["preds_ft"],
        preds_baseline=results["preds_baseline"],
    )

    print("\nРезультаты сохранены:")
    print("  comparison_results.txt")
    print("  confusion_matrix_finetuned.png")
    print("  confusion_matrix_baseline.png")
    print("  predictions.csv")


if __name__ == "__main__":
    main()
