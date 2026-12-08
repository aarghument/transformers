import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.sentiment_dataset import SentimentDataset

MODEL_NAME = "distilbert-base-uncased"
BATCH_SIZE = 16
MAX_LENGTH = 128
NUM_EPOCHS = 3
LEARNING_RATE = 2e-5
RANDOM_STATE = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_epoch(model, dataloader, optimizer, device):
    model.train()

    total_loss = 0
    total_samples = 0

    for batch in dataloader:
        optimizer.zero_grad()
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        batch_size = batch["labels"].size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


def evaluate(model, dataloader, device):
    model.eval()

    predictions = []
    true_labels = []

    with torch.no_grad():
        for batch in dataloader:
            batch = {key: value.to(device) for key, value in batch.items()}
            labels = batch.pop("labels")
            outputs = model(**batch)
            preds = torch.argmax(outputs.logits, dim=1)
            predictions.extend(preds.cpu().tolist())
            true_labels.extend(labels.cpu().tolist())

    accuracy = accuracy_score(true_labels, predictions)
    f1 = f1_score(
        true_labels,
        predictions,
        average="macro",
        zero_division=0,
    )
    return accuracy, f1


def load_dataset():
    df = pd.read_csv(
        "data/twitter_training.csv",
        header=None,
        names=["id", "topic", "sentiment", "text"],
    )

    df = df.dropna(subset=["text", "sentiment"])

    df["text"] = df["text"].astype(str).str.strip()
    df["sentiment"] = df["sentiment"].astype(str).str.strip()

    df = df[(df["text"] != "") & (df["sentiment"] != "")]

    return df.reset_index(drop=True)


def save_results(accuracy, f1):
    with open("reports/fine_tuned_results.txt", "w", encoding="utf-8") as f:
        f.write(f"Model: {MODEL_NAME}\n")
        f.write(f"Epochs: {NUM_EPOCHS}\n")
        f.write(f"Batch size: {BATCH_SIZE}\n")
        f.write(f"Learning rate: {LEARNING_RATE}\n")
        f.write(f"Final Validation F1: {f1:.4f}\n")
        f.write(f"Final Validation Accuracy: {accuracy:.4f}\n")


def main():
    torch.manual_seed(RANDOM_STATE)

    df = load_dataset()

    texts = df["text"].tolist()

    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(df["sentiment"])

    num_labels = len(label_encoder.classes_)

    label2id = {str(label): idx for idx, label in enumerate(label_encoder.classes_)}

    id2label = {idx: label for label, idx in label2id.items()}

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)

    train_dataset = SentimentDataset(
        texts=train_texts,
        labels=train_labels,
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
    )

    val_dataset = SentimentDataset(
        texts=val_texts,
        labels=val_labels,
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=DEVICE.type == "cuda",
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=DEVICE.type == "cuda",
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        label2id=label2id,
        id2label=id2label,
        use_kernels=False,
        attn_implementation="eager",
        local_files_only=True,
    ).to(DEVICE)

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(NUM_EPOCHS):
        train_loss = train_epoch(model, train_loader, optimizer, DEVICE)
        val_acc, val_f1 = evaluate(model, val_loader, DEVICE)

        print(f"Epoch {epoch + 1}/{NUM_EPOCHS}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Accuracy: {val_acc:.4f}")
        print(f"Val Macro F1: {val_f1:.4f}")
        print("-" * 50)

    model.save_pretrained("./fine_tuned_model")
    tokenizer.save_pretrained("./fine_tuned_model")

    save_results(val_acc, val_f1)

    print("Model saved to ./fine_tuned_model")
    print("Results saved to reports/fine_tuned_results.txt")


if __name__ == "__main__":
    main()
