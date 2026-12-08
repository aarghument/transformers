import torch

from src.embeddings import get_cls_embeddings

MAX_LENGTH = 128
BATCH_SIZE = 32


def predict_fine_tuned(
    texts,
    model,
    tokenizer,
    batch_size=BATCH_SIZE,
):
    if isinstance(texts, str):
        texts = [texts]

    results = []
    device = next(model.parameters()).device

    model.eval()

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]

            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(device)

            outputs = model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=1,
            )

            predictions = probabilities.argmax(dim=1)

            probabilities = probabilities.cpu().numpy()
            predictions = predictions.cpu().tolist()

            for text, prediction, probs in zip(
                batch,
                predictions,
                probabilities,
            ):
                results.append(
                    {
                        "text": text,
                        "prediction": model.config.id2label[prediction],
                        "probabilities": {model.config.id2label[j]: float(prob) for j, prob in enumerate(probs)},
                    }
                )

    return results


def predict_baseline(texts, model):
    if isinstance(texts, str):
        texts = [texts]

    embeddings = get_cls_embeddings(texts)

    predictions = model.predict(embeddings)
    probabilities = model.predict_proba(embeddings)

    return [
        {
            "text": text,
            "prediction": str(prediction),
            "probabilities": {str(label): float(prob) for label, prob in zip(model.classes_, probs)},
        }
        for text, prediction, probs in zip(
            texts,
            predictions,
            probabilities,
        )
    ]
