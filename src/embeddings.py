import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def get_models():
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, output_attentions=True)
    model.eval()
    return tokenizer, model


tokenizer, model = get_models()


def tokenize_texts(
    texts: list[str],
    max_length: int = 128,
):
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )


def get_cls_embeddings(
    texts: list[str],
    batch_size: int = 32,
) -> np.ndarray:
    embeddings = []

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            inputs = tokenize_texts(batch)
            outputs = model(**inputs)
            cls_embeddings = outputs.last_hidden_state[:, 0, :]
            embeddings.append(cls_embeddings.cpu().numpy())
    return np.vstack(embeddings)
