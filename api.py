from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

MODEL_PATH = "./fine_tuned_model"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    app.state.model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(DEVICE)
    app.state.model.eval()

    yield

    del app.state.model
    del app.state.tokenizer


app = FastAPI(lifespan=lifespan)


class PredictionRequest(BaseModel):
    text: str = Field(min_length=1)


class PredictionResponse(BaseModel):
    prediction: str
    probabilities: dict[str, float]


@app.post("/predict", response_model=PredictionResponse)
def predict(data: PredictionRequest, request: Request):
    model = request.app.state.model
    tokenizer = request.app.state.tokenizer

    inputs = tokenizer(
        data.text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
    ).to(DEVICE)

    with torch.inference_mode():
        outputs = model(**inputs)

        probs = torch.softmax(outputs.logits, dim=1)
        pred = probs.argmax(dim=1).item()

    label_map = model.config.id2label

    return PredictionResponse(
        prediction=label_map[pred],
        probabilities={label_map[i]: float(prob) for i, prob in enumerate(probs[0].cpu().tolist())},
    )
