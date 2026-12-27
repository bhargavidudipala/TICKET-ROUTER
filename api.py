import json
from pathlib import Path

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.model import FastText, collate
from src.features import Featurizer

app = FastAPI(title="TicketRouter API")

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

# Load model configuration
with open(MODEL_DIR / "config.json") as f:
    config = json.load(f)

labels = config["labels"]

# Load saved featurizer
featurizer = Featurizer.load(
    MODEL_DIR / "featurizer.json"
)

# Initialize FastText architecture
model = FastText(
    num_embeddings=config["num_embeddings"],
    dim=config["dim"],
    num_classes=len(labels)
)

# Load trained model weights
model.load_state_dict(
    torch.load(
        MODEL_DIR / "model.pt",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# Customer ticket input
class TicketRequest(BaseModel):
    ticket: str = Field(min_length=1)

# Health check endpoint
@app.get("/")
def home():
    return {"message": "TicketRouter API is running"}

# Prediction endpoint
@app.post("/predict")
def predict(request: TicketRequest):

    ticket_text = request.ticket

    features = featurizer.transform_one(ticket_text)

    ids, offsets = collate([features])

    with torch.no_grad():
        logits = model(ids, offsets)
        probabilities = torch.softmax(logits, dim=1)

    predicted_id = probabilities.argmax(dim=1).item()
    confidence = probabilities[0, predicted_id].item()

    return {
        "ticket": ticket_text,
        "predicted_queue": labels[predicted_id],
        "confidence": round(confidence * 100, 2)
    }
