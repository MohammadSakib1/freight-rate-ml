"""FastAPI service for the freight-rate model."""
import datetime
import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from train_predict import add_features, predict

ROOT = Path(__file__).resolve().parent.parent
model = joblib.load(ROOT / "artifacts" / "model.joblib")
cities = json.loads((ROOT / "artifacts" / "cities.json").read_text())

app = FastAPI(title="Freight Rate API", version="1.0")


class Load(BaseModel):
    pickup: str
    delivery: str
    distance: float = Field(gt=0, description="road miles")
    weight: float = Field(gt=0, description="pounds")
    equipment: Literal["Dry Van", "Flatbed", "Reefer"]
    date: datetime.date


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_rate(load: Load):
    for name in (load.pickup, load.delivery):
        if name not in cities:
            raise HTTPException(status_code=422, detail=f"Unknown city: {name}")
    p, d = cities[load.pickup], cities[load.delivery]
    row = pd.DataFrame([{
        "pickup_lat": p["lat"], "pickup_lon": p["lon"],
        "delivery_lat": d["lat"], "delivery_lon": d["lon"],
        "distance": load.distance, "weight": load.weight,
        "equipment": load.equipment, "date": load.date,
    }])
    rate = float(predict(model, add_features(row))[0])
    return {"predicted_rate": round(rate, 2),
            "rate_per_mile": round(rate / load.distance, 2)}