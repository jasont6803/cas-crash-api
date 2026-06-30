from fastapi import FastAPI
from contextlib import asynccontextmanager
from app.schemas import CrashFeatures, PredictionResponse
from app.model import load_model, predict, MODEL_VERSION

@asynccontextmanager
async def lifespan(app):
    load_model()
    yield

app = FastAPI(
    title="NZ Crash Severity API",
    description="Predicts whether a NZ road crash will result in serious or fatal injury.",
    version=MODEL_VERSION,
    lifespan=lifespan
)

@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}

@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(features: CrashFeatures):
    return predict(features.model_dump())

@app.get("/metrics")
def metrics():
    return {
        "model_version": MODEL_VERSION,
        "auc_roc": 0.734,
        "training_data": "NZTA CAS crashes 2000-present",
        "features": 8,
        "training_rows": 730771
    }