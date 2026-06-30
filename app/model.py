import joblib
import pandas as pd

MODEL_VERSION = "1.0.0"
pipeline = None

def load_model():
    global pipeline
    pipeline = joblib.load("models/pipeline.pkl")
    print(f"Model loaded successfully — version {MODEL_VERSION}", flush=True)

def predict(features: dict) -> dict:
    df = pd.DataFrame([features])
    prob = float(pipeline.predict_proba(df)[0, 1])
    label = "serious_or_fatal" if prob >= 0.5 else "minor_or_non_injury"
    return {
        "prediction": label,
        "probability": round(prob, 4),
        "model_version": MODEL_VERSION
    }