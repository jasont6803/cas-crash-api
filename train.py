import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

print("Loading data...")
df = pd.read_csv("data/cas_crashes.csv")

# sample 200k rows for Railway memory constraints
df = df.sample(n=200000, random_state=42)
print(f"Sampled {len(df)} rows")

# binary target
df["is_serious"] = df["crashSeverity"].isin(
    ["Fatal Crash", "Serious Crash"]
).astype(int)

# fix count columns
df["pedestrian"] = df["pedestrian"].fillna(0)
df["truck"] = df["truck"].fillna(0)
df["motorcycle"] = df["motorcycle"].fillna(0)

# worst weather feature
weather_order = ["Fine", "Light rain", "Mist or Fog", "Heavy rain",
                 "Strong wind", "Hail or Sleet", "Frost", "Snow"]
weather_rank = {w: i for i, w in enumerate(weather_order)}

def worst_weather(row):
    rank_a = weather_rank.get(row["weatherA"], -1)
    rank_b = weather_rank.get(row["weatherB"], -1)
    best_rank = max(rank_a, rank_b)
    if best_rank == -1:
        return "Fine"
    return weather_order[best_rank]

df["worstWeather"] = df.apply(worst_weather, axis=1)

# features
NUM = ["speedLimit", "truck", "motorcycle", "pedestrian"]
CAT = ["worstWeather", "trafficControl", "roadSurface", "light"]

X = df[NUM + CAT]
y = df["is_serious"]

# pipeline
num_pre = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])
cat_pre = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=-1
    ))
])
preprocessor = ColumnTransformer([
    ("num", num_pre, NUM),
    ("cat", cat_pre, CAT)
])
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

print("Training pipeline...")
pipeline.fit(X, y)

os.makedirs("models", exist_ok=True)
joblib.dump(pipeline, "models/pipeline.pkl")
print("Pipeline saved to models/pipeline.pkl")
