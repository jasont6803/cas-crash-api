from pydantic import BaseModel, Field
from typing import Literal

class CrashFeatures(BaseModel):
    speedLimit: int = Field(..., ge=0, le=110, description="Speed limit in km/h")
    worstWeather: Literal["Fine", "Light rain", "Mist or Fog", "Heavy rain",
                          "Strong wind", "Hail or Sleet", "Frost", "Snow"]
    trafficControl: Literal["Nil", "Unknown", "Give way", "Traffic Signals", "Stop"]
    roadSurface: Literal["Sealed", "Unsealed", "End of seal", "Null"]
    light: Literal["Bright sun", "Overcast", "Twilight", "Dark", "Unknown"]
    truck: int = Field(0, ge=0, description="Number of trucks involved")
    motorcycle: int = Field(0, ge=0, description="Number of motorcycles involved")
    pedestrian: int = Field(0, ge=0, description="Number of pedestrians involved")

class PredictionResponse(BaseModel):
    prediction: Literal["serious_or_fatal", "minor_or_non_injury"]
    probability: float
    model_version: str