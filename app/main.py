"""Farming AI FastAPI application entry point."""
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.training import train_models

CROP_MODEL_PATH = Path("crop_model.joblib")
YIELD_MODEL_PATH = Path("yield_model.joblib")

try:
    crop_model = joblib.load("crop_model.joblib")
except FileNotFoundError:
    crop_model = None

try:
    yield_model = joblib.load("yield_model.joblib")
except FileNotFoundError:
    yield_model = None

DRY_STATES = {
    "rajasthan",
    "gujarat",
    "maharashtra",
    "telangana",
    "karnataka",
}

TYPICAL_YIELD_BY_CROP = {
    "rice": 3.5,
    "wheat": 3.2,
    "maize": 3.0,
    "sugarcane": 80.0,
    "cotton": 1.8,
    "soybean": 1.4,
    "groundnut": 1.5,
    "mustard": 1.2,
    "potato": 25.0,
}


class CropFeatures(BaseModel):
    """Incoming request payload describing field conditions."""

    temperature: float = Field(..., description="Ambient temperature in °C")
    humidity: float = Field(..., description="Relative humidity percentage")
    soil_moisture: float = Field(..., description="Soil moisture percentage")
    soil_type: str = Field(..., description="Categorical soil type identifier")


class FarmInput(BaseModel):
    """Comprehensive farm description payload for AI-driven analytics."""

    farm_size: Optional[float] = Field(
        default=None, description="Total farm area in acres or hectares"
    )
    location_state: Optional[str] = Field(default=None, description="State name")
    location_district: Optional[str] = Field(
        default=None, description="District or county of the farm"
    )
    crop_type: str = Field(..., description="Primary crop being cultivated")
    crop_variety: Optional[str] = Field(
        default=None, description="Specific variety or cultivar"
    )
    planting_date: Optional[str] = Field(
        default=None, description="Planting date in ISO 8601 format"
    )
    growth_stage: Optional[str] = Field(
        default=None, description="Current growth stage of the crop"
    )
    soil_type: Optional[str] = Field(default=None, description="Soil classification")
    soil_pH: float = Field(..., description="Measured soil pH value")
    soil_organic_carbon: Optional[float] = Field(
        default=None, description="Organic carbon content in percentage"
    )
    nitrogen_level: float = Field(..., description="Available nitrogen level")
    phosphorus_level: float = Field(..., description="Available phosphorus level")
    potassium_level: float = Field(..., description="Available potassium level")
    micronutrients: Optional[Dict[str, float]] = Field(
        default=None,
        description="Micronutrient concentrations keyed by nutrient name",
    )
    soil_moisture: Optional[float] = Field(
        default=None, description="Soil moisture percentage"
    )
    average_temperature: float = Field(
        ..., description="Average ambient temperature in °C"
    )
    rainfall_amount: float = Field(
        ..., description="Total rainfall amount for the relevant period"
    )
    humidity: float = Field(..., description="Average relative humidity percentage")
    sunlight_hours: Optional[float] = Field(
        default=None, description="Average daily sunlight hours"
    )
    wind_speed: Optional[float] = Field(
        default=None, description="Average wind speed in km/h"
    )
    season: Optional[str] = Field(default=None, description="Season of cultivation")
    water_source: Optional[str] = Field(
        default=None, description="Primary source of irrigation water"
    )
    irrigation_method: Optional[str] = Field(
        default=None, description="Technique used for irrigation"
    )
    water_quantity: Optional[float] = Field(
        default=None, description="Volume of water applied per irrigation"
    )
    watering_frequency: Optional[str] = Field(
        default=None, description="Frequency of irrigation schedule"
    )
    watering_duration: Optional[float] = Field(
        default=None, description="Duration of each irrigation event"
    )
    fertilizers_used: Optional[List[str]] = Field(
        default=None, description="List of fertilizers applied"
    )
    pesticides_used: Optional[List[str]] = Field(
        default=None, description="List of pesticides applied"
    )
    observed_pests: Optional[str] = Field(
        default=None, description="Observed pest infestations"
    )
    disease_symptoms: Optional[str] = Field(
        default=None, description="Visible plant disease symptoms"
    )
    previous_crop: Optional[str] = Field(
        default=None, description="Crop grown in the previous season"
    )
    tillage_practice: Optional[str] = Field(
        default=None, description="Type of tillage practice employed"
    )
    intercropping: Optional[bool] = Field(
        default=None, description="Indicates whether intercropping is practiced"
    )
    weeding_method: Optional[str] = Field(
        default=None, description="Method used for weed management"
    )
    harvesting_method: Optional[str] = Field(
        default=None, description="Technique employed for harvesting"
    )
    sustainable_practices: Optional[List[str]] = Field(
        default=None, description="Sustainable or regenerative practices applied"
    )
    farmer_experience_years: Optional[int] = Field(
        default=None, description="Years of farming experience"
    )
    equipment_used: Optional[List[str]] = Field(
        default=None, description="Agricultural equipment utilized"
    )


def prepare_features(payload: CropFeatures) -> pd.DataFrame:
    """Convert the request payload into a model-ready DataFrame."""

    data = {
        "temperature": [payload.temperature],
        "humidity": [payload.humidity],
        "soil_moisture": [payload.soil_moisture],
        "soil_type": [payload.soil_type],
    }
    features = pd.DataFrame(data)
    numeric_cols = ["temperature", "humidity", "soil_moisture"]
    features[numeric_cols] = features[numeric_cols].astype(np.float32)
    return features


def _build_crop_classifier_features(input_data: FarmInput) -> pd.DataFrame:
    data = {
        "N": [input_data.nitrogen_level],
        "P": [input_data.phosphorus_level],
        "K": [input_data.potassium_level],
        "temperature": [input_data.average_temperature],
        "humidity": [input_data.humidity],
        "ph": [input_data.soil_pH],
        "rainfall": [input_data.rainfall_amount],
    }
    return pd.DataFrame(data)


def _build_yield_features(input_data: FarmInput) -> pd.DataFrame:
    features = _build_crop_classifier_features(input_data)
    features["state_dummy"] = 1.0
    return features


def generate_advice(
    input_data: FarmInput,
    predicted_crop: Optional[str] = None,
    predicted_yield: Optional[float] = None,
) -> str:
    """Generate agronomic guidance by combining rule-based checks with model insights."""

    messages: List[str] = []

    disease_symptoms = (input_data.disease_symptoms or "").lower()
    pests = (input_data.observed_pests or "").lower()
    humidity = input_data.humidity
    temperature = input_data.average_temperature
    rainfall = input_data.rainfall_amount
    crop_lower = input_data.crop_type.lower()

    disease_rules = [
        (
            crop_lower == "wheat" and "brown" in disease_symptoms and humidity > 70,
            "Likely Leaf Rust - apply fungicide.",
        ),
        (
            crop_lower == "wheat" and "black" in disease_symptoms and humidity > 75,
            "Possible Karnal Bunt - use resistant varieties and seed treatment.",
        ),
        (
            crop_lower == "rice"
            and "spot" in disease_symptoms
            and temperature > 24
            and humidity > 75,
            "Likely Rice Blast - apply triazole fungicide and manage canopy humidity.",
        ),
        (
            crop_lower == "rice" and "yellow" in disease_symptoms and rainfall > 180,
            "Signs of Bacterial Leaf Blight - improve drainage and apply copper bactericide.",
        ),
        (
            crop_lower == "maize"
            and ("blotch" in disease_symptoms or "lesion" in disease_symptoms)
            and humidity > 70,
            "Maize Turcicum Blight risk - rotate crops and spray azoxystrobin.",
        ),
        (
            crop_lower == "sugarcane" and "reddish" in disease_symptoms,
            "Sugarcane Red Rot suspected - rogue affected clumps and treat setts.",
        ),
        (
            crop_lower == "cotton" and "boll" in pests,
            "Cotton Bollworm pressure - deploy pheromone traps and targeted insecticide.",
        ),
        (
            crop_lower == "potato" and "late" in disease_symptoms,
            "Potato Late Blight alert - apply protective fungicide immediately.",
        ),
        (
            crop_lower == "soybean" and "mosaic" in disease_symptoms,
            "Soybean Mosaic Virus hint - manage vectors and remove infected plants.",
        ),
    ]

    for condition, recommendation in disease_rules:
        if condition:
            messages.append(recommendation)

    practices = [p.lower() for p in input_data.sustainable_practices or []]
    if "solar_generation" in practices:
        messages.append("Good: Sustainable energy use.")

    if (
        input_data.water_quantity is not None
        and input_data.location_state
        and input_data.water_quantity < 500
        and input_data.location_state.lower() in DRY_STATES
    ):
        messages.append("Bad: Low water - increase by 20%.")

    if predicted_crop is None and crop_model is not None:
        classifier_features = _build_crop_classifier_features(input_data)
        try:
            predicted_crop = str(crop_model.predict(classifier_features)[0])
        except Exception:  # pragma: no cover - defensive fallback if model misaligned
            predicted_crop = None

    if predicted_crop and predicted_crop.lower() != crop_lower:
        messages.append(f"Switch to {predicted_crop}.")

    if predicted_yield is None and yield_model is not None:
        yield_features = _build_yield_features(input_data)
        try:
            predicted_yield = float(yield_model.predict(yield_features)[0])
        except Exception:  # pragma: no cover - guard against mismatched model schema
            pass

    if predicted_yield is not None:
        reference_yield = TYPICAL_YIELD_BY_CROP.get(crop_lower, predicted_yield)
        if predicted_yield < reference_yield:
            deficit_pct = ((reference_yield - predicted_yield) / reference_yield) * 100
            messages.append(
                (
                    f"Projected yield {predicted_yield:.2f} t/ha is {deficit_pct:.0f}% below typical. "
                    "Increase balanced NPK nutrition and add an extra irrigation cycle."
                )
            )

    if not messages:
        messages.append("No critical issues detected. Continue monitoring crop health.")

    return " ".join(messages)


app = FastAPI(
    title="Farming AI",
    description="API endpoints for intelligent farming recommendations.",
    version="0.1.0",
)


@app.get("/", summary="Service health check")
async def root() -> dict[str, str]:
    """Simple heartbeat endpoint enforcing readiness."""

    return {"message": "Farming AI Ready"}


@app.post("/predict", summary="Generate crop recommendation")
async def predict(features: CropFeatures) -> dict[str, object]:
    """Placeholder prediction endpoint demonstrating library usage."""

    if crop_model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Model unavailable. Upload a trained artifact to "
                f"{CROP_MODEL_PATH.resolve()} and restart the service."
            ),
        )

    prepared = prepare_features(features)
    prediction = crop_model.predict(prepared)[0]

    # scikit-learn returns numpy arrays; convert to native Python types for JSON.
    return {
        "prediction": prediction.item() if hasattr(prediction, "item") else prediction,
    }


@app.post("/analyze", summary="Comprehensive farm analysis")
async def analyze(input_data: FarmInput) -> dict[str, str]:
    """Combine model predictions with expert rules to deliver actionable guidance."""

    if crop_model is None or yield_model is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Required models unavailable. Ensure both crop_model.joblib and "
                "yield_model.joblib are present and restart the service."
            ),
        )

    classifier_frame = _build_crop_classifier_features(input_data)
    classifier_vector = classifier_frame.iloc[0].tolist()

    predicted_crop_label = "Unknown"
    try:
        predicted_crop_label = str(crop_model.predict([classifier_vector])[0])
    except Exception:  # pragma: no cover - defensive against model inference issues
        predicted_crop_label = "Unknown"

    yield_frame = _build_yield_features(input_data)
    yield_vector = yield_frame.iloc[0].tolist()

    predicted_yield_value: Optional[float] = None
    predicted_yield_label = "Unknown"
    try:
        predicted_yield_value = float(yield_model.predict([yield_vector])[0])
        predicted_yield_label = f"{predicted_yield_value:.2f}"
    except Exception:  # pragma: no cover - defensive against model inference issues
        predicted_yield_label = "Unknown"

    guidance = generate_advice(
        input_data,
        None if predicted_crop_label == "Unknown" else predicted_crop_label,
        predicted_yield_value,
    )

    return {"guidance": guidance}


if __name__ == "__main__":
    train_models()  # Comment out after first run.
    # Optional: run the API locally once models are prepared.
    # import uvicorn
    # uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
