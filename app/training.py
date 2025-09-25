"""Model training utilities for the Farming AI project."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

CLASSIFIER_FEATURES = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall",
]


def _resolve_paths(data_dir: Optional[Path]) -> Tuple[Path, Path, Path]:
    base_dir = Path(data_dir) if data_dir is not None else Path(__file__).resolve().parents[1]
    rec_path = base_dir / "Crop_recommendation.csv"
    prod_path = base_dir / "crop_production.csv"
    if not rec_path.exists():
        raise FileNotFoundError(f"Crop recommendation data not found at {rec_path.resolve()}")
    if not prod_path.exists():
        raise FileNotFoundError(f"Crop production data not found at {prod_path.resolve()}")
    return base_dir, rec_path, prod_path


def _train_crop_classifier(
    recommendations: pd.DataFrame,
    classifier_params: Optional[Dict[str, object]] = None,
) -> RandomForestClassifier:
    params = {"n_estimators": 200, "random_state": 42}
    if classifier_params:
        params.update(classifier_params)

    features = recommendations.dropna(subset=CLASSIFIER_FEATURES + ["label"])
    X = features[CLASSIFIER_FEATURES]
    y = features["label"].astype(str)

    model = RandomForestClassifier(**params)
    model.fit(X, y)
    return model


def _prepare_yield_training_frame(recommendations: pd.DataFrame, production: pd.DataFrame) -> pd.DataFrame:
    rec_clean = recommendations.dropna(subset=CLASSIFIER_FEATURES + ["label"])
    rec_clean = rec_clean.assign(label=rec_clean["label"].str.strip().str.lower())

    prod_clean = (
        production.dropna(subset=["State_Name", "Crop", "Area", "Production"])  # type: ignore[arg-type]
        .rename(columns={"Crop": "crop"})
    )
    prod_clean = prod_clean[prod_clean["Area"] > 0]
    prod_clean = prod_clean[prod_clean["Production"] > 0]
    prod_clean["crop"] = prod_clean["crop"].str.strip().str.lower()
    prod_clean["yield"] = prod_clean["Production"] / prod_clean["Area"]

    crop_yield = (
        prod_clean[["crop", "yield"]]
        .groupby("crop", as_index=False)
        .agg({"yield": "mean"})
    )

    feature_summary = (
        rec_clean.groupby("label", as_index=False)[CLASSIFIER_FEATURES].mean()
        .rename(columns={"label": "crop"})
    )

    merged = feature_summary.merge(crop_yield, on="crop", how="inner")
    merged = merged.dropna(subset=CLASSIFIER_FEATURES + ["yield"])
    merged["state_dummy"] = 1.0
    return merged


def _train_yield_regressor(
    training_frame: pd.DataFrame,
    regressor_params: Optional[Dict[str, object]] = None,
) -> RandomForestRegressor:
    params = {"n_estimators": 200, "random_state": 42}
    if regressor_params:
        params.update(regressor_params)

    feature_matrix = training_frame[CLASSIFIER_FEATURES + ["state_dummy"]]
    target = training_frame["yield"]

    model = RandomForestRegressor(**params)
    model.fit(feature_matrix, target)
    return model


def train_models(
    data_dir: Optional[Path] = None,
    classifier_params: Optional[Dict[str, object]] = None,
    regressor_params: Optional[Dict[str, object]] = None,
) -> Tuple[Path, Path]:
    """Train and persist the crop classification and yield regression models.

    Parameters
    ----------
    data_dir:
        Optional base directory containing the required CSV files. Defaults to the
        repository root (two levels above this module).
    classifier_params:
        Optional keyword arguments used to configure the :class:`RandomForestClassifier`.
    regressor_params:
        Optional keyword arguments used to configure the :class:`RandomForestRegressor`.

    Returns
    -------
    tuple[pathlib.Path, pathlib.Path]
        Paths to the serialized classifier and regressor model artifacts.
    """

    base_dir, rec_path, prod_path = _resolve_paths(data_dir)

    rec_df = pd.read_csv(rec_path)
    prod_df = pd.read_csv(prod_path)

    crop_classifier = _train_crop_classifier(rec_df, classifier_params)
    classifier_path = base_dir / "crop_model.joblib"
    joblib.dump(crop_classifier, classifier_path)

    yield_training_frame = _prepare_yield_training_frame(rec_df, prod_df)
    if yield_training_frame.empty:
        raise ValueError("Yield training frame is empty; verify the input data sources.")

    yield_regressor = _train_yield_regressor(yield_training_frame, regressor_params)
    regressor_path = base_dir / "yield_model.joblib"
    joblib.dump(yield_regressor, regressor_path)

    return classifier_path, regressor_path
