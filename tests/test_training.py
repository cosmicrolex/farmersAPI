import joblib
import pandas as pd

from app.training import train_models


def test_train_models_creates_artifacts(tmp_path) -> None:
    crop_recommendation = pd.DataFrame(
        [
            {
                "N": 50,
                "P": 40,
                "K": 35,
                "temperature": 25.0,
                "humidity": 70.0,
                "ph": 6.5,
                "rainfall": 200.0,
                "label": "Rice",
            },
            {
                "N": 60,
                "P": 45,
                "K": 30,
                "temperature": 24.0,
                "humidity": 68.0,
                "ph": 6.3,
                "rainfall": 210.0,
                "label": "Rice",
            },
            {
                "N": 55,
                "P": 42,
                "K": 33,
                "temperature": 27.0,
                "humidity": 65.0,
                "ph": 6.8,
                "rainfall": 180.0,
                "label": "Wheat",
            },
            {
                "N": 58,
                "P": 43,
                "K": 34,
                "temperature": 28.0,
                "humidity": 66.0,
                "ph": 6.7,
                "rainfall": 175.0,
                "label": "Wheat",
            },
        ]
    )
    crop_production = pd.DataFrame(
        [
            {
                "State_Name": "Punjab",
                "District_Name": "Ludhiana",
                "Crop_Year": 2020,
                "Season": "Rabi",
                "Crop": "Rice",
                "Area": 100.0,
                "Production": 320.0,
            },
            {
                "State_Name": "Punjab",
                "District_Name": "Amritsar",
                "Crop_Year": 2020,
                "Season": "Rabi",
                "Crop": "Rice",
                "Area": 110.0,
                "Production": 350.0,
            },
            {
                "State_Name": "Haryana",
                "District_Name": "Karnal",
                "Crop_Year": 2020,
                "Season": "Rabi",
                "Crop": "Wheat",
                "Area": 90.0,
                "Production": 270.0,
            },
            {
                "State_Name": "Haryana",
                "District_Name": "Panipat",
                "Crop_Year": 2020,
                "Season": "Rabi",
                "Crop": "Wheat",
                "Area": 95.0,
                "Production": 280.0,
            },
        ]
    )

    rec_path = tmp_path / "Crop_recommendation.csv"
    prod_path = tmp_path / "crop_production.csv"
    crop_recommendation.to_csv(rec_path, index=False)
    crop_production.to_csv(prod_path, index=False)

    classifier_path, regressor_path = train_models(
        data_dir=tmp_path,
        classifier_params={"n_estimators": 10, "random_state": 0},
        regressor_params={"n_estimators": 10, "random_state": 0},
    )

    assert classifier_path.exists()
    assert regressor_path.exists()

    clf = joblib.load(classifier_path)
    reg = joblib.load(regressor_path)

    assert clf.n_estimators == 10
    assert reg.n_estimators == 10
