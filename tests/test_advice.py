from fastapi.testclient import TestClient

from app import main


class DummyClassifier:
    def __init__(self, prediction):
        self._prediction = prediction

    def predict(self, features):  # pragma: no cover - simple dummy
        return [self._prediction]


class DummyRegressor:
    def __init__(self, value):
        self._value = value

    def predict(self, features):  # pragma: no cover - simple dummy
        return [self._value]


class FailingModel:
    def predict(self, features):  # pragma: no cover - simple dummy
        raise ValueError("Model failure")


def test_generate_advice_compiles_multiple_recommendations(monkeypatch):
    monkeypatch.setattr(main, "crop_model", DummyClassifier("Rice"))
    monkeypatch.setattr(main, "yield_model", DummyRegressor(2.0))

    payload = main.FarmInput(
        crop_type="Wheat",
        nitrogen_level=45.0,
        phosphorus_level=20.0,
        potassium_level=35.0,
        average_temperature=25.0,
        humidity=75.0,
        soil_pH=6.5,
        rainfall_amount=220.0,
        disease_symptoms="brown pustules on leaves",
        sustainable_practices=["solar_generation"],
        water_quantity=400.0,
        location_state="Rajasthan",
    )

    advice = main.generate_advice(payload)

    assert "Likely Leaf Rust" in advice
    assert "Good: Sustainable energy use." in advice
    assert "Bad: Low water" in advice
    assert "Switch to Rice." in advice
    assert "Projected yield" in advice


def test_generate_advice_defaults_when_no_signals(monkeypatch):
    monkeypatch.setattr(main, "crop_model", None)
    monkeypatch.setattr(main, "yield_model", None)

    payload = main.FarmInput(
        crop_type="Rice",
        nitrogen_level=50.0,
        phosphorus_level=40.0,
        potassium_level=30.0,
        average_temperature=26.0,
        humidity=65.0,
        soil_pH=6.8,
        rainfall_amount=180.0,
    )

    advice = main.generate_advice(payload)

    assert advice == "No critical issues detected. Continue monitoring crop health."


def test_analyze_endpoint_returns_guidance(monkeypatch):
    monkeypatch.setattr(main, "crop_model", DummyClassifier("Rice"))
    monkeypatch.setattr(main, "yield_model", DummyRegressor(2.0))

    client = TestClient(main.app)

    response = client.post(
        "/analyze",
        json={
            "crop_type": "Wheat",
            "nitrogen_level": 50.0,
            "phosphorus_level": 40.0,
            "potassium_level": 30.0,
            "average_temperature": 26.0,
            "humidity": 78.0,
            "soil_pH": 6.6,
            "rainfall_amount": 200.0,
            "disease_symptoms": "brown lesions",
            "sustainable_practices": ["solar_generation"],
            "water_quantity": 400.0,
            "location_state": "Rajasthan",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert "guidance" in body
    assert "Likely Leaf Rust" in body["guidance"]
    assert "Switch to Rice." in body["guidance"]


def test_analyze_endpoint_handles_prediction_failures(monkeypatch):
    monkeypatch.setattr(main, "crop_model", FailingModel())
    monkeypatch.setattr(main, "yield_model", FailingModel())

    client = TestClient(main.app)

    response = client.post(
        "/analyze",
        json={
            "crop_type": "Rice",
            "nitrogen_level": 50.0,
            "phosphorus_level": 40.0,
            "potassium_level": 30.0,
            "average_temperature": 26.0,
            "humidity": 65.0,
            "soil_pH": 6.8,
            "rainfall_amount": 180.0,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["guidance"] == "No critical issues detected. Continue monitoring crop health."
