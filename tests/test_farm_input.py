import pytest
from pydantic import ValidationError

from app.main import FarmInput


def test_farm_input_accepts_required_fields_only() -> None:
    payload = FarmInput(
        crop_type="Maize",
        nitrogen_level=45.5,
        phosphorus_level=20.0,
        potassium_level=35.0,
        average_temperature=27.5,
        humidity=68.0,
        soil_pH=6.8,
        rainfall_amount=120.0,
    )

    assert payload.crop_type == "Maize"
    assert payload.nitrogen_level == 45.5


def test_farm_input_missing_required_field_raises_validation_error() -> None:
    with pytest.raises(ValidationError):
        FarmInput(
            crop_type="Maize",
            phosphorus_level=20.0,
            potassium_level=35.0,
            average_temperature=27.5,
            humidity=68.0,
            soil_pH=6.8,
            rainfall_amount=120.0,
        )
