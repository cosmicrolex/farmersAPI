# Farming AI API

A lightweight FastAPI application scaffold for serving farming-focused machine learning models. It demonstrates data validation with Pydantic, feature preparation with pandas/numpy, and integrates with scikit-learn pipelines serialized via joblib.

## Quickstart

1. Activate the provided virtual environment:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

2. Install the project dependencies (already handled if you ran setup once):

   ```powershell
   pip install -r requirements.txt
   ```

3. Launch the API server:

   ```powershell
   uvicorn app.main:app --reload
   ```

4. Test the heartbeat endpoint:

   ```powershell
   Invoke-WebRequest http://127.0.0.1:8000/ | Select-Object -ExpandProperty Content
   ```

## Model artifact

Place a serialized scikit-learn model at `models/farming_model.joblib` to enable the `/predict` endpoint. The helper utilities in `app/main.py` handle loading the model and preparing features for inference.

## Testing

Run the unit tests with:

```powershell
pytest
```

## Model training

Generate the crop recommendation and yield models (artifacts are stored in the project root):

```powershell
python -c "from app.training import train_models; train_models()"
```
