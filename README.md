# Xente Fraud Detection

Time-aware fraud classification for the Xente mobile-money transaction dataset. This repository provides validated training data ingestion, chronological model evaluation, MLflow experiment tracking, an inference API, and an Azure Machine Learning candidate-training pipeline.

## What this project does

- Validates the expected transaction schema with Pandera before Azure ML training.
- Splits by unique transaction timestamps into chronological train, validation, and holdout windows.
- Builds customer and provider history features from strictly earlier transactions; same-timestamp transactions do not leak information to one another.
- Tunes XGBoost parameters and a decision threshold on the validation window with Optuna, then refits on train plus validation and evaluates once on the final holdout.
- Tracks parameters, metrics, data hash, model signature, tuning trials, and evaluation plots in MLflow.
- Registers a passing Azure ML model as a **candidate** only. Production promotion and deployment require separate review and are not automated.

The reported competition metric is weighted F1. Fraud precision, fraud recall, and average precision are also recorded because weighted F1 can obscure minority-class performance.

## Repository layout

```text
src/
  features.py          Event-time preprocessing and chronological splits
  train.py             Optuna/XGBoost training and MLflow logging
  serve.py             FastAPI model-serving endpoints
  azure_steps.py       Data validation and candidate registration
  azure_pipeline.py    Azure ML data-asset and pipeline commands
azure_ml/
  Dockerfile           Azure ML training environment
  requirements.txt     Azure ML SDK dependencies
tests/                 Focused preprocessing, API, and pipeline tests
```

## Local training

Use Python 3.11 and keep the dataset out of Git:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Place the source CSV at `data/raw/train.csv`, then run:

```powershell
python src/train.py --trials 20
```

Training writes an MLflow run to the local `mlflow.db` tracking store by default, creates evaluation plots under `reports/`, and emits the holdout metrics as JSON. The `--trials` option controls the number of Optuna trials; use a fixed seed (`--seed`) for repeatable sampling.

To run tests and lint:

```powershell
python -m pytest
python -m pip install ruff
python -m ruff check src tests
```

## Azure ML candidate workflow

Create an Azure ML workspace and compute cluster, configure a credential supported by `DefaultAzureCredential`, and set:

```powershell
$env:AZURE_SUBSCRIPTION_ID = "<subscription-id>"
$env:AZURE_RESOURCE_GROUP = "<resource-group>"
$env:AZURE_ML_WORKSPACE = "<workspace-name>"
```

Register a local, validated CSV as an immutable versioned Azure ML data asset:

```powershell
python src/azure_pipeline.py register-data --data data/raw/train.csv --name xente-transactions --version 1
```

Submit training against that asset:

```powershell
python src/azure_pipeline.py submit `
  --data azureml:xente-transactions:1 `
  --compute <existing-compute-name> `
  --minimum-weighted-f1 <reviewed-baseline> `
  --trials 20
```

The Azure ML pipeline validates the input, trains and evaluates the candidate, then registers it only if the final chronological holdout weighted F1 passes the configured gate. Registration is candidate-only; this code does not deploy or promote a model.

The GitHub Actions workflow runs tests and lint for pull requests and pushes. Azure submission is manual (`workflow_dispatch`) and uses GitHub OIDC. Configure the Azure federated credential and repository settings for `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, and the `AZURE_SUBSCRIPTION_ID`, `AZURE_RESOURCE_GROUP`, `AZURE_ML_WORKSPACE`, and `AZURE_ML_COMPUTE` variables. The dataset must already exist as an Azure ML data asset.

## Serving

The API requires an explicit MLflow model URI. For example, point `MLFLOW_MODEL_URI` at a run artifact or registered model and configure `MLFLOW_TRACKING_URI` for the tracking store:

```powershell
$env:MLFLOW_TRACKING_URI = "<tracking-uri>"
$env:MLFLOW_MODEL_URI = "<model-uri>"
uvicorn src.serve:app --host 0.0.0.0 --port 8000
```

- `GET /health/live` reports process liveness.
- `GET /health/ready` returns success only after a model is loaded.
- `POST /predict` validates transaction input and returns the model probability and saved decision threshold.

The fitted preprocessor retains the training history as its scoring baseline. A continuously updated online feature store, streaming history refresh, deployment automation, drift monitoring, and human production approval workflow are not implemented here; do not treat the batch history baseline as a real-time feature store.

## Data and performance claims

Do not commit the competition dataset, credentials, MLflow databases, or generated local artifacts. Evaluation numbers should come from a recorded run and its exact data hash/split; there are no hard-coded performance claims because scores depend on the dataset version and tuning configuration.
