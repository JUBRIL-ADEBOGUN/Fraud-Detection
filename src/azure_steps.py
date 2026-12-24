"""Azure ML command steps for dataset validation and candidate registration."""

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import pandera.pandas as pa

from src.train import train_and_log

TRANSACTION_SCHEMA = pa.DataFrameSchema(
    {
        "TransactionId": pa.Column(str, nullable=False, unique=True),
        "BatchId": pa.Column(str, nullable=False),
        "AccountId": pa.Column(str, nullable=False),
        "SubscriptionId": pa.Column(str, nullable=False),
        "CustomerId": pa.Column(str, nullable=False),
        "CurrencyCode": pa.Column(str, nullable=False),
        "CountryCode": pa.Column(int, nullable=False),
        "ProviderId": pa.Column(str, nullable=False),
        "ProductId": pa.Column(str, nullable=False),
        "ProductCategory": pa.Column(str, nullable=False),
        "ChannelId": pa.Column(str, nullable=False),
        "Amount": pa.Column(float, nullable=False),
        "Value": pa.Column(float, checks=pa.Check.ge(0), nullable=False),
        "TransactionStartTime": pa.Column(str, nullable=False),
        "PricingStrategy": pa.Column(int, nullable=False),
        "FraudResult": pa.Column(int, checks=pa.Check.isin([0, 1]), nullable=False),
    },
    strict=True,
    coerce=True,
)


def validate_data(data_path: str | Path, output_path: str | Path, report_path: str | Path) -> None:
    """Validate a versioned source CSV and preserve an immutable job input copy."""
    data = pd.read_csv(data_path, dtype={"TransactionId": str})
    TRANSACTION_SCHEMA.validate(data, lazy=True)
    timestamps = pd.to_datetime(data["TransactionStartTime"], utc=True, errors="coerce")
    if timestamps.isna().any():
        raise ValueError("TransactionStartTime contains missing or invalid values")
    validated = Path(output_path)
    report = Path(report_path)
    validated.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(data_path, validated)
    report.write_text(
        json.dumps(
            {
                "rows": len(data),
                "fraud_rows": int(data["FraudResult"].sum()),
                "fraud_rate": float(data["FraudResult"].mean()),
                "first_event_utc": timestamps.min().isoformat(),
                "last_event_utc": timestamps.max().isoformat(),
                "value_exceeds_amount_abs_rows": int(
                    (data["Value"] > data["Amount"].abs()).sum()
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def train_candidate(
    data_path: str | Path,
    params_path: str | Path,
    model_output: str | Path,
    metrics_output: str | Path,
    reports_output: str | Path,
    seed: int,
    trials: int = 20,
) -> None:
    """Run reproducible time-aware training and export model and evaluation outputs."""
    train_and_log(
        data_path=data_path,
        params_path=params_path,
        artifacts_dir=reports_output,
        model_output_dir=model_output,
        metrics_output_path=metrics_output,
        register_model=False,
        seed=seed,
        n_trials=trials,
    )


def register_candidate(
    model_path: str | Path,
    metrics_path: str | Path,
    output_path: str | Path,
    minimum_weighted_f1: float,
    model_name: str,
) -> dict[str, Any]:
    """Register a model only after the configured holdout gate; never deploy or promote."""
    if not math.isfinite(minimum_weighted_f1) or not 0 <= minimum_weighted_f1 <= 1:
        raise ValueError("minimum_weighted_f1 must be a finite value between 0 and 1")
    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    holdout_score = float(metrics["holdout_weighted_f1"])
    if not math.isfinite(holdout_score) or not 0 <= holdout_score <= 1:
        raise ValueError(f"Invalid holdout weighted-F1 metric: {holdout_score}")
    if holdout_score < minimum_weighted_f1:
        raise ValueError(
            f"Holdout weighted F1 {holdout_score:.6f} is below required gate "
            f"{minimum_weighted_f1:.6f}; candidate was not registered"
        )

    artifact = Path(model_path)
    required = ("MLmodel", "model_config.json")
    missing = [filename for filename in required if not (artifact / filename).is_file()]
    if missing:
        raise ValueError(f"MLflow model is missing required artifacts: {missing}")

    config = json.loads((artifact / "model_config.json").read_text(encoding="utf-8"))
    try:
        from azure.ai.ml import MLClient
        from azure.ai.ml.constants import AssetTypes
        from azure.ai.ml.entities import Model
        from azure.identity import DefaultAzureCredential
    except ImportError as exc:
        raise RuntimeError(
            "Install Azure ML dependencies from azure_ml/requirements.txt"
        ) from exc

    credential = DefaultAzureCredential(exclude_interactive_browser_credential=True)
    client = MLClient(
        credential=credential,
        subscription_id=_required_env("AZURE_SUBSCRIPTION_ID"),
        resource_group_name=_required_env("AZURE_RESOURCE_GROUP"),
        workspace_name=_required_env("AZURE_ML_WORKSPACE"),
    )
    model = client.models.create_or_update(
        Model(
            name=model_name,
            path=str(artifact.resolve()),
            type=AssetTypes.MLFLOW_MODEL,
            description=(
                f"Xente candidate with chronological holdout weighted F1 "
                f"{holdout_score:.6f}; manual production approval required."
            ),
            tags={
                "approval_status": "candidate",
                "holdout_weighted_f1": f"{holdout_score:.8f}",
                "holdout_fraud_precision": f"{float(metrics['holdout_fraud_precision']):.8f}",
                "holdout_fraud_recall": f"{float(metrics['holdout_fraud_recall']):.8f}",
                "holdout_average_precision": (
                    f"{float(metrics['holdout_fraud_average_precision']):.8f}"
                ),
                "decision_threshold": f"{float(config['decision_threshold']):.8f}",
                "mlflow_run_id": str(metrics["mlflow_run_id"]),
                "data_sha256": str(metrics["data_sha256"]),
            },
        )
    )
    result = {
        "name": model.name,
        "version": model.version,
        "id": model.id,
        "approval_status": "candidate",
        "holdout_weighted_f1": holdout_score,
    }
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _required_env(name: str) -> str:
    import os

    value = os.getenv(name)
    if not value:
        raise ValueError(f"Required Azure workspace setting is missing: {name}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="step", required=True)

    validate = commands.add_parser("validate")
    validate.add_argument("--data", required=True)
    validate.add_argument("--output", required=True)
    validate.add_argument("--report", required=True)

    train = commands.add_parser("train")
    train.add_argument("--data", required=True)
    train.add_argument("--params", required=True)
    train.add_argument("--model-output", required=True)
    train.add_argument("--metrics-output", required=True)
    train.add_argument("--reports-output", required=True)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--trials", type=int, default=20)

    register = commands.add_parser("register-candidate")
    register.add_argument("--model", required=True)
    register.add_argument("--metrics", required=True)
    register.add_argument("--output", required=True)
    register.add_argument("--minimum-weighted-f1", type=float, required=True)
    register.add_argument("--model-name", required=True)

    args = parser.parse_args()
    if args.step == "validate":
        validate_data(args.data, args.output, args.report)
    elif args.step == "train":
        train_candidate(
            args.data,
            args.params,
            args.model_output,
            args.metrics_output,
            args.reports_output,
            args.seed,
            args.trials,
        )
    else:
        result = register_candidate(
            args.model,
            args.metrics,
            args.output,
            args.minimum_weighted_f1,
            args.model_name,
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
