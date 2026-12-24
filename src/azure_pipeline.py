"""Azure ML v2 data registration and training-pipeline submission."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def _sdk() -> tuple[Any, ...]:
    try:
        from azure.ai.ml import Input, MLClient, Output, command, dsl
        from azure.ai.ml.constants import AssetTypes
        from azure.ai.ml.entities import (
            BuildContext,
            Data,
            Environment,
            ManagedIdentityConfiguration,
        )
        from azure.identity import DefaultAzureCredential
    except ImportError as exc:
        raise RuntimeError(
            "Install Azure ML packages with `python -m pip install -r azure_ml/requirements.txt`"
        ) from exc
    return (
        Input,
        MLClient,
        Output,
        command,
        dsl,
        AssetTypes,
        BuildContext,
        Data,
        Environment,
        ManagedIdentityConfiguration,
        DefaultAzureCredential,
    )


def _workspace_settings() -> dict[str, str]:
    variables = {
        "subscription_id": "AZURE_SUBSCRIPTION_ID",
        "resource_group": "AZURE_RESOURCE_GROUP",
        "workspace_name": "AZURE_ML_WORKSPACE",
    }
    missing = [env_name for env_name in variables.values() if not os.getenv(env_name)]
    if missing:
        raise ValueError(f"Set Azure ML workspace environment variables: {missing}")
    return {key: os.environ[env_name] for key, env_name in variables.items()}


def _make_client(ml_client_type: Any, credential_type: Any, settings: dict[str, str]) -> Any:
    return ml_client_type(
        credential=credential_type(exclude_interactive_browser_credential=True),
        subscription_id=settings["subscription_id"],
        resource_group_name=settings["resource_group"],
        workspace_name=settings["workspace_name"],
    )


def _environment_version(root: Path) -> str:
    digest = hashlib.sha256()
    files = [
        root / "requirements.txt",
        root / "azure_ml" / "requirements.txt",
        root / "azure_ml" / "Dockerfile",
    ]
    files.extend(sorted((root / "src").glob("*.py")))
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def register_data_asset(data_path: str | Path, name: str, version: str) -> dict[str, str]:
    """Validate and upload a local training CSV as a versioned Azure ML data asset."""
    from src.azure_steps import validate_data

    input_path = Path(data_path).resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Training CSV not found: {input_path}")
    with tempfile.TemporaryDirectory() as temporary_directory:
        temporary_path = Path(temporary_directory)
        validate_data(
            input_path,
            temporary_path / input_path.name,
            temporary_path / "validation.json",
        )

    *_, data_type, _environment, _managed_identity, credential_type = _sdk()
    settings = _workspace_settings()
    client = _make_client(_sdk()[1], credential_type, settings)
    asset = client.data.create_or_update(
        data_type(
            name=name,
            version=version,
            path=str(input_path),
            type="uri_file",
            description="Schema-validated, versioned Xente fraud training dataset.",
            tags={"validation": "pandera", "target": "FraudResult"},
        )
    )
    return {"name": asset.name, "version": asset.version, "id": asset.id}


def submit_pipeline(
    data_uri: str,
    compute: str,
    minimum_weighted_f1: float,
    seed: int = 42,
    trials: int = 20,
    model_name: str = "fraud-detection-model",
    experiment_name: str = "Xente_Fraud_Detection",
) -> dict[str, str]:
    """Submit validate -> chronological train/evaluate -> gated candidate registration."""
    if not data_uri.strip():
        raise ValueError("data_uri must reference a local CSV or registered Azure ML data asset")
    if not 0 <= minimum_weighted_f1 <= 1:
        raise ValueError("minimum_weighted_f1 must be between 0 and 1")
    if trials < 1:
        raise ValueError("trials must be at least one")

    (
        Input,
        MLClient,
        Output,
        command,
        dsl,
        AssetTypes,
        BuildContext,
        _Data,
        Environment,
        ManagedIdentityConfiguration,
        DefaultAzureCredential,
    ) = _sdk()
    settings = _workspace_settings()
    client = _make_client(MLClient, DefaultAzureCredential, settings)
    client.compute.get(compute)
    workspace = client.workspaces.get(settings["workspace_name"])
    tracking_uri = getattr(workspace, "mlflow_tracking_uri", None)
    if not tracking_uri:
        raise RuntimeError("Azure ML workspace did not return its MLflow tracking URI")

    root = Path(__file__).resolve().parents[1]
    environment = Environment(
        name="xente-fraud-training",
        version=_environment_version(root),
        build=BuildContext(path=str(root), dockerfile_path="azure_ml/Dockerfile"),
        description="Pinned XGBoost, Pandera, and Azure ML runtime for Xente training.",
    )
    client.environments.create_or_update(environment)
    environment_ref = f"azureml:{environment.name}:{environment.version}"
    code = str(root)

    validate = command(
        name="xente_validate_data",
        display_name="Validate versioned Xente transactions",
        code=code,
        environment=environment_ref,
        inputs={"data": Input(type=AssetTypes.URI_FILE)},
        outputs={
            "validated": Output(type=AssetTypes.URI_FILE),
            "report": Output(type=AssetTypes.URI_FILE),
        },
        command=(
            "python src/azure_steps.py validate --data ${{inputs.data}} "
            "--output ${{outputs.validated}} --report ${{outputs.report}}"
        ),
    )
    train = command(
        name="xente_train_evaluate",
        display_name="Train and evaluate chronological candidate",
        code=code,
        environment=environment_ref,
        inputs={
            "data": Input(type=AssetTypes.URI_FILE),
            "seed": 42,
            "trials": 20,
        },
        outputs={
            "model": Output(type=AssetTypes.URI_FOLDER),
            "metrics": Output(type=AssetTypes.URI_FILE),
            "reports": Output(type=AssetTypes.URI_FOLDER),
        },
        command=(
            "python src/azure_steps.py train --data ${{inputs.data}} "
            "--params notebooks/best_params.json --model-output ${{outputs.model}} "
            "--metrics-output ${{outputs.metrics}} --reports-output ${{outputs.reports}} "
            "--seed ${{inputs.seed}} --trials ${{inputs.trials}}"
        ),
    )
    register = command(
        name="xente_register_candidate",
        display_name="Apply quality gate and register candidate",
        code=code,
        environment=environment_ref,
        inputs={
            "model": Input(type=AssetTypes.URI_FOLDER),
            "metrics": Input(type=AssetTypes.URI_FILE),
            "minimum_weighted_f1": 0.0,
            "model_name": "fraud-detection-model",
        },
        outputs={"registration": Output(type=AssetTypes.URI_FILE)},
        command=(
            "python src/azure_steps.py register-candidate --model ${{inputs.model}} "
            "--metrics ${{inputs.metrics}} --output ${{outputs.registration}} "
            "--minimum-weighted-f1 ${{inputs.minimum_weighted_f1}} "
            "--model-name ${{inputs.model_name}}"
        ),
    )

    @dsl.pipeline(default_compute=compute)
    def fraud_training(
        training_data: Input,
        score_gate: float,
        registered_model_name: str,
        random_seed: int,
        tuning_trials: int,
    ) -> dict[str, Any]:
        validated = validate(data=training_data)
        candidate = train(
            data=validated.outputs.validated,
            seed=random_seed,
            trials=tuning_trials,
        )
        candidate.environment_variables = {"MLFLOW_TRACKING_URI": tracking_uri}
        registration = register(
            model=candidate.outputs.model,
            metrics=candidate.outputs.metrics,
            minimum_weighted_f1=score_gate,
            model_name=registered_model_name,
        )
        registration.identity = ManagedIdentityConfiguration()
        return {
            "validation_report": validated.outputs.report,
            "metrics": candidate.outputs.metrics,
            "candidate_model": candidate.outputs.model,
            "registration": registration.outputs.registration,
        }

    job = fraud_training(
        training_data=Input(type=AssetTypes.URI_FILE, path=data_uri),
        score_gate=minimum_weighted_f1,
        registered_model_name=model_name,
        random_seed=seed,
        tuning_trials=trials,
    )
    job.experiment_name = experiment_name
    job.display_name = "xente-fraud-training"
    job.description = (
        "Pandera validation, chronological XGBoost training, holdout quality gate, "
        "and Azure ML candidate model registration."
    )
    job.tags = {
        "project": "xente-fraud-detection",
        "approval_status": "candidate-only",
        "training_data": data_uri,
    }
    submitted = client.jobs.create_or_update(job)
    return {
        "name": submitted.name,
        "status": submitted.status or "submitted",
        "studio_url": submitted.studio_url or "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)

    register = commands.add_parser("register-data")
    register.add_argument("--data", default="data/raw/train.csv")
    register.add_argument("--name", default="xente-transactions")
    register.add_argument("--version", required=True)

    submit = commands.add_parser("submit")
    submit.add_argument("--data", required=True, help="Local CSV path or azureml data asset URI")
    submit.add_argument("--compute", required=True, help="Existing Azure ML compute cluster")
    submit.add_argument("--minimum-weighted-f1", type=float, required=True)
    submit.add_argument("--seed", type=int, default=42)
    submit.add_argument("--trials", type=int, default=20)
    submit.add_argument("--model-name", default="fraud-detection-model")
    submit.add_argument("--experiment-name", default="Xente_Fraud_Detection")
    args = parser.parse_args()

    if args.action == "register-data":
        result = register_data_asset(args.data, args.name, args.version)
    else:
        result = submit_pipeline(
            data_uri=args.data,
            compute=args.compute,
            minimum_weighted_f1=args.minimum_weighted_f1,
            seed=args.seed,
            trials=args.trials,
            model_name=args.model_name,
            experiment_name=args.experiment_name,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
