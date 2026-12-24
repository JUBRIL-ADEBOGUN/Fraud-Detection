"""Chronological XGBoost training with MLflow lineage and holdout evaluation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from mlflow.models import infer_signature
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

from src.features import XentePreprocessor, load_and_split_xente

DATA_PATH = Path("data/raw/train.csv")
EXPERIMENT_NAME = "Xente_Fraud_Detection"
PARAMS_PATH = Path("notebooks/best_params.json")


def load_params(params_path: str | Path = PARAMS_PATH) -> dict[str, Any]:
    """Load and validate XGBoost hyperparameters."""
    with Path(params_path).open(encoding="utf-8") as file:
        params = json.load(file)
    if not isinstance(params, dict) or not params:
        raise ValueError(f"Expected a non-empty JSON object in {params_path}")
    return params


def _weighted_f1_threshold(
    labels: pd.Series, probabilities: np.ndarray
) -> tuple[float, float]:
    thresholds = np.linspace(0.01, 0.99, 99)
    scores = [
        f1_score(
            labels,
            probabilities >= threshold,
            average="weighted",
            zero_division=0,
        )
        for threshold in thresholds
    ]
    best = int(np.argmax(scores))
    return float(thresholds[best]), float(scores[best])


def _tune_params(
    base_params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: pd.DataFrame,
    y_valid: pd.Series,
    trials: int,
    seed: int,
) -> tuple[dict[str, Any], float, float, list[dict[str, Any]]]:
    """Tune model parameters and threshold using only the chronological validation split."""
    if trials < 1:
        raise ValueError("trials must be at least one")

    def objective(trial: optuna.Trial) -> float:
        params = dict(base_params)
        params.update(
            {
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0),
                "subsample": trial.suggest_float("subsample", 0.65, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.65, 1.0),
                "gamma": trial.suggest_float("gamma", 0.0, 5.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 50.0, log=True),
                "scale_pos_weight": trial.suggest_float(
                    "scale_pos_weight",
                    max(1.0, float(base_params["scale_pos_weight"]) * 0.5),
                    max(2.0, float(base_params["scale_pos_weight"]) * 1.5),
                ),
                "n_estimators": trial.suggest_int("n_estimators", 300, 1800),
                "random_state": seed,
                "n_jobs": -1,
                "early_stopping_rounds": 30,
            }
        )
        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
        probabilities = model.predict_proba(X_valid)[:, 1]
        threshold, score = _weighted_f1_threshold(y_valid, probabilities)
        trial.set_user_attr("threshold", threshold)
        trial.set_user_attr(
            "best_iteration", int(model.best_iteration) + 1
        )
        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=trials, n_jobs=1)
    best_params = dict(base_params)
    best_params.update(study.best_params)
    best_params["n_estimators"] = int(study.best_trial.user_attrs["best_iteration"])
    best_params["random_state"] = seed
    best_params["n_jobs"] = -1
    best_params.pop("early_stopping_rounds", None)
    trial_records = [
        {
            "number": trial.number,
            "value": trial.value,
            "params": trial.params,
            "state": trial.state.name,
        }
        for trial in study.trials
    ]
    return (
        best_params,
        float(study.best_trial.user_attrs["threshold"]),
        float(study.best_value),
        trial_records,
    )


def train_and_log(
    data_path: str | Path = DATA_PATH,
    params_path: str | Path = PARAMS_PATH,
    artifacts_dir: str | Path = "reports",
    model_output_dir: str | Path | None = None,
    metrics_output_path: str | Path | None = None,
    register_model: bool = False,
    seed: int = 42,
    n_trials: int = 20,
) -> dict[str, Any]:
    """Train with a validation window and evaluate once on the final chronological holdout."""
    data_path = Path(data_path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Training CSV not found: {data_path}")
    X_train, X_valid, X_test, y_train, y_valid, y_test = load_and_split_xente(str(data_path))
    if len(X_train) == 0 or len(X_valid) == 0 or len(X_test) == 0:
        raise ValueError("Chronological train, validation, and holdout windows cannot be empty")

    params = load_params(params_path)
    params["scale_pos_weight"] = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    params.setdefault("enable_categorical", True)
    params.setdefault("objective", "binary:logistic")
    params.setdefault("eval_metric", "aucpr")
    params["random_state"] = seed

    tuning_preprocessor = XentePreprocessor()
    X_train_transformed = tuning_preprocessor.fit_transform(X_train, y_train)
    X_valid_transformed = tuning_preprocessor.transform(X_valid)
    best_params, threshold, validation_weighted_f1, tuning_trials = _tune_params(
        params,
        X_train_transformed,
        y_train,
        X_valid_transformed,
        y_valid,
        trials=n_trials,
        seed=seed,
    )

    final_training = pd.concat([X_train, X_valid]).sort_values(
        ["TransactionStartTime", "TransactionId"], kind="stable"
    )
    final_labels = pd.concat([y_train, y_valid]).loc[final_training.index]
    preprocessor = XentePreprocessor()
    X_final_training = preprocessor.fit_transform(final_training, final_labels)
    X_test_transformed = preprocessor.transform(X_test)
    model = xgb.XGBClassifier(**best_params)
    model.fit(X_final_training, final_labels, verbose=False)
    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", model)])
    holdout_probabilities = model.predict_proba(X_test_transformed)[:, 1]
    holdout_predictions = (holdout_probabilities >= threshold).astype("int8")
    pipeline.fraud_threshold_ = threshold
    metrics = {
        "validation_weighted_f1_best": validation_weighted_f1,
        "decision_threshold": threshold,
        "holdout_weighted_f1": float(
            f1_score(y_test, holdout_predictions, average="weighted", zero_division=0)
        ),
        "holdout_fraud_precision": float(
            precision_score(y_test, holdout_predictions, zero_division=0)
        ),
        "holdout_fraud_recall": float(recall_score(y_test, holdout_predictions, zero_division=0)),
        "holdout_fraud_average_precision": float(
            average_precision_score(y_test, holdout_probabilities)
        ),
        "train_rows": len(X_train),
        "validation_rows": len(X_valid),
        "final_fit_rows": len(final_training),
        "holdout_rows": len(X_test),
        "train_fraud_rate": float(y_train.mean()),
        "validation_fraud_rate": float(y_valid.mean()),
        "holdout_fraud_rate": float(y_test.mean()),
    }

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    elif not os.getenv("AZUREML_RUN_ID"):
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", EXPERIMENT_NAME))

    reports = Path(artifacts_dir)
    reports.mkdir(parents=True, exist_ok=True)
    with mlflow.start_run(run_name="XGB_Xente_Candidate") as run:
        data_sha256 = hashlib.sha256(data_path.read_bytes()).hexdigest()
        metrics["data_sha256"] = data_sha256
        metrics["mlflow_run_id"] = run.info.run_id
        mlflow.log_params(best_params)
        mlflow.log_param("optuna_trials", n_trials)
        mlflow.log_param("data_sha256", data_sha256)
        mlflow.log_param("split_strategy", "chronological_unique_timestamps_70_15_15")
        mlflow.log_param("threshold_selection_split", "validation")
        mlflow.log_metrics(
            {name: value for name, value in metrics.items() if isinstance(value, (int, float))}
        )
        mlflow.log_dict(
            {
                "decision_threshold": threshold,
                "raw_feature_columns": list(X_train.columns),
                "feature_version": "xente-point-in-time-v1",
            },
            "model_config.json",
        )
        mlflow.log_dict({"trials": tuning_trials}, "optuna_trials.json")

        ConfusionMatrixDisplay.from_predictions(
            y_test, holdout_predictions, normalize="true"
        )
        plt.title("Chronological Holdout Confusion Matrix (normalized)")
        confusion_path = reports / "confusion_matrix.png"
        plt.savefig(confusion_path, bbox_inches="tight")
        plt.close()

        precision, recall, _ = precision_recall_curve(y_test, holdout_probabilities)
        plt.figure(figsize=(8, 5))
        plt.plot(
            recall,
            precision,
            label=f"XGBoost (average precision = {metrics['holdout_fraud_average_precision']:.3f})",
        )
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Chronological Holdout Precision-Recall Curve")
        plt.legend()
        curve_path = reports / "precision_recall_curve.png"
        plt.savefig(curve_path, bbox_inches="tight")
        plt.close()
        mlflow.log_artifact(str(confusion_path))
        mlflow.log_artifact(str(curve_path))

        signature = infer_signature(X_test, pipeline.predict(X_test))
        mlflow.sklearn.log_model(
            pipeline,
            name="fraud_pipeline",
            signature=signature,
            input_example=X_test.iloc[: min(3, len(X_test))],
        )
        if model_output_dir:
            output = Path(model_output_dir)
            output.mkdir(parents=True, exist_ok=True)
            mlflow.sklearn.save_model(pipeline, path=str(output))
            (output / "model_config.json").write_text(
                json.dumps(
                    {
                        "decision_threshold": threshold,
                        "feature_version": "xente-point-in-time-v1",
                        "mlflow_run_id": run.info.run_id,
                        **metrics,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        if metrics_output_path:
            metrics_path = Path(metrics_output_path)
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        if register_model:
            mlflow.register_model(f"runs:/{run.info.run_id}/fraud_pipeline", "fraud-detection-model")

        print(json.dumps(metrics, indent=2))
        return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DATA_PATH))
    parser.add_argument("--params", default=str(PARAMS_PATH))
    parser.add_argument("--artifacts", default="reports")
    parser.add_argument("--model-output")
    parser.add_argument("--metrics-output")
    parser.add_argument("--register-model", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()
    train_and_log(
        data_path=args.data,
        params_path=args.params,
        artifacts_dir=args.artifacts,
        model_output_dir=args.model_output,
        metrics_output_path=args.metrics_output,
        register_model=args.register_model,
        seed=args.seed,
        n_trials=args.trials,
    )


if __name__ == "__main__":
    main()
