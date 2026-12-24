import numpy as np
import pandas as pd
import pytest

from src import train


class _FakeClassifier:
    def __init__(self, **params):
        self.params = params

    def fit(self, _features, _labels, eval_set, verbose):
        assert verbose is False
        self.validation_labels = eval_set[0][1]
        self.best_iteration = 7

    def predict_proba(self, features):
        probabilities = np.linspace(0.1, 0.9, len(features))
        return np.column_stack((1 - probabilities, probabilities))


def test_optuna_tuning_uses_validation_and_exports_best_iteration(monkeypatch):
    monkeypatch.setattr(train.xgb, "XGBClassifier", _FakeClassifier)
    X_train = pd.DataFrame({"feature": range(8)})
    y_train = pd.Series([0, 1] * 4)
    X_valid = pd.DataFrame({"feature": range(4)})
    y_valid = pd.Series([0, 1, 0, 1])

    params, threshold, score, trials = train._tune_params(
        {"scale_pos_weight": 4.0, "objective": "binary:logistic"},
        X_train,
        y_train,
        X_valid,
        y_valid,
        trials=1,
        seed=7,
    )

    assert params["n_estimators"] == 8
    assert params["scale_pos_weight"] >= 2.0
    assert "early_stopping_rounds" not in params
    assert 0.01 <= threshold <= 0.99
    assert 0 <= score <= 1
    assert len(trials) == 1
    assert trials[0]["state"] == "COMPLETE"


def test_optuna_tuning_requires_at_least_one_trial():
    with pytest.raises(ValueError, match="at least one"):
        train._tune_params({}, pd.DataFrame(), pd.Series(), pd.DataFrame(), pd.Series(), 0, 7)
