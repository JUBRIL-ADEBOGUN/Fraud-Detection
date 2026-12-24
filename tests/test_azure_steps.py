import json

import pandas as pd
import pytest

from src.azure_steps import register_candidate, validate_data


def _transactions():
    return pd.DataFrame(
        {
            "TransactionId": ["transaction-1", "transaction-2"],
            "BatchId": ["batch-1", "batch-2"],
            "AccountId": ["account-1", "account-2"],
            "SubscriptionId": ["subscription-1", "subscription-2"],
            "CustomerId": ["customer-1", "customer-2"],
            "CurrencyCode": ["UGX", "UGX"],
            "CountryCode": [256, 256],
            "ProviderId": ["provider-1", "provider-1"],
            "ProductId": ["product-1", "product-1"],
            "ProductCategory": ["airtime", "airtime"],
            "ChannelId": ["channel-1", "channel-1"],
            "Amount": [100.0, -20.0],
            "Value": [100.0, 25.0],
            "TransactionStartTime": [
                "2018-01-01T00:00:00Z",
                "2018-01-01T00:05:00Z",
            ],
            "PricingStrategy": [2, 2],
            "FraudResult": [0, 1],
        }
    )


def test_validation_step_writes_verified_copy_and_report(tmp_path):
    data = tmp_path / "transactions.csv"
    output = tmp_path / "validated.csv"
    report = tmp_path / "report.json"
    _transactions().to_csv(data, index=False)

    validate_data(data, output, report)

    assert len(pd.read_csv(output)) == 2
    assert json.loads(report.read_text(encoding="utf-8"))["fraud_rows"] == 1


def test_candidate_below_gate_is_not_registered(tmp_path):
    metrics = tmp_path / "metrics.json"
    metrics.write_text('{"holdout_weighted_f1": 0.8}', encoding="utf-8")

    with pytest.raises(ValueError, match="candidate was not registered"):
        register_candidate(
            model_path=tmp_path / "model",
            metrics_path=metrics,
            output_path=tmp_path / "registration.json",
            minimum_weighted_f1=0.9,
            model_name="fraud-detection-model",
        )
