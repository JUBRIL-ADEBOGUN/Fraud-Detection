import pandas as pd
import pytest

from src.features import XentePreprocessor, load_and_split_xente


def _raw_transactions(times, amounts, customers=None):
    rows = len(times)
    return pd.DataFrame(
        {
            "TransactionId": [f"transaction-{index}" for index in range(rows)],
            "BatchId": ["batch"] * rows,
            "AccountId": ["account"] * rows,
            "SubscriptionId": ["subscription"] * rows,
            "CustomerId": customers or ["customer"] * rows,
            "CurrencyCode": ["UGX"] * rows,
            "CountryCode": [256] * rows,
            "ProviderId": ["provider"] * rows,
            "ProductId": ["product"] * rows,
            "ProductCategory": ["airtime"] * rows,
            "ChannelId": ["channel"] * rows,
            "Amount": amounts,
            "Value": [abs(amount) for amount in amounts],
            "TransactionStartTime": times,
            "PricingStrategy": [2] * rows,
        }
    )


def test_training_features_use_strictly_prior_events_and_timestamp_ties():
    data = _raw_transactions(
        [
            "2018-01-01T00:00:00Z",
            "2018-01-01T00:00:00Z",
            "2018-01-01T00:05:00Z",
        ],
        [100.0, -30.0, 20.0],
    )
    preprocessor = XentePreprocessor()

    transformed = preprocessor.fit_transform(data)

    assert transformed["Customer_Transaction_Count"].tolist() == [0, 0, 2]
    assert transformed["Customer_Avg_Amount"].tolist() == [0.0, 0.0, 65.0]
    assert transformed["Provider_Transaction_Count"].tolist() == [0, 0, 2]


def test_scoring_maps_unknown_categories_and_rejects_non_future_events():
    training = _raw_transactions(["2018-01-01T00:00:00Z"], [100.0])
    later = _raw_transactions(["2018-01-02T00:00:00Z"], [200.0])
    later["ProductCategory"] = "new-category"
    preprocessor = XentePreprocessor().fit(training)

    scored = preprocessor.transform(later)

    assert pd.isna(scored.loc[0, "ProductCategory"])
    assert scored.loc[0, "Customer_Transaction_Count"] == 1
    with pytest.raises(ValueError, match="later than fitted history"):
        preprocessor.transform(training)


def test_time_split_keeps_equal_timestamps_in_one_partition(tmp_path):
    timestamps = pd.date_range("2024-01-01", periods=30, freq="h", tz="UTC")
    frame = _raw_transactions(timestamps, [10.0 + index for index in range(30)])
    frame["FraudResult"] = [index % 2 for index in range(30)]
    frame.loc[1, "TransactionStartTime"] = frame.loc[0, "TransactionStartTime"]
    path = tmp_path / "transactions.csv"
    frame.to_csv(path, index=False)

    train, validation, holdout, _, _, _ = load_and_split_xente(str(path))

    assert train["TransactionStartTime"].max() < validation["TransactionStartTime"].min()
    assert validation["TransactionStartTime"].max() < holdout["TransactionStartTime"].min()
