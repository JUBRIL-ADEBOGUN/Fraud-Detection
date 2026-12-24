"""Leakage-aware Xente transaction preprocessing."""

from collections import defaultdict
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

CATEGORICAL_COLUMNS = ["ProviderId", "ProductId", "ProductCategory", "ChannelId"]
OUTPUT_COLUMNS = [
    *CATEGORICAL_COLUMNS,
    "Value",
    "PricingStrategy",
    "Hour",
    "DayOfWeek",
    "DayOfMonth",
    "Customer_Avg_Amount",
    "Customer_Transaction_Count",
    "Amount_to_Customer_Avg_Ratio",
    "Provider_Transaction_Count",
    "IsCredit",
]
REQUIRED_COLUMNS = {
    "CustomerId",
    "ProviderId",
    "Amount",
    "Value",
    "TransactionStartTime",
    "PricingStrategy",
    *CATEGORICAL_COLUMNS,
}


class XentePreprocessor(BaseEstimator, TransformerMixin):
    """Build event-time features from strictly earlier transactions.

    ``fit_transform`` computes training-row features by walking forward from empty
    history, then retains training history as a scoring-time baseline. A batch passed
    to ``transform`` is processed chronologically and ties are updated only after all
    transactions at that timestamp have been featurized.
    """

    def _fit_categories(self, X: pd.DataFrame) -> None:
        missing = REQUIRED_COLUMNS.difference(X.columns)
        if missing:
            raise ValueError(f"Missing required feature columns: {sorted(missing)}")
        self.categories_ = {
            column: pd.Index(X[column].dropna().astype(str).unique())
            for column in CATEGORICAL_COLUMNS
        }
        self.history_ = self._empty_history()
        self.history_end_ = None
        self.is_fitted_ = True

    def fit(self, X: pd.DataFrame, y: Any = None) -> "XentePreprocessor":
        self._fit_categories(X)
        _, self.history_, self.history_end_ = self._transform_batch(
            X, self._empty_history()
        )
        return self

    def fit_transform(
        self, X: pd.DataFrame, y: Any = None, **fit_params: Any
    ) -> pd.DataFrame:
        self._fit_categories(X)
        transformed, history, latest = self._transform_batch(X, self._empty_history())
        self.history_ = history
        self.history_end_ = latest
        return transformed

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, ["categories_", "history_", "is_fitted_"])
        missing = REQUIRED_COLUMNS.difference(X.columns)
        if missing:
            raise ValueError(f"Missing required feature columns: {sorted(missing)}")
        transformed, _, _ = self._transform_batch(X, self.history_)
        return transformed

    def update_history(self, X: pd.DataFrame) -> None:
        """Append a completed event-time batch to this preprocessor's history state."""
        check_is_fitted(self, ["categories_", "history_", "is_fitted_"])
        missing = REQUIRED_COLUMNS.difference(X.columns)
        if missing:
            raise ValueError(f"Missing required feature columns: {sorted(missing)}")
        _, history, latest = self._transform_batch(X, self.history_)
        if latest is not None:
            self.history_ = history
            self.history_end_ = latest

    @staticmethod
    def _empty_history() -> dict[str, Any]:
        return {
            "customer_sum": defaultdict(float),
            "customer_count": defaultdict(int),
            "provider_count": defaultdict(int),
            "end": None,
        }

    @staticmethod
    def _parse_timestamps(values: pd.Series) -> pd.Series:
        timestamps = pd.to_datetime(values, utc=True, errors="coerce")
        if timestamps.isna().any():
            raise ValueError("TransactionStartTime contains missing or invalid timestamps")
        return timestamps

    def _transform_batch(
        self, X: pd.DataFrame, initial_history: dict[str, Any]
    ) -> tuple[pd.DataFrame, dict[str, Any], pd.Timestamp | None]:
        frame = X.copy()
        timestamps = self._parse_timestamps(frame["TransactionStartTime"])
        if initial_history["end"] is not None and (
            timestamps.min() <= initial_history["end"]
        ):
            raise ValueError("Scoring transactions must be later than fitted history")

        frame["TransactionStartTime"] = timestamps
        frame["Value"] = pd.to_numeric(frame["Value"], errors="raise")
        frame["Amount"] = pd.to_numeric(frame["Amount"], errors="raise")
        if not np.isfinite(frame["Amount"]).all() or not np.isfinite(frame["Value"]).all():
            raise ValueError("Amount and Value must be finite numeric values")
        if (frame["Value"] < 0).any():
            raise ValueError("Value must be non-negative")
        if not frame["PricingStrategy"].map(lambda value: isinstance(value, Real)).all():
            raise ValueError("PricingStrategy must be numeric")
        if frame["CustomerId"].isna().any() or frame["ProviderId"].isna().any():
            raise ValueError("CustomerId and ProviderId cannot be missing")
        for column in CATEGORICAL_COLUMNS:
            if frame[column].isna().any():
                raise ValueError(f"{column} cannot be missing")
            frame[column] = frame[column].astype("string")

        output = pd.DataFrame(index=frame.index)
        output["Value"] = frame["Value"].astype("float64")
        output["PricingStrategy"] = pd.to_numeric(frame["PricingStrategy"], errors="raise")
        output["Hour"] = timestamps.dt.hour
        output["DayOfWeek"] = timestamps.dt.dayofweek
        output["DayOfMonth"] = timestamps.dt.day
        output["IsCredit"] = frame["Amount"].lt(0).astype("int8")

        history = {
            "customer_sum": defaultdict(float, initial_history["customer_sum"]),
            "customer_count": defaultdict(int, initial_history["customer_count"]),
            "provider_count": defaultdict(int, initial_history["provider_count"]),
            "end": initial_history["end"],
        }
        customer_avg = pd.Series(0.0, index=frame.index, dtype="float64")
        customer_count = pd.Series(0, index=frame.index, dtype="int64")
        provider_count = pd.Series(0, index=frame.index, dtype="int64")

        work = frame.assign(_event_timestamp=timestamps)
        for event_timestamp, same_time in work.groupby("_event_timestamp", sort=True):
            for index, row in same_time.iterrows():
                customer = str(row["CustomerId"])
                provider = str(row["ProviderId"])
                count = history["customer_count"][customer]
                total = history["customer_sum"][customer]
                customer_count.at[index] = count
                customer_avg.at[index] = total / count if count else 0.0
                provider_count.at[index] = history["provider_count"][provider]

            for _, row in same_time.iterrows():
                customer = str(row["CustomerId"])
                provider = str(row["ProviderId"])
                history["customer_sum"][customer] += abs(float(row["Amount"]))
                history["customer_count"][customer] += 1
                history["provider_count"][provider] += 1
            history["end"] = event_timestamp

        output["Customer_Avg_Amount"] = customer_avg
        output["Customer_Transaction_Count"] = customer_count
        output["Amount_to_Customer_Avg_Ratio"] = (
            frame["Amount"].abs() / customer_avg.replace(0, np.nan)
        ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        output["Provider_Transaction_Count"] = provider_count

        for column in CATEGORICAL_COLUMNS:
            output[column] = pd.Categorical(
                frame[column],
                categories=self.categories_[column].astype(str),
            )
        return output[OUTPUT_COLUMNS], history, history["end"]


def load_and_split_xente(
    filepath: str, train_fraction: float = 0.7, validation_fraction: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Load data and split on unique event timestamps into ordered train/valid/test sets."""
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("train_fraction and validation_fraction must be between 0 and 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction + validation_fraction must be less than 1")

    frame = pd.read_csv(filepath)
    if "FraudResult" not in frame:
        raise ValueError("Dataset is missing FraudResult")
    timestamps = XentePreprocessor._parse_timestamps(frame["TransactionStartTime"])
    frame = frame.assign(TransactionStartTime=timestamps).sort_values(
        ["TransactionStartTime", "TransactionId"], kind="stable"
    )
    unique_timestamps = timestamps.sort_values().drop_duplicates().reset_index(drop=True)
    if len(unique_timestamps) < 3:
        raise ValueError("At least three unique event timestamps are required for time splits")

    train_end = max(1, int(len(unique_timestamps) * train_fraction))
    validation_end = max(train_end + 1, int(len(unique_timestamps) * (train_fraction + validation_fraction)))
    validation_end = min(validation_end, len(unique_timestamps) - 1)
    train_cutoff = unique_timestamps.iloc[train_end - 1]
    validation_cutoff = unique_timestamps.iloc[validation_end - 1]

    train = frame[frame["TransactionStartTime"] <= train_cutoff]
    validation = frame[
        (frame["TransactionStartTime"] > train_cutoff)
        & (frame["TransactionStartTime"] <= validation_cutoff)
    ]
    test = frame[frame["TransactionStartTime"] > validation_cutoff]
    if any(split.empty or split["FraudResult"].nunique() < 2 for split in (train, validation, test)):
        raise ValueError(
            "Train, validation, and test time windows must each contain both fraud classes"
        )

    feature_columns = [column for column in frame.columns if column != "FraudResult"]
    return (
        train[feature_columns],
        validation[feature_columns],
        test[feature_columns],
        train["FraudResult"].astype("int8"),
        validation["FraudResult"].astype("int8"),
        test["FraudResult"].astype("int8"),
    )
