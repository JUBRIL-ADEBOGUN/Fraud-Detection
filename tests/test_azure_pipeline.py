from types import SimpleNamespace

import pytest

azure_ai_ml = pytest.importorskip("azure.ai.ml")

from src.azure_pipeline import submit_pipeline


class _FakeOperations:
    def get(self, name):
        if name == "workspace":
            return SimpleNamespace(mlflow_tracking_uri="azureml://tracking")
        return SimpleNamespace(name=name)

    def create_or_update(self, value):
        return value


class _FakeJobs:
    def create_or_update(self, _job):
        return SimpleNamespace(name="pipeline-job", status="Preparing", studio_url="https://example")


class _FakeMLClient:
    def __init__(self, **_kwargs):
        self.compute = _FakeOperations()
        self.workspaces = _FakeOperations()
        self.environments = _FakeOperations()
        self.jobs = _FakeJobs()


def test_pipeline_composes_without_accessing_cloud_resources(monkeypatch):
    monkeypatch.setattr(azure_ai_ml, "MLClient", _FakeMLClient)
    monkeypatch.setenv("AZURE_SUBSCRIPTION_ID", "subscription")
    monkeypatch.setenv("AZURE_RESOURCE_GROUP", "resource-group")
    monkeypatch.setenv("AZURE_ML_WORKSPACE", "workspace")

    submitted = submit_pipeline(
        data_uri="azureml:xente-transactions:1",
        compute="cpu-cluster",
        minimum_weighted_f1=0.8,
    )

    assert submitted["name"] == "pipeline-job"
