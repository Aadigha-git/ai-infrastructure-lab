import requests

from local_inference_platform.runtime import RuntimeConfig, check_runtime


class MockResponse:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self.payload = payload or {}

    def json(self):
        return self.payload


def test_runtime_healthy(monkeypatch):
    responses = [
        MockResponse(200),
        MockResponse(200, {"data": [{"id": "test-model"}]}),
    ]

    monkeypatch.setattr(
        requests,
        "get",
        lambda *args, **kwargs: responses.pop(0),
    )

    report = check_runtime(RuntimeConfig(expected_model="test-model"))

    assert report.status == "healthy"
    assert report.model_id == "test-model"


def test_runtime_model_mismatch(monkeypatch):
    responses = [
        MockResponse(200),
        MockResponse(200, {"data": [{"id": "another-model"}]}),
    ]

    monkeypatch.setattr(
        requests,
        "get",
        lambda *args, **kwargs: responses.pop(0),
    )

    report = check_runtime(RuntimeConfig(expected_model="test-model"))

    assert report.status == "unhealthy"


def test_runtime_unreachable(monkeypatch):
    def mock_get(*args, **kwargs):
        raise requests.ConnectionError("Connection refused")

    monkeypatch.setattr(requests, "get", mock_get)

    report = check_runtime(RuntimeConfig())

    assert report.status == "unreachable"
