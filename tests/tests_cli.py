import json

import pytest

from local_inference_platform import cli
from local_inference_platform.runtime import HealthReport


def test_cli_healthy(monkeypatch, capsys):
    monkeypatch.setattr(
        cli,
        "check_runtime",
        lambda config: HealthReport(
            status="healthy",
            message="Runtime ready",
            model_id="test-model",
        ),
    )

    cli.main()

    output = json.loads(capsys.readouterr().out)

    assert output["status"] == "healthy"
    assert output["model_id"] == "test-model"


def test_cli_unhealthy_exits_nonzero(monkeypatch, capsys):
    monkeypatch.setattr(
        cli,
        "check_runtime",
        lambda config: HealthReport(
            status="unreachable",
            message="Connection refused",
        ),
    )

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 1

    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "unreachable"
