import json
from pathlib import Path

from scripts.validate_benchmark_results import validate_file


def test_platform_fixture_passes():
    path = Path("tests/fixtures/benchmark_result.v1.json")
    assert validate_file(path) == []


def test_historical_ollama_summary_passes():
    path = Path("results/ollama_summary.json")
    assert path.exists()
    assert validate_file(path) == []


def test_invalid_platform_schema_fails(tmp_path: Path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"schema_version": "1.0", "status": "passed"}), encoding="utf-8")
    errors = validate_file(path)
    assert errors
    assert any("missing required field" in error for error in errors)
