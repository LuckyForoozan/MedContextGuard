import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_benchmark_has_full_detection_and_no_false_alarms():
    path = ROOT / "data" / "mcp_b" / "benchmark_results.json"
    if not path.exists():
        pytest.skip("benchmark results not available")
    rows = json.loads(path.read_text(encoding="utf-8"))
    planted = [r for r in rows if r["expected"]]
    controls = [r for r in rows if not r["expected"]]
    assert all(r["detected"] for r in planted)
    assert not any(r["detected"] for r in controls)