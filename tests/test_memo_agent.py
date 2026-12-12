"""Unit tests for the deterministic memo agent (src/agent/memo_agent.py).

Offline by design: no LLM key, no network, and nothing is written under the
repository's data/ directory (the audit-log test redirects the log to pytest's
tmp_path). They do not need the trained model or any generated CSV.
"""
import json
import pathlib
import socket

import pandas as pd
import pytest

from src.agent import memo_agent
from src.agent.memo_agent import (
    flag_compliance,
    flag_data_quality,
    flag_sla,
    render_memo,
)


def _row(**overrides) -> pd.Series:
    """A clean vendor/mandate row; override fields per test case."""
    base = dict(
        vendor="Test Vendor", asset_class="Equities", region="EMEA",
        cost_bps=4.0, latency_ms=60.0, fill_rate=0.94, coverage_pct=0.85,
        compliance_flags_12m=0, data_quality_score=80.0, relationship_years=5.0,
        sla_breach_rate=0.03, pred_approved=1, approval_probability=0.90,
    )
    base.update(overrides)
    return pd.Series(base)


def _importance() -> pd.DataFrame:
    return pd.DataFrame({
        "feature": ["compliance_flags_12m", "data_quality_score", "fill_rate"],
        "importance": [0.31, 0.16, 0.11],
    })


def test_flag_thresholds_are_strict_boundaries():
    # compliance: flagged only when > 2
    assert flag_compliance(_row(compliance_flags_12m=2)) is None
    assert flag_compliance(_row(compliance_flags_12m=3)) is not None
    # SLA breach rate: flagged only when > 8 %
    assert flag_sla(_row(sla_breach_rate=0.08)) is None
    assert flag_sla(_row(sla_breach_rate=0.081)) is not None
    # data quality: flagged only when < 60
    assert flag_data_quality(_row(data_quality_score=60)) is None
    assert flag_data_quality(_row(data_quality_score=59.9)) is not None


def test_memo_recommendation_is_deterministic_without_llm_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def _no_network(*args, **kwargs):
        raise AssertionError("memo rendering must not open a network connection")

    monkeypatch.setattr(socket.socket, "connect", _no_network)
    imp = _importance()

    approve = render_memo(_row(pred_approved=1, approval_probability=0.90), imp)
    assert approve.recommendation == "APPROVE"
    assert approve.flags == [] and approve.tool_calls == []
    assert approve.confidence == pytest.approx(0.90)

    decline = render_memo(_row(pred_approved=0, approval_probability=0.20), imp)
    assert decline.recommendation == "DECLINE / ESCALATE"
    assert decline.confidence == pytest.approx(0.80)  # 1 - P(approve)

    # Governance rule: a tripped risk flag overrides a model "approve".
    overridden = render_memo(
        _row(pred_approved=1, approval_probability=0.95, compliance_flags_12m=3), imp
    )
    assert overridden.recommendation == "DECLINE / ESCALATE"
    assert overridden.tool_calls == ["flag_compliance"]
    assert "reviewed by the trading-ops committee" in overridden.memo


REPO_DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"


def _data_dir_snapshot() -> dict:
    """(size, mtime) of every file under the repo's data/ directory."""
    if not REPO_DATA_DIR.exists():
        return {}
    return {p.name: (p.stat().st_size, p.stat().st_mtime_ns)
            for p in REPO_DATA_DIR.iterdir() if p.is_file()}


def test_audit_log_only_appends_and_never_touches_data_dir(tmp_path, monkeypatch):
    """_audit() appends one JSON line per call and never truncates earlier lines.

    Scope note: "append-only" holds *within a run*. The script entry point
    (`python src/agent/memo_agent.py`) deletes the log at start-up for a
    repeatable demo; that reset lives under `if __name__ == "__main__"` and is
    deliberately not exercised here.
    """
    before = _data_dir_snapshot()
    log = tmp_path / "audit.jsonl"
    log.write_text(json.dumps({"seq": 0}) + "\n")  # pre-existing entry
    monkeypatch.setattr(memo_agent, "AUDIT_LOG_PATH", str(log))

    memo_agent._audit({"seq": 1})
    first_snapshot = log.read_text()
    memo_agent._audit({"seq": 2})

    lines = log.read_text().splitlines()
    assert [json.loads(line)["seq"] for line in lines] == [0, 1, 2]
    assert log.read_text().startswith(first_snapshot)  # earlier bytes untouched
    assert _data_dir_snapshot() == before  # nothing written under data/
