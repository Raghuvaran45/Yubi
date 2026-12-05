"""Tests for the Vercel WSGI web dashboard and live simulation API."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wsgi import application


def _call_wsgi(path: str, query: str = "") -> tuple[str, dict[str, str], bytes]:
    captured: dict = {}

    def start_response(status: str, headers: list[tuple[str, str]]) -> None:
        captured["status"] = status
        captured["headers"] = {k: v for k, v in headers}

    body = b"".join(application({"PATH_INFO": path, "QUERY_STRING": query}, start_response))
    return captured["status"], captured["headers"], body


def test_wsgi_health_summary_and_dashboard() -> None:
    status, headers, body = _call_wsgi("/api/health")
    assert status == "200 OK"
    assert json.loads(body)["status"] == "ok"

    status, _, body = _call_wsgi("/api/summary")
    assert status == "200 OK"
    summary = json.loads(body)
    assert "out_of_sample_summary" in summary

    status, headers, body = _call_wsgi("/")
    assert status == "200 OK"
    assert "text/html" in headers["Content-Type"]
    assert b"Adversarial Market-Making Agent" in body


def test_wsgi_live_simulate_endpoint() -> None:
    status, _, body = _call_wsgi("/api/simulate", "regime=normal&adversary=informed&seed=2001&horizon=120")
    assert status == "200 OK"
    data = json.loads(body)
    assert data["params"]["horizon"] == 120
    assert data["adaptive"]["metrics"]["risk_violations"] == 0
    assert len(data["adaptive"]["net_pnl"]) > 0
    assert len(data["baseline"]["net_pnl"]) > 0
