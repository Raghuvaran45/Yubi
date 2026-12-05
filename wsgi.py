"""WSGI entrypoint for Vercel Python runtime."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Callable, Iterable
from urllib.parse import parse_qs

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from market_maker.web_ui import (
    load_benchmark_snapshot,
    render_dashboard_html,
    run_live_simulation,
)


def _json_response(
    start_response: Callable[..., Any],
    status: str,
    payload: dict,
) -> list[bytes]:
    body = json.dumps(payload).encode("utf-8")
    start_response(
        status,
        [
            ("Content-Type", "application/json; charset=utf-8"),
            ("Content-Length", str(len(body))),
            ("Cache-Control", "no-store"),
        ],
    )
    return [body]


def application(environ: dict, start_response: Callable[..., Any]) -> Iterable[bytes]:
    """Standard WSGI application serving dashboard HTML and simulation JSON endpoints."""
    path = environ.get("PATH_INFO", "/") or "/"
    query = parse_qs(environ.get("QUERY_STRING", ""))

    if path == "/api/health":
        return _json_response(
            start_response,
            "200 OK",
            {"status": "ok", "python": sys.version.split()[0], "service": "yubi-adversarial-market-maker"},
        )

    if path == "/api/summary":
        return _json_response(start_response, "200 OK", load_benchmark_snapshot())

    if path == "/api/simulate":
        try:
            regime = query.get("regime", ["normal"])[0]
            adversary = query.get("adversary", ["none"])[0]
            seed = int(query.get("seed", ["2001"])[0])
            horizon = int(query.get("horizon", ["400"])[0])
            result = run_live_simulation(
                regime=regime,
                adversary=adversary,
                seed=seed,
                horizon=horizon,
            )
            return _json_response(start_response, "200 OK", result)
        except Exception as exc:  # pragma: no cover - defensive API error boundary
            return _json_response(start_response, "400 Bad Request", {"error": str(exc)})

    if path == "/":
        html = render_dashboard_html(load_benchmark_snapshot()).encode("utf-8")
        start_response(
            "200 OK",
            [
                ("Content-Type", "text/html; charset=utf-8"),
                ("Content-Length", str(len(html))),
            ],
        )
        return [html]

    return _json_response(start_response, "404 Not Found", {"error": f"Unknown path: {path}"})


app = application
