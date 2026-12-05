"""Interactive web dashboard and simulation API for Vercel WSGI deployment."""

from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
from typing import Any

from market_maker.config import AppConfig, load_config
from market_maker.market_simulator import Adversary, MarketRegime
from market_maker.strategy import AdaptiveMarketMakerStrategy, BaselineFixedSpreadStrategy
from market_maker.tournament import (
    InformedTraderAdversary,
    InventoryExploitationAdversary,
    LiquidityShockAdversary,
    MomentumAdversary,
    run_episode,
)


_PKG_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _PKG_DIR.parents[1]


def load_benchmark_snapshot() -> dict[str, Any]:
    snap_path = _PKG_DIR / "benchmark_snapshot.json"
    if snap_path.exists():
        return json.loads(snap_path.read_text(encoding="utf-8"))
    return {}


def _build_adversaries(name: str) -> list[Adversary]:
    key = name.lower().strip()
    if key == "informed":
        return [InformedTraderAdversary()]
    if key == "inventory":
        return [InventoryExploitationAdversary()]
    if key == "momentum":
        return [MomentumAdversary()]
    if key == "liquidity_shock":
        return [LiquidityShockAdversary()]
    if key == "combined":
        return [
            InformedTraderAdversary(trigger_prob=0.30, order_size=12.0),
            InventoryExploitationAdversary(threshold_inventory=15.0, burst_size=10.0),
            MomentumAdversary(),
        ]
    return []


def run_live_simulation(
    regime: str = "normal",
    adversary: str = "none",
    seed: int = 2001,
    horizon: int = 400,
) -> dict[str, Any]:
    """Run Adaptive vs Baseline live and return metrics + downsampled curves."""
    valid_regimes = {r.value for r in MarketRegime}
    chosen_regime = regime if regime in valid_regimes else MarketRegime.NORMAL.value
    bounded_horizon = max(50, min(1200, int(horizon)))
    safe_seed = int(seed)

    cfg_path = _ROOT_DIR / "config" / "default.yaml"
    base_cfg = load_config(cfg_path) if cfg_path.exists() else AppConfig()
    cfg = replace(
        base_cfg,
        simulation=replace(base_cfg.simulation, horizon_steps=bounded_horizon),
    )

    ad_agent, ad_metrics = run_episode(
        cfg,
        lambda c: AdaptiveMarketMakerStrategy(c, enable_toxicity=True),
        regime=chosen_regime,
        seed=safe_seed,
        adversaries=_build_adversaries(adversary),
        split="live",
        agent_id="ADAPTIVE",
    )
    bs_agent, bs_metrics = run_episode(
        cfg,
        lambda c: BaselineFixedSpreadStrategy(c),
        regime=chosen_regime,
        seed=safe_seed,
        adversaries=_build_adversaries(adversary),
        split="live",
        agent_id="BASELINE",
    )

    stride = max(1, bounded_horizon // 150)
    ad_hist = ad_agent.history[::stride]
    bs_hist = bs_agent.history[::stride]

    return {
        "params": {
            "regime": chosen_regime,
            "adversary": adversary,
            "seed": safe_seed,
            "horizon": bounded_horizon,
        },
        "adaptive": {
            "metrics": asdict(ad_metrics),
            "steps": [h.timestamp for h in ad_hist],
            "net_pnl": [round(h.net_pnl, 3) for h in ad_hist],
            "inventory": [round(h.inventory, 2) for h in ad_hist],
            "toxicity_score": [round(h.toxicity_score, 4) for h in ad_hist],
            "spread": [
                round(h.ask_quote - h.bid_quote, 4)
                if (h.ask_quote is not None and h.bid_quote is not None)
                else None
                for h in ad_hist
            ],
            "mid_price": [round(h.mid_price, 4) for h in ad_hist],
        },
        "baseline": {
            "metrics": asdict(bs_metrics),
            "steps": [h.timestamp for h in bs_hist],
            "net_pnl": [round(h.net_pnl, 3) for h in bs_hist],
            "inventory": [round(h.inventory, 2) for h in bs_hist],
        },
    }


def render_dashboard_html(snapshot: dict[str, Any]) -> str:
    """Render self-contained interactive quantitative trading dashboard HTML."""
    snapshot_json = json.dumps(snapshot)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Yubi Adversarial Market-Making Agent</title>
  <style>
    :root {{
      --bg: #0b1020;
      --panel: #131b31;
      --border: #253256;
      --text: #e6ecff;
      --muted: #93a4cc;
      --accent: #4cc9f0;
      --good: #2ec4b6;
      --warn: #ffbe0b;
      --bad: #ff5964;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .wrap {{ max-width: 1200px; margin: 0 auto; padding: 24px 18px 48px; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 20px;
    }}
    h1 {{ margin: 0; font-size: 1.55rem; }}
    .sub {{ color: var(--muted); font-size: 0.92rem; margin-top: 4px; }}
    .badges {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .badge {{
      background: #1a2645; border: 1px solid var(--border); color: var(--accent);
      padding: 4px 10px; border-radius: 999px; font-size: 0.78rem; text-decoration: none;
    }}
    .grid {{ display: grid; gap: 14px; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); margin-bottom: 18px; }}
    .card {{
      background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
    }}
    .card h3 {{ margin: 0 0 8px; font-size: 0.95rem; color: var(--muted); font-weight: 600; }}
    .big {{ font-size: 1.4rem; font-weight: 700; }}
    .pos {{ color: var(--good); }}
    .neg {{ color: var(--bad); }}
    .controls {{
      display: flex; flex-wrap: wrap; gap: 12px; align-items: end;
      background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; margin-bottom: 18px;
    }}
    .field {{ display: flex; flex-direction: column; gap: 4px; font-size: 0.82rem; color: var(--muted); }}
    select, input, button {{
      background: #0e1529; color: var(--text); border: 1px solid var(--border);
      border-radius: 6px; padding: 8px 10px; font-size: 0.9rem;
    }}
    button {{
      background: var(--accent); color: #051024; font-weight: 700; cursor: pointer; border: none; padding: 9px 16px;
    }}
    button:disabled {{ opacity: 0.6; cursor: wait; }}
    .charts {{ display: grid; gap: 14px; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); margin-bottom: 18px; }}
    svg {{ width: 100%; height: 220px; background: #0e1529; border-radius: 8px; border: 1px solid #1d2848; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
    th {{ color: var(--muted); font-weight: 600; }}
    .table-wrap {{ overflow-x: auto; }}
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Adversarial Market-Making Agent</h1>
      <div class="sub">Avellaneda–Stoikov Inventory Control · Causal Order-Flow Toxicity · Non-Bypassable Risk Gate</div>
    </div>
    <div class="badges">
      <a class="badge" href="https://github.com/charansaigadi007-netizen/yubi" target="_blank" rel="noreferrer">GitHub Repo</a>
      <span class="badge">Python 3.12</span>
      <span class="badge">24/24 Tests Passing</span>
    </div>
  </header>

  <section class="controls">
    <div class="field">
      <label for="regime">Market Regime</label>
      <select id="regime">
        <option value="normal">normal</option>
        <option value="adversarial_informed" selected>adversarial_informed</option>
        <option value="high_volatility">high_volatility</option>
        <option value="low_liquidity">low_liquidity</option>
        <option value="trending">trending</option>
        <option value="price_jump">price_jump</option>
        <option value="liquidity_shock">liquidity_shock</option>
      </select>
    </div>
    <div class="field">
      <label for="adversary">Adversary</label>
      <select id="adversary">
        <option value="none">None (Regime Default)</option>
        <option value="informed" selected>InformedTraderAdversary</option>
        <option value="inventory">InventoryExploitationAdversary</option>
        <option value="momentum">MomentumAdversary</option>
        <option value="liquidity_shock">LiquidityShockAdversary</option>
        <option value="combined">CombinedAdversarial</option>
      </select>
    </div>
    <div class="field">
      <label for="seed">Seed</label>
      <input id="seed" type="number" value="2001" min="1" max="999999" />
    </div>
    <div class="field">
      <label for="horizon">Horizon (Steps)</label>
      <select id="horizon">
        <option value="300">300</option>
        <option value="500" selected>500</option>
        <option value="800">800</option>
      </select>
    </div>
    <button id="runBtn" onclick="runSim()">Run Live Simulation</button>
    <span id="status" class="sub"></span>
  </section>

  <section class="grid" id="liveMetrics"></section>

  <section class="charts">
    <div class="card">
      <h3>Live Net P&amp;L Curve ($): Adaptive (cyan) vs Baseline (red)</h3>
      <svg id="pnlChart" viewBox="0 0 500 220"></svg>
    </div>
    <div class="card">
      <h3>Live Inventory Trajectory (Units): Adaptive vs Baseline</h3>
      <svg id="invChart" viewBox="0 0 500 220"></svg>
    </div>
    <div class="card">
      <h3>Causal Toxicity Score [0,1] (yellow) &amp; Quoted Spread (cyan)</h3>
      <svg id="toxChart" viewBox="0 0 500 220"></svg>
    </div>
  </section>

  <section class="card" style="margin-bottom: 18px;">
    <h3>Out-of-Sample Benchmark Summary (70 Episodes / Strategy, eval_seeds 2001–2010)</h3>
    <div class="table-wrap"><table id="benchTable"></table></div>
  </section>

  <section class="card">
    <h3>Adversarial Tournament Leaderboard (5 Seeds, 3001–3005)</h3>
    <div class="table-wrap"><table id="tourneyTable"></table></div>
  </section>
</div>

<script>
const SNAPSHOT = {snapshot_json};

function renderTables() {{
  const oos = SNAPSHOT.out_of_sample_summary || {{}};
  const benchRows = Object.entries(oos).map(([name, s]) => `
    <tr>
      <td><strong>${{name}}</strong></td>
      <td>${{s.net_pnl_mean.toFixed(2)}} &plusmn; ${{s.net_pnl_95ci.toFixed(2)}}</td>
      <td>${{s.sharpe_mean.toFixed(2)}}</td>
      <td>$${{s.max_drawdown_mean.toFixed(2)}}</td>
      <td>$${{s.spread_capture_mean.toFixed(2)}}</td>
      <td>$${{s.adverse_selection_loss_mean.toFixed(2)}}</td>
      <td>${{s.risk_violations_total}}</td>
    </tr>`).join('');
  document.getElementById('benchTable').innerHTML = `
    <thead><tr><th>Strategy</th><th>Mean Net P&amp;L ($)</th><th>Mean Sharpe</th><th>Mean MaxDD</th><th>Spread Capture</th><th>Adverse Loss</th><th>Violations</th></tr></thead>
    <tbody>${{benchRows}}</tbody>`;

  const lb = SNAPSHOT.tournament_leaderboard || [];
  const tRows = lb.map(r => `
    <tr>
      <td>${{r.scenario}}</td>
      <td><strong>${{r.agent}}</strong></td>
      <td>$${{Number(r.mean_net_pnl).toFixed(2)}}</td>
      <td>${{Number(r.mean_sharpe).toFixed(2)}}</td>
      <td>$${{Number(r.mean_max_drawdown).toFixed(2)}}</td>
      <td>$${{Number(r.mean_adverse_loss).toFixed(2)}}</td>
      <td>${{r.total_risk_violations}}</td>
    </tr>`).join('');
  document.getElementById('tourneyTable').innerHTML = `
    <thead><tr><th>Scenario</th><th>Agent</th><th>Mean Net P&amp;L</th><th>Mean Sharpe</th><th>Mean MaxDD</th><th>Mean Adv Loss</th><th>Violations</th></tr></thead>
    <tbody>${{tRows}}</tbody>`;
}}

function drawLines(svgId, seriesList, zeroLine = true) {{
  const svg = document.getElementById(svgId);
  const w = 500, h = 220, pad = 16;
  const allVals = seriesList.flatMap(s => s.data.filter(v => v !== null && Number.isFinite(v)));
  if (!allVals.length) {{ svg.innerHTML = ''; return; }}
  let minV = Math.min(...allVals), maxV = Math.max(...allVals);
  if (zeroLine) {{ minV = Math.min(minV, 0); maxV = Math.max(maxV, 0); }}
  if (Math.abs(maxV - minV) < 1e-6) {{ maxV += 1; minV -= 1; }}
  const yOf = v => h - pad - ((v - minV) / (maxV - minV)) * (h - 2 * pad);

  let html = '';
  if (zeroLine) {{
    const y0 = yOf(0);
    html += `<line x1="${{pad}}" y1="${{y0}}" x2="${{w - pad}}" y2="${{y0}}" stroke="#30416d" stroke-dasharray="4 4" />`;
  }}
  for (const s of seriesList) {{
    const n = s.data.length;
    const pts = [];
    for (let i = 0; i < n; i++) {{
      const v = s.data[i];
      if (v === null || !Number.isFinite(v)) continue;
      const x = pad + (i / Math.max(1, n - 1)) * (w - 2 * pad);
      pts.push(`${{x.toFixed(1)}},${{yOf(v).toFixed(1)}}`);
    }}
    if (pts.length > 1) {{
      html += `<polyline fill="none" stroke="${{s.color}}" stroke-width="2" points="${{pts.join(' ')}}" />`;
    }}
  }}
  html += `<text x="8" y="14" fill="#93a4cc" font-size="11">${{maxV.toFixed(2)}}</text>`;
  html += `<text x="8" y="${{h - 4}}" fill="#93a4cc" font-size="11">${{minV.toFixed(2)}}</text>`;
  svg.innerHTML = html;
}}

async function runSim() {{
  const btn = document.getElementById('runBtn');
  const status = document.getElementById('status');
  btn.disabled = true;
  status.textContent = 'Running live LOB simulation...';
  try {{
    const q = new URLSearchParams({{
      regime: document.getElementById('regime').value,
      adversary: document.getElementById('adversary').value,
      seed: document.getElementById('seed').value,
      horizon: document.getElementById('horizon').value,
    }});
    const res = await fetch('/api/simulate?' + q.toString());
    const data = await res.json();
    const am = data.adaptive.metrics;
    const bm = data.baseline.metrics;

    document.getElementById('liveMetrics').innerHTML = `
      <div class="card">
        <h3>Adaptive Net P&amp;L</h3>
        <div class="big ${{am.net_pnl >= 0 ? 'pos' : 'neg'}}">$${{am.net_pnl.toFixed(2)}}</div>
        <div class="sub">vs Baseline $${{bm.net_pnl.toFixed(2)}}</div>
      </div>
      <div class="card">
        <h3>Adverse Selection Loss</h3>
        <div class="big">$${{am.adverse_selection_loss.toFixed(2)}}</div>
        <div class="sub">vs Baseline $${{bm.adverse_selection_loss.toFixed(2)}}</div>
      </div>
      <div class="card">
        <h3>Max Drawdown</h3>
        <div class="big">$${{am.max_drawdown.toFixed(2)}}</div>
        <div class="sub">vs Baseline $${{bm.max_drawdown.toFixed(2)}}</div>
      </div>
      <div class="card">
        <h3>Fills &amp; Avg |Inventory|</h3>
        <div class="big">${{am.fill_count}} fills</div>
        <div class="sub">Avg |Inv| ${{am.avg_abs_inventory.toFixed(2)}} (Baseline ${{bm.avg_abs_inventory.toFixed(2)}}) · Violations: ${{am.risk_violations}}</div>
      </div>`;

    drawLines('pnlChart', [
      {{ data: data.baseline.net_pnl, color: '#ff5964' }},
      {{ data: data.adaptive.net_pnl, color: '#4cc9f0' }},
    ]);
    drawLines('invChart', [
      {{ data: data.baseline.inventory, color: '#ff5964' }},
      {{ data: data.adaptive.inventory, color: '#4cc9f0' }},
    ]);
    drawLines('toxChart', [
      {{ data: data.adaptive.toxicity_score, color: '#ffbe0b' }},
      {{ data: data.adaptive.spread, color: '#4cc9f0' }},
    ]);
    status.textContent = `Completed ${{data.params.horizon}} steps (${{data.params.regime}}, seed=${{data.params.seed}})`;
  }} catch (err) {{
    status.textContent = 'Error: ' + err;
  }} finally {{
    btn.disabled = false;
  }}
}}

renderTables();
runSim();
</script>
</body>
</html>
"""
