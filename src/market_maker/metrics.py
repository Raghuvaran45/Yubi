"""Quantitative performance, microstructure markout, and risk metric calculations."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy import stats

from market_maker.accounting import FillRecord
from market_maker.config import AppConfig
from market_maker.strategy import MarketMakerAgent, StepRecord


@dataclass(frozen=True)
class EpisodeMetrics:
    agent_name: str
    regime: str
    seed: int
    split: str
    gross_pnl: float
    net_pnl: float
    realized_pnl: float
    unrealized_pnl: float
    total_fees: float
    spread_capture: float
    adverse_selection_loss: float
    inventory_holding_cost: float
    max_drawdown: float
    sharpe_ratio: float
    fill_rate: float
    fill_count: int
    submitted_orders: int
    inventory_utilization_mean: float
    inventory_utilization_max: float
    avg_inventory_signed: float
    avg_abs_inventory: float
    p95_abs_inventory: float
    p99_abs_inventory: float
    avg_quote_to_fill_latency: float
    p50_quote_to_fill_latency: float
    p95_quote_to_fill_latency: float
    markout_1_bps: float
    markout_5_bps: float
    markout_10_bps: float
    mean_toxicity_score: float
    risk_violations: int
    risk_rejections: int
    halted: bool


def compute_episode_metrics(
    agent: MarketMakerAgent,
    config: AppConfig,
    regime: str,
    seed: int,
    split: str = "eval",
) -> EpisodeMetrics:
    """Compute full quantitative performance and microstructure metrics for an episode."""
    hist = agent.history
    if not hist:
        raise ValueError("Cannot compute metrics on empty agent history")

    final = hist[-1]
    equities = np.array([h.equity for h in hist], dtype=np.float64)
    step_pnl = np.diff(equities, prepend=config.simulation.initial_capital)
    pnl_std = float(np.std(step_pnl, ddof=1)) if len(step_pnl) > 1 else 0.0
    sharpe = (
        float(np.mean(step_pnl)) / pnl_std * math.sqrt(len(step_pnl))
        if pnl_std > 1e-9
        else 0.0
    )

    invs = np.array([h.inventory for h in hist], dtype=np.float64)
    abs_invs = np.abs(invs)
    max_inv = max(config.risk.max_abs_inventory, 1e-9)

    latencies = agent.execution.quote_to_fill_latencies
    if latencies:
        lat_arr = np.array(latencies, dtype=np.float64)
        avg_lat = float(np.mean(lat_arr))
        p50_lat = float(np.percentile(lat_arr, 50))
        p95_lat = float(np.percentile(lat_arr, 95))
    else:
        avg_lat = p50_lat = p95_lat = 0.0

    mids_by_ts = {h.timestamp: h.mid_price for h in hist}
    fills = agent.accounting.fills

    m1_bps, m5_bps, m10_bps, adv_loss = _compute_markouts(fills, mids_by_ts)

    submitted = agent.execution.submitted_order_count
    total_quoted_qty = sum(o.quantity for o in agent.execution.orders.values())
    total_filled_qty = sum(f.quantity for f in fills)
    fill_rate = (total_filled_qty / total_quoted_qty) if total_quoted_qty > 0 else 0.0

    tox_scores = [h.toxicity_score for h in hist]

    return EpisodeMetrics(
        agent_name=agent.strategy.name,
        regime=regime,
        seed=seed,
        split=split,
        gross_pnl=final.gross_pnl,
        net_pnl=final.net_pnl,
        realized_pnl=final.realized_pnl,
        unrealized_pnl=final.unrealized_pnl,
        total_fees=final.total_fees,
        spread_capture=final.spread_capture,
        adverse_selection_loss=adv_loss,
        inventory_holding_cost=final.inventory_holding_cost,
        max_drawdown=agent.accounting.max_drawdown,
        sharpe_ratio=sharpe,
        fill_rate=fill_rate,
        fill_count=len(fills),
        submitted_orders=submitted,
        inventory_utilization_mean=float(np.mean(abs_invs)) / max_inv,
        inventory_utilization_max=float(np.max(abs_invs)) / max_inv,
        avg_inventory_signed=float(np.mean(invs)),
        avg_abs_inventory=float(np.mean(abs_invs)),
        p95_abs_inventory=float(np.percentile(abs_invs, 95)),
        p99_abs_inventory=float(np.percentile(abs_invs, 99)),
        avg_quote_to_fill_latency=avg_lat,
        p50_quote_to_fill_latency=p50_lat,
        p95_quote_to_fill_latency=p95_lat,
        markout_1_bps=m1_bps,
        markout_5_bps=m5_bps,
        markout_10_bps=m10_bps,
        mean_toxicity_score=float(np.mean(tox_scores)),
        risk_violations=agent.risk_manager.violation_count,
        risk_rejections=agent.risk_manager.rejection_count,
        halted=agent.risk_manager.state.value == "HALTED",
    )


def _compute_markouts(
    fills: Sequence[FillRecord],
    mids_by_ts: dict[int, float],
) -> tuple[float, float, float, float]:
    """Calculate signed markout in bps at +1, +5, +10 steps and adverse selection dollar loss."""
    if not fills or not mids_by_ts:
        return 0.0, 0.0, 0.0, 0.0

    max_ts = max(mids_by_ts.keys())

    def horizon_markouts(h: int) -> list[float]:
        vals: list[float] = []
        for f in fills:
            target_ts = min(max_ts, f.timestamp + h)
            if target_ts in mids_by_ts and target_ts > f.timestamp:
                mid_future = mids_by_ts[target_ts]
                # Signed markout relative to fill price in bps:
                # positive = price moved in maker's favor; negative = adverse selection.
                bps = float(f.side) * (mid_future - f.price) / f.price * 1e4
                vals.append(bps)
        return vals

    m1 = horizon_markouts(1)
    m5 = horizon_markouts(5)
    m10 = horizon_markouts(10)

    # Dollar adverse selection loss measured at +5 steps relative to mid_at_fill.
    adv_dollar = 0.0
    for f in fills:
        target_ts = min(max_ts, f.timestamp + 5)
        if target_ts in mids_by_ts:
            mid_future = mids_by_ts[target_ts]
            # Adverse move from fill-time mid against the maker's side.
            move_for_maker = float(f.side) * (mid_future - f.mid_price_at_fill) * f.quantity
            if move_for_maker < 0:
                adv_dollar += -move_for_maker

    return (
        float(np.mean(m1)) if m1 else 0.0,
        float(np.mean(m5)) if m5 else 0.0,
        float(np.mean(m10)) if m10 else 0.0,
        adv_dollar,
    )


def confidence_interval_95(values: Sequence[float]) -> tuple[float, float, float]:
    """Return (mean, std, half_width_95) using Student-t distribution."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    if n == 1:
        return mean, 0.0, 0.0
    std = float(np.std(arr, ddof=1))
    se = std / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return mean, std, t_crit * se
