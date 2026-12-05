"""Configuration schema, YAML loading, and validation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class SimulationConfig:
    horizon_steps: int = 1200
    dt: float = 1.0
    initial_price: float = 100.0
    tick_size: float = 0.01
    initial_capital: float = 100000.0
    maker_fee_bps: float = 0.5
    taker_fee_bps: float = 2.0
    submit_latency_steps: int = 1
    cancel_latency_steps: int = 1
    dev_seeds: tuple[int, ...] = (1001, 1002, 1003, 1004, 1005)
    eval_seeds: tuple[int, ...] = (2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010)
    tournament_seeds: tuple[int, ...] = (3001, 3002, 3003, 3004, 3005)


@dataclass(frozen=True)
class MarketConfig:
    base_volatility: float = 0.0012
    background_spread_ticks: int = 8
    background_levels: int = 5
    background_level_size: float = 20.0
    uninformed_arrival_rate: float = 1.6
    spread_sensitivity_kappa: float = 14.0
    informed_arrival_prob: float = 0.14
    informed_lookahead_steps: int = 3
    informed_size_mean: float = 12.0
    stale_data_max_age_steps: int = 5


@dataclass(frozen=True)
class FairValueConfig:
    imbalance_weight: float = 0.35
    momentum_ewma_alpha: float = 0.15
    momentum_weight: float = 0.08
    vol_ewma_alpha: float = 0.08
    min_volatility: float = 0.0003
    max_volatility: float = 0.05
    trade_flow_alpha: float = 0.25
    trade_flow_weight: float = 0.02


@dataclass(frozen=True)
class ToxicityConfig:
    window_size: int = 25
    ewma_alpha: float = 0.25
    large_trade_z_threshold: float = 2.0
    intensity_spike_ratio: float = 2.0
    markout_horizon_steps: int = 3
    flow_weight: float = 0.65
    markout_weight: float = 0.35
    enter_elevated: float = 0.42
    exit_elevated: float = 0.30
    enter_toxic: float = 0.68
    exit_toxic: float = 0.50
    min_dwell_steps: int = 3


@dataclass(frozen=True)
class StrategyConfig:
    gamma: float = 0.008
    kappa: float = 22.0
    horizon_tau: float = 15.0
    base_quote_size: float = 10.0
    min_quote_size: float = 2.0
    min_half_spread_ticks: int = 2
    max_half_spread_ticks: int = 40
    volatility_spread_mult: float = 1.8
    toxicity_spread_mult: float = 2.8
    toxicity_skew_mult: float = 2.0
    liquidity_spread_mult: float = 0.75
    requote_threshold_ticks: int = 1
    baseline_half_spread_ticks: int = 3
    baseline_quote_size: float = 10.0


@dataclass(frozen=True)
class RiskConfig:
    max_abs_inventory: float = 80.0
    soft_inventory_ratio: float = 0.55
    max_quote_size: float = 25.0
    max_open_orders: int = 6
    max_order_notional: float = 5000.0
    max_permitted_spread_bps: float = 250.0
    max_session_loss: float = 1200.0
    max_drawdown: float = 1500.0
    holding_cost_bps_per_step: float = 0.02


@dataclass(frozen=True)
class AppConfig:
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    market: MarketConfig = field(default_factory=MarketConfig)
    fair_value: FairValueConfig = field(default_factory=FairValueConfig)
    toxicity: ToxicityConfig = field(default_factory=ToxicityConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)

    def validate(self) -> None:
        if self.simulation.horizon_steps <= 0:
            raise ValueError("horizon_steps must be positive")
        if self.simulation.tick_size <= 0 or self.simulation.initial_price <= 0:
            raise ValueError("tick_size and initial_price must be positive")
        if self.simulation.initial_capital <= 0:
            raise ValueError("initial_capital must be positive")
        if self.simulation.submit_latency_steps < 0 or self.simulation.cancel_latency_steps < 0:
            raise ValueError("latencies must be non-negative")
        if not (0.0 <= self.toxicity.exit_elevated < self.toxicity.enter_elevated < 1.0):
            raise ValueError("Invalid elevated toxicity hysteresis thresholds")
        if not (0.0 <= self.toxicity.exit_toxic < self.toxicity.enter_toxic <= 1.0):
            raise ValueError("Invalid toxic hysteresis thresholds")
        if self.strategy.min_half_spread_ticks <= 0 or self.strategy.max_half_spread_ticks < self.strategy.min_half_spread_ticks:
            raise ValueError("Invalid half-spread tick bounds")
        if self.risk.max_abs_inventory <= 0 or self.risk.max_quote_size <= 0:
            raise ValueError("Risk inventory and quote size limits must be positive")
        if self.risk.max_open_orders < 2:
            raise ValueError("max_open_orders must be at least 2 for two-sided quoting")
        if self.risk.max_session_loss <= 0 or self.risk.max_drawdown <= 0:
            raise ValueError("Loss and drawdown limits must be positive")


def _build_section(cls: type[Any], raw: dict[str, Any] | None) -> Any:
    if not raw:
        return cls()
    converted = {}
    for k, v in raw.items():
        if isinstance(v, list):
            converted[k] = tuple(v)
        else:
            converted[k] = v
    return cls(**converted)


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load configuration from YAML, falling back to defaults if path is None."""
    if path is None:
        cfg = AppConfig()
        cfg.validate()
        return cfg

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg = AppConfig(
        simulation=_build_section(SimulationConfig, raw.get("simulation")),
        market=_build_section(MarketConfig, raw.get("market")),
        fair_value=_build_section(FairValueConfig, raw.get("fair_value")),
        toxicity=_build_section(ToxicityConfig, raw.get("toxicity")),
        strategy=_build_section(StrategyConfig, raw.get("strategy")),
        risk=_build_section(RiskConfig, raw.get("risk")),
    )
    cfg.validate()
    return cfg
