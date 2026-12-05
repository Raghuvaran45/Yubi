"""Causal order-flow toxicity and adverse-selection detection engine."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import StrEnum
import math

import numpy as np

from market_maker.accounting import FillRecord
from market_maker.config import ToxicityConfig
from market_maker.market_data import MarketState, TradeEvent


class ToxicityRegime(StrEnum):
    LOW = "LOW"
    ELEVATED = "ELEVATED"
    TOXIC = "TOXIC"


@dataclass(frozen=True)
class ToxicityState:
    timestamp: int
    toxicity_score: float
    flow_toxicity_score: float
    markout_reaction_score: float
    threat_direction: float  # [-1, +1]: +1 threatens ask (buy flow), -1 threatens bid (sell flow)
    aggressor_imbalance: float
    large_order_score: float
    intensity_spike_score: float
    book_imbalance_score: float
    regime: ToxicityRegime


class ToxicityEngine:
    """Computes interpretable, causal order-flow toxicity with hysteresis."""

    def __init__(self, config: ToxicityConfig, base_volatility: float = 0.0012) -> None:
        self.config = config
        self._base_vol = max(base_volatility, 1e-6)
        self._trade_sizes: deque[float] = deque(maxlen=max(config.window_size * 2, 20))
        self._intensities: deque[float] = deque(maxlen=max(config.window_size * 2, 20))
        self._seen_trade_ids: set[str] = set()

        self._ewma_score = 0.0
        self._ewma_direction = 0.0
        self._regime = ToxicityRegime.LOW
        self._steps_in_regime = 0

    def update(self, market: MarketState, recent_fills: list[FillRecord]) -> ToxicityState:
        """Update toxicity metrics strictly causally using observations up to market.timestamp."""
        # Record newly seen public trades for rolling size baseline.
        for tr in market.recent_trades:
            tid = tr.trade_id or f"{tr.timestamp}-{tr.price}-{tr.quantity}"
            if tid not in self._seen_trade_ids:
                self._seen_trade_ids.add(tid)
                self._trade_sizes.append(tr.quantity)
                if len(self._seen_trade_ids) > 2000:
                    # Keep bounded memory while preserving recent IDs.
                    self._seen_trade_ids = set(
                        t.trade_id or f"{t.timestamp}-{t.price}-{t.quantity}"
                        for t in market.recent_trades
                    )

        self._intensities.append(market.trade_intensity)

        # 1. Predictive / contemporaneous flow signals:
        # 1a. Signed aggressor-side imbalance (VPIN-like).
        if market.recent_trade_volume > 0.0:
            signed_ratio = market.recent_signed_volume / market.recent_trade_volume
            aggressor_imbalance = abs(signed_ratio)
        else:
            signed_ratio = 0.0
            aggressor_imbalance = 0.0

        # 1b. Order-book imbalance extremity.
        book_imbalance_score = min(1.0, abs(market.imbalance))

        # 1c. Unusually large market orders relative to rolling trade size distribution.
        large_order_score = self._compute_large_order_score(market.recent_trades)

        # 1d. Trade intensity burst relative to rolling mean intensity.
        intensity_spike_score = self._compute_intensity_score(market.trade_intensity)

        flow_toxicity_score = min(
            1.0,
            max(
                0.0,
                0.35 * aggressor_imbalance
                + 0.25 * large_order_score
                + 0.20 * intensity_spike_score
                + 0.20 * book_imbalance_score,
            ),
        )

        # 2. Reactive signals (explicitly separated from predictive flow signals):
        # 2a. Causal realized adverse markouts on the agent's own past fills.
        adverse_markout_score = self._compute_causal_markout_score(market, recent_fills)
        # 2b. Volatility burst relative to baseline.
        vol_ratio = market.realized_volatility / self._base_vol
        vol_burst_score = min(1.0, max(0.0, (vol_ratio - 1.5) / 2.5))

        markout_reaction_score = min(
            1.0,
            max(0.0, 0.65 * adverse_markout_score + 0.35 * vol_burst_score),
        )

        raw_score = (
            self.config.flow_weight * flow_toxicity_score
            + self.config.markout_weight * markout_reaction_score
        )
        raw_score = min(1.0, max(0.0, raw_score))

        alpha = self.config.ewma_alpha
        self._ewma_score = (1.0 - alpha) * self._ewma_score + alpha * raw_score

        # Threat direction combines aggressor flow and book imbalance.
        raw_dir = 0.65 * signed_ratio + 0.35 * market.imbalance
        self._ewma_direction = (1.0 - alpha) * self._ewma_direction + alpha * raw_dir
        threat_direction = max(-1.0, min(1.0, self._ewma_direction))

        regime = self._update_regime_with_hysteresis(self._ewma_score)

        return ToxicityState(
            timestamp=market.timestamp,
            toxicity_score=self._ewma_score,
            flow_toxicity_score=flow_toxicity_score,
            markout_reaction_score=markout_reaction_score,
            threat_direction=threat_direction,
            aggressor_imbalance=aggressor_imbalance,
            large_order_score=large_order_score,
            intensity_spike_score=intensity_spike_score,
            book_imbalance_score=book_imbalance_score,
            regime=regime,
        )

    def _compute_large_order_score(self, recent_trades: tuple[TradeEvent, ...]) -> float:
        if len(self._trade_sizes) < 5 or not recent_trades:
            return 0.0
        arr = np.fromiter(self._trade_sizes, dtype=np.float64)
        mean_sz = float(np.mean(arr))
        std_sz = float(np.std(arr))
        latest_max = max(t.quantity for t in recent_trades[-3:])
        if std_sz < 1e-6:
            ratio = latest_max / max(mean_sz, 1e-6)
            return min(1.0, max(0.0, (ratio - 1.5) / 2.5))
        z = (latest_max - mean_sz) / std_sz
        return min(1.0, max(0.0, (z - 0.5) / max(self.config.large_trade_z_threshold, 0.5)))

    def _compute_intensity_score(self, current_intensity: float) -> float:
        if len(self._intensities) < 5:
            return 0.0
        baseline = float(np.mean(self._intensities))
        if baseline <= 1e-6:
            return min(1.0, current_intensity / 2.0)
        ratio = current_intensity / baseline
        return min(1.0, max(0.0, (ratio - 1.0) / max(self.config.intensity_spike_ratio - 1.0, 0.25)))

    def _compute_causal_markout_score(
        self,
        market: MarketState,
        recent_fills: list[FillRecord],
    ) -> float:
        if not recent_fills or market.mid_price <= 0.0:
            return 0.0
        # Evaluate only fills strictly in the past (t_fill < t_now) within a recent causal window.
        window_fills = [
            f
            for f in recent_fills[-15:]
            if 1 <= (market.timestamp - f.timestamp) <= max(10, self.config.markout_horizon_steps * 3)
        ]
        if not window_fills:
            return 0.0

        adverse_bps_list: list[float] = []
        for f in window_fills:
            # Signed markout: positive if price moved in our favor, negative if adverse.
            signed_markout = float(f.side) * (market.mid_price - f.price) / f.price * 1e4
            adverse_bps = max(0.0, -signed_markout)
            adverse_bps_list.append(adverse_bps)

        mean_adverse_bps = float(np.mean(adverse_bps_list))
        # Scale ~15 bps of adverse markout to score 1.0.
        return min(1.0, mean_adverse_bps / 15.0)

    def _update_regime_with_hysteresis(self, score: float) -> ToxicityRegime:
        self._steps_in_regime += 1
        if self._steps_in_regime < self.config.min_dwell_steps:
            return self._regime

        prev = self._regime
        if self._regime == ToxicityRegime.LOW:
            if score >= self.config.enter_toxic:
                self._regime = ToxicityRegime.TOXIC
            elif score >= self.config.enter_elevated:
                self._regime = ToxicityRegime.ELEVATED
        elif self._regime == ToxicityRegime.ELEVATED:
            if score >= self.config.enter_toxic:
                self._regime = ToxicityRegime.TOXIC
            elif score <= self.config.exit_elevated:
                self._regime = ToxicityRegime.LOW
        elif self._regime == ToxicityRegime.TOXIC:
            if score <= self.config.exit_toxic:
                self._regime = (
                    ToxicityRegime.ELEVATED
                    if score >= self.config.exit_elevated
                    else ToxicityRegime.LOW
                )

        if self._regime != prev:
            self._steps_in_regime = 0
        return self._regime
