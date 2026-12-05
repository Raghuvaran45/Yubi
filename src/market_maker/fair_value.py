"""Causal fair-value and volatility estimation engine."""

from __future__ import annotations

from dataclasses import dataclass
import math

from market_maker.config import FairValueConfig
from market_maker.market_data import MarketState


@dataclass(frozen=True)
class FairValueEstimate:
    fair_value: float
    micro_price: float
    volatility: float
    momentum: float
    trade_flow_signal: float
    uncertainty: float


class FairValueEstimator:
    """Estimates fair value and realized volatility strictly causally."""

    def __init__(self, config: FairValueConfig, initial_price: float = 100.0, base_volatility: float = 0.0012) -> None:
        self.config = config
        self._last_fair_value = float(initial_price)
        self._last_mid = float(initial_price)
        self._ewma_momentum = 0.0
        self._ewma_trade_flow = 0.0
        self._ewma_var = float(base_volatility) ** 2
        self._initialized = False

    def update(self, market: MarketState) -> FairValueEstimate:
        """Compute updated fair value using only market state up to current timestamp."""
        if market.is_stale or market.mid_price <= 0.0 or not math.isfinite(market.mid_price):
            # When data is stale, hold last valid fair value and inflate uncertainty.
            base_vol = math.sqrt(max(self._ewma_var, self.config.min_volatility ** 2))
            stale_mult = 1.0 + 0.25 * min(market.stale_steps, 20)
            vol = min(self.config.max_volatility, base_vol * stale_mult)
            return FairValueEstimate(
                fair_value=self._last_fair_value,
                micro_price=self._last_fair_value,
                volatility=vol,
                momentum=self._ewma_momentum,
                trade_flow_signal=self._ewma_trade_flow,
                uncertainty=vol * self._last_fair_value,
            )

        mid = market.mid_price
        total_top = market.bid_qty + market.ask_qty
        if total_top > 0.0:
            micro_price = (market.best_ask * market.bid_qty + market.best_bid * market.ask_qty) / total_top
        else:
            micro_price = mid

        if self._initialized and self._last_mid > 0.0:
            ret = math.log(mid / self._last_mid)
            self._ewma_momentum = (
                (1.0 - self.config.momentum_ewma_alpha) * self._ewma_momentum
                + self.config.momentum_ewma_alpha * ret
            )
            self._ewma_var = (
                (1.0 - self.config.vol_ewma_alpha) * self._ewma_var
                + self.config.vol_ewma_alpha * (ret ** 2)
            )
        else:
            self._initialized = True

        self._last_mid = mid

        if market.recent_trade_volume > 0.0:
            inst_flow = market.recent_signed_volume / market.recent_trade_volume
        else:
            inst_flow = 0.0
        self._ewma_trade_flow = (
            (1.0 - self.config.trade_flow_alpha) * self._ewma_trade_flow
            + self.config.trade_flow_alpha * inst_flow
        )

        # Blend mid-price with order-book imbalance micro-price, damped momentum, and trade flow.
        imb_fv = (1.0 - self.config.imbalance_weight) * mid + self.config.imbalance_weight * micro_price
        momentum_adj = self.config.momentum_weight * self._ewma_momentum * mid
        flow_adj = self.config.trade_flow_weight * self._ewma_trade_flow * max(market.spread, 1e-4)

        fair_value = max(1e-6, imb_fv + momentum_adj + flow_adj)
        self._last_fair_value = fair_value

        vol = math.sqrt(max(self._ewma_var, 1e-12))
        vol = min(self.config.max_volatility, max(self.config.min_volatility, vol))

        return FairValueEstimate(
            fair_value=fair_value,
            micro_price=micro_price,
            volatility=vol,
            momentum=self._ewma_momentum,
            trade_flow_signal=self._ewma_trade_flow,
            uncertainty=vol * fair_value,
        )
