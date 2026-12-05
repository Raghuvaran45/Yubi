"""Tests for causal ToxicityEngine, signal separation, and hysteresis."""

from __future__ import annotations

from market_maker.accounting import FillRecord
from market_maker.config import ToxicityConfig
from market_maker.market_data import MarketDataEngine, QuoteUpdate, Side, TradeEvent
from market_maker.toxicity import ToxicityEngine, ToxicityRegime


def test_toxicity_detects_toxic_buy_flow_with_hysteresis() -> None:
    cfg = ToxicityConfig(
        window_size=20,
        ewma_alpha=0.5,
        enter_elevated=0.40,
        exit_elevated=0.25,
        enter_toxic=0.65,
        exit_toxic=0.45,
        min_dwell_steps=2,
    )
    tox = ToxicityEngine(cfg, base_volatility=0.001)
    md = MarketDataEngine(initial_price=100.0, trade_window=20)

    # Baseline calm trades
    for t in range(1, 10):
        md.update_quote(QuoteUpdate(t, 99.98, 100.02, 20.0, 20.0), current_time=t)
        side = Side.BUY if t % 2 == 0 else Side.SELL
        md.update_trade(TradeEvent(t, 100.0, 2.0, side, f"T{t}"), current_time=t)
        st = tox.update(md.advance_time(t), [])

    assert st.regime == ToxicityRegime.LOW

    # Sudden one-sided large aggressive BUY burst + skewed book imbalance
    for t in range(10, 18):
        md.update_quote(QuoteUpdate(t, 99.98, 100.02, 60.0, 3.0), current_time=t)
        md.update_trade(TradeEvent(t, 100.02, 25.0, Side.BUY, f"TB{t}"), current_time=t)
        md.update_trade(TradeEvent(t, 100.02, 20.0, Side.BUY, f"TB2{t}"), current_time=t)
        st = tox.update(md.advance_time(t), [])

    assert st.flow_toxicity_score > 0.6
    assert st.threat_direction > 0.4
    assert st.regime in (ToxicityRegime.ELEVATED, ToxicityRegime.TOXIC)


def test_causal_markout_reaction_separation() -> None:
    cfg = ToxicityConfig(flow_weight=0.5, markout_weight=0.5)
    tox = ToxicityEngine(cfg, base_volatility=0.001)
    md = MarketDataEngine(initial_price=100.0)
    md.update_quote(QuoteUpdate(1, 99.98, 100.02, 20.0, 20.0), current_time=1)
    st_before = tox.update(md.advance_time(1), [])

    # Past fill: sold at 100.02 at t=1, then price jumped to 100.25 at t=4 (adverse to our short!)
    past_fill = FillRecord("F1", "O1", timestamp=1, side=Side.SELL, price=100.02, quantity=5.0, fee=0.02, mid_price_at_fill=100.0, spread_capture=0.1)
    md.update_quote(QuoteUpdate(4, 100.23, 100.27, 20.0, 20.0), current_time=4)
    st_after = tox.update(md.advance_time(4), [past_fill])

    assert st_after.markout_reaction_score > st_before.markout_reaction_score
    assert st_after.markout_reaction_score > 0.3
