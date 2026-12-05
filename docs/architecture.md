# System Architecture

## Overview

The `yubi-adversarial-market-maker` system is structured as an event-driven, modular algorithmic trading engine with strict separation between market simulation, market-data ingestion, alpha/fair-value estimation, toxicity detection, quoting strategy, centralized risk management, execution, and accounting.

```text
+-----------------------------------------------------------------------+
|                         MarketSimulator (LOB)                         |
|  - Stochastic true price path P_true(t) across 7 regimes              |
|  - Price-time LimitOrderBook (partial fills, cancels, queue priority) |
|  - Background LPs, uninformed takers, informed snipers, adversaries   |
|  - Submit & cancel latency queues                                     |
+-------------------+-----------------------------------+---------------+
                    | QuoteUpdate / TradeEvent          | ExecutionEvent
                    v                                   v
         +--------------------+              +--------------------+
         |  MarketDataEngine  |              |  ExecutionEngine   |
         |  - Causal state    |              |  - Unique order IDs|
         |  - Invalid/stale   |              |  - Idempotency     |
         |    & OOO guards    |              |  - PENDING_CANCEL  |
         +---------+----------+              +---------+----------+
                   |                                   |
        +----------+----------+                        v
        v                     v              +--------------------+
+---------------+   +----------------+       |  AccountingEngine  |
| FairValueEst. |   | ToxicityEngine |       |  - Cash & avg cost |
| - Microprice  |   | - Flow signal  |       |  - Realized/Unreal.|
| - EWMA vol    |   | - Markout react|       |  - Fees & spread   |
| - Trade flow  |   | - Hysteresis   |       +---------+----------+
+-------+-------+   +-------+--------+                 |
        |                   |                          |
        +---------+---------+--------------------------+
                  v
       +--------------------+
       |  QuotingStrategy   |  (AdaptiveAdversarialMM / InventoryOnlyMM / Baseline)
       +---------+----------+
                 | Desired QuotePlan
                 v
       +--------------------+
       |    RiskManager     |  <-- Centralized, non-bypassable gate
       | - NORMAL / REDUCE  |      Checks worst-case inventory incl. PENDING_CANCEL,
       |   / HALTED states  |      max quote size, notional, open orders, max loss/DD
       +---------+----------+
                 | Approved Orders / Cancellations
                 v
       Latency Queue -> MarketSimulator (LOB)
```

## Key Design Decisions

1. **Zero Look-Ahead Bias**: The simulator generates `true_prices` internally solely for background LP anchoring and informed-trader decisions. The agent receives only public `QuoteUpdate`, `TradeEvent`, and its own `ExecutionEvent`s up to step `t`.
2. **Non-Bypassable Risk Gate**: Every order submission or replacement from any strategy passes through `RiskManager.validate_order`, which computes worst-case post-fill inventory including orders in `PENDING_CANCEL`.
3. **Explicit Cancel-in-Flight Accounting**: `ExecutionEngine` keeps orders in `PENDING_CANCEL` (`is_active = True`) until `OrderCancelAckEvent` arrives, ensuring fills racing with cancellations are never miscounted or double-booked.
4. **Idempotent Event Processing**: Both `ExecutionEngine` (by `event_id`) and `AccountingEngine` (by `fill_id`) maintain deduplication sets so replayed or duplicate events cannot corrupt inventory or fees.
5. **Pluggable Adversaries**: `TournamentRunner` accepts any adversary implementing the `Adversary` protocol (`act(ctx, rng) -> list[AdversaryAction]`) without touching core market-making modules.
