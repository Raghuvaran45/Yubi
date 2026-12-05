# Yubi Adversarial Market-Making Agent (`yubi-adversarial-market-maker`)

- **Live Vercel Dashboard**: https://yubi-alpha.vercel.app (and https://yubi-kanyarasi-eed3.vercel.app)
- **GitHub Repository**: https://github.com/charansaigadi007-netizen/yubi

A modular, event-driven automated market-making system engineered in Python 3.12 to generate competitive two-sided liquidity while defending against adverse selection, toxic order flow, inventory accumulation, and adversarial trading strategies.

## 1. Project Overview

Market makers earn the bid-ask spread from uninformed order flow while facing adverse selection from informed traders, momentum sweeps, and inventory risk. This repository provides:

- **Causal Market Data & Fair-Value Engine**: Sanitizes out-of-order, stale, missing, and invalid market updates; estimates fair value from micro-price, order-book imbalance, damped momentum, and EWMA realized volatility without look-ahead bias.
- **Price-Time Priority Limit Order Book Simulator**: Models background liquidity providers, spread-sensitive uninformed takers, informed snipers, and pluggable adversarial traders across 7 market regimes with explicit submit/cancel latency queues.
- **Order-Flow Toxicity Engine**: Separates prospective flow toxicity (aggressor imbalance, large-trade anomalies, arrival intensity spikes, book imbalance) from reactive post-fill adverse markouts, smoothed with a 3-state hysteresis machine (`LOW`, `ELEVATED`, `TOXIC`).
- **Adaptive Avellaneda–Stoikov Strategy**: Computes inventory-adjusted reservation prices, dynamic volatility/liquidity/toxicity spreads, directional quote skew, and size throttling, benchmarked against an `InventoryOnlyMM` ablation and a `BaselineFixedSpread` strategy.
- **Non-Bypassable Risk Manager & Idempotent Execution/Accounting**: Enforces worst-case inventory limits (including `PENDING_CANCEL` exposure), order notional, open-order caps, and emergency session-loss/drawdown halts.

## 2. Architecture Diagram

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

See [docs/architecture.md](docs/architecture.md) for full component details.

## 3. Execution Flow

At each discrete simulation step `t`:
1. `MarketSimulator.step(t)` delivers due latency-queue cancellations/submissions (`post_only=True` for passive MM quotes), replenishes passive background LP depth, and executes uninformed, informed, and adversarial market orders against the LOB.
2. `MarketMakerAgent.on_step(t, ...)` processes execution events (`OrderAck`, `OrderReject`, `OrderFill`, `OrderCancelAck`) idempotently in `ExecutionEngine` and `AccountingEngine`.
3. `MarketDataEngine` ingests sanitized quotes/trades and advances staleness state.
4. `RiskManager` marks inventory to market and updates `NORMAL` / `RISK_REDUCTION` / `HALTED` state.
5. `FairValueEstimator` and `ToxicityEngine` compute causal `S(t)`, `sigma(t)`, `toxicity_score`, and `threat_direction`.
6. The quoting strategy produces a `QuotePlan`; `RiskManager` mandates cancellations for any policy-violating orders and validates every replacement order against worst-case post-fill inventory before dispatching to the simulator latency queue.

## 4. Mathematical Formulation

- **Reservation Price**: `r(t) = S(t) - q(t) * gamma * sigma_p^2(t) * tau - (q(t) / q_max) * 3 * tick`
- **Dynamic Half-Spread**: Scales the Avellaneda–Stoikov base spread `0.5 * gamma * sigma_p^2 * tau + (1/gamma) * ln(1 + gamma/kappa)` by realized volatility expansion, top-of-book depth depletion, causal toxicity score `T(t)`, and data staleness, plus directional toxicity skew.
- **Accounting Identity**: At every step, `equity = cash + inventory * mark_price = initial_capital + realized_pnl + unrealized_pnl - total_fees`.

See [docs/mathematical_formulation.md](docs/mathematical_formulation.md) for full derivations.

## 5. Installation

### Local Python 3.12 Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --no-cache-dir -r requirements-lock.txt
```

### Docker Setup

```bash
docker build -t yubi-mm .
docker run --rm -v "$(pwd)/results:/app/results" yubi-mm
```

## 6. One-Command Execution & Commands

```bash
make run         # Loads config/default.yaml, runs benchmark + tournament, generates reports (< 1 min)
make test        # Runs full pytest + Hypothesis unit & invariant suite
make benchmark   # Regenerates benchmark CSV/JSON/PNG outputs
make tournament  # Runs adversarial tournament and saves results/tournament.csv
make clean       # Clears generated artifacts and caches
```

Individual episode inspection:

```bash
PYTHONPATH=src python scripts/run_simulation.py --regime normal --seed 2001 --strategy adaptive
```

## 7. Sample Output

```text
[1/4] Running multi-regime benchmark (dev=5 seeds, eval=10 seeds)...
[2/4] Running adversarial tournament (5 seeds)...
[3/4] Generating reports and visualizations in results/...
[4/4] Performance Summary (Out-of-Sample):
  - AdaptiveAdversarialMM    | Net P&L:   -25.09 +/-  23.32 | Sharpe:   0.05 | MaxDD:   58.54 | Violations: 0
  - BaselineFixedSpread      | Net P&L:   -71.89 +/-  18.10 | Sharpe:  -1.70 | MaxDD:  107.06 | Violations: 0
  - InventoryOnlyMM          | Net P&L:   -65.36 +/-  24.49 | Sharpe:  -1.01 | MaxDD:   99.35 | Violations: 0
```

## 8. Empirical Performance Results (Out-of-Sample)

Aggregated over 70 out-of-sample episodes per strategy (`eval_seeds`: 2001–2010 across 7 regimes; horizon 1,200 steps; initial capital $100,000; maker fee 0.5 bps):

| Strategy | Mean Net P&L ($) | 95% CI ($) | Mean Sharpe | Mean Max DD ($) | Mean Adverse Loss ($) | Risk Violations |
|---|---:|---:|---:|---:|---:|---:|
| `AdaptiveAdversarialMM` | **-25.09** | ±23.32 | **0.05** | **58.54** | **80.78** | **0** |
| `InventoryOnlyMM` (Ablation) | -65.36 | ±24.49 | -1.01 | 99.35 | 222.93 | 0 |
| `BaselineFixedSpread` | -71.89 | ±18.10 | -1.70 | 107.06 | 430.89 | 0 |

Per-regime out-of-sample Net P&L ($):
- **`normal`**: Adaptive **+12.51** (Sharpe +1.62) vs Baseline -34.42 (Sharpe -1.29)
- **`low_liquidity`**: Adaptive **+35.90** (Sharpe +3.37) vs Baseline +8.09 (Sharpe +0.34)
- **`trending`**: Adaptive **-8.10** (MaxDD 25.42) vs Baseline -136.61 (MaxDD 143.78)
- **`adversarial_informed`**: Adaptive **-28.53** (AdvLoss 79.28) vs Baseline -103.62 (AdvLoss 432.24)
- **`high_volatility`**: Adaptive **-37.77** (MaxDD 64.33) vs Baseline -113.99 (MaxDD 172.05)
- **`price_jump`**: Adaptive **-55.63** vs Baseline -65.99
- **`liquidity_shock`**: Adaptive -93.99 vs Baseline -56.69 (see Known Limitations)

Adversarial tournament (5 out-of-sample seeds `3001–3005`, mean Net P&L $):
- `InformedTrader`: Adaptive **-8.17** (Sharpe -0.30, MaxDD 29.11) vs Baseline -197.55 (Sharpe -4.37, MaxDD 207.93)
- `InventoryExploitation`: Adaptive **-5.74** (Sharpe -0.05, MaxDD 37.11) vs Baseline -99.47 (Sharpe -0.94, MaxDD 172.02)
- `MomentumSweep`: Adaptive **-11.69** (Sharpe -0.77, MaxDD 27.47) vs Baseline -145.52 (Sharpe -4.61, MaxDD 156.32)
- `CombinedAdversarial`: Adaptive **-32.25** (Sharpe -1.16, MaxDD 52.13) vs Baseline -120.82 (Sharpe -2.26, MaxDD 137.65)
- `LiquidityShock`: Adaptive -208.82 vs Baseline -151.46

Generated artifacts in `results/`: `summary.json`, `benchmark.csv`, `tournament.csv`, `equity_curve.png`, `inventory_curve.png`, `toxicity_analysis.png`.

## 9. Known Limitations

1. **Liquidity-Vacuum Vulnerability**: In `liquidity_shock` when background LPs withdraw 100% of depth (`BG_LP` canceled), the adaptive agent remains the sole quoting participant and can absorb correlated sweeps before toxicity EWMA saturates. Adding an explicit minimum-book-depth circuit breaker to pull quotes during total depth vacuums is a natural extension.
2. **Discrete-Step Latency Model**: Exchange latency is modeled in integer simulation steps (`submit_latency_steps`, `cancel_latency_steps`) rather than continuous sub-millisecond timestamps.
3. **Docker Runtime Verification**: The `Dockerfile` and pinned `requirements-lock.txt` are provided for reproducible container builds, though `docker` CLI/daemon was not installed on the local development host to execute `docker build` directly.
