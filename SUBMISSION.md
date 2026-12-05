# Technical Report: Problem 3 – Adversarial Market-Making Agent

**Submission Header:** Problem 3 – Adversarial Market-Making Agent  
**Candidate Name:** Raya Raghuvaran  
**Institution & Roll Identifier:** VIT-AP | 23BCE9386  
**GitHub Repository Link:** https://github.com/Raghuvaran45/Yubi  
**Live Deployment Link:** https://yubi-adversarial-market-making-agent-ho8tt6ci0.vercel.app/  
**Target Commit Hash:** Frozen HEAD on `main` (submitted via portal)    

## 1. Problem Definition
Automated market makers earn the bid-ask spread by posting continuous two-sided quotes, but lose capital to adverse selection from informed order flow, inventory accumulation during trends, and sudden liquidity shocks. The objective is a deterministic, non-overfitted Python 3.12 market-making system that adapts quotes causally, enforces hard risk limits under latency, and beats a fixed-spread baseline across unseen regimes and adversaries.

## 2. Solution Approach & Use Case
**Workflow:** (1) Configure parameters in `config/default.yaml` or `config/stress.yaml`; (2) Run `make run` (or open the Vercel dashboard) to simulate a limit order book across 7 regimes and 5 tournament scenarios; (3) Inspect metrics, `results/summary.json`, CSV leaderboards, and equity/inventory/toxicity charts.  
**Trade-off rationale:** We chose causal microstructure signals plus Avellaneda–Stoikov control over deep RL so quoting stays deterministic, zero-look-ahead, defensible live, and immune to training overfitting.

## 3. User Interface Design
Provides a CLI (`make run`, `make test`, `make tournament`, `scripts/run_simulation.py`) generating Matplotlib diagnostics (`equity_curve.png`, `inventory_curve.png`, `toxicity_analysis.png`) and a Python 3.12 WSGI web dashboard ([wsgi.py](wsgi.py)) with live SVG charts and interactive simulation via `/api/simulate`.

## 4. System Architecture & Technical Approach
**Mathematical formulation:** Causal fair value blends mid-price $M_t$, micro-price $P^{\text{micro}}_t$, damped EWMA return momentum $m_t$, and trade-flow imbalance $f_t$:
$$S_t = (1-w_{\text{imb}})M_t + w_{\text{imb}}P^{\text{micro}}_t + w_m m_t M_t + w_f f_t s_t$$
Reservation price combines Avellaneda–Stoikov inventory risk with bounded limit urgency:
$$r_t = S_t - q_t \gamma \sigma_{p,t}^2 \tau - \frac{q_t}{q_{\max}} \cdot 3\delta_{\text{tick}}$$
Dynamic half-spread scales $\frac{1}{2}\gamma\sigma_{p,t}^2\tau + \frac{1}{\gamma}\ln(1+\frac{\gamma}{\kappa})$ by realized volatility expansion, depth depletion, and causal toxicity $T_t \in [0,1]$, plus directional skew away from the threatened side. `ToxicityEngine` separates prospective flow signals (aggressor imbalance, large-trade $z$-score, intensity spike, book imbalance) from reactive past-fill adverse markouts via a 3-state hysteresis machine (`LOW`, `ELEVATED`, `TOXIC`).  
**Data structures:** `LimitOrderBook` uses price-keyed `deque` queues (FIFO price-time priority), `MarketSimulator` uses a `heapq` latency queue, `MarketDataEngine` uses bounded `deque` windows, and `ExecutionEngine` uses an $O(1)$ `_active_orders` map—completing 365 1,200-step episodes in ~50s.

## 5. Invariants, Concurrency & Edge Conditions
Verified by 26 tests (`tests/test_invariants.py`, Hypothesis property tests in `tests/test_accounting.py`, WSGI tests):
1. Worst-case inventory (including `PENDING_CANCEL`) never exceeds `max_abs_inventory`.
2. `HALTED` cancels active orders and blocks all new orders.
3. Duplicate `event_id`/`fill_id` events are idempotently ignored.
4. `cash + inventory * mark_price == initial_capital + net_pnl` holds within $10^{-6}$.
5. Perturbing future prices $P_{\text{true}}(t+1\dots T)$ yields identical quotes through $t$.
6. Orders obey positive/finite price, size, notional, and max-spread limits.
7. Cancels stay exposed in `PENDING_CANCEL` until `OrderCancelAckEvent`.
8. Stale, missing, NaN, crossed, or out-of-order updates keep quoting operational.
9. `config/stress.yaml` passes with zero violations.
10. Identical seeds produce identical histories.

## 6. Empirical Benchmarks & Performance Metrics
Environment: Python 3.12.14, NumPy 2.5.5, Pandas 3.1.2, SciPy 1.18.1; `horizon=1200`, `capital=$100k`, `maker_fee=0.5 bps`, `taker_fee=2.0 bps`, `latency=1 step`. Out-of-sample (`eval_seeds` 2001–2010, 7 regimes, 70 episodes/agent; `make run` ~50s):
- **Aggregate:** `AdaptiveAdversarialMM` achieves Net P&L **-\$25.09 ± \$23.32** (Sharpe **+0.05**, MaxDD **\$58.54**, Adverse Loss **\$80.78**, 0 violations), beating `InventoryOnlyMM` (-\$65.36, Sharpe -1.01, MaxDD \$99.35, AdvLoss \$222.93) and `BaselineFixedSpread` (-\$71.89, Sharpe -1.70, MaxDD \$107.06, AdvLoss \$430.89).
- **Positive Regimes:** `normal` (**+\$12.51**, Sharpe +1.62 vs -\$34.42) and `low_liquidity` (**+\$35.90**, Sharpe +3.37 vs +\$8.09).
- **Tournament (5 seeds):** Beats Baseline in `InformedTrader` (-\$8.17 vs -\$197.55), `InventoryExploitation` (-\$5.74 vs -\$99.47), `MomentumSweep` (-\$11.69 vs -\$145.52), and `CombinedAdversarial` (-\$32.25 vs -\$120.82); lags in `LiquidityShock` (-\$208.82 vs -\$151.46).

## 7. Trade-Off Analysis & Scalability Limits
Widening spreads and pulling exposed quotes cuts adverse selection by 81% (\$80.78 vs \$430.89), trading off lower spread capture (\$44.63 vs \$138.57). Under total background LP withdrawal (`LiquidityShock`), re-centering on distorted 1-sided books hurts without a minimum-depth circuit breaker. At **10× scale**, Python object allocation in `LimitOrderBook` and single-process sequential runs become bottlenecks; remediation is Cython/Rust LOB matching, incremental rolling stats, and `multiprocessing` across seeds.

## 8. AI Assistance Audit Log
Antigravity AI (Gemini) assisted with module scaffolding, tests, and the WSGI dashboard; all code was reviewed and validated via `pytest` and end-to-end runs. **Real bugs fixed:**
1. *Dropped Fills & Zombie `PENDING_CANCEL` Orders:* Early runs stalled after 30 orders (2,370 risk rejections) because `_replenish_background_book` omitted `post_only=True` and discarded `OrderFillEvent`s when crossing stale MM bids, leaving 6 zombie `PENDING_CANCEL` orders blocking `max_open_orders`. Fixed via `post_only=True` and FIFO latency handling.
2. *Ternary Precedence & O(N) Scan:* Fixed an empty-dict `ValueError` in `add_limit_order` and replaced O(N) `active_orders()` scans with an O(1) `_active_orders` dict.
