# Mathematical Formulation

## 1. Causal Fair-Value Estimation

Given top-of-book bid $B_t$, ask $A_t$, bid quantity $Q^b_t$, and ask quantity $Q^a_t$, the mid-price is $M_t = \frac{1}{2}(B_t + A_t)$ and spread is $s_t = A_t - B_t$.

The volume-weighted micro-price is:

$$P^{\text{micro}}_t = \frac{A_t Q^b_t + B_t Q^a_t}{Q^b_t + Q^a_t}$$

Short-term log-return momentum $m_t$ and variance $\sigma_t^2$ are updated causally via EWMA:

$$r_t = \ln\left(\frac{M_t}{M_{t-1}}\right), \qquad m_t = (1-\alpha_m)m_{t-1} + \alpha_m r_t, \qquad \sigma_t^2 = (1-\alpha_v)\sigma_{t-1}^2 + \alpha_v r_t^2$$

The estimated fair value $S_t$ blends mid-price, micro-price, damped momentum, and smoothed trade-flow imbalance $f_t$:

$$S_t = (1 - w_{\text{imb}}) M_t + w_{\text{imb}} P^{\text{micro}}_t + w_m m_t M_t + w_f f_t s_t$$

When market data is stale, $S_t$ holds the last valid estimate while $\sigma_t$ is scaled upward with staleness age.

## 2. Inventory-Aware Reservation Price and Dynamic Spread

Following Avellaneda–Stoikov (2008), let $q_t$ be current inventory, $\gamma > 0$ be inventory risk aversion, $\sigma_{p,t} = \sigma_t S_t$ be dollar price volatility, and $\tau$ be effective horizon. The reservation price is:

$$r_t = S_t - q_t \, \gamma \, \sigma_{p,t}^2 \, \tau$$

The baseline optimal half-spread is:

$$\delta^{\text{AS}}_t = \frac{1}{2}\gamma \sigma_{p,t}^2 \tau + \frac{1}{\gamma}\ln\left(1 + \frac{\gamma}{\kappa}\right)$$

The dynamic half-spread scales $\delta^{\text{AS}}_t$ by volatility expansion, top-of-book depth depletion, and causal toxicity score $T_t \in [0, 1]$:

$$\delta_t = \text{clip}\Big(\max\big(\delta^{\text{AS}}_t, \delta_{\text{fee}}\big) \cdot \big(1 + c_{\sigma}\max(0, \tfrac{\sigma_t}{\sigma_0}-1)\big) \cdot (1 + c_{\text{liq}} d_t) \cdot (1 + c_{\text{tox}} T_t) \cdot c_{\text{stale}}, \; \delta_{\min}, \; \delta_{\max}\Big)$$

## 3. Causal Order-Flow Toxicity Detection

The toxicity engine separates **prospective flow toxicity** from **reactive post-fill markout signals**:

- **Flow toxicity** $T^{\text{flow}}_t \in [0, 1]$: weighted combination of rolling aggressor-side volume imbalance ($|\sum \text{side}_i v_i| / \sum v_i$), large-trade $z$-score, arrival-intensity burst ratio, and order-book imbalance $|(Q^b_t - Q^a_t)/(Q^b_t + Q^a_t)|$.
- **Markout reaction** $T^{\text{mark}}_t \in [0, 1]$: causal realized adverse markout on strictly past fills ($t_{\text{fill}} < t$) evaluated against $M_t$, combined with realized volatility expansion.

The EWMA-smoothed score $T_t$ drives a three-state hysteresis machine (`LOW`, `ELEVATED`, `TOXIC`) with separate entry/exit thresholds and minimum dwell steps to prevent regime chattering. Directional threat $\theta_t \in [-1, 1]$ shifts quotes and throttles size asymmetrically away from the threatened side, and extreme toxicity pulls exposed quotes.

## 4. Accounting Identity

At every step $t$, cash $C_t$, inventory $q_t$, realized P&L $R_t$, unrealized P&L $U_t = q_t(M_t - \bar{p}_t)$, and cumulative fees $F_t$ satisfy:

$$E_t = C_t + q_t M_t = E_0 + R_t + U_t - F_t = E_0 + \text{Net P\&L}_t$$
