# Results

Everything below is produced by `scripts/run_experiments.py` on SYNTHETIC data from a zero-intelligence limit-order-book simulator.
No real market data was used, so nothing here is a statement about real markets; it shows that the tools measure what they should
when the true mechanics are known.


## E1. One simulated day (150,000 events, 21,050 market orders, 0.3 s)

| Statistic | Value |
|---|---|
| Quoted spread, mean / median (ticks) | 1.16 / 1 |
| Share of events with a one-tick spread | 85.7% |
| Best-level depth, bid / ask (mean shares) | 512 / 526 |
| Realised variance / bipower variation (1-minute bins) | 1.11 (about 1 means no jumps, as built) |
| OFI regression: mid change per 100 shares of imbalance | +0.0603 ticks (HAC t = 22.6, R2 = 0.25, 2339 bins) |

Trade-sign autocorrelation (the simulator plants a one-step persistence of 0.70, which implies lag 1 = 0.40 and geometric decay):

| Lag | Autocorrelation |
|---|---|
| 1 | +0.403 |
| 2 | +0.166 |
| 3 | +0.066 |
| 5 | +0.004 |
| 10 | +0.006 |

![E1](e1_microstructure.png)

## E2. Execution strategies (paired over 120 simulated markets)

Parent order Q = 3,414 shares, about 10% of the market volume in the window, sent as 20 child market orders over 3,000 events;
half of the markets are buys and half sells. Every strategy trades in exactly the same market (common random numbers), so differences are paired.
Costs are implementation shortfall in basis points of the arrival mid price; brackets are bootstrap 95% intervals over markets.

| Strategy | Shortfall, mean [95% CI] | Std across markets | Execution | Impact | Timing, mean (std) | Paired difference vs TWAP | Unfilled shares |
|---|---|---|---|---|---|---|---|
| TWAP | 1.81 [1.56, 2.08] | 1.53 | 0.75 | 0.98 | 0.09 (1.51) | reference | 0 |
| Front-loaded | 1.78 [1.54, 2.02] | 1.35 | 0.80 | 0.92 | 0.07 (1.17) | -0.03 [-0.27, +0.20] | 0 |
| Back-loaded | 1.87 [1.52, 2.22] | 1.95 | 0.78 | 0.98 | 0.11 (1.92) | +0.06 [-0.28, +0.38] | 0 |
| POV 10% | 1.84 [1.53, 2.14] | 1.77 | 0.82 | 0.93 | 0.09 (1.62) | +0.02 [-0.28, +0.31] | 0 |
| Almgren-Chriss kT=1 | 1.84 [1.56, 2.12] | 1.56 | 0.74 | 1.02 | 0.08 (1.42) | +0.03 [-0.20, +0.26] | 0 |
| Almgren-Chriss kT=2 | 1.87 [1.61, 2.13] | 1.46 | 0.77 | 1.03 | 0.07 (1.22) | +0.06 [-0.19, +0.30] | 0 |
| Almgren-Chriss kT=4 | 1.89 [1.69, 2.09] | 1.08 | 0.88 | 0.96 | 0.05 (0.92) | +0.08 [-0.18, +0.33] | 0 |

Execution + impact + timing add up to the shortfall for every order (this identity is a unit test).
Timing is the market drift that would have happened anyway (mean near zero); compare its standard deviation with the standard deviation of the shortfall to see how much of the spread of outcomes it explains.

![E2](e2_strategies.png)

## E3. Cost versus order size (TWAP, 60 markets)

| Order size / window volume | Shares (average) | Own cost, bps [95% CI] |
|---|---|---|
| 2% | 684 | 0.59 [0.16, 1.01] |
| 5% | 1,711 | 1.14 [0.66, 1.60] |
| 10% | 3,423 | 1.46 [1.05, 1.87] |
| 20% | 6,846 | 3.23 [2.66, 3.82] |
| 40% | 13,693 | 5.52 [4.94, 6.15] |

Log-log fit of own cost on size: exponent 0.74 (standard error 0.06, R2 = 0.98). Real markets are often described by an exponent
near 0.5 (the square-root law); this simulator has no reason to reproduce that, and the exponent above is simply what this model gives.

Immediate book-walk cost of one market order of 100 / 500 / 1,000 / 2,000 / 4,000 shares on a typical warmed-up book, in ticks per share:
0.66, 0.92, 1.28, 1.81, 2.78.

![E3](e3_size.png)


## Limits

- Zero-intelligence agents: no informed traders, no strategic behaviour, no hidden liquidity, single venue, one stock, no fees.
- Trade signs decay geometrically; real signs have long memory.
- Market orders are the only execution tool, there are no passive child orders.
- The Almgren-Chriss kappa values are set directly; `kappa_T_from_risk` shows how they relate to risk aversion, volatility and temporary impact, but it is not calibrated here.
