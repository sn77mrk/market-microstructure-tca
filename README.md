# market-microstructure-tca

[![ci](https://github.com/sn77mrk/market-microstructure-tca/actions/workflows/ci.yml/badge.svg)](https://github.com/sn77mrk/market-microstructure-tca/actions/workflows/ci.yml)

A small, tested Python toolkit for market microstructure and transaction cost analysis, built on a simulated
limit order book. **All data is synthetic.** The point is to have tools whose output can be checked against
mechanics that are known, because the simulator is written by the same person who writes the analysis.

## Results at a glance

On one simulated day the toolkit recovers what was planted: trade-sign autocorrelation of 0.403 at lag 1, where the simulator implies 0.40.

Selling or buying the same order (10% of the volume) with seven strategies in 120 paired markets:

| Strategy | Cost, bps of arrival price | Spread of outcomes (std) |
|---|---|---|
| TWAP | 1.81 | 1.53 |
| Front-loaded | 1.78 | 1.35 |
| Almgren-Chriss, kT = 4 | 1.89 | **1.08** |

No strategy is cheaper on average, but trading earlier makes the cost 30% less uncertain. Full tables: [results/REPORT.md](results/REPORT.md).

![Execution strategies](results/e2_strategies.png)

## What is in it

| Module | What it does |
|---|---|
| `mmtca/orderbook.py` | Limit order book with price-time priority: limit and market orders, cancels, multi-level fills, O(1) cancel, invariant checker |
| `mmtca/sim.py` | Event-driven zero-intelligence market: limit orders placed at a distance from the opposite quote, per-order cancels, market orders with persistent signs, intraday U-shaped activity. All random numbers are drawn up front per event, so a market can be replayed with and without an extra order (common random numbers) |
| `mmtca/metrics.py` | Quoted spread, trade signs and their autocorrelation, order flow imbalance (Cont, Kukanov and Stoikov, 2014) and its regression on mid-price changes with HAC errors, realised variance and bipower variation, VWAP and TWAP, intraday profiles |
| `mmtca/tca.py` | Execution of a parent order as child market orders: TWAP, front- and back-loaded, percentage of volume, Almgren-Chriss trajectories. Implementation shortfall split into execution cost, own impact and timing, which adds up exactly because the counterfactual market is replayed without the order |

## Run it

```bash
./run_all_mac.sh            # tests + experiments, about a minute; writes results/REPORT.md and PNG figures
./run_all_mac.sh --quick    # smaller sizes
python -m pytest            # tests only (28 of them)
```

The experiments (`scripts/run_experiments.py`):

1. **E1**: one simulated day. Spread, trade-sign autocorrelation, intraday profile, order flow imbalance regression.
   The simulator plants a trade-sign persistence of 0.70, so the autocorrelation at lag 1 should come out near 0.40
   and decay geometrically; the report shows what the code recovers.
2. **E2**: the same parent order executed with seven strategies in identical markets, with paired comparisons and bootstrap intervals.
3. **E3**: how the cost of a parent order grows with its size, with a log-log fit.

`results/REPORT.md` is written by your own run. The numbers in this repository come from that file, not from this README.

## Tests worth reading

- `test_orderbook.py`: price-time priority, partial fills, cancels, and a 6,000-operation random test that checks the book never crosses and that every submitted share is accounted for.
- `test_tca.py`: the shortfall identity (execution + impact + timing = shortfall) for buys, sells and POV; Almgren-Chriss limits (kappa T = 0 is TWAP); an empty order costs nothing and leaves the simulator unchanged.
- `test_metrics.py`: order flow imbalance checked by hand, jump detection with bipower variation, binning helpers.

## Honest limits

- Zero-intelligence agents: no informed traders, no strategic behaviour, no hidden liquidity, one venue, one stock, no fees.
- Trade signs decay geometrically; in real markets they have long memory, and price impact is often closer to a square-root law than what this simulator gives.
- Only market orders are used for execution; there are no passive child orders.
- Almgren-Chriss kappa values are set directly. `kappa_T_from_risk` shows the relationship to risk aversion, volatility and temporary impact but is not calibrated to anything here.
- Nothing here has been tried on real market data.

## Layout

```
mmtca/        orderbook.py  sim.py  metrics.py  tca.py
scripts/      run_experiments.py
tests/        28 tests
.github/     CI: tests and a quick end-to-end run on every push
```
