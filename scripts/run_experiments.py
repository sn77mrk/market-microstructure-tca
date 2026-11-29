#!/usr/bin/env python3
"""Run the three experiments and write results/REPORT.md plus PNG figures.

  E1  one simulated trading day: spreads, trade-sign autocorrelation, intraday profile, order flow imbalance
  E2  execution strategies for the same parent order, paired over many simulated markets
  E3  how the cost of a parent order grows with its size

Use --quick for a ~1 minute check, no flags for the full run (a few minutes).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from mmtca import metrics
from mmtca.orderbook import BUY, SELL
from mmtca.sim import MarketSimulator
from mmtca.tca import (almgren_chriss_weights, book_walk_cost_per_share, counterfactual_mids, execute, execute_pov,
                       linear_weights, split_quantity, twap_weights)


def boot_ci(x: np.ndarray, rng: np.random.Generator, n: int = 4000) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def warmed_up(seed: int, warmup: int, window: int) -> MarketSimulator:
    sim = MarketSimulator(seed, warmup + window, seasonal=False)
    sim.run(warmup)
    return sim


def window_volume(sim: MarketSimulator, window: int) -> int:
    probe = sim.clone()
    before = len(probe.trades)
    probe.run(window)
    return int(sum(t[2] for t in probe.trades[before:]))


# ------------------------------------------------------------------------------------------------ E1
def experiment_1(out: str, quick: bool) -> str:
    n = 30_000 if quick else 150_000
    t0 = time.time()
    sim = MarketSimulator(11, n)
    sim.run()
    tape = sim.tape()
    sec = time.time() - t0
    spread = metrics.quoted_spread(tape)
    spread = spread[~np.isnan(spread)]
    signs = metrics.trade_signs(tape)
    acf = metrics.autocorrelation(signs, 10)
    ofi = metrics.ofi_price_regression(tape, bin_seconds=30.0 if quick else 10.0, t_end=float(tape["time"][-1]) + 1e-9)
    prof = metrics.intraday_profile(tape, bins=13)
    mid = metrics.mid_series(tape)
    ok = ~np.isnan(mid)
    bins = metrics.bin_last(tape["time"][ok], mid[ok], 60.0, float(tape["time"][-1]) + 1e-9)
    rv, bv = metrics.realized_variance(bins), metrics.bipower_variation(bins)

    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    centers = (prof["edges"][:-1] + prof["edges"][1:]) / 2 / 3600
    ax[0].bar(centers, prof["volume"] / prof["volume"].mean(), width=0.45, color="#4c78a8")
    ax[0].set(title="Traded volume by time of day (relative)", xlabel="hours since open")
    ax[1].bar(range(1, 11), acf, color="#f58518")
    ax[1].set(title="Trade-sign autocorrelation", xlabel="lag (market orders)")
    ax[2].plot(centers, prof["spread"], "o-", color="#54a24b")
    ax[2].set(title="Mean quoted spread (ticks)", xlabel="hours since open")
    fig.tight_layout(); fig.savefig(f"{out}/e1_microstructure.png", dpi=130); plt.close(fig)

    rows = "\n".join(f"| {k+1} | {acf[k]:+.3f} |" for k in (0, 1, 2, 4, 9))
    return f"""## E1. One simulated day ({n:,} events, {len(signs):,} market orders, {sec:.1f} s)

| Statistic | Value |
|---|---|
| Quoted spread, mean / median (ticks) | {spread.mean():.2f} / {np.median(spread):.0f} |
| Share of events with a one-tick spread | {np.mean(spread == 1):.1%} |
| Best-level depth, bid / ask (mean shares) | {tape['bid_qty'].mean():.0f} / {tape['ask_qty'].mean():.0f} |
| Realised variance / bipower variation (1-minute bins) | {rv / bv:.2f} (about 1 means no jumps, as built) |
| OFI regression: mid change per 100 shares of imbalance | {ofi['beta_ticks_per_100sh']:+.4f} ticks (HAC t = {ofi['t_stat']:.1f}, R2 = {ofi['r2']:.2f}, {ofi['n_bins']} bins) |

Trade-sign autocorrelation (the simulator plants a one-step persistence of 0.70, which implies lag 1 = 0.40 and geometric decay):

| Lag | Autocorrelation |
|---|---|
{rows}

![E1](e1_microstructure.png)
"""


# ------------------------------------------------------------------------------------------------ E2
def experiment_2(out: str, quick: bool, rng: np.random.Generator) -> str:
    seeds = range(100, 112 if quick else 220)
    warmup, window, n_slices, participation = 3000, 3000, 20, 0.10
    calib = [window_volume(warmed_up(s, warmup, window), window) for s in list(seeds)[:10]]
    Q = int(participation * np.median(calib))
    strategies = {
        "TWAP": lambda sim, side, cf: execute(sim, side, split_quantity(Q, twap_weights(n_slices)), window, cf),
        "Front-loaded": lambda sim, side, cf: execute(sim, side, split_quantity(Q, linear_weights(n_slices, True)), window, cf),
        "Back-loaded": lambda sim, side, cf: execute(sim, side, split_quantity(Q, linear_weights(n_slices, False)), window, cf),
        "POV 10%": lambda sim, side, cf: execute_pov(sim, side, Q, 0.10, n_slices, window, cf),
        "Almgren-Chriss kT=1": lambda sim, side, cf: execute(sim, side, split_quantity(Q, almgren_chriss_weights(n_slices, 1.0)), window, cf),
        "Almgren-Chriss kT=2": lambda sim, side, cf: execute(sim, side, split_quantity(Q, almgren_chriss_weights(n_slices, 2.0)), window, cf),
        "Almgren-Chriss kT=4": lambda sim, side, cf: execute(sim, side, split_quantity(Q, almgren_chriss_weights(n_slices, 4.0)), window, cf),
    }
    data = {k: {"total": [], "exec": [], "impact": [], "timing": [], "unfilled": 0} for k in strategies}
    for s in seeds:
        side = BUY if s % 2 == 0 else SELL
        sim = warmed_up(s, warmup, window)
        cf = counterfactual_mids(sim, window)
        for name, fn in strategies.items():
            r = fn(sim, side, cf)
            d = data[name]
            d["total"].append(r.shortfall_bps); d["exec"].append(r.execution_bps)
            d["impact"].append(r.impact_bps); d["timing"].append(r.timing_bps); d["unfilled"] += r.unfilled
    base = np.array(data["TWAP"]["total"])
    lines = []
    for name, d in data.items():
        tot = np.array(d["total"])
        lo, hi = boot_ci(tot, rng)
        diff = tot - base
        if name == "TWAP":
            cmp_ = "reference"
        else:
            dlo, dhi = boot_ci(diff, rng)
            cmp_ = f"{diff.mean():+.2f} [{dlo:+.2f}, {dhi:+.2f}]"
        lines.append(f"| {name} | {tot.mean():.2f} [{lo:.2f}, {hi:.2f}] | {tot.std(ddof=1):.2f} | {np.mean(d['exec']):.2f} | "
                     f"{np.mean(d['impact']):.2f} | {np.mean(d['timing']):.2f} ({np.std(d['timing'], ddof=1):.2f}) | {cmp_} | {d['unfilled']} |")
    names = list(data)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(names))
    e, i, t = (np.array([np.mean(data[k][f]) for k in names]) for f in ("exec", "impact", "timing"))
    ax.bar(x, e, label="execution (spread + book walk)", color="#4c78a8")
    ax.bar(x, i, bottom=e, label="impact of own orders", color="#e45756")
    ax.bar(x, t, bottom=e + i, label="timing (market drift)", color="#bab0ac")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=25, ha="right"); ax.set_ylabel("bps of arrival price")
    ax.legend(fontsize=8); ax.set_title(f"Implementation shortfall by strategy (Q = {Q:,} shares, {len(list(seeds))} markets)")
    fig.tight_layout(); fig.savefig(f"{out}/e2_strategies.png", dpi=130); plt.close(fig)
    return f"""## E2. Execution strategies (paired over {len(list(seeds))} simulated markets)

Parent order Q = {Q:,} shares, about {participation:.0%} of the market volume in the window, sent as {n_slices} child market orders over {window:,} events;
half of the markets are buys and half sells. Every strategy trades in exactly the same market (common random numbers), so differences are paired.
Costs are implementation shortfall in basis points of the arrival mid price; brackets are bootstrap 95% intervals over markets.

| Strategy | Shortfall, mean [95% CI] | Std across markets | Execution | Impact | Timing, mean (std) | Paired difference vs TWAP | Unfilled shares |
|---|---|---|---|---|---|---|---|
""" + "\n".join(lines) + """

Execution + impact + timing add up to the shortfall for every order (this identity is a unit test).
Timing is the market drift that would have happened anyway (mean near zero); compare its standard deviation with the standard deviation of the shortfall to see how much of the spread of outcomes it explains.

![E2](e2_strategies.png)
"""


# ------------------------------------------------------------------------------------------------ E3
def experiment_3(out: str, quick: bool, rng: np.random.Generator) -> str:
    seeds = range(300, 308 if quick else 360)
    warmup, window, n_slices = 3000, 3000, 20
    fractions = [0.02, 0.05, 0.10, 0.20, 0.40]
    cost = {f: [] for f in fractions}
    walk = []
    vols = []
    for s in seeds:
        side = BUY if s % 2 == 0 else SELL
        sim = warmed_up(s, warmup, window)
        cf = counterfactual_mids(sim, window)
        v = window_volume(sim, window); vols.append(v)
        for f in fractions:
            r = execute(sim, side, split_quantity(int(f * v), twap_weights(n_slices)), window, cf)
            cost[f].append(r.execution_bps + r.impact_bps)         # our own footprint, excluding market drift
        walk.append(book_walk_cost_per_share(sim, side, [100, 500, 1000, 2000, 4000]))
    mean_cost = np.array([np.mean(cost[f]) for f in fractions])
    lo_hi = [boot_ci(np.array(cost[f]), rng) for f in fractions]
    xs = np.log(np.array(fractions))
    slope, intercept, r_value, _, se = stats.linregress(xs, np.log(np.maximum(mean_cost, 1e-6)))
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.errorbar(fractions, mean_cost, yerr=[mean_cost - [a for a, _ in lo_hi], [b for _, b in lo_hi] - mean_cost], fmt="o-", capsize=3)
    ax.set(xscale="log", yscale="log", xlabel="order size / window volume", ylabel="own cost (execution + impact), bps",
           title="Cost versus order size (TWAP)")
    fig.tight_layout(); fig.savefig(f"{out}/e3_size.png", dpi=130); plt.close(fig)
    rows = "\n".join(f"| {f:.0%} | {int(f * np.mean(vols)):,} | {m:.2f} [{a:.2f}, {b:.2f}] |" for f, m, (a, b) in zip(fractions, mean_cost, lo_hi))
    w = np.nanmean(np.array(walk), axis=0)
    return f"""## E3. Cost versus order size (TWAP, {len(list(seeds))} markets)

| Order size / window volume | Shares (average) | Own cost, bps [95% CI] |
|---|---|---|
{rows}

Log-log fit of own cost on size: exponent {slope:.2f} (standard error {se:.2f}, R2 = {r_value ** 2:.2f}). Real markets are often described by an exponent
near 0.5 (the square-root law); this simulator has no reason to reproduce that, and the exponent above is simply what this model gives.

Immediate book-walk cost of one market order of 100 / 500 / 1,000 / 2,000 / 4,000 shares on a typical warmed-up book, in ticks per share:
{', '.join(f'{x:.2f}' for x in w)}.

![E3](e3_size.png)
"""


HEADER = """# Results

Everything below is produced by `scripts/run_experiments.py` on SYNTHETIC data from a zero-intelligence limit-order-book simulator.
No real market data was used, so nothing here is a statement about real markets; it shows that the tools measure what they should
when the true mechanics are known.

"""

FOOTER = """
## Limits

- Zero-intelligence agents: no informed traders, no strategic behaviour, no hidden liquidity, single venue, one stock, no fees.
- Trade signs decay geometrically; real signs have long memory.
- Market orders are the only execution tool, there are no passive child orders.
- The Almgren-Chriss kappa values are set directly; `kappa_T_from_risk` shows how they relate to risk aversion, volatility and temporary impact, but it is not calibrated here.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    t0 = time.time()
    parts = [HEADER, experiment_1(a.out, a.quick)]
    print(f"E1 done ({time.time() - t0:.0f} s)", flush=True)
    parts.append(experiment_2(a.out, a.quick, rng))
    print(f"E2 done ({time.time() - t0:.0f} s)", flush=True)
    parts.append(experiment_3(a.out, a.quick, rng))
    print(f"E3 done ({time.time() - t0:.0f} s)", flush=True)
    parts.append(FOOTER)
    with open(f"{a.out}/REPORT.md", "w", encoding="utf-8") as f:
        f.write("\n".join(parts))
    print(f"Wrote {a.out}/REPORT.md in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
