"""Transaction cost analysis for a parent order executed inside the simulated market.

A parent order of Q shares is split into child market orders sent at fixed event offsets. Because the
simulator uses common random numbers, the same market can be replayed WITHOUT our order (the counterfactual).
For every fill with price p, pre-trade mid m, counterfactual mid m0 and arrival mid a (all in ticks, side s=+1
for a buy and -1 for a sell):

    s (p - a) = s (p - m)      execution cost: crossing the spread and walking the book
              + s (m - m0)     impact: how much our own earlier orders moved the mid
              + s (m0 - a)     timing: the price drift the market would have had anyway

so the implementation shortfall splits exactly into three parts that sum to the total.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .orderbook import BUY
from .sim import MarketSimulator


# ----------------------------------------------------------------------------- schedules
def split_quantity(total: int, weights: np.ndarray) -> np.ndarray:
    """Integer slices proportional to weights that sum exactly to total (largest-remainder rounding)."""
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    raw = w * total
    base = np.floor(raw).astype(np.int64)
    short = int(total - base.sum())
    if short > 0:
        order = np.argsort(-(raw - base))[:short]
        base[order] += 1
    return base


def twap_weights(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def linear_weights(n: int, front: bool) -> np.ndarray:
    w = np.arange(n, 0, -1, dtype=float) if front else np.arange(1, n + 1, dtype=float)
    return w / w.sum()


def almgren_chriss_weights(n: int, kappa_T: float) -> np.ndarray:
    """Share of the order traded in each of n slices for the Almgren-Chriss trajectory.

    Holdings follow x(t) = X sinh(kappa (T - t)) / sinh(kappa T). kappa_T = kappa * T is dimensionless:
    0 gives TWAP, larger values trade faster early (more risk averse or lower temporary impact).
    """
    if kappa_T < 1e-9:
        return twap_weights(n)
    t = np.linspace(0.0, 1.0, n + 1)
    holdings = np.sinh(kappa_T * (1.0 - t)) / np.sinh(kappa_T)
    w = holdings[:-1] - holdings[1:]
    return w / w.sum()


def kappa_T_from_risk(risk_aversion: float, sigma_per_slice: float, eta_per_share: float, n: int) -> float:
    """kappa T = n sqrt(lambda sigma^2 / eta) with sigma and eta measured per slice (Almgren and Chriss, 2000)."""
    return float(n * np.sqrt(max(risk_aversion, 0.0) * sigma_per_slice ** 2 / eta_per_share))


# ----------------------------------------------------------------------------- execution
@dataclass
class ExecResult:
    side: int
    total_qty: int
    filled: int
    arrival_mid: float
    avg_price: float
    shortfall_bps: float
    execution_bps: float
    impact_bps: float
    timing_bps: float
    fills: list[tuple[int, int, int, float, float]] = field(default_factory=list)  # (offset, price, qty, mid_pre, mid_cf)

    @property
    def unfilled(self) -> int:
        return self.total_qty - self.filled


def counterfactual_mids(sim: MarketSimulator, window: int) -> np.ndarray:
    """Mid before each of the next `window` events when no parent order is sent (index = event offset)."""
    base = sim.clone()
    out = np.empty(window + 1)
    for k in range(window):
        out[k] = base.book.mid()
        base.step()
    out[window] = base.book.mid()
    return out


def execute(sim: MarketSimulator, side: int, slices: np.ndarray, window: int,
            cf_mids: np.ndarray | None = None) -> ExecResult:
    """Run the parent order from the current state of `sim` (a clone is used, `sim` is not changed).

    slices[j] shares are sent as one market order before event offset floor(j * window / len(slices)).
    """
    n = len(slices)
    offsets = [int(j * window / n) for j in range(n)]
    cf = counterfactual_mids(sim, window) if cf_mids is None else cf_mids
    work = sim.clone()
    arrival = work.book.mid()
    total = int(np.sum(slices))
    fills: list[tuple[int, int, int, float, float]] = []
    j = 0
    for k in range(window):
        while j < n and offsets[j] == k:
            q = int(slices[j])
            if q > 0:
                mid_pre = work.book.mid()
                for tr in work.book.add_market(side, q):
                    fills.append((k, tr.price, tr.qty, mid_pre, cf[k]))
            j += 1
        work.step()
    if not fills:
        return ExecResult(side, total, 0, arrival, float("nan"), 0.0, 0.0, 0.0, 0.0, [])
    qty = np.array([f[2] for f in fills], dtype=float)
    px = np.array([f[1] for f in fills], dtype=float)
    pre = np.array([f[3] for f in fills])
    cfm = np.array([f[4] for f in fills])
    scale = 1e4 / arrival / qty.sum()
    avg = float(np.dot(px, qty) / qty.sum())
    return ExecResult(
        side=side, total_qty=total, filled=int(qty.sum()), arrival_mid=arrival, avg_price=avg,
        shortfall_bps=float(side * np.dot(px - arrival, qty) * scale),
        execution_bps=float(side * np.dot(px - pre, qty) * scale),
        impact_bps=float(side * np.dot(pre - cfm, qty) * scale),
        timing_bps=float(side * np.dot(cfm - arrival, qty) * scale),
        fills=fills)


def execute_pov(sim: MarketSimulator, side: int, total: int, rate: float, n_slices: int, window: int,
                cf_mids: np.ndarray | None = None) -> ExecResult:
    """Percentage-of-volume: each slice sends `rate` times the market volume seen since the previous slice.
    Whatever is left at the last slice is sent at once."""
    cf = counterfactual_mids(sim, window) if cf_mids is None else cf_mids
    work = sim.clone()
    arrival = work.book.mid()
    offsets = [int(j * window / n_slices) for j in range(n_slices)]
    fills: list[tuple[int, int, int, float, float]] = []
    remaining, j, seen_volume, trades_seen = total, 0, 0, len(work.trades)
    for k in range(window):
        while j < n_slices and offsets[j] == k:
            new = work.trades[trades_seen:]
            trades_seen = len(work.trades)
            seen_volume += sum(t[2] for t in new)
            q = remaining if j == n_slices - 1 else min(remaining, int(rate * seen_volume))
            seen_volume = 0
            if q > 0:
                mid_pre = work.book.mid()
                got = 0
                for tr in work.book.add_market(side, q):
                    fills.append((k, tr.price, tr.qty, mid_pre, cf[k])); got += tr.qty
                remaining -= got
            j += 1
        work.step()
    if not fills:
        return ExecResult(side, total, 0, arrival, float("nan"), 0.0, 0.0, 0.0, 0.0, [])
    qty = np.array([f[2] for f in fills], dtype=float)
    px = np.array([f[1] for f in fills], dtype=float)
    pre = np.array([f[3] for f in fills]); cfm = np.array([f[4] for f in fills])
    scale = 1e4 / arrival / qty.sum()
    return ExecResult(
        side=side, total_qty=total, filled=int(qty.sum()), arrival_mid=arrival,
        avg_price=float(np.dot(px, qty) / qty.sum()),
        shortfall_bps=float(side * np.dot(px - arrival, qty) * scale),
        execution_bps=float(side * np.dot(px - pre, qty) * scale),
        impact_bps=float(side * np.dot(pre - cfm, qty) * scale),
        timing_bps=float(side * np.dot(cfm - arrival, qty) * scale), fills=fills)


def book_walk_cost_per_share(sim: MarketSimulator, side: int, sizes: list[int]) -> list[float]:
    """Immediate cost in ticks per share of a market order of each size on the current book (no time passes)."""
    out = []
    for q in sizes:
        b = sim.book.copy()
        mid = b.mid()
        tr = b.add_market(side, q)
        filled = sum(t.qty for t in tr)
        out.append(side * (sum(t.price * t.qty for t in tr) / filled - mid) if filled else float("nan"))
    return out
