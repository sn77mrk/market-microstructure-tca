"""Microstructure statistics computed from a simulator tape (see sim.MarketSimulator.tape)."""
from __future__ import annotations

import numpy as np
import statsmodels.api as sm


def mid_series(tape: dict[str, np.ndarray]) -> np.ndarray:
    return (tape["bid"] + tape["ask"]) / 2.0


def quoted_spread(tape: dict[str, np.ndarray]) -> np.ndarray:
    return tape["ask"] - tape["bid"]


def trade_signs(tape: dict[str, np.ndarray]) -> np.ndarray:
    """One sign per market order (the aggressor side), collapsing multi-level fills of the same order."""
    ev, side = tape["trade_event"], tape["trade_side"]
    if len(ev) == 0:
        return np.array([], dtype=np.int64)
    first = np.r_[True, ev[1:] != ev[:-1]]
    return side[first].astype(np.int64)


def autocorrelation(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    denom = float(np.dot(x, x))
    if denom == 0:
        return np.zeros(max_lag)
    return np.array([np.dot(x[:-k], x[k:]) / denom for k in range(1, max_lag + 1)])


def order_flow_imbalance(tape: dict[str, np.ndarray]) -> np.ndarray:
    """Best-level order flow imbalance per event (Cont, Kukanov and Stoikov, 2014).

    e_n = 1[Pb_n >= Pb_{n-1}] qb_n - 1[Pb_n <= Pb_{n-1}] qb_{n-1} - 1[Pa_n <= Pa_{n-1}] qa_n + 1[Pa_n >= Pa_{n-1}] qa_{n-1}
    """
    pb, pa = tape["bid"], tape["ask"]
    qb, qa = tape["bid_qty"].astype(float), tape["ask_qty"].astype(float)
    e = np.zeros(len(pb))
    pb0, pb1, pa0, pa1 = pb[:-1], pb[1:], pa[:-1], pa[1:]
    qb0, qb1, qa0, qa1 = qb[:-1], qb[1:], qa[:-1], qa[1:]
    e[1:] = (np.where(pb1 >= pb0, qb1, 0.0) - np.where(pb1 <= pb0, qb0, 0.0)
             - np.where(pa1 <= pa0, qa1, 0.0) + np.where(pa1 >= pa0, qa0, 0.0))
    return np.nan_to_num(e)


def bin_sum(times: np.ndarray, values: np.ndarray, width: float, t_end: float) -> np.ndarray:
    edges = np.arange(0.0, t_end + width, width)
    idx = np.clip(np.searchsorted(edges, times, side="right") - 1, 0, len(edges) - 2)
    return np.bincount(idx, weights=values, minlength=len(edges) - 1)


def bin_last(times: np.ndarray, values: np.ndarray, width: float, t_end: float) -> np.ndarray:
    """Last observation in each bin, forward-filled across empty bins."""
    edges = np.arange(0.0, t_end + width, width)
    idx = np.clip(np.searchsorted(edges, times, side="right") - 1, 0, len(edges) - 2)
    out = np.full(len(edges) - 1, np.nan)
    out[idx] = values  # later events overwrite earlier ones in the same bin
    for k in range(1, len(out)):
        if np.isnan(out[k]):
            out[k] = out[k - 1]
    return out


def ofi_price_regression(tape: dict[str, np.ndarray], bin_seconds: float = 10.0, t_end: float | None = None,
                         hac_lags: int = 5) -> dict[str, float]:
    """Regress mid-price changes (ticks) on order flow imbalance (hundreds of shares) over time bins."""
    t = tape["time"]
    t_end = float(t[-1]) + 1e-9 if t_end is None else t_end
    mid = mid_series(tape)
    ok = ~np.isnan(mid)
    mid_b = bin_last(t[ok], mid[ok], bin_seconds, t_end)
    ofi_b = bin_sum(t, order_flow_imbalance(tape), bin_seconds, t_end) / 100.0
    dm = np.diff(mid_b)
    x = ofi_b[1:]
    keep = ~np.isnan(dm)
    res = sm.OLS(dm[keep], sm.add_constant(x[keep])).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
    return {"beta_ticks_per_100sh": float(res.params[1]), "t_stat": float(res.tvalues[1]),
            "r2": float(res.rsquared), "n_bins": int(keep.sum())}


def realized_variance(mid_bins: np.ndarray) -> float:
    r = np.diff(mid_bins)
    return float(np.sum(r * r))


def bipower_variation(mid_bins: np.ndarray) -> float:
    r = np.abs(np.diff(mid_bins))
    return float((np.pi / 2.0) * np.sum(r[1:] * r[:-1]))


def vwap(prices: np.ndarray, qty: np.ndarray) -> float:
    return float(np.dot(prices, qty) / qty.sum())


def twap(prices: np.ndarray) -> float:
    return float(np.mean(prices))


def intraday_profile(tape: dict[str, np.ndarray], bins: int = 13, t_end: float = 23_400.0) -> dict[str, np.ndarray]:
    """Event count, traded volume and mean quoted spread (ticks) by time of day."""
    edges = np.linspace(0.0, t_end, bins + 1)
    ev_idx = np.clip(np.searchsorted(edges, tape["time"], side="right") - 1, 0, bins - 1)
    events = np.bincount(ev_idx, minlength=bins)
    t_idx = ev_idx[tape["trade_event"]]
    volume = np.bincount(t_idx, weights=tape["trade_qty"], minlength=bins)
    spr = quoted_spread(tape)
    spread = np.array([np.nanmean(spr[ev_idx == b]) if np.any(ev_idx == b) else np.nan for b in range(bins)])
    return {"edges": edges, "events": events, "volume": volume, "spread": spread}
