"""Event-driven simulation of one stock with a zero-intelligence limit order book.

Order flow follows the structure of the Cont-Stoikov-Talreja style models: limit orders arrive at a distance
from the opposite best quote, resting orders are cancelled at a constant per-order rate, and market orders
arrive with persistent signs (so trade signs are positively autocorrelated). Nothing here is calibrated to a
real market: it is a controlled laboratory where the true mechanics are known.

All random numbers are drawn up front as one matrix indexed by event number. Event i therefore uses the same
random numbers in every run, so a run with an extra parent order and a run without it can be compared
event by event (common random numbers). That is what makes the cost decomposition in tca.py exact.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri

from .orderbook import BUY, SELL, LimitOrderBook


@dataclass(frozen=True)
class SimParams:
    lam_limit: float = 1.0        # limit-order arrival weight
    mu_market: float = 0.28       # market-order arrival weight
    theta: float = 0.004          # cancel hazard per resting order (relative weight)
    mean_offset: float = 4.0      # mean distance (ticks) of a new limit order from the opposite best quote
    max_offset: int = 40
    size_mu: float = 4.0          # lognormal order size: median exp(4) ~ 55 shares
    size_sigma: float = 0.9
    sign_persistence: float = 0.70  # probability that a market order has the same sign as the previous one
    market_size_scale: float = 1.0
    start_price: int = 10_000     # ticks (100.00 with a 0.01 tick)
    init_levels: int = 25
    init_qty: int = 120
    seasonal_amp: float = 1.5     # intraday U-shape of the event intensity (0 = flat)
    day_seconds: float = 23_400.0


class MarketSimulator:
    def __init__(self, seed: int, n_events: int, params: SimParams | None = None, seasonal: bool = True,
                 _empty: bool = False) -> None:
        self.p = params or SimParams()
        self.n_events = n_events
        if _empty:
            return
        rng = np.random.default_rng(seed)
        self.U = rng.random((n_events, 5))
        p = self.p
        self.sizes = np.maximum(1, np.rint(np.exp(p.size_mu + p.size_sigma * ndtri(self.U[:, 3])))).astype(np.int64)
        self.offsets = np.minimum(p.max_offset, 1 + (-p.mean_offset * np.log1p(-self.U[:, 2])).astype(np.int64))
        self.times = self._event_times(rng, n_events, seasonal)
        self.book = LimitOrderBook()
        self.i = 0
        self.next_oid = 1
        self.last_sign = BUY
        self.ref_mid = float(p.start_price)
        self._seed_book()
        # tape: one row per processed event, state AFTER the event
        self.t_type = np.zeros(n_events, dtype=np.int8)      # 0 limit, 1 market, 2 cancel
        self.t_side = np.zeros(n_events, dtype=np.int8)
        self.t_bid = np.full(n_events, np.nan)
        self.t_ask = np.full(n_events, np.nan)
        self.t_bidq = np.zeros(n_events, dtype=np.int64)
        self.t_askq = np.zeros(n_events, dtype=np.int64)
        self.trades: list[tuple[int, int, int, int]] = []     # (event index, price, qty, aggressor)

    # ------------------------------------------------------------------ setup
    def _event_times(self, rng: np.random.Generator, n: int, seasonal: bool) -> np.ndarray:
        T = self.p.day_seconds
        if not seasonal or self.p.seasonal_amp == 0:
            return np.sort(rng.random(n)) * T
        grid = np.linspace(0.0, 1.0, 2001)
        intensity = 1.0 + self.p.seasonal_amp * (2 * grid - 1.0) ** 2        # high at open and close
        cdf = np.cumsum(intensity)
        cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])
        return np.interp(np.sort(rng.random(n)), cdf, grid) * T

    def _seed_book(self) -> None:
        p = self.p
        for k in range(1, p.init_levels + 1):
            self.book.add_limit(self.next_oid, BUY, p.start_price - k, p.init_qty); self.next_oid += 1
            self.book.add_limit(self.next_oid, SELL, p.start_price + k, p.init_qty); self.next_oid += 1

    # ------------------------------------------------------------------ dynamics
    def step(self) -> None:
        i = self.i
        if i >= self.n_events:
            raise IndexError("no more events")
        p, book, u = self.p, self.book, self.U[i]
        w_l, w_m, w_c = p.lam_limit, p.mu_market, book.n_orders * p.theta
        x = u[0] * (w_l + w_m + w_c)
        if x < w_l:
            side = BUY if u[1] < 0.5 else SELL
            bid, ask = book.best_bid(), book.best_ask()
            k = int(self.offsets[i])
            if side == BUY:
                price = (ask if ask is not None else int(self.ref_mid) + 1) - k
            else:
                price = (bid if bid is not None else int(self.ref_mid) - 1) + k
            price = max(1, price)
            for tr in book.add_limit(self.next_oid, side, price, int(self.sizes[i])):   # never marketable by construction
                self.trades.append((i, tr.price, tr.qty, tr.aggressor))
            self.next_oid += 1
            self.t_type[i], self.t_side[i] = 0, side
        elif x < w_l + w_m:
            sign = self.last_sign if u[1] < p.sign_persistence else -self.last_sign
            self.last_sign = sign
            qty = max(1, int(self.sizes[i] * p.market_size_scale))
            for tr in book.add_market(sign, qty):
                self.trades.append((i, tr.price, tr.qty, tr.aggressor))
            self.t_type[i], self.t_side[i] = 1, sign
        else:
            if book.n_orders > 0:
                book.cancel(book.live_oid_at(int(u[4] * book.n_orders)))
            self.t_type[i], self.t_side[i] = 2, 0
        bid, ask = book.best_bid(), book.best_ask()
        if bid is not None and ask is not None:
            self.ref_mid = (bid + ask) / 2.0
        if bid is not None:
            self.t_bid[i], self.t_bidq[i] = bid, book.depth_at(BUY, bid)
        if ask is not None:
            self.t_ask[i], self.t_askq[i] = ask, book.depth_at(SELL, ask)
        self.i += 1

    def run(self, n: int | None = None) -> None:
        stop = self.n_events if n is None else min(self.n_events, self.i + n)
        while self.i < stop:
            self.step()

    def clone(self) -> "MarketSimulator":
        """Independent copy of the current state (book, tape, counters); the random matrix is shared."""
        c = MarketSimulator(0, self.n_events, self.p, _empty=True)
        c.U, c.sizes, c.offsets, c.times = self.U, self.sizes, self.offsets, self.times
        c.book = self.book.copy()
        c.i, c.next_oid, c.last_sign, c.ref_mid = self.i, self.next_oid, self.last_sign, self.ref_mid
        c.t_type, c.t_side = self.t_type.copy(), self.t_side.copy()
        c.t_bid, c.t_ask = self.t_bid.copy(), self.t_ask.copy()
        c.t_bidq, c.t_askq = self.t_bidq.copy(), self.t_askq.copy()
        c.trades = list(self.trades)
        return c

    # ------------------------------------------------------------------ outputs
    def tape(self) -> dict[str, np.ndarray]:
        n = self.i
        trades = np.array(self.trades, dtype=np.int64).reshape(-1, 4)
        return {
            "time": self.times[:n], "type": self.t_type[:n], "side": self.t_side[:n],
            "bid": self.t_bid[:n], "ask": self.t_ask[:n], "bid_qty": self.t_bidq[:n], "ask_qty": self.t_askq[:n],
            "trade_event": trades[:, 0], "trade_price": trades[:, 1], "trade_qty": trades[:, 2], "trade_side": trades[:, 3],
        }
