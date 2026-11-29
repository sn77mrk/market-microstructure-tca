"""Limit order book with price-time priority.

Prices are integer ticks, quantities are integer shares. Resting orders are kept per price level in a FIFO
queue. Best prices are found with lazy-deletion heaps, cancels are O(1) (the order is zeroed in place and
skipped when it reaches the front), and a swap-remove list gives a uniformly random live order in O(1).
"""
from __future__ import annotations

import copy
import heapq
from collections import deque
from dataclasses import dataclass

BUY, SELL = 1, -1


@dataclass(slots=True)
class Order:
    oid: int
    side: int
    price: int
    qty: int


@dataclass(frozen=True, slots=True)
class Trade:
    price: int
    qty: int
    aggressor: int      # BUY if the incoming order was a buy
    maker_oid: int


class LimitOrderBook:
    def __init__(self) -> None:
        self._levels: dict[int, dict[int, deque[Order]]] = {BUY: {}, SELL: {}}
        self._depth: dict[int, dict[int, int]] = {BUY: {}, SELL: {}}
        self._heaps: dict[int, list[int]] = {BUY: [], SELL: []}   # BUY stores -price
        self._orders: dict[int, Order] = {}
        self._oid_list: list[int] = []
        self._oid_pos: dict[int, int] = {}

    # ------------------------------------------------------------------ queries
    def _best(self, side: int) -> int | None:
        heap, depth = self._heaps[side], self._depth[side]
        while heap:
            p = -heap[0] if side == BUY else heap[0]
            if p in depth:
                return p
            heapq.heappop(heap)
        return None

    def best_bid(self) -> int | None:
        return self._best(BUY)

    def best_ask(self) -> int | None:
        return self._best(SELL)

    def mid(self) -> float | None:
        b, a = self.best_bid(), self.best_ask()
        return None if b is None or a is None else (b + a) / 2.0

    def spread(self) -> int | None:
        b, a = self.best_bid(), self.best_ask()
        return None if b is None or a is None else a - b

    def depth_at(self, side: int, price: int) -> int:
        return self._depth[side].get(price, 0)

    def top_levels(self, side: int, n: int) -> list[tuple[int, int]]:
        prices = sorted(self._depth[side], reverse=(side == BUY))[:n]
        return [(p, self._depth[side][p]) for p in prices]

    @property
    def n_orders(self) -> int:
        return len(self._orders)

    def live_oid_at(self, index: int) -> int:
        return self._oid_list[index]

    def copy(self) -> "LimitOrderBook":
        return copy.deepcopy(self)

    # ------------------------------------------------------------------ mutations
    def add_limit(self, oid: int, side: int, price: int, qty: int) -> list[Trade]:
        """Match against the opposite side while marketable, rest any remainder."""
        if qty <= 0:
            raise ValueError("qty must be positive")
        trades: list[Trade] = []
        opp = -side
        while qty > 0:
            best = self._best(opp)
            if best is None or (side == BUY and best > price) or (side == SELL and best < price):
                break
            qty = self._match_level(opp, best, qty, side, trades)
        if qty > 0:
            self._rest(Order(oid, side, price, qty))
        return trades

    def add_market(self, side: int, qty: int) -> list[Trade]:
        """Walk the opposite side; any quantity the book cannot absorb is dropped."""
        if qty <= 0:
            raise ValueError("qty must be positive")
        trades: list[Trade] = []
        opp = -side
        while qty > 0:
            best = self._best(opp)
            if best is None:
                break
            qty = self._match_level(opp, best, qty, side, trades)
        return trades

    def cancel(self, oid: int) -> bool:
        order = self._orders.get(oid)
        if order is None:
            return False
        depth = self._depth[order.side]
        depth[order.price] -= order.qty
        order.qty = 0
        self._forget(oid)
        if depth[order.price] == 0:
            del depth[order.price]
            del self._levels[order.side][order.price]
        return True

    # ------------------------------------------------------------------ internals
    def _match_level(self, resting_side: int, price: int, qty: int, aggressor: int, trades: list[Trade]) -> int:
        queue = self._levels[resting_side][price]
        depth = self._depth[resting_side]
        while qty > 0 and queue:
            head = queue[0]
            if head.qty == 0:           # cancelled placeholder
                queue.popleft()
                continue
            fill = min(qty, head.qty)
            head.qty -= fill
            qty -= fill
            depth[price] -= fill
            trades.append(Trade(price, fill, aggressor, head.oid))
            if head.qty == 0:
                self._forget(head.oid)
                queue.popleft()
        if depth[price] == 0:
            del depth[price]
            del self._levels[resting_side][price]
        return qty

    def _rest(self, order: Order) -> None:
        levels = self._levels[order.side]
        if order.price not in levels:
            levels[order.price] = deque()
            self._depth[order.side][order.price] = 0
            heapq.heappush(self._heaps[order.side], -order.price if order.side == BUY else order.price)
        levels[order.price].append(order)
        self._depth[order.side][order.price] += order.qty
        self._orders[order.oid] = order
        self._oid_pos[order.oid] = len(self._oid_list)
        self._oid_list.append(order.oid)

    def _forget(self, oid: int) -> None:
        self._orders.pop(oid, None)
        pos = self._oid_pos.pop(oid)
        last = self._oid_list.pop()
        if last != oid:
            self._oid_list[pos] = last
            self._oid_pos[last] = pos

    # ------------------------------------------------------------------ checks (used by tests)
    def check_invariants(self) -> None:
        b, a = self.best_bid(), self.best_ask()
        assert b is None or a is None or b < a, "crossed book"
        live = 0
        for side in (BUY, SELL):
            for price, qty in self._depth[side].items():
                level_qty = sum(o.qty for o in self._levels[side][price])
                assert qty == level_qty > 0, "depth does not match the queue"
                live += sum(1 for o in self._levels[side][price] if o.qty > 0)
        assert live == len(self._orders) == len(self._oid_list) == len(self._oid_pos), "order bookkeeping"
