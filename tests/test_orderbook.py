import random

import pytest

from mmtca.orderbook import BUY, SELL, LimitOrderBook


def test_price_time_priority_and_partial_fill():
    b = LimitOrderBook()
    b.add_limit(1, BUY, 100, 10)
    b.add_limit(2, BUY, 100, 5)
    b.add_limit(3, BUY, 99, 20)
    trades = b.add_market(SELL, 12)
    assert [(t.maker_oid, t.price, t.qty) for t in trades] == [(1, 100, 10), (2, 100, 2)]
    assert b.depth_at(BUY, 100) == 3 and b.best_bid() == 100
    b.check_invariants()


def test_market_order_walks_levels_and_drops_remainder():
    b = LimitOrderBook()
    b.add_limit(1, SELL, 101, 5)
    b.add_limit(2, SELL, 102, 5)
    trades = b.add_market(BUY, 8)
    assert [(t.price, t.qty) for t in trades] == [(101, 5), (102, 3)]
    assert b.best_ask() == 102 and b.depth_at(SELL, 102) == 2
    assert sum(t.qty for t in b.add_market(BUY, 100)) == 2     # only 2 shares were left
    assert b.best_ask() is None


def test_marketable_limit_order_trades_then_rests():
    b = LimitOrderBook()
    b.add_limit(1, SELL, 101, 4)
    trades = b.add_limit(2, BUY, 102, 10)
    assert [(t.price, t.qty) for t in trades] == [(101, 4)]
    assert b.best_bid() == 102 and b.depth_at(BUY, 102) == 6 and b.best_ask() is None
    b.check_invariants()


def test_cancel_removes_depth_and_skips_placeholder():
    b = LimitOrderBook()
    b.add_limit(1, BUY, 100, 10)
    b.add_limit(2, BUY, 100, 7)
    assert b.cancel(1) is True and b.cancel(1) is False
    assert b.depth_at(BUY, 100) == 7
    trades = b.add_market(SELL, 5)
    assert [(t.maker_oid, t.qty) for t in trades] == [(2, 5)]
    assert b.cancel(2) and b.best_bid() is None
    b.check_invariants()


def test_rejects_non_positive_quantity():
    b = LimitOrderBook()
    with pytest.raises(ValueError):
        b.add_limit(1, BUY, 100, 0)
    with pytest.raises(ValueError):
        b.add_market(BUY, -1)


def test_random_operations_keep_invariants_and_conserve_quantity():
    rng = random.Random(5)
    b = LimitOrderBook()
    next_oid, submitted, cancelled, maker_traded, taker_from_limit = 1, 0, 0, 0, 0
    for step in range(6000):
        r = rng.random()
        if r < 0.55:
            qty = rng.randint(1, 30)
            tr = b.add_limit(next_oid, rng.choice([BUY, SELL]), 100 + rng.randint(-8, 8), qty)
            submitted += qty
            taker_from_limit += sum(t.qty for t in tr)
            maker_traded += sum(t.qty for t in tr)
            next_oid += 1
        elif r < 0.75:
            maker_traded += sum(t.qty for t in b.add_market(rng.choice([BUY, SELL]), rng.randint(1, 40)))
        elif b.n_orders:
            oid = b.live_oid_at(rng.randrange(b.n_orders))
            cancelled += b._orders[oid].qty
            assert b.cancel(oid)
        if step % 250 == 0:
            b.check_invariants()
    b.check_invariants()
    resting = sum(o.qty for o in b._orders.values())
    # The book starts empty, so every share that ever rested came from a submitted limit order. Each submitted share
    # is still resting, was cancelled, traded immediately as the incoming order, or was consumed as a resting maker
    # (maker_traded counts the maker side of every trade, from limit and market orders alike).
    assert submitted == resting + cancelled + taker_from_limit + maker_traded
