import numpy as np

from mmtca.sim import MarketSimulator


def test_same_seed_same_tape():
    a, b = MarketSimulator(3, 4000), MarketSimulator(3, 4000)
    a.run(); b.run()
    ta, tb = a.tape(), b.tape()
    for k in ("bid", "ask", "bid_qty", "ask_qty", "trade_price", "trade_qty"):
        assert np.array_equal(ta[k], tb[k], equal_nan=True)


def test_different_seed_differs():
    a, b = MarketSimulator(1, 3000), MarketSimulator(2, 3000)
    a.run(); b.run()
    assert not np.array_equal(a.tape()["trade_price"][:200], b.tape()["trade_price"][:200])


def test_book_never_crossed_and_invariants_hold():
    s = MarketSimulator(4, 8000)
    for _ in range(8000):
        s.step()
        assert s.book.best_bid() < s.book.best_ask()
    s.book.check_invariants()
    tp = s.tape()
    assert np.nanmin(tp["ask"] - tp["bid"]) >= 1


def test_clone_is_independent_and_continues_identically():
    s = MarketSimulator(5, 4000)
    s.run(1500)
    c = s.clone()
    s.run(); c.run()
    assert np.array_equal(s.tape()["trade_price"], c.tape()["trade_price"])
    d = s.clone()
    d.book.add_market(1, 10_000)               # change the clone only
    assert s.book.best_ask() != d.book.best_ask()


def test_event_times_sorted_and_u_shaped():
    s = MarketSimulator(6, 60_000)
    t = s.times
    assert np.all(np.diff(t) >= 0) and 0 <= t[0] and t[-1] <= s.p.day_seconds
    h, _ = np.histogram(t, bins=10)
    assert h[0] > h[5] and h[-1] > h[5]


def test_trade_signs_are_persistent():
    from mmtca.metrics import autocorrelation, trade_signs
    s = MarketSimulator(8, 80_000)
    s.run()
    acf = autocorrelation(trade_signs(s.tape()), 2)
    assert 0.3 < acf[0] < 0.5 and acf[1] < acf[0]       # planted: lag 1 = 2*0.70 - 1 = 0.40, geometric decay
