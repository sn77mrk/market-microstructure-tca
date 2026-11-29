import numpy as np

from mmtca import metrics


def make_tape(bid, ask, bq, aq, times=None):
    n = len(bid)
    return {"time": np.arange(n, dtype=float) if times is None else times, "bid": np.array(bid, float), "ask": np.array(ask, float),
            "bid_qty": np.array(bq), "ask_qty": np.array(aq), "trade_event": np.array([], dtype=np.int64),
            "trade_price": np.array([], dtype=np.int64), "trade_qty": np.array([], dtype=np.int64), "trade_side": np.array([], dtype=np.int64)}


def test_spread_and_mid():
    t = make_tape([100, 100], [102, 101], [5, 5], [5, 5])
    assert list(metrics.quoted_spread(t)) == [2, 1]
    assert list(metrics.mid_series(t)) == [101.0, 100.5]


def test_ofi_matches_hand_computation():
    # event 1: bid price up (new level, qty 7) -> +7; ask unchanged (qty 5 -> 4): "Pa>=Pa_prev" adds qa_prev=5, "Pa<=Pa_prev" subtracts qa_new=4 -> +1
    t = make_tape([100, 101], [103, 103], [10, 7], [5, 4])
    ofi = metrics.order_flow_imbalance(t)
    assert ofi[0] == 0 and ofi[1] == 7 - 0 - 4 + 5


def test_ofi_negative_when_ask_depth_rises_after_price_cut():
    t = make_tape([100, 100], [103, 102], [10, 10], [5, 8])
    ofi = metrics.order_flow_imbalance(t)
    # bid unchanged: +10 - 10 = 0 ; ask price fell: -qa_new = -8, (Pa >= Pa_prev) false
    assert ofi[1] == -8


def test_autocorrelation_of_alternating_signs():
    x = np.array([1, -1] * 500)
    acf = metrics.autocorrelation(x, 3)
    assert acf[0] < -0.99 and acf[1] > 0.99


def test_trade_signs_collapse_multi_level_fills():
    t = make_tape([100] * 3, [101] * 3, [1] * 3, [1] * 3)
    t["trade_event"] = np.array([0, 0, 2]); t["trade_side"] = np.array([1, 1, -1])
    assert list(metrics.trade_signs(t)) == [1, -1]


def test_realized_variance_and_bipower_on_gaussian_walk():
    rng = np.random.default_rng(0)
    path = np.cumsum(rng.normal(0, 1.0, 20_000))
    rv, bv = metrics.realized_variance(path), metrics.bipower_variation(path)
    assert abs(rv / 20_000 - 1) < 0.05 and abs(bv / rv - 1) < 0.05
    jumpy = path.copy(); jumpy[10_000:] += 80.0                 # one big jump
    assert metrics.realized_variance(jumpy) / metrics.bipower_variation(jumpy) > 1.2


def test_vwap_and_twap():
    assert metrics.vwap(np.array([10.0, 20.0]), np.array([1, 3])) == 17.5
    assert metrics.twap(np.array([10.0, 20.0])) == 15.0


def test_bin_helpers():
    times = np.array([0.5, 1.5, 1.7, 4.2])
    assert list(metrics.bin_sum(times, np.array([1.0, 2.0, 3.0, 4.0]), 1.0, 5.0)) == [1.0, 5.0, 0.0, 0.0, 4.0]
    last = metrics.bin_last(times, np.array([1.0, 2.0, 3.0, 4.0]), 1.0, 5.0)
    assert list(last) == [1.0, 3.0, 3.0, 3.0, 4.0]
