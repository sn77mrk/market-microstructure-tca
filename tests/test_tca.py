import numpy as np
import pytest

from mmtca.orderbook import BUY, SELL
from mmtca.sim import MarketSimulator
from mmtca.tca import (almgren_chriss_weights, counterfactual_mids, execute, execute_pov, kappa_T_from_risk,
                       linear_weights, split_quantity, twap_weights)

WINDOW = 1200


@pytest.fixture(scope="module")
def warmed():
    sim = MarketSimulator(21, 2400, seasonal=False)
    sim.run(1200)
    return sim


def test_split_quantity_sums_exactly():
    for total in (1, 7, 100, 3414):
        for w in (twap_weights(7), linear_weights(7, True), almgren_chriss_weights(7, 3.0)):
            q = split_quantity(total, w)
            assert q.sum() == total and (q >= 0).all()


def test_ac_weights_limits_and_shape():
    n = 10
    assert np.allclose(almgren_chriss_weights(n, 0.0), twap_weights(n))
    w = almgren_chriss_weights(n, 4.0)
    assert abs(w.sum() - 1) < 1e-12 and np.all(np.diff(w) < 0)          # decreasing: trade faster early
    assert almgren_chriss_weights(n, 6.0)[0] > almgren_chriss_weights(n, 2.0)[0]


def test_kappa_formula():
    assert kappa_T_from_risk(0.0, 1.0, 1.0, 10) == 0.0
    assert abs(kappa_T_from_risk(4.0, 1.0, 1.0, 10) - 20.0) < 1e-12


def test_shortfall_identity_for_buys_and_sells(warmed):
    cf = counterfactual_mids(warmed, WINDOW)
    for side in (BUY, SELL):
        r = execute(warmed, side, split_quantity(1500, twap_weights(10)), WINDOW, cf)
        assert r.filled == 1500 and r.unfilled == 0
        assert r.shortfall_bps == pytest.approx(r.execution_bps + r.impact_bps + r.timing_bps, abs=1e-9)
        assert r.execution_bps > 0                                       # crossing the spread always costs


def test_pov_identity_and_fills_everything(warmed):
    r = execute_pov(warmed, BUY, 1500, 0.1, 10, WINDOW)
    assert r.filled == 1500
    assert r.shortfall_bps == pytest.approx(r.execution_bps + r.impact_bps + r.timing_bps, abs=1e-9)


def test_empty_order_has_zero_cost_and_does_not_change_sim(warmed):
    i_before, trades_before = warmed.i, len(warmed.trades)
    r = execute(warmed, BUY, np.zeros(5, dtype=np.int64), WINDOW)
    assert r.filled == 0 and r.shortfall_bps == 0.0
    assert warmed.i == i_before and len(warmed.trades) == trades_before     # the original sim is untouched


def test_first_slice_impact_is_zero_before_any_own_trade(warmed):
    cf = counterfactual_mids(warmed, WINDOW)
    r = execute(warmed, BUY, split_quantity(400, twap_weights(1)), WINDOW, cf)    # single slice at offset 0
    assert r.impact_bps == pytest.approx(0.0, abs=1e-12) and r.timing_bps == pytest.approx(0.0, abs=1e-12)


def test_bigger_orders_cost_more(warmed):
    cf = counterfactual_mids(warmed, WINDOW)
    small = execute(warmed, BUY, split_quantity(300, twap_weights(10)), WINDOW, cf)
    large = execute(warmed, BUY, split_quantity(6000, twap_weights(10)), WINDOW, cf)
    assert large.execution_bps + large.impact_bps > small.execution_bps + small.impact_bps
