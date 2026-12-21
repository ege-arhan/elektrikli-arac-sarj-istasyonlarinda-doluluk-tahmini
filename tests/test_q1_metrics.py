"""Purely synthetic checks for the post-warm-up decision diagnostics."""
import numpy as np
import pandas as pd
import pytest

from src.q1.metrics import MODELS, analyze, calibration, costs, paired, results


def test_calibration_edges_and_within_bin_residual():
    y = np.array([0, 1, 0, 1, 1])
    p = np.array([0, .1, .11, .9, 1])
    s, bins = calibration(y, p)
    assert [b['n'] for b in bins] == [1, 2, 0, 0, 0, 0, 0, 0, 0, 2]
    assert bins[2]['observed'] is None
    assert s['ece'] == pytest.approx((2*.395 + 2*.05) / 5)
    assert s['brier'] == pytest.approx((.9**2 + .11**2 + .1**2) / 5)
    grouped = ((1-.105)**2 + .105**2 + 2*.05**2) / 5
    assert s['binned_brier'] == pytest.approx(grouped)
    assert s['residual'] == pytest.approx(s['brier']-grouped)
    assert s['residual'] != 0


def test_costs_use_probability_threshold_and_ties():
    loss, fp, fn = costs(np.array([0, 0, 1, 1]), np.array([.1, 1/6, 1/6, .1]), 5)
    assert (fp, fn) == (1, 1)
    assert loss.tolist() == [0, 1, 0, 5]


def test_weekly_contrast_uses_pooled_means_and_preserves_pairing():
    stats = paired(np.array([6, -1]), np.array([10, 1]))
    assert stats['delta'] == pytest.approx(5/11)
    assert stats['lo'] == -1 and stats['hi'] == .6


def test_initially_free_is_a_forecast_time_condition():
    arrays = {m: [.25, .5, .75, .9] for m in MODELS}
    arrays.update(now=[0, 1, 1, 0], y=[0, 0, 1, 1], hour=[0, 0, 168, 168],
                  xw=[0, 0, 1, 1], cw=[1, 1, 0, 0])
    out = results()
    analyze('tiny', arrays, out)
    cal = pd.DataFrame(out['calibration']).query("cohort=='free' and model=='now'").iloc[0]
    assert cal.n == 2 and cal.positives == 1 and cal.brier == .5
    c = pd.DataFrame(out['contrasts']).query("reference=='cw' and ratio==10")
    assert set(c.delta) == {-5.5}
    ep = pd.DataFrame(out['endpoints']).query("model=='now'")
    assert ep.n.sum() == 4 and ep.contribution.sum() == .5
    arrays['rh'][0] = np.nan
    with pytest.raises(ValueError, match='Nonfinite'):
        analyze('tiny', arrays, out)
