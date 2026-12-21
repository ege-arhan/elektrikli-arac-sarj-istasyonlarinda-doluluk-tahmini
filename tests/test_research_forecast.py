"""Time alignment, interval union, conditional cells and causal adaptation checks."""
import numpy as np
import pandas as pd
from src.research.forecast import features, fit_table, grid, panels, threshold
from src.research.rolling import updated_cells


def test_interval_union_and_boundaries():
    hours = pd.date_range('2020-01-01', periods=3, freq='h', tz='UTC')
    a = hours[0]
    sessions = pd.DataFrame([
        ('a', a + pd.Timedelta(seconds=1), a + pd.Timedelta(hours=1)),
        ('a', a + pd.Timedelta(minutes=45), a + pd.Timedelta(minutes=75)),
        ('b', a, a + pd.Timedelta(minutes=15)),
    ], columns=['port','start','end'])
    state = grid(sessions,hours)
    assert state[:,0].tolist() == [0,1,1,1,1,0,0,0,0]
    assert state[:,1].tolist() == [1,0,0,0,0,0,0,0,0]


def test_alignment_and_known_history_only():
    hours = pd.date_range('2020-01-01', periods=1000, freq='h', tz='UTC')
    df = pd.DataFrame([('a', hours[0], hours[1]),
                       ('a', hours[800]+pd.Timedelta(minutes=15), hours[801]),
                       ('a', hours[999], hours[999]+pd.Timedelta(minutes=10))],
                      columns=['port','start','end'])
    panel, = panels(df,'network',[('test',hours[760],hours[805]+pd.Timedelta(hours=1))],{})
    assert panel.times[-1] == hours[800]
    assert not panel.x[-1,0] and not panel.active[-1]
    assert panel.targets[15][-1] and not panel.targets[60][-1]
    y = grid(df,hours)[::4]
    before, mask = features(hours,y)
    assert mask[719,0] and not mask[720,0]
    y[801:] = ~y[801:]
    after, _ = features(hours,y)
    np.testing.assert_array_equal(before[:801],after[:801])


def test_rolling_uses_only_completed_outcomes_and_expires_oldest():
    hours = pd.date_range('2020-10-17', periods=900, freq='h', tz='UTC')
    state = np.random.default_rng(1).integers(0,2,(len(hours),5)).astype(bool)
    result = updated_cells(hours,state)
    local = hours.tz_convert('America/Los_Angeles')
    for t in (720,721,862,899):
        idx = np.arange(t-720,t)
        idx = idx[(local.hour[idx]==local.hour[t]) &
                  ((local.dayofweek[idx]>=5)==(local.dayofweek[t]>=5))]
        for j in range(5):
            same = state[idx] == state[t,j]
            p = (state[idx+1][same].sum()+1)/(same.sum()+2)
            assert result[t-720,j] == p
    state[751:] = ~state[751:]
    np.testing.assert_array_equal(result[:31], updated_cells(hours,state)[:31])


def test_smoothing_and_decision_cut():
    table = fit_table(np.array([0,0,1]),np.array([0,1,1]))
    assert len(table)==96 and table[0]==.5 and table[1]==2/3 and table[95]==.5
    assert threshold([0,1,1],[.2,.9,.6])==.6


def test_matched_refits_consume_only_completed_labels():
    from src.research.matched import rolling_blocks

    n = 7606
    forecasts = []
    for train, future in rolling_blocks(n):
        assert train.stop - train.start == 720
        assert train.stop - 1 + 1 == future.start
        assert future.stop - future.start <= 168
        forecasts.extend(range(future.start, future.stop))
    assert forecasts == list(range(720,n))
