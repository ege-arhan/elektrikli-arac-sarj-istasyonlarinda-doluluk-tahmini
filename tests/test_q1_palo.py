"""Small, source-free tests of Palo Alto exclusion and comparison rules."""
import numpy as np
import pandas as pd

from src.q1.palo import DURATION, METHODS, contrasts, flags, hourly_probs, known_rows


def test_flag_alignment_and_strict_cutoff():
    start = pd.Timestamp('2020-06-01', tz='UTC')
    sessions = pd.DataFrame({'start': start, 'end': start+pd.to_timedelta([24, 25, 1, 1], unit='h')},
                            index=[2, 0, 3, 1])
    extra = pd.DataFrame({DURATION: ['01:00:00']*4,
                          'Ended By': ['OK', 'OK', 'OK', 'Station Offline']})
    marked, qc = flags(sessions, extra)
    assert marked.tolist() == [False, True, True, False]
    assert qc['union'] == 2 and qc['within_minute_of_day_multiple'] == 1


def test_unknown_tick_masks_history_and_target_by_port():
    times = pd.date_range('2020-05-01', periods=7, freq='h', tz='UTC')
    # One flagged session covers tick 2 only. Tick 3 is at its excluded end.
    sessions = pd.DataFrame({'start': [times[1]+pd.Timedelta(minutes=5), times[0]],
                             'end': [times[3], times[6]], 'port': ['b', 'a']})
    valid, targets = known_rows(sessions, [True, False], times, window=3)
    assert valid[:, 0].all()
    assert np.flatnonzero(~valid[:, 1]).tolist() == [1, 2, 3, 4]
    assert np.flatnonzero(targets[:, 1]).tolist() == [1]


def test_table_past_only_ignores_excluded_rows_and_keeps_time_window():
    cells = np.array([[4, 5], [4, 5], [4, 5], [4, 6], [4, 5]])
    y = np.array([[0, 1], [1, 1], [0, 1], [1, 0], [0, 1]])
    valid = np.ones_like(y, dtype=bool)
    valid[1:3, 0] = False
    pred = hourly_probs(cells, y, valid, window=2)
    for i in range(2, 5):
        for p in range(2):
            match = (cells[i-2:i] == cells[i, p]) & valid[i-2:i]
            assert pred[i-2, p] == (1+y[i-2:i][match].sum())/(2+match.sum())
    y[~valid] ^= 1
    y[-1] ^= 1
    np.testing.assert_array_equal(pred, hourly_probs(cells, y, valid, window=2))


def test_contrasts_use_summed_sse_and_unequal_block_sizes():
    weeks = pd.DataFrame({'scenario': 'mock', 'n': [100, 100, 100, 100, 10], 'positives': 3,
                          **{m:[1.0]*5 for m in METHODS}})
    weeks.loc[4, 'xf'] = 3
    c = contrasts(weeks).query("a=='xf' and b=='cf'")
    assert c.blocks.tolist() == [5, 3, 2]
    np.testing.assert_allclose(c.delta, 2/410)
