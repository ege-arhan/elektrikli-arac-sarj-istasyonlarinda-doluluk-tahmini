"""First-window control and state-specific fallback for sparse cells."""
import numpy as np
import pandas as pd

from src.q1.local_start import contrasts, table_predictions, update_tables


def test_empty_cell_uses_only_current_state():
    cell = np.array([0, 0, 48, 48])
    y = np.array([0, 0, 1, 1])
    base, pred, empty = table_predictions(cell, y, np.array([0, 48, 1, 49]))
    np.testing.assert_array_equal(empty, [False, False, True, True])
    np.testing.assert_allclose(base, [0.25, 0.75, 0.5, 0.5])
    np.testing.assert_allclose(pred, [0.25, 0.75, 0.25, 0.75])


def test_first_week_matches_and_no_label_leakage():
    hour = np.arange(900)
    cell = np.zeros(900, dtype=int)
    y = (hour >= 720).astype(int)
    p = update_tables(hour, cell, y, len(hour))
    for left, right in [('lb', 'wb'), ('cl', 'cw')]:
        np.testing.assert_array_equal(p[left][:168], p[right][:168])
        np.testing.assert_allclose(p[left], 1/722)
        np.testing.assert_allclose(p[right][168:], 169/722)


def test_denominator_is_row_count_and_after_week1_discards_first():
    b = pd.DataFrame(dict(n=[10, 5], xl=[1, 2], xw=[1, 1]))
    whole, later = contrasts(b, [('xw', 'xl')]).to_dict('records')
    assert whole['ties'] == 1 and whole['wins'] == 1
    assert whole['diff'] == -1/15
    assert later['ties'] == 0
    assert later['diff'] == later['lo'] == later['hi'] == -1/5
