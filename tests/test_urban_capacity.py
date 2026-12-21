import pandas as pd
import pytest
from src.urban_capacity import capacities


def test_capacity_alignment_and_other_zone_exclusion():
    zones = pd.DataFrame({'charge_count': [8, 3]}, index=[7, 1])
    raw = pd.DataFrame({'TAZID': [1, 7, 7, 11], 'station_id': [10, 20, 30, 40],
                        'charge_count': [3, 2, 6, 13]})
    total, retained = capacities(zones, raw, raw.iloc[:2])
    assert total.tolist() == [8, 3]
    assert retained.tolist() == [2, 3]
    with pytest.raises(ValueError, match='eksik'):
        capacities(zones, raw, raw.iloc[:1])
    with pytest.raises(ValueError, match='farklı'):
        capacities(zones, raw.iloc[:2], raw.iloc[:2])
