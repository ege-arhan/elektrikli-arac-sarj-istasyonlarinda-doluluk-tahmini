from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.q1 import equal, replay
from src.research.forecast import caltech, utc


def test_archived_replays():
    replay.audit()
    equal.audit()


def test_swiss_gap_and_recovery():
    blocks = pd.read_csv('reports/q1/replay_blocks.tsv', sep='\t')
    part = blocks.query("year == 2025 and fit == 'common'")
    assert (part.n > 0).sum() == 20
    assert (part.iloc[18:29].n == 0).all()
    first = part.iloc[29]
    assert first.wmiss == first.n == 6086
    assert first.wb == first.cw == first.n/4
    wide = blocks.query("year == 2025 and fit == 'own'")
    assert wide.wmiss.sum() == 0
    np.testing.assert_array_equal(part.n, wide.n)


@pytest.mark.skipif(not Path('data/raw/acn/caltech_2020_Q4.json').exists(), reason='ACN files absent')
def test_coverage_caltech():
    df = caltech()
    first = df[df.end > utc('2020-11-01')].start.min().ceil('h')
    assert first == utc('2020-11-18 22:00')
    assert ((df.start <= first) & (df.end > first)).any()
    assert not ((df.start < utc('2020-11-01')) & (df.end > utc('2020-09-01'))).any()
