import numpy as np
import pandas as pd

from info import change, known_before


def test_외부_자료는_전날까지_나온_값만_쓴다():
    s = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-05"]))
    korea = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"])
    np.testing.assert_array_equal(known_before(s, korea), [np.nan, 1, 2, 2, 3])


def test_특징은_미래_값에_영향받지_않는다():
    s = pd.Series(np.random.default_rng(0).normal(size=300).cumsum())
    later = s.copy()
    later[200:] += 100
    pd.testing.assert_series_equal(change(s, 20)[:200], change(later, 20)[:200])
