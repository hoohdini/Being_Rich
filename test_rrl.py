import numpy as np
import pandas as pd

import rrl
from test_backtest import random_walk


def test_기울기가_수치미분과_같다():
    rng = np.random.default_rng(0)
    theta, x, ret = rng.normal(0, 0.5, (2, 6)), rng.normal(size=(200, 2, 4)), rng.normal(0.0005, 0.01, (200, 2))
    grad = rrl.score_and_grad(theta, x, ret, 0.001, 0.002)[1]
    for p in range(6):
        step = np.zeros_like(theta)
        step[:, p] = 1e-6
        up, down = (rrl.score_and_grad(theta + s, x, ret, 0.001, 0.002)[0] for s in (step, -step))
        np.testing.assert_allclose(grad[:, p], (up - down) / 2e-6, rtol=1e-4, atol=1e-6)


def test_검증_구간_가격은_학습에_들어가지_않는다():
    df = random_walk(0, 900)
    split = df.index[600]
    changed = df.copy()
    changed.iloc[600:] *= np.random.default_rng(1).uniform(0.5, 2, (300, 2))
    (a,), theta_a, _ = rrl.train([df], split)
    (b,), theta_b, _ = rrl.train([changed], split)
    np.testing.assert_array_equal(theta_a, theta_b)
    pd.testing.assert_series_equal(a[:600], b[:600])
