import numpy as np
import pandas as pd
import pytest


def synthetic_panel(n: int = 800, seed: int = 0, start: str = "2019-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    close = pd.Series(3.0 * np.exp(np.cumsum(rng.normal(0, 0.03, n))), index=idx)
    return pd.DataFrame({"close": close, "ret": close.pct_change(), "hdd_z": rng.normal(0, 1.2, n)},
                        index=idx).iloc[1:]


@pytest.fixture
def panel() -> pd.DataFrame:
    return synthetic_panel()
