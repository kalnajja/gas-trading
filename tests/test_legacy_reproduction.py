"""The legacy re-implementations must regenerate what the original scripts saved in 2025."""
import pytest

from gasweather import config as C
from gasweather import legacy

pytestmark = pytest.mark.skipif(not C.PRICES_CSV.exists() or not C.WEATHER_CSV.exists(), reason="data snapshot missing")


@pytest.fixture(scope="module")
def reproduction():
    return legacy.reproduce_saved_outputs(legacy.legacy_frame())


def test_original_numbers_are_reproduced_exactly(reproduction):
    checked = reproduction.dropna(subset=["reproduced"])
    assert len(checked) == 4
    for row in checked.itertuples():
        assert row.reproduced == pytest.approx(row.saved_original, abs=1e-6), row.quantity


def test_saved_charts_contain_the_train_test_reset(reproduction):
    jumps = reproduction[reproduction["quantity"].str.startswith("artificial")]
    assert (jumps["saved_original"] < -0.15).all()
