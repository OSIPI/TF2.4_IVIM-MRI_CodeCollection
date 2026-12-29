import numpy as np
import pytest

from src.wrappers.OsipiBase import OsipiBase

BVALUES = np.array([0, 10, 20, 50, 100, 200, 400, 600, 800])
D, F, DP = 0.001, 0.1, 0.05


def ivim_signal(bvalues):
    return F * np.exp(-bvalues * DP) + (1 - F) * np.exp(-bvalues * D)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("method", ["WLS", "RLM"])
def test_no_b0_raises(method):
    bvalues = BVALUES[1:]
    fit = OsipiBase(algorithm="DT_IIITN_WLS", bvalues=bvalues, method=method)
    with pytest.raises(ValueError, match="b-value of 0"):
        fit.osipi_fit(ivim_signal(bvalues))


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_empty_voxel_still_returns_zeros():
    # only missing b-values are an error, a voxel without signal is not
    fit = OsipiBase(algorithm="DT_IIITN_WLS", bvalues=BVALUES)
    empty = fit.ivim_fit(np.zeros(len(BVALUES)))
    assert empty == {"D": 0, "f": 0, "Dp": 0}

    result = fit.osipi_fit(ivim_signal(BVALUES))
    np.testing.assert_allclose([result["D"], result["f"], result["Dp"]], [D, F, DP], rtol=0.01)
