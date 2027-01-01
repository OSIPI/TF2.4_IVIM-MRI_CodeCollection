import numpy as np
import pytest

from src.wrappers.OsipiBase import OsipiBase

BVALUES = np.array([10, 20, 50, 100, 200, 400, 600, 800])


def ivim_volume(f, D, Dp):
    f, D, Dp = f[..., None], D[..., None], Dp[..., None]
    return f * np.exp(-BVALUES * Dp) + (1 - f) * np.exp(-BVALUES * D)


def test_IAR_LU_biexp_fits_volume_without_b0():
    truth = {
        "f": np.array([[0.1, 0.2], [0.3, 0.0]]),
        "D": np.array([[0.001, 0.0015], [0.0008, 0.0]]),
        "Dp": np.array([[0.05, 0.03], [0.08, 0.0]]),
    }
    signals = ivim_volume(**truth)
    signals[1, 1] = 0  # background voxel, has to stay masked out

    fit = OsipiBase(algorithm="IAR_LU_biexp", bvalues=BVALUES)
    result = fit.osipi_fit_full_volume(signals)

    assert result is not False
    for name in truth:
        np.testing.assert_allclose(result[name], truth[name], rtol=0.01, err_msg=name)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_bayesian_full_volume_needs_b0():
    signals = ivim_volume(np.full((2, 2), 0.1), np.full((2, 2), 0.001), np.full((2, 2), 0.05))
    fit = OsipiBase(algorithm="OGC_AmsterdamUMC_Bayesian_biexp", bvalues=BVALUES)
    with pytest.raises(ValueError, match="b-value of 0"):
        fit.ivim_fit_full_volume(signals)
