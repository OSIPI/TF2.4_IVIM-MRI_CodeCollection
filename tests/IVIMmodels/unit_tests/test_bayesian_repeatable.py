import numpy as np
import pytest

from src.wrappers.OsipiBase import OsipiBase

BVALUES = np.array([0, 10, 20, 50, 100, 200, 400, 600, 800])


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_full_volume_fit_is_repeatable():
    rng = np.random.default_rng(1)
    f = rng.uniform(0.05, 0.3, (20, 1))
    D = rng.uniform(0.0005, 0.002, (20, 1))
    Dp = rng.uniform(0.02, 0.1, (20, 1))
    signals = f * np.exp(-BVALUES * Dp) + (1 - f) * np.exp(-BVALUES * D)
    signals = signals + rng.normal(0, 0.01, signals.shape)

    fit = OsipiBase(algorithm="OGC_AmsterdamUMC_Bayesian_biexp", bvalues=BVALUES)
    global_state = np.random.get_state()
    first = fit.osipi_fit_full_volume(signals)
    second = fit.osipi_fit_full_volume(signals)

    assert first is not False
    for name in ("f", "D", "Dp"):
        np.testing.assert_array_equal(first[name], second[name], err_msg=name)
    # the fit should not touch NumPy's global random numbers either
    np.testing.assert_equal(np.random.get_state(), global_state)
