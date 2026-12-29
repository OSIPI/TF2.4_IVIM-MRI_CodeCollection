import numpy as np
import pytest

from src.wrappers.OsipiBase import OsipiBase

BVALUES = np.array([0, 5, 10, 20, 35, 50, 75, 100, 150, 200, 300, 400, 600, 800])


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("algorithm, rtol", [
    ("OGC_AmsterdamUMC_biexp", 1e-3),
    ("OGC_AmsterdamUMC_biexp_segmented", 0.05),
    ("OGC_AmsterdamUMC_Bayesian_biexp", 0.05),
])
@pytest.mark.parametrize("bounds, truth", [
    # each case leaves out one value of the default initial guess (D 0.001, f 0.1, Dp 0.01, S0 1)
    ({"Dp": [0.02, 0.2]}, {"D": 0.001, "f": 0.1, "Dp": 0.05}),
    ({"f": [0.2, 0.4]}, {"D": 0.001, "f": 0.3, "Dp": 0.05}),
    ({"D": [0.0012, 0.005]}, {"D": 0.0015, "f": 0.2, "Dp": 0.05}),
    ({"D": [0, 0.0009]}, {"D": 0.0007, "f": 0.2, "Dp": 0.05}),
])
def test_default_initial_guess_outside_bounds(algorithm, rtol, bounds, truth):
    signal = truth["f"] * np.exp(-BVALUES * truth["Dp"]) + (1 - truth["f"]) * np.exp(-BVALUES * truth["D"])
    all_bounds = {"S0": [0.7, 1.3], "f": [0, 1], "Dp": [0.005, 0.2], "D": [0, 0.005], **bounds}

    fit = OsipiBase(algorithm=algorithm, bvalues=BVALUES, thresholds=150, bounds=all_bounds)
    result = fit.osipi_fit(signal)

    for name, value in truth.items():
        np.testing.assert_allclose(result[name], value, rtol=rtol, err_msg=name)
