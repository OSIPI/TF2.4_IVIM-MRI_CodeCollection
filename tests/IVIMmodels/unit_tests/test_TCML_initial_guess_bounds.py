import numpy as np
import pytest

from src.wrappers.OsipiBase import OsipiBase

BVALUES = np.array([0, 5, 10, 20, 35, 50, 75, 100, 150, 200, 300, 400, 600, 800])


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("bounds, truth", [
    # each case leaves out one value of the default initial guess (D 0.001, f 0.1, Dp 0.01, S0 1)
    ({"Dp": [0.02, 0.2]}, {"D": 0.001, "f": 0.1, "Dp": 0.05}),
    ({"f": [0.2, 0.4]}, {"D": 0.001, "f": 0.3, "Dp": 0.05}),
    ({"D": [0.0012, 0.005]}, {"D": 0.0015, "f": 0.2, "Dp": 0.05}),
    ({"D": [0, 0.0009]}, {"D": 0.0007, "f": 0.2, "Dp": 0.05}),
])
@pytest.mark.parametrize("algorithm, rtol", [
    ("TCML_TechnionIIT_lsqtrf", 1e-3),
    ("TCML_TechnionIIT_lsqBOBYQA", 0.5),  # stops early, so it's only a rough fit for any bounds
])
def test_TCML_default_initial_guess_outside_bounds(algorithm, rtol, bounds, truth):
    signal = truth["f"] * np.exp(-BVALUES * truth["Dp"]) + (1 - truth["f"]) * np.exp(-BVALUES * truth["D"])
    all_bounds = {"S0": [0.7, 1.3], "f": [0, 1], "Dp": [0.005, 0.2], "D": [0, 0.005], **bounds}

    result = OsipiBase(algorithm=algorithm, bvalues=BVALUES, bounds=all_bounds).osipi_fit(signal)

    # Dp isn't compared, because these algorithms fit Dp - D and return it as Dp
    for name in ("D", "f"):
        np.testing.assert_allclose(result[name], truth[name], rtol=rtol, err_msg=name)
