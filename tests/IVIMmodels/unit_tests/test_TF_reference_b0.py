import numpy as np
import pytest

from src.original.fitting.TF_reference.segmented_IVIMfit import segmented_IVIM_fit
from src.wrappers.OsipiBase import OsipiBase

BVALUES = np.array([0, 10, 20, 50, 100, 200, 400, 600, 800])
D, F, DP = 0.001, 0.1, 0.05


def ivim_signal(bvalues):
    return F * np.exp(-bvalues * DP) + (1 - F) * np.exp(-bvalues * D)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("bvalues", [
    np.insert(BVALUES, 0, 0),  # b = 0 twice at the start
    np.append(BVALUES, 0),  # and once at each end
])
def test_repeated_b0(bvalues):
    # the two b = 0 signals differ, only their mean is the true S0
    signal = 1000 * ivim_signal(bvalues)
    signal[bvalues == 0] = [950, 1050]

    result = OsipiBase(algorithm="TF_reference_IVIMfit", bvalues=bvalues).osipi_fit(signal)

    np.testing.assert_allclose(result["D"], D, rtol=0.01)
    np.testing.assert_allclose(result["f"], F, rtol=0.01)
    np.testing.assert_allclose(result["Dp"], DP, rtol=0.01)


def test_no_b0_raises():
    bvalues = BVALUES[1:]
    with pytest.raises(ValueError, match="b-value of 0"):
        segmented_IVIM_fit(bvalues, ivim_signal(bvalues))
