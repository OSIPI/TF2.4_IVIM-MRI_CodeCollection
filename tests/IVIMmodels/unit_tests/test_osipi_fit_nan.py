import warnings

import numpy as np
import pytest

from src.wrappers.OsipiBase import OsipiBase

BVALUES = np.array([0, 10, 20, 50, 100, 200, 400, 800], dtype=float)


def signal():
    return 0.2 * np.exp(-0.02 * BVALUES) + 0.8 * np.exp(-0.001 * BVALUES)


class RecordingFit(OsipiBase):
    def __init__(self, bvalues=BVALUES):
        super().__init__(
            bvalues=bvalues,
            bounds={
                "S0": [0.7, 1.3],
                "f": [0, 1.0],
                "Dp": [0.005, 0.2],
                "D": [0, 0.005],
            },
            initial_guess={"S0": 1, "f": 0.1, "Dp": 0.01, "D": 0.001},
        )

    def ivim_fit(self, data):
        if np.isnan(data).any():
            raise AssertionError("A voxel containing NaN was passed to the fitter")
        return {"f": float(data[-1]), "Dp": 0.02, "D": 0.001}


@pytest.fixture(autouse=True)
def quiet_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def use_threads(monkeypatch):
    import src.wrappers.OsipiBase as module
    from joblib import Parallel

    calls = []

    def parallel(*args, **kwargs):
        calls.append(kwargs.get("n_jobs"))
        return Parallel(*args, backend="threading", **kwargs)

    monkeypatch.setattr(module, "Parallel", parallel)
    return calls


@pytest.mark.parametrize("njobs", [1, 2, -1])
@pytest.mark.parametrize("position", [0, 3, 7])
def test_nan_at_any_position_returns_zeros(position, njobs, monkeypatch):
    calls = use_threads(monkeypatch)
    data = np.stack([signal() for _ in range(3)])
    data[1, position] = np.nan
    original = data.copy()

    result = RecordingFit().osipi_fit(data, njobs=njobs)

    for key in ("f", "Dp", "D"):
        assert result[key][1] == 0
        assert np.isfinite(result[key]).all()
    assert result["D"][0] == 0.001
    assert result["D"][2] == 0.001
    np.testing.assert_array_equal(data, original)
    assert bool(calls) == (njobs != 1)


def test_unsorted_bvalues_and_multidimensional_data():
    order = np.array([3, 7, 0, 1, 2, 4, 5, 6])
    s = signal()[order]
    data = np.stack([[s, s.copy()], [s.copy(), s.copy()]])
    data[0, 1, 1] = np.nan  # b = 800, the minimum b-value is at index 2
    data[1, 0, 2] = np.nan  # b = 0

    result = RecordingFit(bvalues=BVALUES[order]).osipi_fit(data)

    np.testing.assert_array_equal(result["D"], [[0.001, 0], [0, 0.001]])


def test_single_voxel_all_nan_and_integer_input():
    model = RecordingFit()
    single = signal()
    single[-1] = np.nan
    assert model.osipi_fit(single)["D"] == 0

    all_nan = np.full((3, len(BVALUES)), np.nan)
    for values in model.osipi_fit(all_nan).values():
        np.testing.assert_array_equal(values, np.zeros(3))

    integer = np.array(
        [[100, 95, 90, 80, 70, 60, 50, 40], [100, 90, 80, 70, 60, 50, 40, 30]]
    )
    np.testing.assert_array_equal(model.osipi_fit(integer)["f"], [0.4, 0.3])


def test_empty_volume_and_missing_bvalues():
    empty = np.empty((0, len(BVALUES)))
    assert RecordingFit().osipi_fit(empty)["D"].shape == (0,)

    model = RecordingFit()
    model.bvalues = None
    with pytest.raises(ValueError, match="b-values must be provided"):
        model.osipi_fit(np.stack([signal()]))


@pytest.mark.parametrize("algorithm", ["ETP_SRI_LinearFitting", "PV_MUMC_biexp"])
def test_real_algorithm_skips_voxel_with_missing_measurement(algorithm):
    data = np.stack([signal() for _ in range(3)])
    reference = OsipiBase(bvalues=BVALUES, algorithm=algorithm).osipi_fit(data.copy())
    data[1, -1] = np.nan

    result = OsipiBase(bvalues=BVALUES, algorithm=algorithm).osipi_fit(data)

    for key in ("f", "Dp", "D"):
        assert result[key][1] == 0
        np.testing.assert_allclose(result[key][[0, 2]], reference[key][[0, 2]])
