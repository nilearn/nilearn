"""Benchmarks for  nilearn.connectome."""
# ruff: noqa: ARG002

from typing import Any, ClassVar, Literal

import numpy as np
import scipy
from sklearn.covariance import EmpiricalCovariance

from nilearn.connectome import ConnectivityMeasure

from .._utils import _rng


def generate_signals(
    n_features: int,
    n_confounds: int,
    length: int,
    same_variance: bool = True,
    order: Literal["C", "F"] = "C",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate test signals.

    All returned signals have no trends at all (to machine precision).

    Adapted from  nilearn/tests/test_signal.py

    Parameters
    ----------
    n_features, n_confounds : int
        respectively number of features to generate, and number of confounds
        to use for generating noise signals.

    length : int
        number of samples for every signal.

    same_variance : :obj:`bool`, optional
        if True, every column of "signals" have a unit variance. Otherwise,
        a random amplitude is applied.

    order : "C" or "F"
        gives the contiguousness of the output arrays.

    Returns
    -------
    signals : numpy.ndarray, shape (length, n_features)
        Unperturbed signals.

    noises : numpy.ndarray, shape (length, n_features)
        Confound-based noises. Each column is a signal obtained by linear
        combination of all confounds signals (below). The coefficients in
        the linear combination are also random.

    confounds : numpy.ndarray, shape (length, n_confounds)
        Random signals used as confounds.
    """
    rng = _rng()

    # Generate random confounds
    confounds_shape = (length, n_confounds)
    confounds: np.ndarray = np.ndarray(confounds_shape, order=order)
    confounds[...] = rng.standard_normal(size=confounds_shape)
    confounds[...] = scipy.signal.detrend(confounds, axis=0)

    # Compute noise based on confounds, with random factors
    factors = rng.standard_normal(size=(n_confounds, n_features))
    noises_shape = (length, n_features)
    noises: np.ndarray = np.ndarray(noises_shape, order=order)
    noises[...] = np.dot(confounds, factors)
    noises[...] = scipy.signal.detrend(noises, axis=0)

    # Generate random signals with random amplitudes
    signals_shape = noises_shape
    signals: np.ndarray = np.ndarray(signals_shape, order=order)
    if same_variance:
        signals[...] = rng.standard_normal(size=signals_shape)
    else:
        signals[...] = (
            4.0 * abs(rng.standard_normal(size=signals_shape[1])) + 0.5
        ) * rng.standard_normal(size=signals_shape)

    signals[...] = scipy.signal.detrend(signals, axis=0)
    return signals, noises, confounds


def _signals(
    n_subjects: int, n_features: int, n_samples: int
) -> tuple[list[np.ndarray], np.ndarray]:
    """Generate signals and compute covariances \
    and apply confounds while computing covariances.
    """
    signals = []
    confounds = np.empty(1)
    for k in range(n_subjects):
        signal, _, confounds = generate_signals(
            n_features=n_features,
            n_confounds=5,
            length=n_samples + k,
            same_variance=False,
        )
        signals.append(signal)
        signal -= signal.mean(axis=0)
    return signals, confounds


class ConnectivityMeasureBenchmark:
    """Benchmarks for ConnectivityMeasure with input array sizes."""

    timeout: int = 2400  # 40 mins

    param_names = (
        "n_subjects",
        "n_features",
        "n_samples",
        "kind",
        "cov_estimator",
        "fit_transform",
    )
    params: ClassVar[
        tuple[
            list[int], list[int], list[int], list[str], list[Any], list[bool]
        ]
    ] = (
        [50, 100],
        [50, 100],
        [100, 200],
        [
            "covariance",
            # "correlation",
            # "partial correlation",
            # "tangent",
            # "precision",
        ],
        [EmpiricalCovariance()],
        [True, False],
    )

    def setup(
        self,
        n_subjects,
        n_features,
        n_samples,
        kind,
        cov_estimator,
        fit_transform,
    ):
        """Set up signals and confounds values."""
        self.signals, confounds = _signals(n_subjects, n_features, n_samples)

        self.confounds = confounds[:n_subjects]

    def time_connectivity_measure_fit_transform(
        self,
        n_subjects,
        n_features,
        n_samples,
        kind,
        cov_estimator,
        fit_transform,
    ):
        """Time ConnectivityMeasure ."""
        conn_measure = ConnectivityMeasure(
            kind=kind, cov_estimator=cov_estimator, vectorize=True
        )
        if fit_transform:
            conn_measure.fit_transform(self.signals, self.confounds)
        else:
            conn_measure.fit(self.signals)
            conn_measure.transform(self.signals, self.confounds)

    def peakmem_connectivity_measure_fit_transform(
        self,
        n_subjects,
        n_features,
        n_samples,
        kind,
        cov_estimator,
        fit_transform,
    ):
        """Measure peak memory for ConnectivityMeasure."""
        conn_measure = ConnectivityMeasure(
            kind=kind, cov_estimator=cov_estimator, vectorize=True
        )
        if fit_transform:
            conn_measure.fit_transform(self.signals, self.confounds)
        else:
            conn_measure.fit(self.signals)
            conn_measure.transform(self.signals, self.confounds)
