"""Benchmarks for nilearn.connectome."""
# ruff: noqa: ARG002

from typing import ClassVar

import numpy as np
from sklearn.covariance import EmpiricalCovariance, LedoitWolf

from nilearn.connectome import ConnectivityMeasure

from .._utils import _rng

N_CONFOUNDS = 5

COV_ESTIMATORS = {
    "empirical": EmpiricalCovariance,
    "ledoit_wolf": LedoitWolf,
}


def _signals(
    n_subjects: int, n_features: int, n_samples: int
) -> list[np.ndarray]:
    """Generate one time series per subject.

    A single random generator is used for all subjects
    so that subjects are independent draws.
    Each subject gets a slightly different number of samples
    and random per-feature amplitudes.
    """
    rng = _rng()
    signals = []
    for k in range(n_subjects):
        amplitudes = 4.0 * np.abs(rng.standard_normal(n_features)) + 0.5
        signal = amplitudes * rng.standard_normal((n_samples + k, n_features))
        signal -= signal.mean(axis=0)
        signals.append(signal)
    return signals


class ConnectivityMeasureBenchmark:
    """Benchmarks for ConnectivityMeasure with input array sizes.

    n_samples is kept larger than n_features
    so that covariances are well conditioned
    even with the empirical covariance estimator.
    """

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
            list[int], list[int], list[int], list[str], list[str], list[bool]
        ]
    ] = (
        # keep sizes small:
        # run time grows steeply with n_features (especially for 'tangent')
        # and every case must finish within asv's default timeout (60 s).
        # With 500 subjects / 500 features / 1000 samples
        # a single run takes several minutes and all cases time out.
        [100],
        [100],
        [200],
        ["covariance", "correlation", "tangent"],
        list(COV_ESTIMATORS),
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
        """Generate signals and confounds."""
        self.signals = _signals(n_subjects, n_features, n_samples)
        # confounds are regressed out of the vectorized connectivities
        # so they must have one row per subject
        self.confounds = _rng().standard_normal((n_subjects, N_CONFOUNDS))

    def _run(self, kind, cov_estimator, fit_transform):
        conn_measure = ConnectivityMeasure(
            kind=kind,
            cov_estimator=COV_ESTIMATORS[cov_estimator](),
            vectorize=True,
        )
        if fit_transform:
            conn_measure.fit_transform(self.signals, confounds=self.confounds)
        else:
            conn_measure.fit(self.signals)
            conn_measure.transform(self.signals, confounds=self.confounds)

    def time_connectivity_measure_fit_transform(
        self,
        n_subjects,
        n_features,
        n_samples,
        kind,
        cov_estimator,
        fit_transform,
    ):
        """Time ConnectivityMeasure."""
        self._run(kind, cov_estimator, fit_transform)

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
        self._run(kind, cov_estimator, fit_transform)
