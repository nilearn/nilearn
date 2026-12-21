"""Test module to test
nilearn.connectome.connectivity_matrices.ConnectivityMeasure class.
"""

import pytest
from sklearn.covariance import EmpiricalCovariance

from nilearn._estimator_checks.tests.test_base import (
    ATestTransformerMixin,
    sklearn_estimator_checks,
)
from nilearn.connectome.connectivity_matrices import ConnectivityMeasure


@sklearn_estimator_checks
class TestConnectivityMeasure(ATestTransformerMixin):
    """A test class to test
    nilearn.connectome.connectivity_matrices.ConnectivityMeasure class.
    """

    # the list of estimators to run scikit learn estimator checks
    estimator_list: tuple[ConnectivityMeasure, ...] = (
        ConnectivityMeasure(),
        ConnectivityMeasure(cov_estimator=EmpiricalCovariance()),
    )

    @classmethod
    def expected_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for ConnectivityMeasure
        class.
        """
        expected_failed_checks = super().expected_failed_checks()
        expected_failed_checks.update(
            {
                "check_fit2d_predict1d": "not applicable",
                "check_estimator_sparse_array": "TODO",
                "check_estimator_sparse_matrix": "TODO",
                "check_methods_sample_order_invariance": "TODO",
                "check_methods_subset_invariance": "TODO",
                "check_readonly_memmap_input": "TODO",
                "check_transformer_data_not_an_array": "TODO",
                "check_transformer_general": "TODO",
                "check_transformer_preserve_dtypes": "TODO",
            }
        )
        return expected_failed_checks

    @pytest.fixture
    def estimator(self) -> ConnectivityMeasure:
        """Return ConnectivityMeasure instance."""
        return ConnectivityMeasure()
