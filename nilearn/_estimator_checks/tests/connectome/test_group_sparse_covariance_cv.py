"""Test module to test
nilearn.connectome.group_sparse_cov.GroupSparseCovarianceCV class.
"""

import pytest

from nilearn._estimator_checks.tests.test_base import (
    ATestNilearnBaseEstimator,
    sklearn_estimator_checks,
)
from nilearn.connectome.group_sparse_cov import (
    GroupSparseCovarianceCV,
)


@sklearn_estimator_checks
class TestGroupSparseCovarianceCV(ATestNilearnBaseEstimator):
    """A test class to test
    nilearn.connectome.group_sparse_cov.GroupSparseCovarianceCV class.
    """

    estimator_list = (GroupSparseCovarianceCV(),)

    @classmethod
    def expected_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for GroupSparseCovarianceCV
        class.
        """
        expected_failed_checks = super().expected_failed_checks()
        expected_failed_checks.update(
            {
                "check_estimator_sparse_data": (
                    "removed when dropping sklearn 1.4"
                ),
                "check_estimator_sparse_array": "TODO",
                "check_estimator_sparse_matrix": "TODO",
                "check_estimator_sparse_tag": "TODO",
                "check_dtype_object": "TODO",
            }
        )
        return expected_failed_checks

    @pytest.fixture
    def estimator(self) -> GroupSparseCovarianceCV:
        """Return GroupSparseCovarianceCV instance."""
        return GroupSparseCovarianceCV()
