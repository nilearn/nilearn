"""Test module to test
nilearn.connectome.group_sparse_cov.GroupSparseCovariance class.
"""

import pytest

from nilearn.connectome.group_sparse_cov import (
    GroupSparseCovariance,
    GroupSparseCovarianceCV,
)
from nilearn.tests.test_base import (
    ATestCacheMixin,
    ATestNilearnBaseEstimator,
    sklearn_estimator_checks,
)


@sklearn_estimator_checks
class TestGroupSparseCovariance(ATestCacheMixin, ATestNilearnBaseEstimator):
    """A test class to test
    nilearn.connectome.group_sparse_cov.GroupSparseCovariance class.
    """

    estimator_list = (GroupSparseCovariance(),)

    @classmethod
    def expected_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for GroupSparseCovariance."""
        return {
            "check_estimator_sparse_data": "removed when dropping sklearn 1.4",
            "check_estimator_sparse_array": "TODO",
            "check_estimator_sparse_matrix": "TODO",
            "check_estimator_sparse_tag": "TODO",
        }

    @pytest.fixture
    def estimator(self) -> GroupSparseCovariance:
        """Return GroupSparseCovariance instance."""
        return GroupSparseCovariance()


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
        return {
            "check_estimator_sparse_data": "removed when dropping sklearn 1.4",
            "check_estimator_sparse_array": "TODO",
            "check_estimator_sparse_matrix": "TODO",
            "check_estimator_sparse_tag": "TODO",
            "check_dtype_object": "TODO",
        }

    @pytest.fixture
    def estimator(self) -> GroupSparseCovarianceCV:
        """Return GroupSparseCovarianceCV instance."""
        return GroupSparseCovarianceCV()
