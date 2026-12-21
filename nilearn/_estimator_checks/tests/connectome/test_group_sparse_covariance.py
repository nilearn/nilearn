"""Test module to test
nilearn.connectome.group_sparse_cov.GroupSparseCovariance class.
"""

from nilearn._estimator_checks.tests.test_base import (
    ATestCacheMixin,
    ATestNilearnBaseEstimator,
    sklearn_estimator_checks,
)
from nilearn.connectome.group_sparse_cov import (
    GroupSparseCovariance,
)


@sklearn_estimator_checks
class TestGroupSparseCovariance(ATestCacheMixin, ATestNilearnBaseEstimator):
    """A test class to test
    nilearn.connectome.group_sparse_cov.GroupSparseCovariance class.
    """

    # the list of estimators to run scikit learn estimator checks
    estimator_list: tuple[GroupSparseCovariance, ...] = (
        GroupSparseCovariance(),
    )

    @classmethod
    def expected_failed_checks(
        cls, estimator: GroupSparseCovariance
    ) -> dict[str, str]:
        """Return expected failing sklearn checks for GroupSparseCovariance."""
        expected_failed_checks = super().expected_failed_checks(estimator)
        expected_failed_checks.update(
            {
                "check_estimator_sparse_array": "TODO",
                "check_estimator_sparse_matrix": "TODO",
                "check_estimator_sparse_tag": "TODO",
            }
        )
        return expected_failed_checks
