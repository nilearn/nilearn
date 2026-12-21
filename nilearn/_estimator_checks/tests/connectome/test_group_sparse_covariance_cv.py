"""Test module to test
nilearn.connectome.group_sparse_cov.GroupSparseCovarianceCV class.
"""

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

    # the list of estimators to run scikit learn estimator checks
    estimator_list: tuple[GroupSparseCovarianceCV, ...] = (
        GroupSparseCovarianceCV(),
    )

    @classmethod
    def expected_failed_checks(
        cls, estimator: GroupSparseCovarianceCV
    ) -> dict[str, str]:
        """Return expected failing sklearn checks for GroupSparseCovarianceCV
        class.
        """
        expected_failed_checks = super().expected_failed_checks(estimator)
        expected_failed_checks.update(
            {
                "check_estimator_sparse_array": "TODO",
                "check_estimator_sparse_matrix": "TODO",
                "check_estimator_sparse_tag": "TODO",
                "check_dtype_object": "TODO",
            }
        )
        return expected_failed_checks
