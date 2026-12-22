"""Test module to test nilearn.decomposition.canica.CanICA."""

from nilearn._estimator_checks.tests.decomposition.test_base import (
    ATestBaseDecomposition,
)
from nilearn._estimator_checks.tests.test_base import (
    IMAGE_ESTIMATOR_EXPECTED_COMMON_FAILED_CHECKS,
    RANDOM_STATE,
    sklearn_estimator_checks,
)
from nilearn.decomposition.canica import CanICA


@sklearn_estimator_checks
class TestCanICA(ATestBaseDecomposition):
    """A test class to test nilearn.decomposition.canica.CanICA class."""

    estimator_list = (CanICA(random_state=RANDOM_STATE),)

    @classmethod
    def sklearn_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for CanICA."""
        expected = IMAGE_ESTIMATOR_EXPECTED_COMMON_FAILED_CHECKS | {
            "check_transformer_data_not_an_array": "TODO",
            "check_transformer_general": "TODO",
            "check_transformer_preserve_dtypes": "TODO",
        }
        expected.pop("check_estimator_sparse_tag")

        return expected
