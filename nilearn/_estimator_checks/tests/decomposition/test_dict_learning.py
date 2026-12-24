"""Test module to test nilearn.decomposition.dict_learning.DictLearning."""

from nilearn._estimator_checks.tests.decomposition.test_base import (
    ATestBaseDecomposition,
)
from nilearn._estimator_checks.tests.test_base import (
    IMAGE_ESTIMATOR_EXPECTED_COMMON_FAILED_CHECKS,
    sklearn_estimator_checks,
)
from nilearn.decomposition.dict_learning import DictLearning


@sklearn_estimator_checks
class TestDictLearning(ATestBaseDecomposition):
    """A test class to test
    nilearn.decomposition.dict_learning.DictLearning class.
    """

    # the list of estimators to run scikit learn estimator checks
    estimator_list: tuple[DictLearning, ...] = (DictLearning(),)

    @classmethod
    def sklearn_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for DictLearning."""
        expected = IMAGE_ESTIMATOR_EXPECTED_COMMON_FAILED_CHECKS | {
            "check_transformer_data_not_an_array": "TODO",
            "check_transformer_general": "TODO",
            "check_transformer_preserve_dtypes": "TODO",
        }
        expected.pop("check_estimator_sparse_tag")

        return expected
