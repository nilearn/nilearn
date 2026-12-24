"""Test module to test nilearn.glm.second_level.SecondLevelModel."""

from nilearn._estimator_checks.tests.glm.test_base import ATestBaseGLM
from nilearn._estimator_checks.tests.test_base import (
    IMAGE_ESTIMATOR_EXPECTED_COMMON_FAILED_CHECKS,
    sklearn_estimator_checks,
)
from nilearn.glm.second_level.second_level import SecondLevelModel


@sklearn_estimator_checks
class TestSecondLevelGLM(ATestBaseGLM):
    """A test class to test nilearn.glm.second_level.SecondLevelModel class."""

    # the list of estimators to run scikit learn estimator checks
    estimator_list: tuple[SecondLevelModel, ...] = (SecondLevelModel(),)

    @classmethod
    def sklearn_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for SecondLevelModel."""
        expected = IMAGE_ESTIMATOR_EXPECTED_COMMON_FAILED_CHECKS | {
            # have nilearn replacements
            "check_estimators_dtypes": (
                "replaced by check_img_estimator_dtypes"
            ),
            "check_dict_unchanged": "does not apply - no transform method",
            "check_methods_sample_order_invariance": (
                "does not apply - no relevant method"
            ),
            "check_estimators_empty_data_messages": (
                "not implemented for nifti data for performance reasons"
            ),
            "check_estimators_fit_returns_self": (
                "replaced by check_glm_fit_returns_self"
            ),
            "check_fit_check_is_fitted": (
                "replaced by check_img_estimator_fit_check_is_fitted"
            ),
        }
        expected.pop("check_estimator_sparse_data")
        expected.pop("check_estimator_sparse_matrix")
        expected.pop("check_estimator_sparse_array")
        expected.pop("check_estimator_sparse_tag")

        return expected
