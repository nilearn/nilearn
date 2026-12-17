"""Test module that defines test classes for
nilearn.decoding._mixin._ClassifierMixin and
nilearn.decoding._mixin._RegressorMixin mixin classes.
"""

from sklearn.utils import ClassifierTags, RegressorTags

from nilearn._estimator_checks.tests.test_base import ATestNilearnBaseEstimator


class ATestClassifierMixin(ATestNilearnBaseEstimator):
    """A test class to test nilearn.decoding._mixin._ClassifierMixin
    functionality.
    """

    @classmethod
    def expected_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for classes that inherit
        _ClassifierMixin.
        """
        return {
            "check_classifier_data_not_an_array": (
                "not applicable for image input"
            ),
            "check_classifiers_classes": "TODO",
            "check_classifiers_one_label": "TODO",
            "check_classifiers_regression_target": "TODO",
            "check_classifiers_train": "TODO",
        }

    def test_sklearn_tags(self, estimator) -> None:
        """Test if the estimator has expected tags and corresponding values."""
        super().test_sklearn_tags(estimator)
        tags = estimator.__sklearn_tags__()
        assert hasattr(tags, "estimator_type")
        assert tags.estimator_type == "classifier"
        assert hasattr(tags, "classifier_tags")
        assert tags.classifier_tags == ClassifierTags()


class ATestRegressorMixin(ATestNilearnBaseEstimator):
    """A test class to test nilearn.decoding._mixin._RegressorMixin
    functionality.
    """

    @classmethod
    def expected_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for classes that inherit
        _RegressorMixin.
        """
        return {
            "check_regressors_no_decision_function": (
                "replaced by check_img_regressor_no_decision_function"
            ),
            "check_regressor_data_not_an_array": (
                "not applicable for image input"
            ),
            "check_regressor_multioutput": "TODO",
            "check_regressors_int": "TODO",
            "check_regressors_train": "TODO",
        }

    def test_sklearn_tags(self, estimator) -> None:
        """Test if the estimator has expected tags and corresponding values."""
        super().test_sklearn_tags(estimator)
        tags = estimator.__sklearn_tags__()
        assert hasattr(tags, "estimator_type")
        assert tags.estimator_type == "regressor"
        assert hasattr(tags, "regressor_tags")
        assert tags.regressor_tags == RegressorTags()


class ATestMultiOutputMixin:
    """A test class to test sklearn.base.MultiOutputMixin functionality."""
