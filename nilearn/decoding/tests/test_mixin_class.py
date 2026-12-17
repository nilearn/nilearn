from sklearn.utils import ClassifierTags, RegressorTags

from nilearn.tests.test_base import ATestNilearnBaseEstimator


class ATestClassifierMixin(ATestNilearnBaseEstimator):
    """A test class to test nilearn.decoding._mixin._ClassifierMixin
    functionality.
    """

    def test_sklearn_tags_(self, estimator) -> None:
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

    def test_sklearn_tags_(self, estimator) -> None:
        """Test if the estimator has expected tags and corresponding values."""
        super().test_sklearn_tags(estimator)
        tags = estimator.__sklearn_tags__()
        assert hasattr(tags, "estimator_type")
        assert tags.estimator_type == "regressor"
        assert hasattr(tags, "regressor_tags")
        assert tags.regressor_tags == RegressorTags()


class ATestMultiOutputMixin:
    """A test class to test sklearn.base.MultiOutputMixin functionality."""
