import pytest
from sklearn.utils import ClassifierTags, RegressorTags

from nilearn.tests.test_base import ATestNilearnBaseEstimator


class ATestClassifierMixin(ATestNilearnBaseEstimator):
    """A test class to test nilearn.decoding._mixin._ClassifierMixin
    functionality.
    """

    def test_sklearn_tags_(self, estimator) -> None:
        """Test if the estimator has expected tags and corresponding values."""
        super().test_sklearn_tags(estimator)
        tags = estimator.__sklearn_tags__().input_tags
        assert hasattr(tags, "estimator_type")
        assert tags.estimator_type == "classifier"
        assert hasattr(tags, "classifier_tags")
        assert tags.classifier_tags == ClassifierTags()

    # TODO
    @pytest.mark.skip(reason="not implemented")
    def test_n_problems(self, estimator) -> None:
        """Test if _n_problems return expected value."""

    # TODO
    @pytest.mark.skip(reason="not implemented")
    def test_binarize_y(self) -> None:
        """Test _binarize_y function."""

    # TODO
    @pytest.mark.skip(reason="not implemented")
    def test_get_classes(self, estimator) -> None:
        """Test _get_classes function."""


class ATestRegressorMixin(ATestNilearnBaseEstimator):
    """A test class to test nilearn.decoding._mixin._RegressorMixin
    functionality.
    """

    def test_sklearn_tags_(self, estimator) -> None:
        """Test if the estimator has expected tags and corresponding values."""
        super().test_sklearn_tags(estimator)
        tags = estimator.__sklearn_tags__().input_tags
        assert hasattr(tags, "estimator_type")
        assert tags.estimator_type == "regressor"
        assert hasattr(tags, "regressor_tags")
        assert tags.regressor_tags == RegressorTags()

    def test_n_problems(self, estimator) -> None:
        """Test if _n_problems always return 1 for regressors."""
        assert estimator._n_problems == 1

    # TODO
    @pytest.mark.skip(reason="not implemented")
    def test_binarize_y(self) -> None:
        """Test _binarize_y function."""

    # TODO
    @pytest.mark.skip(reason="not implemented")
    def test_get_classes(self, estimator) -> None:
        """Test _get_classes function."""
