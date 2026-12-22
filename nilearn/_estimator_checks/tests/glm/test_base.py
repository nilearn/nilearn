"""Test module that defines test classes for
nilearn.glm._base.BaseGLM class.
"""

from nilearn._base import NilearnBaseEstimator
from nilearn._estimator_checks.tests.test_base import (
    ATestCacheMixin,
    ATestNilearnBaseEstimator,
    ATestReportMixin,
)


class ATestBaseGLM(
    ATestReportMixin, ATestCacheMixin, ATestNilearnBaseEstimator
):
    """Abstract base test class to test common functionality of estimators
    inheriting from nilearn.glm._base.BaseGLM class.
    """

    def test_sklearn_tags(self, estimator: NilearnBaseEstimator) -> None:
        """Test if the estimator has expected tags and corresponding values."""
        super().test_sklearn_tags(estimator)
        tags = estimator.__sklearn_tags__()
        assert tags.estimator_type == "glm"

    def test_nilearn_tags(self, estimator: NilearnBaseEstimator) -> None:
        """Test if the estimator has expected tags and corresponding values
        from nilearn.
        """
        input_tags = estimator.__sklearn_tags__().input_tags
        assert hasattr(input_tags, "niimg_like")
        assert input_tags.niimg_like is True
        assert hasattr(input_tags, "surf_img")
        assert input_tags.surf_img is True
