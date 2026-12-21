"""Test module to test nilearn.decoding.decoder.space_net.SpaceNetClassifier
and nilearn.decoding.decoder.space_net.SpaceNetRegressor classes.
"""

from nilearn._estimator_checks.tests.decoding.test_base import (
    ATestBaseDecoder,
    ATestClassifierMixin,
    ATestRegressorMixin,
)
from nilearn._estimator_checks.tests.test_base import (
    ATestCacheMixin,
    ATestNilearnBaseEstimator,
    sklearn_estimator_checks,
)
from nilearn.decoding.space_net import (
    BaseSpaceNet,
    SpaceNetClassifier,
    SpaceNetRegressor,
)


# TODO Add LinearRegression Test class
class ATestBaseSpaceNet(ATestCacheMixin, ATestNilearnBaseEstimator):
    """Abstract base test class to test common functionality of estimators
    inheriting from nilearn.decoding.space_net.BaseSpaceNet class.
    """

    @classmethod
    def expected_failed_checks(cls, estimator: BaseSpaceNet) -> dict[str, str]:
        """Return expected failing sklearn checks for BaseSpaceNet."""
        expected_failed_checks = super().expected_failed_checks(estimator)
        expected_failed_checks |= ATestBaseDecoder.expected_failed_checks(
            estimator
        )
        expected_failed_checks.update(
            {
                "check_non_transformer_estimators_n_iter": ("TODO"),
            }
        )
        return expected_failed_checks

    def test_nilearn_tags(self, estimator: BaseSpaceNet) -> None:
        """Test if the estimator has expected tags and corresponding values."""
        input_tags = estimator.__sklearn_tags__().input_tags
        assert hasattr(input_tags, "niimg_like")
        assert input_tags.niimg_like is True
        assert hasattr(input_tags, "surf_img")
        assert input_tags.surf_img is False


@sklearn_estimator_checks
class TestSpaceNetClassifier(ATestClassifierMixin, ATestBaseSpaceNet):
    """A test class to test
    nilearn.decoding.decoder.space_net.SpaceNetClassifier.
    """

    estimator_list = (SpaceNetClassifier(),)

    @classmethod
    def expected_failed_checks(
        cls, estimator: SpaceNetClassifier
    ) -> dict[str, str]:
        """Return expected failing sklearn checks for SpaceNetClassifier."""
        expected_failed_checks = super().expected_failed_checks(estimator)
        expected_failed_checks.update(
            {
                "check_classifier_multioutput": ("TODO"),
            }
        )
        return expected_failed_checks


@sklearn_estimator_checks
class TestSpaceNetRegressor(ATestRegressorMixin, ATestBaseSpaceNet):
    """A test class to test
    nilearn.decoding.decoder.space_net.SpaceNetRegressor.
    """

    estimator_list = (SpaceNetRegressor(),)
