"""Test module to test nilearn.decoding.decoder.space_net.SpaceNetClassifier
and nilearn.decoding.decoder.space_net.SpaceNetRegressor classes.
"""

from nilearn._estimator_checks.tests.decoding.test_base import (
    DECODING_CLASSIFIER_EXPECTED_FAILED_CHECKS,
    DECODING_EXPECTED_FAILED_CHECKS,
    DECODING_REGRESSOR_EXPECTED_FAILED_CHECKS,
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

    # the list of estimators to run scikit learn estimator checks
    estimator_list: tuple[SpaceNetClassifier, ...] = (SpaceNetClassifier(),)

    @classmethod
    def sklearn_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for SpaceNetClassifier."""
        expected = (
            DECODING_EXPECTED_FAILED_CHECKS
            | DECODING_CLASSIFIER_EXPECTED_FAILED_CHECKS
        )
        expected.update(
            {
                "check_non_transformer_estimators_n_iter": ("TODO"),
                "check_classifier_multioutput": ("TODO"),
            }
        )
        return expected


@sklearn_estimator_checks
class TestSpaceNetRegressor(ATestRegressorMixin, ATestBaseSpaceNet):
    """A test class to test
    nilearn.decoding.decoder.space_net.SpaceNetRegressor.
    """

    # the list of estimators to run scikit learn estimator checks
    estimator_list: tuple[SpaceNetRegressor, ...] = (SpaceNetRegressor(),)

    @classmethod
    def sklearn_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for SpaceNetRegressor."""
        expected = (
            DECODING_EXPECTED_FAILED_CHECKS
            | DECODING_REGRESSOR_EXPECTED_FAILED_CHECKS
        )
        expected.update(
            {
                "check_non_transformer_estimators_n_iter": ("TODO"),
            }
        )
        return expected
