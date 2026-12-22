"""Test module to test nilearn.decoding.searchlight.SearchLight class."""

from sklearn.utils import ClassifierTags, RegressorTags

from nilearn._estimator_checks.tests.decoding.test_base import (
    DECODING_CLASSIFIER_EXPECTED_FAILED_CHECKS,
    DECODING_EXPECTED_FAILED_CHECKS,
    DECODING_REGRESSOR_EXPECTED_FAILED_CHECKS,
    ESTIMATOR_ARGS,
)
from nilearn._estimator_checks.tests.test_base import (
    ATestNilearnBaseEstimator,
    ATestTransformerMixin,
    sklearn_estimator_checks,
)
from nilearn.decoding.searchlight import SearchLight

SEARCHLIGHT_TRANSFORMER_EXPECTED_FAILED_CHECKS = {
    "check_transformer_data_not_an_array": "TODO",
    "check_transformer_general": "TODO",
    "check_transformer_preserve_dtypes": (
        "replaced by check_img_estimator_dtypes"
    ),
}


@sklearn_estimator_checks
class ATestSearchLight(ATestTransformerMixin, ATestNilearnBaseEstimator):
    """An abstract test class to test common functionality of
    nilearn.decoding.searchlight.SearchLight class.
    """

    def test_nilearn_tags(self, estimator: SearchLight) -> None:
        """Test if the estimator has expected tags and corresponding values
        from nilearn.
        """
        input_tags = estimator.__sklearn_tags__().input_tags
        assert hasattr(input_tags, "niimg_like")
        assert input_tags.niimg_like is True
        assert hasattr(input_tags, "surf_img")
        assert input_tags.surf_img is False


@sklearn_estimator_checks
class TestSearchLightClassifier(ATestSearchLight):
    """A test class to test nilearn.decoding.searchlight.SearchLight class for
    which ``estimator`` argument is a classifier.
    """

    # the list of estimators to run scikit learn estimator checks
    estimator_list = (
        SearchLight(estimator_args=ESTIMATOR_ARGS),
        SearchLight(estimator="svcl1", estimator_args=ESTIMATOR_ARGS),
    )

    @classmethod
    def sklearn_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for SearchLight class for
        which ``estimator`` argument is a classifier.
        """
        expected = (
            DECODING_EXPECTED_FAILED_CHECKS
            | DECODING_CLASSIFIER_EXPECTED_FAILED_CHECKS
            | SEARCHLIGHT_TRANSFORMER_EXPECTED_FAILED_CHECKS
        )
        return expected

    def test_sklearn_tags(self, estimator: SearchLight) -> None:
        """Test if the estimator has expected tags and corresponding values."""
        super().test_sklearn_tags(estimator)

        assert estimator._estimator_type == "classifier"
        tags = estimator.__sklearn_tags__()
        assert tags.estimator_type == "classifier"
        assert hasattr(tags, "classifier_tags")
        assert tags.classifier_tags == ClassifierTags()


@sklearn_estimator_checks
class TestSearchLightRegressor(ATestSearchLight):
    """A test class to test nilearn.decoding.searchlight.SearchLight class for
    which ``estimator`` argument is a regressor.
    """

    # the list of estimators to run scikit learn estimator checks
    estimator_list = (
        SearchLight(estimator="svr", estimator_args=ESTIMATOR_ARGS),
        SearchLight(
            estimator="ridge_regressor", estimator_args=ESTIMATOR_ARGS
        ),
    )

    @classmethod
    def sklearn_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for SearchLight class for
        which ``estimator`` argument is a regressor.
        """
        expected = (
            DECODING_EXPECTED_FAILED_CHECKS
            | DECODING_REGRESSOR_EXPECTED_FAILED_CHECKS
            | SEARCHLIGHT_TRANSFORMER_EXPECTED_FAILED_CHECKS
        )
        return expected

    def test_sklearn_tags(self, estimator: SearchLight) -> None:
        """Test if the estimator has expected tags and corresponding values."""
        super().test_sklearn_tags(estimator)

        assert estimator._estimator_type == "regressor"
        tags = estimator.__sklearn_tags__()
        assert tags.estimator_type == "regressor"
        assert hasattr(tags, "regressor_tags")
        assert tags.regressor_tags == RegressorTags()
