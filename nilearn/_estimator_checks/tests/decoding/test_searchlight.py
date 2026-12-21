"""Test module to test nilearn.decoding.searchlight.SearchLight class."""

from sklearn.utils import ClassifierTags, RegressorTags

from nilearn._estimator_checks.tests.decoding.test_base import (
    ESTIMATOR_ARGS,
    ATestBaseDecoder,
    ATestClassifierMixin,
    ATestRegressorMixin,
)
from nilearn._estimator_checks.tests.test_base import (
    ATestImageTransformerMixin,
    ATestNilearnBaseEstimator,
    sklearn_estimator_checks,
)
from nilearn.decoding.searchlight import SearchLight


@sklearn_estimator_checks
class TestSearchLight(ATestImageTransformerMixin, ATestNilearnBaseEstimator):
    """A test class to test nilearn.decoding.searchlight.SearchLight class."""

    # the list of estimators to run scikit learn estimator checks
    estimator_list = (
        SearchLight(estimator_args=ESTIMATOR_ARGS),
        SearchLight(estimator="svr", estimator_args=ESTIMATOR_ARGS),
        SearchLight(estimator="svc", estimator_args=ESTIMATOR_ARGS),
    )

    @classmethod
    def expected_failed_checks(cls, estimator: SearchLight) -> dict[str, str]:
        """Return expected failing sklearn checks for Decoder."""
        expected_failed_checks = super().expected_failed_checks(estimator)
        expected_failed_checks |= ATestBaseDecoder.expected_failed_checks(
            estimator
        )
        if estimator._estimator_type == "classifier":
            expected_failed_checks |= (
                ATestClassifierMixin.expected_failed_checks(estimator)
            )
        elif estimator._estimator_type == "regressor":
            expected_failed_checks |= (
                ATestRegressorMixin.expected_failed_checks(estimator)
            )

        expected_failed_checks.update(
            {
                "check_transformer_data_not_an_array": "TODO",
                "check_transformer_general": "TODO",
            }
        )
        return expected_failed_checks

    def test_sklearn_tags(self, estimator: SearchLight) -> None:
        """Test if the estimator has expected tags and corresponding values."""
        super().test_sklearn_tags(estimator)

        tags = estimator.__sklearn_tags__()
        assert hasattr(tags, "estimator_type")
        if estimator._estimator_type == "classifier":
            assert tags.estimator_type == "classifier"
            assert hasattr(tags, "classifier_tags")
            assert tags.classifier_tags == ClassifierTags()
        elif estimator._estimator_type == "regressor":
            assert tags.estimator_type == "regressor"
            assert hasattr(tags, "regressor_tags")
            assert tags.regressor_tags == RegressorTags()

    def test_nilearn_tags(self, estimator: SearchLight) -> None:
        """Test if the estimator has expected tags and corresponding values
        from nilearn.
        """
        input_tags = estimator.__sklearn_tags__().input_tags
        assert hasattr(input_tags, "niimg_like")
        assert input_tags.niimg_like is True
        assert hasattr(input_tags, "surf_img")
        assert input_tags.surf_img is False
