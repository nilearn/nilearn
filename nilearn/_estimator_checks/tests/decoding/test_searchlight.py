"""Test module to test nilearn.decoding.searchlight.SearchLight class."""

import pytest
from sklearn.utils import ClassifierTags, RegressorTags

from nilearn._estimator_checks.tests.decoding.test_base import (
    ESTIMATOR_ARGS,
    ATestBaseDecoder,
    ATestClassifierMixin,
    ATestRegressorMixin,
)
from nilearn._estimator_checks.tests.test_base import (
    ATestNilearnBaseEstimator,
    ATestTransformerMixin,
    sklearn_estimator_checks,
)
from nilearn.decoding.searchlight import SearchLight


@sklearn_estimator_checks
class TestSearchLight(ATestTransformerMixin, ATestNilearnBaseEstimator):
    """A test class to test nilearn.decoding.searchlight.SearchLight class."""

    estimator_list = (
        SearchLight(estimator_args=ESTIMATOR_ARGS),
        SearchLight(estimator="svr", estimator_args=ESTIMATOR_ARGS),
        SearchLight(estimator="svc", estimator_args=ESTIMATOR_ARGS),
    )

    @classmethod
    def expected_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for Decoder."""
        expected_failed_checks = ATestBaseDecoder.expected_failed_checks()
        expected_failed_checks |= ATestClassifierMixin.expected_failed_checks()
        expected_failed_checks |= ATestRegressorMixin.expected_failed_checks()
        expected_failed_checks |= {
            "check_transformer_data_not_an_array": "TODO",
            "check_transformer_general": "TODO",
            "check_transformer_preserve_dtypes": (
                "replaced by check_img_estimator_dtypes"
            ),
        }
        return expected_failed_checks

    @pytest.fixture
    def estimator(self) -> SearchLight:
        """Return SearchLight instance."""
        return SearchLight(estimator_args=ESTIMATOR_ARGS)

    def test_sklearn_tags(self, estimator) -> None:
        """Test if the estimator has expected tags and corresponding values."""
        ATestTransformerMixin.test_sklearn_tags(self, estimator)

        input_tags = estimator.__sklearn_tags__().input_tags
        assert hasattr(input_tags, "niimg_like")
        assert input_tags.niimg_like is True
        assert hasattr(input_tags, "surf_img")
        assert input_tags.surf_img is False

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
