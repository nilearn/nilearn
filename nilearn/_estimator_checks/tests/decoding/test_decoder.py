"""Test module to test nilearn.decoding.decoder.Decoder class."""

import pytest

from nilearn._estimator_checks.tests.decoding.test_mixin import (
    ATestClassifierMixin,
    ATestMultiOutputMixin,
    ATestRegressorMixin,
)
from nilearn._estimator_checks.tests.test_base import (
    RANDOM_STATE,
    ATestCacheMixin,
    ATestNilearnBaseEstimator,
    sklearn_estimator_checks,
)
from nilearn.decoding.decoder import (
    Decoder,
    DecoderRegressor,
    FREMClassifier,
    FREMRegressor,
)

ESTIMATOR_ARGS = {"random_state": RANDOM_STATE}


class ATestBaseDecoder(ATestCacheMixin, ATestNilearnBaseEstimator):
    """Abstract base test class to test common functionality of estimators
    inheriting from nilearn.decoding.decoder._BaseDecoder class.
    """

    @classmethod
    def expected_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for classes that inherit
        _BaseDecoder.
        """
        return {
            "check_dict_unchanged": (
                "replaced by check_img_estimator_dict_unchanged"
            ),
            "check_dont_overwrite_parameters": (
                "replaced by check_img_estimator_dont_overwrite_parameters"
            ),
            "check_estimators_empty_data_messages": (
                "replaced by check_*_empty_data_messages "
            ),
            "check_estimators_fit_returns_self": (
                "replaced by check_fit_returns_self"
            ),
            "check_estimators_overwrite_params": (
                "replaced by check_img_estimator_overwrite_params"
            ),
            "check_estimators_pickle": (
                "replaced by check_img_estimator_pickle"
            ),
            "check_fit_check_is_fitted": (
                "replaced by check_img_estimator_fit_check_is_fitted"
            ),
            "check_fit_idempotent": (
                "replaced by check_img_estimator_fit_idempotent"
            ),
            "check_fit_score_takes_y": (
                "replaced by check_img_estimator_fit_score_takes_y"
            ),
            "check_methods_sample_order_invariance": (
                "replaced by check_nilearn_methods_sample_order_invariance"
            ),
            "check_n_features_in": (
                "replaced by check_img_estimator_n_elements"
            ),
            "check_n_features_in_after_fitting": (
                "replaced by check_img_estimator_n_elements"
            ),
            "check_pipeline_consistency": (
                "replaced by check_img_estimator_pipeline_consistency"
            ),
            "check_requires_y_none": (
                "replaced by check_img_estimator_requires_y_none"
            ),
            "check_supervised_y_no_nan": (
                "replaced by check_supervised_img_estimator_y_no_nan"
            ),
            # Those are skipped for now they fail
            # for unknown reasons
            # most often because sklearn inputs expect a numpy array
            # that errors with maskers,
            # or because a suitable nilearn replacement
            # has not yet been created.
            "check_estimators_dtypes": (
                "replaced by check_img_estimator_dtypes"
            ),
            "check_estimators_nan_inf": "TODO",
            "check_methods_subset_invariance": "TODO",
            "check_positive_only_tag_during_fit": "TODO",
            "check_readonly_memmap_input": "TODO",
            "check_supervised_y_2d": "TODO",
            # checks not applicable to image input
            "check_complex_data": "not applicable for image input",
            "check_dtype_object": "not applicable for image input",
            "check_estimator_sparse_array": "not applicable for image input",
            "check_estimator_sparse_data": "not applicable for image input",
            "check_estimator_sparse_matrix": "not applicable for image input",
            "check_estimator_sparse_tag": "not applicable for image input",
            "check_f_contiguous_array_estimator": (
                "not applicable for image input"
            ),
            "check_fit1d": "not applicable for image input",
            "check_fit2d_1feature": "not applicable for image input",
            "check_fit2d_1sample": "not applicable for image input",
            "check_fit2d_predict1d": "not applicable for image input",
        }

    def test_sklearn_tags(self, estimator) -> None:
        """Test if the estimator has expected tags and corresponding values."""
        input_tags = estimator.__sklearn_tags__().input_tags
        assert hasattr(input_tags, "niimg_like")
        assert input_tags.niimg_like is True
        assert hasattr(input_tags, "surf_img")
        assert input_tags.surf_img is True


@sklearn_estimator_checks
class TestDecoder(ATestClassifierMixin, ATestBaseDecoder):
    """A test class to test nilearn.decoding.decoder.Decoder class."""

    estimator_list = (
        Decoder(screening_percentile=100, estimator_args=ESTIMATOR_ARGS),
    )

    @classmethod
    def expected_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for Decoder."""
        expected_failed_checks = ATestBaseDecoder.expected_failed_checks()
        expected_failed_checks |= ATestClassifierMixin.expected_failed_checks()
        return expected_failed_checks

    @pytest.fixture
    def estimator(self) -> Decoder:
        """Return Decoder instance."""
        return Decoder(estimator_args=ESTIMATOR_ARGS)


@sklearn_estimator_checks
class TestDecoderRegressor(
    ATestMultiOutputMixin, ATestRegressorMixin, ATestBaseDecoder
):
    """A test class to test nilearn.decoding.decoder.DecoderRegressor class."""

    estimator_list = (
        DecoderRegressor(
            screening_percentile=100, estimator_args=ESTIMATOR_ARGS
        ),
    )

    @classmethod
    def expected_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for DecoderRegressor."""
        expected_failed_checks = ATestBaseDecoder.expected_failed_checks()
        expected_failed_checks |= ATestRegressorMixin.expected_failed_checks()
        return expected_failed_checks

    @pytest.fixture
    def estimator(self) -> DecoderRegressor:
        """Return DecoderRegressor instance."""
        return DecoderRegressor(estimator_args=ESTIMATOR_ARGS)


@sklearn_estimator_checks
class TestFREMRegressor(
    ATestMultiOutputMixin, ATestRegressorMixin, ATestBaseDecoder
):
    """A test class to test nilearn.decoding.decoder.FREMRegressor class."""

    estimator_list = (
        FREMRegressor(screening_percentile=100, estimator_args=ESTIMATOR_ARGS),
    )

    @classmethod
    def expected_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for FREMRegressor."""
        expected_failed_checks = ATestBaseDecoder.expected_failed_checks()
        expected_failed_checks |= ATestRegressorMixin.expected_failed_checks()
        return expected_failed_checks

    @pytest.fixture
    def estimator(self) -> FREMRegressor:
        """Return FREMRegressor instance."""
        return FREMRegressor(estimator_args=ESTIMATOR_ARGS)


@sklearn_estimator_checks
class TestFREMClassifier(ATestClassifierMixin, ATestBaseDecoder):
    """A test class to test nilearn.decoding.decoder.FREMClassifier class."""

    estimator_list = (
        FREMClassifier(
            screening_percentile=100, estimator_args=ESTIMATOR_ARGS
        ),
    )

    @classmethod
    def expected_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for FREMClassifier."""
        expected_failed_checks = ATestBaseDecoder.expected_failed_checks()
        expected_failed_checks |= ATestClassifierMixin.expected_failed_checks()
        return expected_failed_checks

    @pytest.fixture
    def estimator(self) -> FREMClassifier:
        """Return FREMClassifier instance."""
        return FREMClassifier()
