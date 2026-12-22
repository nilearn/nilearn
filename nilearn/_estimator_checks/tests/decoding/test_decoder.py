"""Test module to test nilearn.decoding.decoder.Decoder and
nilearn.decoding.decoder.DecoderRegressor classes.
"""

from nilearn._estimator_checks.tests.decoding.test_base import (
    DECODING_CLASSIFIER_EXPECTED_FAILED_CHECKS,
    DECODING_EXPECTED_FAILED_CHECKS,
    DECODING_REGRESSOR_EXPECTED_FAILED_CHECKS,
    ESTIMATOR_ARGS,
    ATestBaseDecoder,
    ATestClassifierMixin,
    ATestMultiOutputMixin,
    ATestRegressorMixin,
)
from nilearn._estimator_checks.tests.test_base import sklearn_estimator_checks
from nilearn.decoding.decoder import Decoder, DecoderRegressor


@sklearn_estimator_checks
class TestDecoder(ATestClassifierMixin, ATestBaseDecoder):
    """A test class to test nilearn.decoding.decoder.Decoder class."""

    # the list of estimators to run scikit learn estimator checks
    estimator_list: tuple[Decoder, ...] = (
        Decoder(estimator_args=ESTIMATOR_ARGS),
        Decoder(screening_percentile=100, estimator_args=ESTIMATOR_ARGS),
    )

    @classmethod
    def sklearn_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for Decoder class."""
        expected = (
            DECODING_EXPECTED_FAILED_CHECKS
            | DECODING_CLASSIFIER_EXPECTED_FAILED_CHECKS
        )
        return expected


@sklearn_estimator_checks
class TestDecoderRegressor(
    ATestMultiOutputMixin, ATestRegressorMixin, ATestBaseDecoder
):
    """A test class to test nilearn.decoding.decoder.DecoderRegressor class."""

    # the list of estimators to run scikit learn estimator checks
    estimator_list: tuple[DecoderRegressor, ...] = (
        DecoderRegressor(estimator_args=ESTIMATOR_ARGS),
        DecoderRegressor(
            screening_percentile=100, estimator_args=ESTIMATOR_ARGS
        ),
    )

    @classmethod
    def sklearn_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for DecoderRegressor."""
        expected = (
            DECODING_EXPECTED_FAILED_CHECKS
            | DECODING_REGRESSOR_EXPECTED_FAILED_CHECKS
        )
        return expected
