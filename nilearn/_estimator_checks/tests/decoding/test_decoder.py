"""Test module to test nilearn.decoding.decoder.Decoder class."""

import pytest

from nilearn._estimator_checks.tests.decoding.test_base import ATestBaseDecoder
from nilearn._estimator_checks.tests.decoding.test_mixin import (
    ATestClassifierMixin,
    ATestMultiOutputMixin,
    ATestRegressorMixin,
)
from nilearn._estimator_checks.tests.test_base import (
    RANDOM_STATE,
    sklearn_estimator_checks,
)
from nilearn.decoding.decoder import (
    Decoder,
    DecoderRegressor,
    FREMClassifier,
    FREMRegressor,
)

ESTIMATOR_ARGS = {"random_state": RANDOM_STATE}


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
