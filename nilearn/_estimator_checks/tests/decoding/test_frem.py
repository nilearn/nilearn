"""Test module to test nilearn.decoding.decoder.FREMClassifier and
nilearn.decoding.decoder.FREMRegressor classes.
"""

import pytest

from nilearn._estimator_checks.tests.decoding.test_base import (
    ESTIMATOR_ARGS,
    ATestBaseDecoder,
    ATestClassifierMixin,
    ATestMultiOutputMixin,
    ATestRegressorMixin,
)
from nilearn._estimator_checks.tests.test_base import sklearn_estimator_checks
from nilearn.decoding.decoder import FREMClassifier, FREMRegressor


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
        expected_failed_checks = (
            ATestBaseDecoder.expected_failed_checks()
            | ATestClassifierMixin.expected_failed_checks()
        )
        return expected_failed_checks

    @pytest.fixture
    def estimator(self) -> FREMClassifier:
        """Return FREMClassifier instance."""
        return FREMClassifier()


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
        expected_failed_checks = (
            ATestBaseDecoder.expected_failed_checks()
            | ATestRegressorMixin.expected_failed_checks()
        )
        return expected_failed_checks

    @pytest.fixture
    def estimator(self) -> FREMRegressor:
        """Return FREMRegressor instance."""
        return FREMRegressor(estimator_args=ESTIMATOR_ARGS)
