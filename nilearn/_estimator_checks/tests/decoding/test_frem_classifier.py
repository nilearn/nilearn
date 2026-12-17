"""Test module to test nilearn.decoding.decoder.FREMClassifier class."""

import pytest

from nilearn._estimator_checks.tests.decoding.test_base import (
    ESTIMATOR_ARGS,
    ATestBaseDecoder,
    ATestClassifierMixin,
)
from nilearn._estimator_checks.tests.test_base import sklearn_estimator_checks
from nilearn.decoding.decoder import FREMClassifier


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
