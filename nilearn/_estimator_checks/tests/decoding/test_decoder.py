"""Test module to test nilearn.decoding.decoder.Decoder class."""

import pytest

from nilearn._estimator_checks.tests.decoding.test_base import (
    ESTIMATOR_ARGS,
    ATestBaseDecoder,
    ATestClassifierMixin,
)
from nilearn._estimator_checks.tests.test_base import sklearn_estimator_checks
from nilearn.decoding.decoder import Decoder


@sklearn_estimator_checks
class TestDecoder(ATestClassifierMixin, ATestBaseDecoder):
    """A test class to test nilearn.decoding.decoder.Decoder class."""

    estimator_list = (
        Decoder(screening_percentile=100, estimator_args=ESTIMATOR_ARGS),
    )

    @classmethod
    def expected_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for Decoder."""
        expected_failed_checks = (
            ATestBaseDecoder.expected_failed_checks()
            | ATestClassifierMixin.expected_failed_checks()
        )
        return expected_failed_checks

    @pytest.fixture
    def estimator(self) -> Decoder:
        """Return Decoder instance."""
        return Decoder(estimator_args=ESTIMATOR_ARGS)
