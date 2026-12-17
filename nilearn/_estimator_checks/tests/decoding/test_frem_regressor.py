"""Test module to test nilearn.decoding.decoder.FREMRegressor class."""

import pytest

from nilearn._estimator_checks.tests.decoding.test_base import (
    ESTIMATOR_ARGS,
    ATestBaseDecoder,
    ATestMultiOutputMixin,
    ATestRegressorMixin,
)
from nilearn._estimator_checks.tests.test_base import sklearn_estimator_checks
from nilearn.decoding.decoder import FREMRegressor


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
