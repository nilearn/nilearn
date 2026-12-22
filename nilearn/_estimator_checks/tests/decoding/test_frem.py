"""Test module to test nilearn.decoding.decoder.FREMClassifier and
nilearn.decoding.decoder.FREMRegressor classes.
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
from nilearn.decoding.decoder import FREMClassifier, FREMRegressor


@sklearn_estimator_checks
class TestFREMClassifier(ATestClassifierMixin, ATestBaseDecoder):
    """A test class to test nilearn.decoding.decoder.FREMClassifier class."""

    # the list of estimators to run scikit learn estimator checks
    estimator_list = (
        FREMClassifier(),
        FREMClassifier(
            screening_percentile=100, estimator_args=ESTIMATOR_ARGS
        ),
    )

    @classmethod
    def sklearn_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for FREMClassifier class."""
        expected = (
            DECODING_EXPECTED_FAILED_CHECKS
            | DECODING_CLASSIFIER_EXPECTED_FAILED_CHECKS
        )
        return expected


@sklearn_estimator_checks
class TestFREMRegressor(
    ATestMultiOutputMixin, ATestRegressorMixin, ATestBaseDecoder
):
    """A test class to test nilearn.decoding.decoder.FREMRegressor class."""

    # the list of estimators to run scikit learn estimator checks
    estimator_list = (
        FREMRegressor(estimator_args=ESTIMATOR_ARGS),
        FREMRegressor(screening_percentile=100, estimator_args=ESTIMATOR_ARGS),
    )

    @classmethod
    def sklearn_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for FREMRegressor class."""
        expected = (
            DECODING_EXPECTED_FAILED_CHECKS
            | DECODING_REGRESSOR_EXPECTED_FAILED_CHECKS
        )
        return expected
