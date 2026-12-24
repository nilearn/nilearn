"""Test module to test
nilearn.regions.rena_clustering.ReNA class.
"""

from nilearn._estimator_checks.tests.test_base import (
    ATestClusterMixin,
    ATestNilearnBaseEstimator,
    ATestTransformerMixin,
    sklearn_estimator_checks,
)
from nilearn.regions.rena_clustering import ReNA


@sklearn_estimator_checks
class TestReNA(
    ATestClusterMixin, ATestTransformerMixin, ATestNilearnBaseEstimator
):
    """A test class to test nilearn.regions.rena_clustering.ReNA class."""

    # the list of estimators to run scikit learn estimator checks
    estimator_list: tuple[ReNA, ...] = (ReNA(),)

    @classmethod
    def sklearn_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for ReNA."""
        return {"check_clustering": "TODO"}
