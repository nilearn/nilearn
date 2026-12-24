"""Test module to test
nilearn.regions.hierarchical_kmeans_clustering.HierarchicalKMeans.
"""

from nilearn._estimator_checks.tests.test_base import (
    ATestClusterMixin,
    ATestNilearnBaseEstimator,
    ATestTransformerMixin,
    sklearn_estimator_checks,
)
from nilearn.regions.hierarchical_kmeans_clustering import HierarchicalKMeans


# TODO think of  ClassNamePrefixFeaturesOutMixin
@sklearn_estimator_checks
class TestHierarchicalKMeans(
    ATestClusterMixin, ATestTransformerMixin, ATestNilearnBaseEstimator
):
    """A test class to test
    nilearn.regions.hierarchical_kmeans_clustering.HierarchicalKMeans class.
    """

    # the list of estimators to run scikit learn estimator checks
    estimator_list: tuple[HierarchicalKMeans, ...] = (HierarchicalKMeans(),)

    @classmethod
    def sklearn_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for HierarchicalKMeans."""
        return {"check_clustering": "TODO"}
