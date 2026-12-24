"""Test module to test
nilearn.regions.rena_clustering.ReNA class.
"""

from nilearn._estimator_checks.tests.decomposition.test_base import (
    ATestMultiPCA,
)
from nilearn._estimator_checks.tests.test_base import (
    IMAGE_ESTIMATOR_EXPECTED_COMMON_FAILED_CHECKS,
    RANDOM_STATE,
    sklearn_estimator_checks,
)
from nilearn.regions.parcellations import Parcellations


@sklearn_estimator_checks
class TestParcellations(ATestMultiPCA):
    """A test class to test nilearn.regions.parcellations.Parcellations."""

    # the list of estimators to run scikit learn estimator checks
    estimator_list: tuple[Parcellations, ...] = (
        Parcellations(),
        Parcellations(method="kmeans", n_parcels=5, random_state=RANDOM_STATE),
        Parcellations(method="ward", n_parcels=5),
        Parcellations(method="rena", n_parcels=5),
    )

    # @pytest.mark.todo("Complete missing docstring in Parcellations")
    def test_doc_no_undocumented_params(self, undocumented_parameters):
        assert len(undocumented_parameters) == 3

    @classmethod
    def sklearn_failed_checks(cls) -> dict[str, str]:
        """Return expected failing sklearn checks for CanICA."""
        expected = IMAGE_ESTIMATOR_EXPECTED_COMMON_FAILED_CHECKS | {
            "check_transformer_data_not_an_array": "TODO",
            "check_transformer_general": "TODO",
            "check_transformer_preserve_dtypes": "TODO",
        }
        expected.pop("check_estimator_sparse_tag")

        return expected
