"""Test module to test
nilearn.regions.region_extractor.RegionExtractor class.
"""

from nilearn._estimator_checks.tests.maskers.test_nifti_maskers import (
    TestNiftiMapsMasker,
)
from nilearn._estimator_checks.tests.test_base import sklearn_estimator_checks
from nilearn.regions.region_extractor import RegionExtractor


@sklearn_estimator_checks
class TestRegionExtractorMasker(TestNiftiMapsMasker):
    """A test class to test nilearn.regions.region_extractor.RegionExtractor
    class.
    """

    # the list of estimators to run scikit learn estimator checks
    estimator_list: tuple[RegionExtractor, ...] = (RegionExtractor(),)
