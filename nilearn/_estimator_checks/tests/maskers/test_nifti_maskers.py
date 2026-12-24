"""Test module to test
- nilearn.maskers.nifti_masker.NiftiMasker
- nilearn.maskers.multi_nifti_masker.MultiNiftiMasker
- nilearn.maskers.nifti_spheres_masker.NiftiSpheresMasker
- nilearn.maskers.nifti_labels_masker.NiftiLabelsMasker
- nilearn.maskers.multi_nifti_labels_masker.MultiNiftiLabelsMasker
- nilearn.maskers.nifti_maps_masker.NiftiMapsMasker
- nilearn.maskers.multi_nifti_maps_masker.MultiNiftiMapsMasker
classes.
"""

from nilearn._estimator_checks.tests.maskers.test_base import (
    ATestBaseNiftiMasker,
)
from nilearn._estimator_checks.tests.test_base import sklearn_estimator_checks
from nilearn.maskers import (
    MultiNiftiLabelsMasker,
    MultiNiftiMapsMasker,
    MultiNiftiMasker,
    NiftiLabelsMasker,
    NiftiMapsMasker,
    NiftiMasker,
    NiftiSpheresMasker,
)


@sklearn_estimator_checks
class TestNiftiMasker(ATestBaseNiftiMasker):
    """A test class to test nilearn.maskers.nifti_masker.NiftiMasker class."""

    # The list of estimators to run scikit-learn estimator checks.
    estimator_list: tuple[NiftiMasker, ...] = (NiftiMasker(),)


@sklearn_estimator_checks
class TestMultiNiftiMasker(ATestBaseNiftiMasker):
    """A test class to test
    nilearn.maskers.multi_nifti_masker.MultiNiftiMasker class.
    """

    # the list of estimators to run scikit learn estimator checks
    estimator_list: tuple[MultiNiftiMasker, ...] = (MultiNiftiMasker(),)


@sklearn_estimator_checks
class TestNiftiSpheresMasker(ATestBaseNiftiMasker):
    """A test class to test
    nilearn.maskers.nifti_spheres_masker.NiftiSpheresMasker class.
    """

    # the list of estimators to run scikit learn estimator checks
    estimator_list: tuple[NiftiSpheresMasker, ...] = (NiftiSpheresMasker(),)


@sklearn_estimator_checks
class TestNiftiLabelsMasker(ATestBaseNiftiMasker):
    """A test class to test
    nilearn.maskers.nifti_labels_masker.NiftiLabelsMasker class.
    """

    # the list of estimators to run scikit learn estimator checks
    estimator_list: tuple[NiftiLabelsMasker, ...] = (NiftiLabelsMasker(),)


@sklearn_estimator_checks
class TestMultiNiftiLabelsMasker(ATestBaseNiftiMasker):
    """A test class to test
    nilearn.maskers.multi_nifti_labels_masker.MultiNiftiLabelsMasker
    class.
    """

    # the list of estimators to run scikit learn estimator checks
    estimator_list: tuple[MultiNiftiLabelsMasker, ...] = (
        MultiNiftiLabelsMasker(),
    )


@sklearn_estimator_checks
class TestNiftiMapsMasker(ATestBaseNiftiMasker):
    """A test class to test
    nilearn.maskers.nifti_maps_masker.NiftiMapsMasker class.
    """

    # the list of estimators to run scikit learn estimator checks
    estimator_list: tuple[NiftiMapsMasker, ...] = (NiftiMapsMasker(),)


@sklearn_estimator_checks
class TestMultiNiftiMapsMasker(ATestBaseNiftiMasker):
    """A test class to test
    nilearn.maskers.multi_nifti_maps_masker.MultiNiftiMapsMasker class.
    """

    # the list of estimators to run scikit learn estimator checks
    estimator_list: tuple[MultiNiftiMapsMasker, ...] = (
        MultiNiftiMapsMasker(),
    )
