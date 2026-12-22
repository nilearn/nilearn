"""Test module to test
- nilearn.maskers.surface_masker.SurfaceMasker
- nilearn.maskers.multi_surface_masker.MultiSurfaceMasker
- nilearn.maskers.surface_labels_masker.SurfaceLabelsMasker
- nilearn.maskers.multi_surface_labels_masker.MultiSurfaceLabelsMasker
- nilearn.maskers.surface_maps_masker.SurfaceMapsMasker
- nilearn.maskers.multi_surface_maps_masker.MultiSurfaceMapsMasker
classes.
"""

from nilearn._estimator_checks.tests.maskers.test_base import (
    ATestBaseSurfaceMasker,
)
from nilearn._estimator_checks.tests.test_base import sklearn_estimator_checks
from nilearn.maskers import (
    MultiSurfaceLabelsMasker,
    MultiSurfaceMapsMasker,
    MultiSurfaceMasker,
    SurfaceLabelsMasker,
    SurfaceMapsMasker,
    SurfaceMasker,
)


@sklearn_estimator_checks
class TestSurfaceMasker(ATestBaseSurfaceMasker):
    """A test class to test nilearn.maskers.surface_masker.SurfaceMasker
    class.
    """

    estimator_list = (SurfaceMasker(),)


@sklearn_estimator_checks
class TestMultiSurfaceMasker(ATestBaseSurfaceMasker):
    """A test class to test
    nilearn.maskers.multi_surface_masker.MultiSurfaceMasker class.
    """

    estimator_list = (MultiSurfaceMasker(),)


@sklearn_estimator_checks
class TestSurfaceLabelsMasker(ATestBaseSurfaceMasker):
    """A test class to test
    nilearn.maskers.surface_labels_masker.SurfaceLabelsMasker class.
    """

    estimator_list = (SurfaceLabelsMasker(),)


@sklearn_estimator_checks
class TestMultiSurfaceLabelsMasker(ATestBaseSurfaceMasker):
    """A test class to test
    nilearn.maskers.multi_surface_labels_masker.MultiSurfaceLabelsMasker
    class.
    """

    estimator_list = (MultiSurfaceLabelsMasker(),)


@sklearn_estimator_checks
class TestSurfaceMapsMasker(ATestBaseSurfaceMasker):
    """A test class to test
    nilearn.maskers.surface_maps_masker.SurfaceMapsMasker class.
    """

    estimator_list = (SurfaceMapsMasker(),)


@sklearn_estimator_checks
class TestMultiSurfaceMapsMasker(ATestBaseSurfaceMasker):
    """A test class to test
    nilearn.maskers.multi_surface_maps_masker.MultiSurfaceMapsMasker
    class.
    """

    estimator_list = (MultiSurfaceMapsMasker(),)
