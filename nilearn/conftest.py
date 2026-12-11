"""Configuration and extra fixtures for pytest."""

import threading
from collections.abc import Callable, Generator
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest
from nibabel import Nifti1Image
from scipy.signal import get_window

from nilearn._utils import html_document
from nilearn._utils.helpers import (
    is_gil_enabled,
    is_matplotlib_installed,
    is_windows_platform,
)
from nilearn.image import get_data
from nilearn.masking import unmask
from nilearn.surface import (
    InMemoryMesh,
    PolyMesh,
    SurfaceImage,
)

collect_ignore = []
# Plotting tests are skipped if matplotlib is missing.
# If the version is greater than the minimum one we support
# We skip the tests where the generated figures are compared to a baseline.

if is_matplotlib_installed():
    import matplotlib

    from nilearn._utils.versions import (
        OPTIONAL_MATPLOTLIB_MIN_VERSION,
        compare_version,
    )

    if compare_version(
        matplotlib.__version__, ">", OPTIONAL_MATPLOTLIB_MIN_VERSION
    ):
        # the tests that compare plotted figures
        # against their expected baseline is only run
        # with the oldest version of matplolib
        collect_ignore.extend(
            [
                "glm/tests/test_baseline_comparisons.py",
                "maskers/tests/test_baseline_comparisons.py",
                "plotting/tests/test_baseline_comparisons.py",
                "reporting/tests/test_baseline_comparisons.py",
            ]
        )

else:
    collect_ignore.extend(
        [
            "_utils/plotting.py",
            "glm/tests/test_baseline_comparisons.py",
            "maskers/tests/test_baseline_comparisons.py",
            "plotting",
            "reporting/tests/test_baseline_comparisons.py",
        ]
    )
    matplotlib = None  # type: ignore[assignment]

if not is_gil_enabled():
    collect_ignore.extend(
        [
            # data fetchers tests are using a monkeypatch fixture
            # making the tests thread unsafe
            # therefore we skip them when testing without the GIL
            "datasets",
        ]
    )


def pytest_configure(config):
    """Use Agg so that no figures pop up.

    Also ignore pyparsing deprecation warnings we have no control over:
    they come from older versions of our dependencies (e.g. matplotlib)
    using newer pyparsing.
    The filter is only added if pyparsing defines that warning class,
    as pytest errors on categories it cannot import.
    """
    if matplotlib is not None:
        matplotlib.use("Agg", force=True)

    # TODO: warnings are only thrown when testing oldest supported versions
    # of our dependencies (matplotlib),
    # so this ignore could be removed in the future
    try:
        from pyparsing import PyparsingDeprecationWarning  # noqa: F401
    except ImportError:
        pass
    else:
        config.addinivalue_line(
            "filterwarnings",
            "ignore::pyparsing.PyparsingDeprecationWarning",
        )


def pytest_collection_modifyitems(items):
    """Set estimator tests flaky only on windows platform \
    and mark some estimator checks as thread unsafe.

    https://docs.pytest.org/en/stable/example/markers.html#automatically-adding-markers-based-on-test-names
    """
    flaky_tests = [
        # decomposition
        "test_canica_square_img",
    ]

    # Estimator checks that capture stdout (contextlib.redirect_stdout),
    # which is not thread safe.
    thread_unsafe_checks = {
        "check_img_estimator_verbose",
        "check_masker_mask_img",
        "check_masker_transform_resampling",
        "check_masker_verbose",
        "check_verbosity_embedded_masker",
    }

    for item in items:
        if not isinstance(item, pytest.Function):
            continue
        if is_windows_platform() and (
            item.originalname in flaky_tests
            or (
                item.originalname == "test_check_estimator_nilearn"
                and getattr(item, "callspec", None) is not None
                and item.callspec.params.get("name") == "CanICA"
            )
        ):
            item.add_marker(pytest.mark.flaky(reruns=5, reruns_delay=2))
        if item.originalname == "test_check_estimator_nilearn":
            check = item.callspec.params["check"]
            if getattr(check, "func", check).__name__ in thread_unsafe_checks:
                item.add_marker(
                    pytest.mark.thread_unsafe(reason="captures stdout")
                )


@pytest.fixture(autouse=True, scope="session")
def no_html_views_warning() -> Generator[None, None, None]:
    """Disable the warning about the number of open HTML views.

    Open views are counted for the whole process,
    so the warning can be thrown by any test generating HTML views
    when tests run in parallel threads.
    The warning itself is tested in test_open_view_warning.

    Yields
    ------
    None
    """
    max_views = html_document.MAX_IMG_VIEWS_BEFORE_WARNING
    html_document.set_max_img_views_before_warning(None)
    yield
    html_document.set_max_img_views_before_warning(max_views)


@pytest.fixture(autouse=True)
def close_all() -> Generator[None, None, None]:
    """Close all matplotlib figures.

    Yields
    ------
    None
    """
    yield
    if matplotlib is not None:
        import matplotlib.pyplot as plt

        plt.close("all")  # takes < 1 us so just always do it


# ------------------------   RNG   ------------------------#


def _rng(seed=42):
    return np.random.default_rng(seed)


class _ThreadLocalGenerator(np.random.Generator):
    """Random number generator with one independent generator per thread.

    Each thread gets its own generator initialized with the same seed,
    so all threads draw the same sequence of numbers
    as a single-threaded run would.

    This is needed because pytest-run-parallel shares fixtures across threads:
    with a plain generator, each thread would get different numbers
    depending on how threads interleave.
    """

    def __init__(self, seed):
        super().__init__(np.random.PCG64(seed))
        object.__setattr__(self, "_seed", seed)
        object.__setattr__(self, "_local", threading.local())

    def _generator(self) -> np.random.Generator:
        local = object.__getattribute__(self, "_local")
        if not hasattr(local, "generator"):
            local.generator = _rng(object.__getattribute__(self, "_seed"))
        return local.generator

    def __getattribute__(self, name):
        if name.startswith("__") or name == "_generator":
            return object.__getattribute__(self, name)
        return getattr(object.__getattribute__(self, "_generator")(), name)


@pytest.fixture()
def rng() -> np.random.Generator:
    """Return a seeded random number generator.

    Safe to use when running tests in parallel threads:
    each thread gets the same sequence of random numbers.
    """
    return _ThreadLocalGenerator(seed=42)


# ------------------------ AFFINES ------------------------#


def _affine_mni() -> np.ndarray:
    """Return an affine corresponding to 2mm isotropic MNI template.

    Mostly used for set up in other fixtures in other testing modules.
    """
    return np.array(
        [
            [2.0, 0.0, 0.0, -98.0],
            [0.0, 2.0, 0.0, -134.0],
            [0.0, 0.0, 2.0, -72.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


@pytest.fixture()
def affine_mni() -> np.ndarray:
    """Return an affine corresponding to 2mm isotropic MNI template."""
    return _affine_mni()


def _affine_eye() -> np.ndarray:
    """Return an identity matrix affine.

    Mostly used for set up in other fixtures in other testing modules.
    """
    return np.eye(4)


@pytest.fixture()
def affine_eye() -> np.ndarray:
    """Return an identity matrix affine."""
    return _affine_eye()


# ------------------------ SHAPES ------------------------#


def _shape_3d_default() -> tuple[int, int, int]:
    """Return default shape for a 3D image.

    Mostly used for set up in other fixtures in other testing modules.
    """
    # avoid having identical shapes values,
    # because this fails to detect if the code does not handle dimensions well.
    return (7, 8, 9)


def _shape_3d_large() -> tuple[int, int, int]:
    """Shape usually used for maps images.

    Mostly used for set up in other fixtures in other testing modules.
    """
    # avoid having identical shapes values,
    # because this fails to detect if the code does not handle dimensions well.
    return (29, 30, 31)


def _shape_4d_default() -> tuple[int, int, int, int]:
    """Return default shape for a 4D image.

    Mostly used for set up in other fixtures in other testing modules.
    """
    # avoid having identical shapes values,
    # because this fails to detect if the code does not handle dimensions well.
    return (7, 8, 9, 5)


def _shape_4d_medium() -> tuple[int, int, int, int]:
    """Return default shape for a long 4D image."""
    # avoid having identical shapes values,
    # because this fails to detect if the code does not handle dimensions well.
    return (7, 8, 9, 100)


def _shape_4d_long() -> tuple[int, int, int, int]:
    """Return default shape for a long 4D image."""
    # avoid having identical shapes values,
    # because this fails to detect if the code does not handle dimensions well.
    return (7, 8, 9, 1500)


@pytest.fixture()
def shape_3d_default() -> tuple[int, int, int]:
    """Return default shape for a 3D image."""
    return _shape_3d_default()


@pytest.fixture
def shape_3d_large() -> tuple[int, int, int]:
    """Shape usually used for maps images."""
    return _shape_3d_large()


@pytest.fixture()
def shape_4d_default() -> tuple[int, int, int, int]:
    """Return default shape for a 4D image."""
    return _shape_4d_default()


@pytest.fixture()
def shape_4d_long() -> tuple[int, int, int, int]:
    """Return long shape for a 4D image."""
    return _shape_4d_long()


def _img_zeros(shape, affine) -> Nifti1Image:
    return Nifti1Image(np.zeros(shape), affine)


def _img_ones(shape, affine) -> Nifti1Image:
    return Nifti1Image(np.ones(shape), affine)


# ------------------------ 3D IMAGES ------------------------#


def _img_3d_rand(affine=None) -> Nifti1Image:
    """Return random 3D Nifti1Image in MNI space.

    Mostly used for set up in other fixtures in other testing modules.
    """
    if affine is None:
        affine = _affine_eye()
    data = _rng().random(_shape_3d_default())
    return Nifti1Image(data, affine)


@pytest.fixture()
def img_3d_rand_eye() -> Nifti1Image:
    """Return random 3D Nifti1Image in MNI space."""
    return _img_3d_rand()


def _img_3d_mni(affine=None) -> Nifti1Image:
    if affine is None:
        affine = _affine_mni()
    data_positive = np.zeros((7, 7, 3))
    rng = _rng()
    data_rng = rng.random((7, 7, 3))
    data_positive[1:-1, 2:-1, 1:] = data_rng[1:-1, 2:-1, 1:]
    return Nifti1Image(data_positive, affine)


@pytest.fixture()
def img_3d_mni() -> Nifti1Image:
    """Return a default random 3D Nifti1Image in MNI space."""
    return _img_3d_mni()


def _add_nans_to_img(img) -> Nifti1Image:
    """Add non-finite values to a 3D Nifti1Image.

    Puts several NaN and one inf in the data,
    so that tests do not have to spell out indices of their own.
    """
    data = get_data(img)
    data[6, 5, 1] = np.nan
    data[1, 5, 2] = np.nan
    data[1, 3, 2] = np.nan
    data[6, 5, 2] = np.inf
    return Nifti1Image(data, img.affine)


@pytest.fixture
def add_nans_to_img() -> Callable[..., Nifti1Image]:
    """Add non-finite values to a 3D Nifti1Image."""
    return _add_nans_to_img


@pytest.fixture()
def img_3d_mni_as_file(tmp_path) -> Path:
    """Return path to a random 3D Nifti1Image in MNI space saved to disk."""
    filename = tmp_path / "img.nii"
    _img_3d_mni().to_filename(filename)
    return filename


def _img_3d_zeros(shape=None, affine=None) -> Nifti1Image:
    """Return a default zeros filled 3D Nifti1Image (identity affine).

    Mostly used for set up in other fixtures in other testing modules.
    """
    if shape is None:
        shape = _shape_3d_default()
    if affine is None:
        affine = _affine_eye()
    return _img_zeros(shape, affine)


@pytest.fixture
def img_3d_zeros_eye() -> Nifti1Image:
    """Return a zeros-filled 3D Nifti1Image (identity affine)."""
    return _img_3d_zeros()


def _img_3d_ones(shape=None, affine=None) -> Nifti1Image:
    """Return a ones-filled 3D Nifti1Image (identity affine).

    Mostly used for set up in other fixtures in other testing modules.
    """
    if shape is None:
        shape = _shape_3d_default()
    if affine is None:
        affine = _affine_eye()
    return _img_ones(shape, affine)


@pytest.fixture
def img_3d_ones_eye() -> Nifti1Image:
    """Return a ones-filled 3D Nifti1Image (identity affine)."""
    return _img_3d_ones()


@pytest.fixture
def img_3d_ones_mni() -> Nifti1Image:
    """Return a ones-filled 3D Nifti1Image (identity affine)."""
    return _img_3d_ones(shape=_shape_3d_default(), affine=_affine_mni())


def _mask_data() -> np.ndarray:
    mask_data = np.zeros(_shape_3d_default(), dtype="int32")
    mask_data[3:6, 3:6, 3:6] = 1
    return mask_data


def _img_mask_mni() -> Nifti1Image:
    """Return a 3D nifti mask in MNI space with some 1s in the center."""
    return Nifti1Image(_mask_data(), _affine_mni())


@pytest.fixture
def img_mask_mni() -> Nifti1Image:
    """Return a 3D nifti mask in MNI space with some 1s in the center."""
    return _img_mask_mni()


def _img_mask_eye() -> Nifti1Image:
    """Return a 3D nifti mask with identity affine with 1s in the center."""
    return Nifti1Image(_mask_data(), _affine_eye())


@pytest.fixture
def img_mask_eye() -> Nifti1Image:
    """Return a 3D nifti mask with identity affine with 1s in the center."""
    return _img_mask_eye()


# ------------------------ 4D IMAGES ------------------------#


def _img_4d_zeros(shape=None, affine=None) -> Nifti1Image:
    """Return a default zeros filled 4D Nifti1Image (identity affine).

    Mostly used for set up in other fixtures in other testing modules.
    """
    if shape is None:
        shape = _shape_4d_default()
    if affine is None:
        affine = _affine_eye()
    return _img_zeros(shape, affine)


def _img_4d_rand_eye() -> Nifti1Image:
    """Return a default random filled 4D Nifti1Image (identity affine)."""
    data = _rng().random(_shape_4d_default())
    return Nifti1Image(data, _affine_eye())


def _img_4d_rand_eye_medium() -> Nifti1Image:
    """Return a random 4D Nifti1Image (identity affine, many volumes)."""
    data = _rng().random(_shape_4d_medium())
    return Nifti1Image(data, _affine_eye())


def _img_4d_mni(shape=None, affine=None) -> Nifti1Image:
    if shape is None:
        shape = _shape_4d_default()
    if affine is None:
        affine = _affine_mni()
    return Nifti1Image(_rng().uniform(size=shape), affine=affine)


@pytest.fixture
def img_4d_zeros_eye() -> Nifti1Image:
    """Return a default zeros filled 4D Nifti1Image (identity affine)."""
    return _img_4d_zeros()


@pytest.fixture
def img_4d_ones_eye() -> Nifti1Image:
    """Return a default ones filled 4D Nifti1Image (identity affine)."""
    return _img_ones(_shape_4d_default(), _affine_eye())


@pytest.fixture
def img_4d_rand_eye() -> Nifti1Image:
    """Return a default random filled 4D Nifti1Image (identity affine)."""
    return _img_4d_rand_eye()


@pytest.fixture
def img_4d_mni() -> Nifti1Image:
    """Return a default random filled 4D Nifti1Image."""
    return _img_4d_mni()


@pytest.fixture
def img_4d_rand_eye_medium() -> Nifti1Image:
    """Return a default random filled 4D Nifti1Image of medium length."""
    return _img_4d_rand_eye_medium()


@pytest.fixture
def img_4d_long_mni(rng, shape_4d_long, affine_mni) -> Nifti1Image:
    """Return a default random filled long 4D Nifti1Image."""
    return Nifti1Image(rng.uniform(size=shape_4d_long), affine=affine_mni)


# ------------------------ ATLAS, LABELS, MAPS ------------------------#


@pytest.fixture()
def img_atlas(shape_3d_default, affine_mni) -> dict[str, Any]:
    """Return an atlas and its labels."""
    atlas = np.ones(shape_3d_default, dtype="int32")
    atlas[2:5, :, :] = 2
    atlas[5:8, :, :] = 3
    return {
        "img": Nifti1Image(atlas, affine_mni),
        "labels": {
            "gm": 1,
            "wm": 2,
            "csf": 3,
        },
    }


def _n_regions() -> int:
    """Return a default number of regions for maps."""
    return 9


def generate_regions_ts(n_features, n_regions) -> np.ndarray:
    """Generate some regions as timeseries.

    adapted from nilearn._utils.data_gen.generate_regions_ts

    Parameters
    ----------
    n_features : :obj:`int`
        Number of features.

    n_regions : :obj:`int`
        Number of regions.

    Returns
    -------
    regions : :obj:`numpy.ndarray`
        Regions, represented as signals
        with shape (n_features, n_regions).
    """
    rand_gen = _rng()
    window = "boxcar"
    overlap = 0

    assert n_features > n_regions

    # Compute region boundaries indices.
    # Start at 1 to avoid getting an empty region
    boundaries = np.zeros(n_regions + 1)
    boundaries[-1] = n_features
    boundaries[1:-1] = rand_gen.permutation(np.arange(1, n_features))[
        : n_regions - 1
    ]
    boundaries.sort()

    regions = np.zeros((n_regions, n_features), order="C")
    overlap_end = int((overlap + 1) / 2.0)
    overlap_start = int(overlap / 2.0)
    for n in range(len(boundaries) - 1):
        start = int(max(0, boundaries[n] - overlap_start))
        end = int(min(n_features, boundaries[n + 1] + overlap_end))
        win = get_window(window, end - start)
        win /= win.mean()  # unity mean
        regions[n, start:end] = win

    return regions


@pytest.fixture
def n_regions() -> int:
    """Return a default number of regions for maps."""
    return _n_regions()


def _img_maps(n_regions=None) -> Nifti1Image:
    """Generate a default map image.

    adapted from nilearn._utils.data_gen.generate_maps
    """
    if n_regions is None:
        n_regions = _n_regions()

    border = 1

    mask = np.zeros(_shape_3d_default(), dtype=np.int8)
    mask[border:-border, border:-border, border:-border] = 1
    ts = generate_regions_ts(mask.sum(), n_regions)
    mask_img = Nifti1Image(mask, _affine_eye())
    return unmask(ts, mask_img)


@pytest.fixture
def img_maps(n_regions) -> Nifti1Image:
    """Generate fixture for default map image."""
    return _img_maps(n_regions)


def _img_labels(n_regions=None) -> Nifti1Image:
    """Generate fixture for default label image.

    adapted from nilearn._utils.data_gen.generate_labeled_regions

    DO NOT CHANGE n_regions (some tests expect this value).
    """
    shape = _shape_3d_default()
    n_voxels = shape[0] * shape[1] * shape[2]

    if n_regions is None:
        n_regions = _n_regions()

    n_regions += 1
    labels = range(n_regions)

    regions = generate_regions_ts(n_voxels, n_regions)
    # replace weights with labels
    for n, row in zip(labels, regions, strict=False):
        row[row > 0] = n
    data = np.zeros(shape, dtype="int32")
    data[np.ones(shape, dtype=bool)] = regions.sum(axis=0).T

    return Nifti1Image(data, _affine_eye())


@pytest.fixture
def img_labels(n_regions) -> Nifti1Image:
    """Generate fixture for default label image."""
    return _img_labels(n_regions)


@pytest.fixture
def length() -> int:
    """Return a default length for 4D images."""
    return 10


@pytest.fixture
def img_fmri(shape_3d_default, affine_eye, length, rng) -> Nifti1Image:
    """Return a default length for fmri images.

    adapted from nilearn._utils.data_gen.generate_fmri_image
    """
    full_shape = (*shape_3d_default, length)
    fmri = np.zeros(full_shape)

    # Fill central voxels timeseries with random signals
    width = [s // 2 for s in shape_3d_default]
    shift = [s // 4 for s in shape_3d_default]

    signals = rng.integers(256, size=([*width, length]))

    fmri[
        shift[0] : shift[0] + width[0],
        shift[1] : shift[1] + width[1],
        shift[2] : shift[2] + width[2],
        :,
    ] = signals

    return Nifti1Image(fmri, affine_eye)


# ------------------------ SURFACE ------------------------#
@pytest.fixture
def single_mesh(rng) -> list[np.ndarray]:
    """Create random coordinates and faces for a single mesh.

    This does not generate meaningful surfaces.
    """
    coords = rng.random((20, 3))
    faces = rng.integers(coords.shape[0], size=(30, 3))
    return [coords, faces]


@pytest.fixture
def in_memory_mesh(single_mesh) -> InMemoryMesh:
    """Create a random InMemoryMesh.

    This does not generate meaningful surfaces.
    """
    coords, faces = single_mesh
    return InMemoryMesh(coordinates=coords, faces=faces)


def _make_mesh() -> PolyMesh:
    """Create a sample mesh with two parts: left and right, and total of
    9 vertices and 10 faces.

    The left part is a tetrahedron with four vertices and four faces.
    The right part is a pyramid with five vertices and six faces.
    """
    left_coords = np.asarray([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    left_faces = np.asarray([[1, 0, 2], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    right_coords = (
        np.asarray([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1]])
        + 2.0
    )
    right_faces = np.asarray(
        [
            [0, 1, 4],
            [0, 3, 1],
            [1, 3, 2],
            [1, 2, 4],
            [2, 3, 4],
            [0, 4, 3],
        ]
    )
    return PolyMesh(
        left=InMemoryMesh(left_coords, left_faces),
        right=InMemoryMesh(right_coords, right_faces),
    )


@pytest.fixture()
def surf_mesh() -> PolyMesh:
    """Return _make_mesh as a function allowing it to be used as a fixture."""
    return _make_mesh()


def _make_surface_img(n_samples: int = 1) -> SurfaceImage:
    """Create data with increasing values for each vertex."""
    mesh = _make_mesh()
    data = {}
    for i, (key, val) in enumerate(mesh.parts.items()):
        data_shape = (val.n_vertices, n_samples)
        data_part = (
            np.arange(np.prod(data_shape)).reshape(data_shape[::-1])
        ) * 10**i
        data[key] = data_part.astype(float).T
    return SurfaceImage(mesh, data)


@pytest.fixture
def surf_img_2d() -> Callable[..., SurfaceImage]:
    """Return a 2D SurfaceImage.

    The shape of the data will be (n_vertices, n_samples).
    n_samples by default is 1.
    """
    return _make_surface_img


def _surf_img_1d() -> SurfaceImage:
    """Return a 1D SurfaceImage.

    The shape of the data will be (n_vertices,).
    """
    img = _make_surface_img(n_samples=1)
    img.data.parts["left"] = np.squeeze(img.data.parts["left"])
    img.data.parts["right"] = np.squeeze(img.data.parts["right"])
    return img


@pytest.fixture
def surf_img_1d() -> SurfaceImage:
    """Return a 1D SurfaceImage.

    The shape of the data will be (n_vertices,).
    """
    return _surf_img_1d()


@pytest.fixture
def surf_img_ones_1d(surf_mesh) -> SurfaceImage:
    """Return a 1D SurfaceImage with only 1."""
    data = {
        "left": np.ones((surf_mesh.parts["left"].n_vertices, 1)),
        "right": np.ones((surf_mesh.parts["right"].n_vertices, 1)),
    }
    return SurfaceImage(surf_mesh, data)


def _make_surface_mask(n_zeros: int = 4) -> SurfaceImage:
    mesh = _make_mesh()
    data = {}
    for key, val in mesh.parts.items():
        data_shape = (val.n_vertices, 1)
        data_part = np.ones(data_shape, dtype=int)
        for i in range(n_zeros // 2):
            data_part[i, ...] = 0
        data_part = data_part.astype(bool)
        data[key] = data_part
    return SurfaceImage(mesh, data)


def _surf_mask_1d() -> SurfaceImage:
    """Create a sample surface mask using the sample mesh.
    This will create a mask with n_zeros zeros (default is 4) and the
    rest ones.

    The shape of the data will be (n_vertices,).
    """
    mask = _make_surface_mask()
    mask.data.parts["left"] = np.squeeze(mask.data.parts["left"])
    mask.data.parts["right"] = np.squeeze(mask.data.parts["right"])

    return mask


@pytest.fixture
def surf_mask_1d() -> SurfaceImage:
    """Create a sample surface mask using the sample mesh.
    This will create a mask with n_zeros zeros (default is 4) and the
    rest ones.

    The shape of the data will be (n_vertices,).
    """
    return _surf_mask_1d()


@pytest.fixture
def surf_mask_2d() -> Callable[..., SurfaceImage]:
    """Create a sample surface mask using the sample mesh.
    This will create a mask with n_zeros zeros (default is 4) and the
    rest ones.

    The shape of the data will be (n_vertices, 1). Could be useful for testing
    input validation where we throw an error if the mask is not 1D.
    """
    return _make_surface_mask


@pytest.fixture
def surf_label_img(surf_mesh) -> SurfaceImage:
    """Return a sample surface label image using the sample mesh.
    Has two regions with values 0 and 1 respectively.
    """
    data = {
        "left": np.asarray([0, 0, 1, 1]),
        "right": np.asarray([1, 1, 0, 0, 0]),
    }
    return SurfaceImage(surf_mesh, data)


@pytest.fixture
def surf_three_labels_img(surf_mesh) -> SurfaceImage:
    """Return a sample surface label image using the sample mesh.
    Has 3 regions with values 0, 1 and 2.
    """
    data = {
        "left": np.asarray([0, 0, 1, 1]),
        "right": np.asarray([1, 1, 0, 2, 0]),
    }
    return SurfaceImage(surf_mesh, data)


def _surf_maps_img(n_regions: int = 6) -> SurfaceImage:
    """Return a sample surface map image using the sample mesh.
    Has 6 regions in total: 3 in both, 1 only in left and 2 only in right.
    Later we multiply the data with random "probability" values to make it
    more realistic.
    """
    if n_regions > 6 or n_regions < 1:
        raise ValueError(
            f"'n_regions' must be  in interval '[1, 6]'. Got {n_regions=}."
        )
    data = {
        "left": np.asarray(
            [
                [1, 1, 0, 1, 0, 0],
                [0, 1, 1, 1, 0, 0],
                [1, 0, 1, 1, 0, 0],
                [1, 1, 1, 0, 0, 0],
            ]
        ),
        "right": np.asarray(
            [
                [1, 0, 0, 0, 1, 1],
                [1, 1, 0, 0, 1, 1],
                [0, 1, 1, 0, 1, 1],
                [1, 1, 1, 0, 0, 1],
                [0, 0, 1, 0, 0, 1],
            ]
        ),
    }
    data["left"] = data["left"][..., 0:n_regions]
    data["right"] = data["right"][..., 0:n_regions]

    assert data["left"].shape == (4, n_regions)
    assert data["right"].shape == (5, n_regions)

    # multiply with random "probability" values
    data = {
        part: data[part] * _rng().random(data[part].shape) for part in data
    }
    return SurfaceImage(_make_mesh(), data)


@pytest.fixture
def surf_maps_img() -> SurfaceImage:
    """Return a sample surface map as fixture."""
    return _surf_maps_img()


def _flip_surf_img_parts(poly_obj) -> dict:
    """Flip hemispheres of a surface image data or mesh."""
    keys = list(poly_obj.parts.keys())
    keys = [keys[-1], *keys[:-1]]
    return dict(zip(keys, poly_obj.parts.values(), strict=False))


@pytest.fixture
def flip_surf_img_parts() -> Callable[..., Any]:
    """Flip hemispheres of a surface image data or mesh."""
    return _flip_surf_img_parts


def _flip_surf_img(img) -> SurfaceImage:
    """Flip hemispheres of a surface image."""
    return SurfaceImage(
        _flip_surf_img_parts(img.mesh), _flip_surf_img_parts(img.data)
    )


@pytest.fixture
def flip_surf_img() -> Callable[..., SurfaceImage]:
    """Flip hemispheres of a surface image."""
    return _flip_surf_img


def _drop_surf_img_part(img, part_name="right") -> SurfaceImage:
    """Remove one hemisphere from a SurfaceImage."""
    mesh_parts = img.mesh.parts.copy()
    mesh_parts.pop(part_name)
    data_parts = img.data.parts.copy()
    data_parts.pop(part_name)
    return SurfaceImage(mesh_parts, data_parts)


@pytest.fixture
def drop_surf_img_part() -> Callable[..., SurfaceImage]:
    """Remove one hemisphere from a SurfaceImage."""
    return _drop_surf_img_part


def _add_nans_to_surf_img(img, parts=("left",)) -> SurfaceImage:
    """Add non-finite values to a SurfaceImage.

    Only the hemispheres listed in ``parts`` are touched,
    so that the default leaves the other one finite:
    several behaviors (for example warning once per image)
    can only be told apart when a single hemisphere is affected.
    """
    for part in parts:
        data = img.data.parts[part]
        data[0] = np.nan
        data[1] = np.inf
    return img


@pytest.fixture
def add_nans_to_surf_img() -> Callable[..., SurfaceImage]:
    """Add non-finite values to a SurfaceImage."""
    return _add_nans_to_surf_img


def _make_surface_img_and_design(
    n_samples=5,
) -> tuple[SurfaceImage, pd.DataFrame]:
    des = pd.DataFrame(
        _rng().standard_normal((n_samples, 3)), columns=["", "", ""]
    )
    return _make_surface_img(n_samples), des


@pytest.fixture()
def surface_glm_data() -> Callable[..., tuple[SurfaceImage, pd.DataFrame]]:
    """Create a surface image and design matrix for testing."""
    return _make_surface_img_and_design


# ------------------------ DATAFRAMES ------------------------#


@pytest.fixture(params=["pandas", "polars"])
def dataframe_backend(request) -> str:
    """Return the name of a dataframe library to test with.

    Tests using this fixture run once per library.
    Tests run with ``"polars"`` are skipped if polars is not installed.

    Returns
    -------
    :obj:`str`
        Name of the dataframe library.
    """
    if request.param == "polars":
        pytest.importorskip("polars")
    return request.param


@pytest.fixture
def to_dataframe_backend(
    dataframe_backend,
) -> Callable[[pd.DataFrame | np.ndarray], Any]:
    """Return a function converting a pandas dataframe or numpy array \
    to a dataframe of the library under test.

    Use it to build test inputs from a pandas dataframe or a numpy array,
    so that the same test runs with each library of ``dataframe_backend``.

    Returns
    -------
    Callable
        Function taking a :class:`pandas.DataFrame`
        or a 2D :class:`numpy.ndarray`
        and returning the equivalent dataframe of the library under test.
        Columns of arrays are named ``"col_0"``, ``"col_1"``...
    """

    def _convert(data: pd.DataFrame | np.ndarray) -> Any:
        if isinstance(data, np.ndarray):
            data = pd.DataFrame(
                data, columns=[f"col_{i}" for i in range(data.shape[1])]
            )

        if dataframe_backend == "pandas":
            return data

        import polars as pl

        return pl.from_pandas(data)

    return _convert


# ------------------------ PLOTTING ------------------------#


@pytest.fixture(scope="function")
def matplotlib_pyplot() -> Generator[ModuleType, None, None]:
    """Set up and teardown fixture for matplotlib.

    This fixture checks if we can import matplotlib. If not, the tests will be
    skipped. Otherwise, we close the figures before and after running the
    functions.

    Yields
    ------
    pyplot : module
        The ``matplotlib.pyplot`` module.
    """
    pyplot = pytest.importorskip("matplotlib.pyplot")
    pyplot.close("all")
    yield pyplot
    pyplot.close("all")


@pytest.fixture(scope="function")
def plotly() -> Generator[ModuleType, None, None]:
    """Check if we can import plotly.

    If not, the tests will be skipped.

    Yields
    ------
    plotly : module
        The ``plotly`` module.
    """
    yield pytest.importorskip(
        "plotly", reason="Plotly is not installed; required to run the tests!"
    )


@pytest.fixture
def transparency_image(rng, affine_mni) -> Nifti1Image:
    """Return 3D image to use as transparency image.

    Make sure that values are not just between 0 and 1.
    """
    data_positive = np.zeros((7, 7, 3))
    data_rng = rng.random((7, 7, 3)) * 10 - 5
    data_positive[1:-1, 2:-1, 1:] = data_rng[1:-1, 2:-1, 1:]
    return Nifti1Image(data_positive, affine_mni)
