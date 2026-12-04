"""Test for "region" module."""

import warnings

import numpy as np
import pytest
from nibabel import Nifti1Image
from numpy.testing import assert_almost_equal, assert_equal

from nilearn._utils.data_gen import (
    generate_fake_fmri,
    generate_labeled_regions,
    generate_maps,
    generate_timeseries,
)
from nilearn._utils.testing import write_imgs_to_path
from nilearn.conftest import _affine_eye, _shape_3d_default
from nilearn.exceptions import DimensionError
from nilearn.image import get_data
from nilearn.regions.signal_extraction import (
    _check_shape_and_affine_compatibility,
    _trim_maps,
    img_to_signals_labels,
    img_to_signals_maps,
    signals_to_img_labels,
    signals_to_img_maps,
)

_3D_EXPECTED_ERROR_MSG = (
    "Input data has incompatible dimensionality: "
    "Expected dimension is 3D and you provided "
    "a 4D image"
)

_4D_EXPECTED_ERROR_MSG = (
    "Input data has incompatible dimensionality: "
    "Expected dimension is 4D and you provided "
    "a 3D image"
)

SHAPE_ERROR_MSG = "Images have incompatible shapes."

AFFINE_ERROR_MSG = "Images have different affine matrices."

EPS = np.finfo(np.float64).eps

INF = 1000 * np.finfo(np.float32).eps

N_REGIONS = 8

N_TIMEPOINTS = 17


def _make_label_data(shape=None) -> np.ndarray:
    if shape is None:
        shape = _shape_3d_default()
    labels_data = np.zeros(shape, dtype="int32")
    h0, h1, h2 = (s // 2 for s in shape)
    labels_data[:h0, :h1, :h2] = 1
    labels_data[:h0, :h1, h2:] = 2
    labels_data[:h0, h1:, :h2] = 3
    labels_data[:h0, h1:, h2:] = 4
    labels_data[h0:, :h1, :h2] = 5
    labels_data[h0:, :h1, h2:] = 6
    labels_data[h0:, h1:, :h2] = 7
    labels_data[h0:, h1:, h2:] = 8
    return labels_data


def _create_mask_with_3_regions_from_labels_data(
    labels_data, affine
) -> Nifti1Image:
    """Create a mask containing only 3 regions."""
    mask_data = (labels_data == 1) + (labels_data == 2) + (labels_data == 5)
    return Nifti1Image(mask_data.astype(np.int8), affine)


@pytest.fixture
def labels_data() -> np.ndarray:
    """Return 3D labels array with 8 regions."""
    return _make_label_data()


@pytest.fixture
def labels_img() -> Nifti1Image:
    """Return 3D labels image with 8 regions."""
    return Nifti1Image(_make_label_data(_shape_3d_default()), _affine_eye())


@pytest.fixture
def mask_img() -> Nifti1Image:
    """Return 3D mask image excluding the borders."""
    mask_data = np.zeros(_shape_3d_default())
    mask_data[1:-1, 1:-1, 1:-1] = 1
    return Nifti1Image(mask_data, _affine_eye())


@pytest.fixture
def signals() -> np.ndarray:
    """Return random timeseries, one per region."""
    return generate_timeseries(n_timepoints=N_TIMEPOINTS, n_features=N_REGIONS)


@pytest.fixture
def fmri_img() -> Nifti1Image:
    """Return fake 4D fMRI image."""
    return generate_fake_fmri(shape=_shape_3d_default(), affine=_affine_eye())[
        0
    ]


@pytest.fixture
def labeled_regions() -> Nifti1Image:
    """Return 3D labels image with 8 regions and a background."""
    labels = list(range(N_REGIONS + 1))  # 0 is background
    return generate_labeled_regions(
        shape=_shape_3d_default(), n_regions=N_REGIONS, labels=labels
    )


def _all_voxel_of_each_region_have_same_values(
    data, labels_data, region_ids, signals, signal_indices=None
) -> None:
    """Check that each region's voxels all carry its expected signal.

    ``signal_indices[i]`` gives the column of ``signals`` that should
    have been written into the voxels of region ``region_ids[i]``.
    Defaults to ``region_ids[i] - 1``, which only holds when ``signals``
    has one column per label value (i.e. no mask was applied).
    """
    if signal_indices is None:
        signal_indices = [n - 1 for n in region_ids]
    for n, signal_index in zip(region_ids, signal_indices, strict=True):
        sigs = data[labels_data == n, :]
        assert_almost_equal(sigs[0, :], signals[:, signal_index])
        assert abs(sigs - sigs[0, :]).max() < EPS


def test_check_shape_and_affine_compatibility_without_dim(img_3d_zeros_eye):
    """Ensure correct behavior for valid data without dim."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _check_shape_and_affine_compatibility(
            img1=img_3d_zeros_eye, img2=img_3d_zeros_eye
        )


def test_check_shape_and_affine_compatibility_with_dim(
    img_3d_zeros_eye, img_4d_zeros_eye
):
    """Ensure correct behavior for valid data without dim."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _check_shape_and_affine_compatibility(
            img1=img_4d_zeros_eye, img2=img_3d_zeros_eye, dim=3
        )


@pytest.mark.parametrize(
    "test_shape, test_affine, msg",
    [
        ((8, 9, 11), _affine_eye(), SHAPE_ERROR_MSG),
        (_shape_3d_default(), 2 * _affine_eye(), AFFINE_ERROR_MSG),
    ],
)
def test_check_shape_and_affine_compatibility_error(
    img_3d_zeros_eye, test_shape, test_affine, msg
):
    """Check error for incompatible shape or affine."""
    img2 = Nifti1Image(np.zeros(test_shape), test_affine)

    with pytest.raises(ValueError, match=msg):
        _check_shape_and_affine_compatibility(img1=img_3d_zeros_eye, img2=img2)


@pytest.mark.thread_unsafe
def test_errors_3d(img_3d_zeros_eye, img_4d_zeros_eye):
    """Verify that 3D images are refused."""
    wrong_dim_image = img_3d_zeros_eye

    with pytest.raises(DimensionError, match=_4D_EXPECTED_ERROR_MSG):
        img_to_signals_labels(
            imgs=wrong_dim_image, labels_img=img_3d_zeros_eye
        )

    with pytest.raises(DimensionError, match=_4D_EXPECTED_ERROR_MSG):
        img_to_signals_maps(imgs=img_4d_zeros_eye, maps_img=wrong_dim_image)


@pytest.mark.thread_unsafe
def test_errors_4d_labels(img_4d_zeros_eye):
    """Verify that 4D images are refused."""
    wrong_dim_label_img = img_4d_zeros_eye

    with pytest.raises(DimensionError, match=_3D_EXPECTED_ERROR_MSG):
        img_to_signals_labels(
            imgs=img_4d_zeros_eye, labels_img=wrong_dim_label_img
        )

    with pytest.raises(DimensionError, match=_3D_EXPECTED_ERROR_MSG):
        signals_to_img_labels(
            signals=img_4d_zeros_eye, labels_img=wrong_dim_label_img
        )


@pytest.mark.thread_unsafe
def test_errors_4d_masks(img_3d_zeros_eye, img_4d_zeros_eye):
    """Verify that 4D images are refused."""
    wrong_dim_mask_img = img_4d_zeros_eye

    with pytest.raises(DimensionError, match=_3D_EXPECTED_ERROR_MSG):
        img_to_signals_labels(
            imgs=img_4d_zeros_eye,
            labels_img=img_3d_zeros_eye,
            mask_img=wrong_dim_mask_img,
        )

    with pytest.raises(DimensionError, match=_3D_EXPECTED_ERROR_MSG):
        signals_to_img_labels(
            signals=img_4d_zeros_eye,
            labels_img=img_3d_zeros_eye,
            mask_img=wrong_dim_mask_img,
        )

    with pytest.raises(DimensionError, match=_3D_EXPECTED_ERROR_MSG):
        img_to_signals_maps(
            imgs=img_4d_zeros_eye,
            maps_img=img_4d_zeros_eye,
            mask_img=wrong_dim_mask_img,
        )


@pytest.mark.thread_unsafe
@pytest.mark.parametrize(
    "shape, affine, error_msg",
    [
        ((8, 9, 11), _affine_eye(), SHAPE_ERROR_MSG),
        (_shape_3d_default(), 2 * _affine_eye(), AFFINE_ERROR_MSG),
    ],
)
def test_img_to_signals_labels_bad_labels_input(
    img_4d_zeros_eye, shape, affine, error_msg
):
    """Check error for labels image with wrong shape or affine."""
    bad_img = Nifti1Image(np.zeros(shape), affine)

    with pytest.raises(ValueError, match=error_msg):
        img_to_signals_labels(imgs=img_4d_zeros_eye, labels_img=bad_img)


@pytest.mark.thread_unsafe
@pytest.mark.parametrize(
    "shape, affine, error_msg",
    [
        ((8, 9, 11), _affine_eye(), SHAPE_ERROR_MSG),
        (_shape_3d_default(), 2 * _affine_eye(), AFFINE_ERROR_MSG),
    ],
)
def test_img_to_signals_labels_bad_mask_input(
    img_4d_zeros_eye, img_3d_zeros_eye, shape, affine, error_msg
):
    """Check error for mask image with wrong shape or affine."""
    bad_img = Nifti1Image(np.zeros(shape), affine)

    with pytest.raises(ValueError, match=error_msg):
        img_to_signals_labels(
            imgs=img_4d_zeros_eye,
            labels_img=img_3d_zeros_eye,
            mask_img=bad_img,
        )


@pytest.mark.thread_unsafe
def test_img_to_signals_labels_error_strategy(
    img_4d_zeros_eye, img_3d_zeros_eye
):
    """Check error for invalid strategy."""
    with pytest.raises(ValueError, match="'strategy' must be one of"):
        img_to_signals_labels(
            imgs=img_4d_zeros_eye, labels_img=img_3d_zeros_eye, strategy="foo"
        )


@pytest.mark.parametrize(
    "shape, affine, error_msg",
    [
        ((8, 9, 11), _affine_eye(), SHAPE_ERROR_MSG),
        (_shape_3d_default(), 2 * _affine_eye(), AFFINE_ERROR_MSG),
    ],
)
def test_signals_to_img_labels_bad_label_input(
    img_4d_zeros_eye, img_3d_zeros_eye, shape, affine, error_msg
):
    """Check error for labels image with wrong shape or affine."""
    bad_img = Nifti1Image(np.zeros(shape), affine)

    with pytest.raises(ValueError, match=error_msg):
        signals_to_img_labels(
            signals=img_4d_zeros_eye,
            labels_img=bad_img,
            mask_img=img_3d_zeros_eye,
        )


@pytest.mark.parametrize(
    "shape, affine, error_msg",
    [
        ((8, 9, 11), _affine_eye(), SHAPE_ERROR_MSG),
        (_shape_3d_default(), 2 * _affine_eye(), AFFINE_ERROR_MSG),
    ],
)
def test_signals_to_img_labels_bad_mask_input(
    img_4d_zeros_eye, img_3d_zeros_eye, shape, affine, error_msg
):
    """Check error for mask image with wrong shape or affine."""
    bad_img = Nifti1Image(np.zeros(shape), affine)

    with pytest.raises(ValueError, match=error_msg):
        signals_to_img_labels(
            signals=img_4d_zeros_eye,
            labels_img=img_3d_zeros_eye,
            mask_img=bad_img,
        )


@pytest.mark.thread_unsafe
@pytest.mark.parametrize(
    "shape, affine, error_msg",
    [
        ((8, 9, 11, 7), _affine_eye(), SHAPE_ERROR_MSG),
        ((*_shape_3d_default(), 7), 2 * _affine_eye(), AFFINE_ERROR_MSG),
    ],
)
def test_img_to_signals_maps_bad_maps(
    img_4d_zeros_eye, shape, affine, error_msg
):
    """Check error for maps image with wrong shape or affine."""
    bad_img = Nifti1Image(np.zeros(shape), affine)

    with pytest.raises(ValueError, match=error_msg):
        img_to_signals_maps(
            imgs=img_4d_zeros_eye,
            maps_img=bad_img,
        )


@pytest.mark.thread_unsafe
@pytest.mark.parametrize(
    "shape, affine, error_msg",
    [
        ((8, 9, 11), _affine_eye(), SHAPE_ERROR_MSG),
        (_shape_3d_default(), 2 * _affine_eye(), AFFINE_ERROR_MSG),
    ],
)
def test_img_to_signals_maps_bad_masks(
    img_4d_zeros_eye, shape, affine, error_msg
):
    """Check error for mask image with wrong shape or affine."""
    bad_img = Nifti1Image(np.zeros(shape), affine)

    with pytest.raises(ValueError, match=error_msg):
        img_to_signals_maps(
            imgs=img_4d_zeros_eye, maps_img=img_4d_zeros_eye, mask_img=bad_img
        )


@pytest.mark.thread_unsafe
@pytest.mark.parametrize("create_files", [True, False])
def test_signals_extraction_with_labels_without_mask(
    signals, labels_data, labels_img, shape_3d_default, tmp_path, create_files
):
    """Test conversion between signals and images \
    using regions defined by labels.
    """
    data_img = signals_to_img_labels(signals=signals, labels_img=labels_img)

    assert data_img.shape == (*shape_3d_default, N_TIMEPOINTS)
    data = get_data(data_img)
    assert np.all(data.std(axis=-1) > 0)
    # There must be non-zero data (safety net)
    assert abs(data).max() > 1e-9

    _all_voxel_of_each_region_have_same_values(
        data, labels_data, range(1, N_REGIONS + 1), signals
    )

    # and back
    filenames = write_imgs_to_path(
        data_img, file_path=tmp_path, create_files=create_files
    )
    signals_r, labels_r, masked_atlas_r = img_to_signals_labels(
        imgs=filenames,
        labels_img=labels_img,
    )

    assert_almost_equal(signals_r, signals)
    assert labels_r == list(range(1, 9))

    # masked_atlas_r should be the same as labels_img
    labels_data = get_data(labels_img)
    labels_data_r = get_data(masked_atlas_r)
    assert_equal(labels_data_r, labels_data)

    # labels should be the same as before
    # the labels_img does not contain background
    assert list(np.unique(labels_data_r)) == list(range(1, 9))


@pytest.mark.parametrize(
    "label_values", [[10, 20, 30], [100, 150, 200, 256, 300, 400]]
)
def test_masked_atlas_keeps_the_label_values(affine_eye, label_values):
    """The masked atlas must carry the same labels it reports.

    Real atlases label well past 127, and Schaefer-400 goes to 400, so casting
    the atlas to int8 wraps those labels around; 256 lands on the background.
    """
    labels_data = np.zeros((6, 6, 6), dtype=np.int32)
    for i, label_value in enumerate(label_values):
        labels_data[i, 0, 0] = label_value
    signals_data = np.ones((6, 6, 6, 1))

    _, labels, masked_atlas = img_to_signals_labels(
        imgs=Nifti1Image(signals_data, affine_eye),
        labels_img=Nifti1Image(labels_data, affine_eye),
    )

    assert set(np.unique(get_data(masked_atlas))) - {0} == set(labels)


@pytest.mark.thread_unsafe
@pytest.mark.parametrize("create_files", [True, False])
def test_signals_extraction_with_labels_with_mask(
    signals,
    labels_img,
    labels_data,
    mask_img,
    shape_3d_default,
    tmp_path,
    create_files,
    labeled_regions,
):
    """Test conversion between signals and images \
    using regions defined by labels with a mask.
    """
    mask_img = _create_mask_with_3_regions_from_labels_data(
        labels_data, labeled_regions.affine
    )
    filenames = write_imgs_to_path(
        labels_img, mask_img, file_path=tmp_path, create_files=create_files
    )
    data_img = signals_to_img_labels(
        signals=signals, labels_img=filenames[0], mask_img=filenames[1]
    )

    assert data_img.shape == (*shape_3d_default, N_TIMEPOINTS)

    # There must be non-zero data (safety net)
    data = get_data(data_img)
    assert abs(data).max() > 1e-9

    # Zero outside of the mask
    assert np.all(data[np.logical_not(get_data(mask_img))].std(axis=-1) < EPS)

    # mask labels before checking
    masked_labels_data = labels_data.copy()
    masked_labels_data[np.logical_not(get_data(mask_img))] = 0
    # the mask only keeps regions 1, 2 and 5: with a mask, signal
    # columns are written positionally into the surviving labels,
    # in ascending label order, not by ``label - 1``.
    _all_voxel_of_each_region_have_same_values(
        data, masked_labels_data, [1, 2, 5], signals, signal_indices=[0, 1, 2]
    )

    # and back
    signals_r, labels_r, masked_atlas_r = img_to_signals_labels(
        imgs=data_img, labels_img=labels_img, mask_img=mask_img
    )

    # only the signals for the regions surviving the mask (1, 2 and 5)
    # are round-tripped, in that (ascending label) order
    assert_almost_equal(signals_r, signals[:, :3])
    assert labels_r == [1, 2, 5]

    # labels should be masked and only contain 3 regions
    # and the background
    labels_data_r = get_data(masked_atlas_r)
    unique_labels = list(np.unique(labels_data_r))
    assert unique_labels == [0, 1, 2, 5]


def test_signal_extraction_with_maps(affine_eye, shape_3d_default, rng):
    """Check round trip between signals and images with maps."""
    # Generate signal imgs
    maps_img, mask_img = generate_maps(shape_3d_default, N_REGIONS)
    maps_data = get_data(maps_img)
    data = np.zeros((*shape_3d_default, N_TIMEPOINTS))
    signals = np.zeros((N_TIMEPOINTS, maps_data.shape[-1]))
    for n in range(maps_data.shape[-1]):
        signals[:, n] = rng.standard_normal(size=N_TIMEPOINTS)
        data[maps_data[..., n] > 0, :] = signals[:, n]
    imgs = Nifti1Image(data, affine_eye)

    # Get signals
    signals_r, _ = img_to_signals_maps(
        imgs=imgs, maps_img=maps_img, mask_img=mask_img
    )
    assert_almost_equal(signals, signals_r)

    # Recover image
    img_r = signals_to_img_maps(signals, maps_img, mask_img=mask_img)
    assert_almost_equal(get_data(img_r), get_data(imgs))

    # Same thing without mask
    signals_r, _ = img_to_signals_maps(imgs, maps_img)
    assert_almost_equal(signals, signals_r)
    img_r = signals_to_img_maps(signals, maps_img)
    assert_almost_equal(get_data(img_r), get_data(imgs))


@pytest.mark.thread_unsafe
def test_signal_extraction_with_maps_and_labels(
    labeled_regions, fmri_img, shape_3d_default
):
    """Extract signals from maps and labels: results must be identical."""
    labels = list(range(N_REGIONS + 1))
    labels_data = get_data(labeled_regions)
    # Convert to maps
    maps_data = np.zeros((*shape_3d_default, N_REGIONS))
    for n, l in enumerate(labels):
        if n == 0:
            continue
        maps_data[labels_data == l, n - 1] = 1

    maps_img = Nifti1Image(maps_data, labeled_regions.affine)

    maps_signals, maps_labels = img_to_signals_maps(fmri_img, maps_img)

    labels_signals, labels_labels, _ = img_to_signals_labels(
        imgs=fmri_img, labels_img=labeled_regions
    )
    assert_almost_equal(maps_signals, labels_signals)

    # Inverse operation with mask (mostly smoke test)
    mask_img = _create_mask_with_3_regions_from_labels_data(
        labels_data, labeled_regions.affine
    )

    labels_img_r = signals_to_img_labels(
        labels_signals, labeled_regions, mask_img=mask_img
    )
    assert labels_img_r.shape == (*shape_3d_default, N_TIMEPOINTS)

    maps_img_r = signals_to_img_maps(maps_signals, maps_img, mask_img=mask_img)
    assert maps_img_r.shape == (*shape_3d_default, N_TIMEPOINTS)

    # Extract signals from maps and labels with a mask,
    # containing only 3 regions.
    labels_signals, labels_labels, _ = img_to_signals_labels(
        imgs=fmri_img, labels_img=labeled_regions, mask_img=mask_img
    )
    maps_signals, maps_labels = img_to_signals_maps(
        fmri_img, maps_img, mask_img=mask_img
    )

    assert_almost_equal(maps_signals, labels_signals)
    assert maps_signals.shape[1] == 3
    assert maps_labels == [0, 1, 4]
    assert labels_signals.shape == (N_TIMEPOINTS, 3)
    assert labels_labels == [1, 2, 5]


@pytest.mark.thread_unsafe
def test_img_to_signals_labels_warnings(labeled_regions, fmri_img):
    """Apply img_to_signals_labels with a masking,
    containing only 3 regions, but
    not keeping the masked labels.
    """
    labels_data = get_data(labeled_regions)

    mask_img = _create_mask_with_3_regions_from_labels_data(
        labels_data, labeled_regions.affine
    )

    with pytest.warns(
        UserWarning,
        match="After applying mask to the labels image, "
        "the following labels were "
        r"removed: \{3, 4, 6, 7, 8\}. "
        "Out of 9 labels, the "
        "masked labels image only contains "
        "4 labels "
        r"\(including background\).",
    ):
        labels_signals, labels_labels, _ = img_to_signals_labels(
            imgs=fmri_img,
            labels_img=labeled_regions,
            mask_img=mask_img,
        )

    # only 3 regions must be kept, others must be removed
    assert labels_signals.shape == (N_TIMEPOINTS, 3)
    assert len(labels_labels) == 3


@pytest.mark.thread_unsafe
def test_img_to_signals_maps_warnings(
    labeled_regions, fmri_img, shape_3d_default
):
    """Apply img_to_signals_maps with a masking,
     containing only 3 regions, but
    not keeping the masked maps.
    """
    labels = list(range(N_REGIONS + 1))
    labels_data = get_data(labeled_regions)
    # Convert to maps
    maps_data = np.zeros((*shape_3d_default, N_REGIONS))
    for n, l in enumerate(labels):
        if n == 0:
            continue
        maps_data[labels_data == l, n - 1] = 1

    maps_img = Nifti1Image(maps_data, labeled_regions.affine)

    mask_img = _create_mask_with_3_regions_from_labels_data(
        labels_data, labeled_regions.affine
    )

    with pytest.warns(
        UserWarning,
        match="After applying mask to the maps image, "
        "maps with the following indices were "
        r"removed: \{2, 3, 5, 6, 7\}. "
        "Out of 8 maps, the "
        "masked map image only contains "
        "3 maps.",
    ):
        maps_signals, maps_labels = img_to_signals_maps(
            fmri_img, maps_img, mask_img=mask_img
        )

    # only 3 regions must be kept, others must be removed
    assert maps_signals.shape == (N_TIMEPOINTS, 3)
    assert len(maps_labels) == 3


@pytest.mark.thread_unsafe
def test_signal_extraction_nans_in_regions_are_replaced_with_zeros():
    """Check NaNs in a region yield a zero signal."""
    shape = (4, 5, 6)
    labels = list(range(N_REGIONS + 1))  # 0 is background
    labels_img = generate_labeled_regions(shape, N_REGIONS, labels=labels)
    labels_data = get_data(labels_img)
    fmri_img, _ = generate_fake_fmri(
        shape=shape, affine=labels_img.affine, length=N_TIMEPOINTS
    )

    mask_img = _create_mask_with_3_regions_from_labels_data(
        labels_data, labels_img.affine
    )

    region1 = labels_data == 2
    indices = tuple(ind[:1] for ind in np.where(region1))
    get_data(fmri_img)[indices] = np.nan

    labels_signals, labels_labels, _ = img_to_signals_labels(
        imgs=fmri_img, labels_img=labels_img, mask_img=mask_img
    )

    assert np.all(labels_signals[:, labels_labels.index(2)] == 0.0)


def test_trim_maps_all_regions(shape_3d_default):
    """Use mask intersecting all regions."""
    maps_data = np.zeros((*shape_3d_default, N_REGIONS), dtype=np.float32)
    h0, h1, h2 = (s // 2 for s in shape_3d_default)
    maps_data[:h0, :h1, :h2, 0] = 1
    maps_data[:h0, :h1, h2:, 1] = 1.1
    maps_data[:h0, h1:, :h2, 2] = 1
    maps_data[:h0, h1:, h2:, 3] = 0.5
    maps_data[h0:, :h1, :h2, 4] = 1
    maps_data[h0:, :h1, h2:, 5] = 1.4
    maps_data[h0:, h1:, :h2, 6] = 1
    maps_data[h0:, h1:, h2:, 7] = 1

    mask_data = np.zeros(shape_3d_default, dtype=np.int8)
    mask_data[1:-1, 1:-1, 1:-1] = 1

    maps_i, maps_i_mask, maps_i_indices = _trim_maps(maps_data, mask_data)

    assert maps_i.flags["F_CONTIGUOUS"]
    assert len(maps_i_indices) == maps_i.shape[-1]
    assert maps_i.shape == maps_data.shape

    maps_i_correct = maps_data.copy()
    maps_i_correct[np.logical_not(mask_data), :] = 0
    assert_almost_equal(maps_i_correct, maps_i)

    assert_equal(mask_data, maps_i_mask)
    assert_equal(np.asarray(list(range(8))), maps_i_indices)


def test_trim_maps_half_regions(shape_3d_default):
    """Use mask intersecting half of the regions."""
    # maps
    maps_data = np.zeros((*shape_3d_default, N_REGIONS), dtype=np.float32)
    h0, h1, h2 = (s // 2 for s in shape_3d_default)
    maps_data[:h0, :h1, :h2, 0] = 1
    maps_data[:h0, :h1, h2:, 1] = 1.1
    maps_data[:h0, h1:, :h2, 2] = 1
    maps_data[:h0, h1:, h2:, 3] = 0.5
    maps_data[h0:, :h1, :h2, 4] = 1
    maps_data[h0:, :h1, h2:, 5] = 1.4
    maps_data[h0:, h1:, :h2, 6] = 1
    maps_data[h0:, h1:, h2:, 7] = 1
    maps_data[1, 1, 1, 0] = 0  # remove one point inside mask

    mask_data = np.zeros(shape_3d_default, dtype=np.int8)
    mask_data[1:2, 1:-1, 1:-1] = 1

    maps_i, maps_i_mask, maps_i_indices = _trim_maps(maps_data, mask_data)

    assert maps_i.flags["F_CONTIGUOUS"]
    assert len(maps_i_indices) == maps_i.shape[-1]
    assert maps_i.shape == ((*maps_data.shape[:3], 4))

    maps_i_correct = maps_data[..., :4].copy()
    maps_i_correct[np.logical_not(mask_data), :] = 0
    assert_almost_equal(maps_i_correct, maps_i)

    mask_data[1, 1, 1] = 0  # for test to succeed
    assert_equal(mask_data, maps_i_mask)

    mask_data[1, 1, 1] = 1  # reset, just in case.
    assert_equal(np.asarray(list(range(4))), maps_i_indices)


@pytest.mark.parametrize("weight", [3.0, -3.0])
def test_trim_maps_support_covers_negative_weights(shape_3d_default, weight):
    """A kept map must contribute its voxels to the support, whatever its sign.

    Which maps are kept is decided with abs(), so a negative-weighted map
    survives the trim. The support must agree, otherwise the map is declared
    present while covering no voxel at all.
    """
    maps_data = np.zeros((*shape_3d_default, 2), dtype=np.float32)
    maps_data[0, 0, 0, 0] = weight
    maps_data[1, 1, 1, 1] = 5.0

    mask_data = np.ones(shape_3d_default, dtype=np.int8)

    _, maps_i_mask, maps_i_indices = _trim_maps(maps_data, mask_data)

    assert len(maps_i_indices) == 2
    assert maps_i_mask.sum() == 2


@pytest.mark.single_process
def test_img_to_signals_labels_parallel_extraction(fmri_img, labeled_regions):
    """Check results are the same with n_jobs > 1."""
    expected_labels_signals, expected_labels_labels, _ = img_to_signals_labels(
        imgs=fmri_img,
        labels_img=labeled_regions,
    )

    # Test with n_jobs > 1
    labels_signals, labels_labels, _ = img_to_signals_labels(
        imgs=fmri_img,
        labels_img=labeled_regions,
        n_jobs=2,
    )
    np.testing.assert_almost_equal(labels_signals, expected_labels_signals)
    assert np.allclose(labels_labels, expected_labels_labels)


def test_signals_to_img_non_finite_warnings():
    """Check that low-level functions emit warnings on non-finite inputs."""

    # Setup dummy label image with explicit int32 dtype to avoid nibabel int64 warnings/errors
    labels_data = np.zeros((3, 3, 3), dtype=np.int32)
    labels_data[0, 0, 0] = 1
    labels_img = Nifti1Image(labels_data, np.eye(4))

    signals = np.array([[np.nan]])

    # Test signals_to_img_labels emits UserWarning on non-finite values
    with pytest.warns(UserWarning, match="non-finite values"):
        signals_to_img_labels(signals, labels_img)

    # Setup dummy maps image with explicit float dtype
    maps_data = np.zeros((3, 3, 3, 1), dtype=np.float32)
    maps_data[0, 0, 0, 0] = 1.0
    maps_img = Nifti1Image(maps_data, np.eye(4))

    # Test signals_to_img_maps emits UserWarning on non-finite values
    with pytest.warns(UserWarning, match="non-finite values"):
        signals_to_img_maps(signals, maps_img)
