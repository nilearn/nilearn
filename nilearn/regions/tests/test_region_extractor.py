"""Test Region Extractor and its functions."""

import warnings
from copy import deepcopy

import numpy as np
import pytest
from nibabel import Nifti1Image
from scipy.ndimage import label

from nilearn._utils.data_gen import generate_labeled_regions, generate_maps
from nilearn.conftest import _affine_eye, _img_4d_zeros
from nilearn.exceptions import DimensionError
from nilearn.image import get_data, threshold_img
from nilearn.maskers.tests.conftest import nifti_masker_context
from nilearn.regions import (
    RegionExtractor,
    connected_label_regions,
    connected_regions,
)
from nilearn.regions.region_extractor import (
    _remove_small_regions,
    _threshold_maps_ratio,
)


@pytest.fixture
def negative_regions() -> bool:
    """Return whether maps should contain negative regions."""
    return False


@pytest.fixture
def dummy_map(shape_3d_default, n_regions) -> Nifti1Image:
    """Generate a small dummy map.

    Use for error testing
    """
    return generate_maps(shape=shape_3d_default, n_regions=n_regions)[0]


@pytest.fixture
def map_img_3d(rng, affine_eye, shape_3d_default) -> Nifti1Image:
    """Return a 3D image of small random noise."""
    map_img = np.zeros(shape_3d_default) + 0.1 * rng.standard_normal(
        size=shape_3d_default
    )
    return Nifti1Image(map_img, affine=affine_eye)


N_REGIONS = 3


@pytest.fixture
def maps(negative_regions, n_regions, shape_3d_large) -> Nifti1Image:
    """Return 4D maps image."""
    return generate_maps(
        shape=shape_3d_large,
        n_regions=n_regions,
        rand_gen=42,
        negative_regions=negative_regions,
    )[0]


@pytest.fixture
def maps_and_mask(
    n_regions, shape_3d_large
) -> tuple[Nifti1Image, Nifti1Image]:
    """Return 4D maps image and its mask."""
    return generate_maps(
        shape=shape_3d_large, n_regions=n_regions, rand_gen=42
    )


@pytest.mark.parametrize("invalid_threshold", ["80%", "auto", -1.0])
def test_invalid_thresholds_in_threshold_maps_ratio(
    dummy_map, invalid_threshold
):
    """Check error for invalid threshold values."""
    with pytest.raises(
        ValueError,
        match="threshold given as ratio to the number of voxels must "
        "be Real number and should be positive "
        "and between 0 and total number of maps "
        f"i.e. n_maps={dummy_map.shape[-1]}. "
        f"You provided {invalid_threshold}",
    ):
        _threshold_maps_ratio(maps_img=dummy_map, threshold=invalid_threshold)


def test_nans_threshold_maps_ratio(maps, affine_eye):
    """Smoke test _threshold_maps_ratio on maps with NaNs."""
    # modified in place, and the fixture is shared across threads
    data = get_data(maps).copy()
    data[:, :, 0] = np.nan

    maps_img = Nifti1Image(data, affine_eye)
    _threshold_maps_ratio(maps_img, threshold=0.8)


def test_threshold_maps_ratio(maps):
    """Check _threshold_maps_ratio with randomly generated maps."""
    # modified in place, and the fixture is shared across threads
    maps = deepcopy(maps)

    # test that there is no side effect
    get_data(maps)[:3] = 100
    maps_data = get_data(maps).copy()
    thr_maps = _threshold_maps_ratio(maps, threshold=1.0)
    np.testing.assert_array_equal(get_data(maps), maps_data)

    # make sure that n_regions (4th dimension) are kept same even
    # in thresholded image
    assert thr_maps.shape[-1] == maps.shape[-1]


def test_threshold_maps_ratio_3d(map_img_3d):
    """Check size is the same for 3D image before and after thresholding."""
    thr_maps_3d = _threshold_maps_ratio(map_img_3d, threshold=0.5)
    assert map_img_3d.shape == thr_maps_3d.shape


def test_connected_regions_non_finite_does_not_warn(maps, affine_eye):
    """Extract local regions without warning about non-finite values."""
    # modified in place, and the fixture is shared across threads
    data = get_data(maps).copy()
    data[0, 0, 0] = np.nan
    maps_img = Nifti1Image(data, affine_eye)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Non-finite values detected")
        regions_img, _ = connected_regions(
            maps_img, extract_type="local_regions"
        )

    assert regions_img.shape[-1] > 0


@pytest.mark.parametrize("invalid_extract_type", ["spam", 1])
def test_invalids_extract_types_in_connected_regions(
    dummy_map, invalid_extract_type
):
    """Check error for invalid extract_type."""
    with pytest.raises(ValueError, match="'extract_type' must be one of"):
        connected_regions(dummy_map, extract_type=invalid_extract_type)


@pytest.mark.parametrize(
    "extract_type", ["connected_components", "local_regions"]
)
def test_connected_regions_4d(maps, extract_type):
    """Check extracted regions are equal or more than already present."""
    connected_extraction_img, index = connected_regions(
        maps, min_region_size=10, extract_type=extract_type
    )
    assert connected_extraction_img.shape[-1] >= N_REGIONS
    assert index, np.ndarray


@pytest.mark.parametrize(
    "extract_type", ["connected_components", "local_regions"]
)
def test_connected_regions_3d(map_img_3d, extract_type):
    """For 3D images regions extracted should be more than equal to 1."""
    connected_extraction_3d_img, _ = connected_regions(
        maps_img=map_img_3d, min_region_size=10, extract_type=extract_type
    )
    assert connected_extraction_3d_img.shape[-1] >= 1


def test_connected_regions_different_results_with_different_mask_images(
    maps_and_mask,
):
    """Check mask_img restricts the extracted regions."""
    maps, mask_img = maps_and_mask
    # modified in place, and the fixture is shared across threads
    mask_img = deepcopy(mask_img)

    # Test input mask_img
    mask = get_data(mask_img)
    mask[1, 1, 1] = 0

    extraction_with_mask_img, _ = connected_regions(maps, mask_img=mask_img)

    assert extraction_with_mask_img.shape[-1] >= 1

    extraction_without_mask_img, _ = connected_regions(maps)

    assert np.all(get_data(extraction_with_mask_img)[mask == 0] == 0.0)
    assert not np.all(get_data(extraction_without_mask_img)[mask == 0] == 0.0)

    # mask_img with different shape
    mask = np.zeros(shape=(10, 11, 12), dtype="uint8")
    mask[1:-1, 1:-1, 1:-1] = 1
    affine = np.array(
        [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0, 2.0],
        ]
    )
    mask_img = Nifti1Image(mask, affine=affine)
    extraction_not_same_fov_mask, _ = connected_regions(
        maps, mask_img=mask_img
    )

    assert maps.shape[:3] == extraction_not_same_fov_mask.shape[:3]
    assert mask_img.shape != extraction_not_same_fov_mask.shape[:3]

    extraction_not_same_fov, _ = connected_regions(maps)

    assert np.sum(get_data(extraction_not_same_fov) == 0) > np.sum(
        get_data(extraction_not_same_fov_mask) == 0
    )


def test_connected_regions_no_regions(map_img_3d):
    """Test if nilearn.regions.region_extractor.connected_regions raises
    warning when no supra-threshold regions are found.

    See issue : https://github.com/nilearn/nilearn/issues/5906
    """
    pos_thresholded_img = threshold_img(
        map_img_3d,
        threshold="99.9%",
        copy=True,
        two_sided=False,
        copy_header=True,
    )
    with pytest.warns(UserWarning, match="No supra threshold regions"):
        pos_regions_img, pos_index = connected_regions(
            pos_thresholded_img, min_region_size=1000
        )

        assert pos_regions_img is None
        assert pos_index is None


def test_invalid_threshold_strategies(dummy_map):
    """Check error for invalid thresholding_strategy."""
    extract_strategy_check = RegionExtractor(
        dummy_map, thresholding_strategy="n_"
    )

    with pytest.raises(
        ValueError, match="'thresholding_strategy' must be one of"
    ):
        extract_strategy_check.fit()


@pytest.mark.parametrize("threshold", [None, "30%"])
def test_threshold_as_none_and_string_cases(dummy_map, threshold):
    """Check error for threshold as None or string."""
    to_check = RegionExtractor(dummy_map, threshold=threshold)

    with pytest.raises(
        ValueError, match=r"The given input to threshold is not valid."
    ):
        to_check.fit()


def test_fit_and_transform(maps_and_mask):
    """Check extracted regions are zero outside the mask."""
    maps, mask_img = maps_and_mask

    # Test maps are zero in the mask
    mask_data = get_data(mask_img)
    mask_data[1, 1, 1] = 0

    extractor_without_mask = RegionExtractor(maps)
    with nifti_masker_context(extractor_without_mask):
        extractor_without_mask.fit()

    extractor_with_mask = RegionExtractor(maps, mask_img=mask_img)
    with nifti_masker_context(extractor_with_mask):
        extractor_with_mask.fit()

    assert not np.all(
        get_data(extractor_without_mask.regions_img_)[mask_data == 0] == 0.0
    )
    assert np.all(
        get_data(extractor_with_mask.regions_img_)[mask_data == 0] == 0.0
    )


def test_strategy_ratio_n_voxels(maps):
    """Check the 'ratio_n_voxels' thresholding strategy."""
    extract_ratio = RegionExtractor(
        maps, threshold=0.2, thresholding_strategy="ratio_n_voxels"
    )
    with nifti_masker_context(extract_ratio):
        extract_ratio.fit()

    assert extract_ratio.regions_img_ != ""
    assert extract_ratio.regions_img_.shape[-1] >= N_REGIONS


@pytest.mark.parametrize("negative_regions", [True])
def test_two_sided(maps):
    """Check two_sided thresholding changes the extracted regions."""
    threshold = 0.4
    thresholding_strategy = "img_value"
    min_region_size = 5

    extract_ratio1 = RegionExtractor(
        maps,
        threshold=threshold,
        thresholding_strategy=thresholding_strategy,
        two_sided=False,
        min_region_size=min_region_size,
        extractor="connected_components",
    )
    with nifti_masker_context(extract_ratio1):
        extract_ratio1.fit()

    extract_ratio2 = RegionExtractor(
        maps,
        threshold=threshold,
        thresholding_strategy=thresholding_strategy,
        two_sided=True,
        min_region_size=min_region_size,
        extractor="connected_components",
    )

    with nifti_masker_context(extract_ratio2):
        extract_ratio2.fit()

    assert not np.array_equal(
        np.unique(extract_ratio1.regions_img_.get_fdata()),
        np.unique(extract_ratio2.regions_img_.get_fdata()),
    )


def test_strategy_percentile(maps_and_mask):
    """Check 'percentile' thresholding strategy and transform."""
    maps, mask_img = maps_and_mask

    extractor = RegionExtractor(
        maps,
        threshold=30,
        thresholding_strategy="percentile",
        mask_img=mask_img,
        two_sided=True,
    )
    with nifti_masker_context(extractor):
        extractor.fit()

    assert extractor.index_, np.ndarray
    assert extractor.regions_img_ != ""
    assert extractor.regions_img_.shape[-1] >= N_REGIONS

    n_regions_extracted = extractor.regions_img_.shape[-1]
    shape = (91, 109, 91, 7)
    expected_signal_shape = (7, n_regions_extracted)
    n_subjects = 3
    for _ in range(n_subjects):
        # smoke test NiftiMapsMasker transform inherited in Region Extractor
        signal = extractor.transform(_img_4d_zeros(shape=shape))

        assert expected_signal_shape == signal.shape


def test_high_resolution_image(affine_eye, n_regions, shape_3d_large):
    """Check region extraction on a high resolution image."""
    maps, _ = generate_maps(
        shape=shape_3d_large, n_regions=n_regions, affine=0.2 * affine_eye
    )

    extract_ratio = RegionExtractor(
        maps,
        thresholding_strategy="ratio_n_voxels",
        smoothing_fwhm=0.6,
        min_region_size=0.4,
    )

    with nifti_masker_context(extract_ratio):
        extract_ratio.fit()

    assert extract_ratio.regions_img_ != ""
    assert extract_ratio.regions_img_.shape[-1] >= n_regions


def test_zeros_affine_diagonal(n_regions):
    """Check region extraction with zeros on affine diagonal."""
    # affine modified in place: do not use the affine_eye fixture
    # as it would be shared across threads
    affine = _affine_eye()
    affine[[0, 1]] = affine[[1, 0]]  # permutes first and second lines
    maps, _ = generate_maps(
        shape=[40, 40, 40],
        n_regions=n_regions,
        affine=affine,
        rand_gen=42,
    )

    extract_ratio = RegionExtractor(
        maps, threshold=0.2, thresholding_strategy="ratio_n_voxels"
    )
    with nifti_masker_context(extract_ratio):
        extract_ratio.fit()

    assert extract_ratio.regions_img_ != ""
    assert extract_ratio.regions_img_.shape[-1] >= n_regions


def test_error_messages_connected_label_regions(img_labels):
    """Check errors for invalid min_size and connect_diag."""
    with pytest.raises(
        ValueError, match=r"Expected 'min_size' to be specified as integer."
    ):
        connected_label_regions(labels_img=img_labels, min_size="a")
    with pytest.raises(
        ValueError, match=r"'connect_diag' must be specified as True or False."
    ):
        connected_label_regions(labels_img=img_labels, connect_diag=None)


def test_remove_small_regions(affine_eye):
    """Check _remove_small_regions removes small regions."""
    data = np.array(
        [
            [[0.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]],
        ]
    )
    # To remove small regions, data should be labeled
    label_map, _ = label(data)
    sum_label_data = np.sum(label_map)

    min_size = 10
    # data can be act as mask_data to identify regions in label_map because
    # features in label_map are built upon non-zeros in data
    removed_data = _remove_small_regions(label_map, affine_eye, min_size)
    sum_removed_data = np.sum(removed_data)

    assert sum_removed_data < sum_label_data


def test_connected_label_regions(img_labels):
    """Check connected_label_regions with and without min_size."""
    labels_data = get_data(img_labels)
    n_labels_without_region_extraction = len(np.unique(labels_data))

    # extract region without specifying min_size
    extracted_regions_on_labels_img = connected_label_regions(img_labels)
    extracted_regions_labels_data = get_data(extracted_regions_on_labels_img)
    n_labels_without_min = len(np.unique(extracted_regions_labels_data))

    assert n_labels_without_region_extraction < n_labels_without_min

    # with specifying min_size
    extracted_regions_with_min = connected_label_regions(
        img_labels, min_size=100
    )
    extracted_regions_with_min_data = get_data(extracted_regions_with_min)
    n_labels_with_min = len(np.unique(extracted_regions_with_min_data))

    assert n_labels_without_min > n_labels_with_min


def test_connected_label_regions_connect_diag_false(img_labels):
    """Check connected_label_regions with connect_diag=False."""
    labels_data = get_data(img_labels)
    n_labels_without_region_extraction = len(np.unique(labels_data))

    ext_reg_without_connect_diag = connected_label_regions(
        img_labels, connect_diag=False
    )

    data_wo_connect_diag = get_data(ext_reg_without_connect_diag)
    n_labels_wo_connect_diag = len(np.unique(data_wo_connect_diag))
    assert n_labels_wo_connect_diag > n_labels_without_region_extraction


def test_connected_label_regions_return_empty_for_large_min_size(img_labels):
    """If min_size is large and if all the regions are removed \
    then empty image will be returned.
    """
    extract_reg_min_size_large = connected_label_regions(
        img_labels, min_size=500
    )

    assert np.unique(get_data(extract_reg_min_size_large)) == 0


def test_connected_label_regions_check_labels(img_labels):
    """Test the names of the brain regions given in labels."""
    # Test labels for 9 regions in n_regions
    labels = [f"region_{x}" for x in "abcdefghi"]

    # If labels are provided, first return will contain extracted labels image
    # and second return will contain list of new names generated based on same
    # name with assigned on both hemispheres for example.
    _, new_labels = connected_label_regions(
        img_labels, min_size=100, labels=labels
    )
    # The length of new_labels returned can differ depending upon min_size. If
    # min_size given is more small regions can be removed therefore newly
    # generated labels can be less than original size of labels. Or if min_size
    # is less then newly generated labels can be more.

    # We test here whether labels returned are empty or not.
    assert new_labels != ""
    assert len(new_labels) <= len(labels)


@pytest.mark.parametrize(
    "label_values",
    [
        [1, 2, 3, 4],  # contiguous, as the other fixtures use
        [17, 34, 51, 68],  # sparse, as real atlases are
    ],
)
def test_connected_label_regions_names_follow_label_order(
    affine_eye, label_values
):
    """Check names are assigned in the order of the unique labels.

    The docstring asks callers to order names to match the unique labels, and
    np.unique returns them sorted, so iteration must stay sorted too.
    """
    data = np.zeros((12, 12, 12), dtype=np.int32)
    for i, label_value in enumerate(label_values):
        data[i, 0, 0] = label_value
    labels_img = Nifti1Image(data, affine_eye)

    names = [f"n{label_value}" for label_value in sorted(label_values)]

    extracted, new_names = connected_label_regions(labels_img, labels=names)

    extracted_data = get_data(extracted)
    for new_label, name in enumerate(new_names, start=1):
        position = np.argwhere(extracted_data == new_label)[0]
        original_label = data[tuple(position)]

        assert name == f"n{original_label}"


def test_connected_label_regions_check_labels_as_numpy_array(img_labels):
    """Test the names of the brain regions given in labels."""
    # labels given in numpy array
    # Test labels for 9 regions in n_regions
    labels = [f"region_{x}" for x in "abcdefghi"]
    labels = np.asarray(labels)
    _, new_labels2 = connected_label_regions(img_labels, labels=labels)

    assert new_labels2 != ""
    # By default min_size is less, so newly generated labels can be more.
    assert len(new_labels2) >= len(labels)

    # If number of labels provided are wrong (which means less than number of
    # unique labels in img_labels), then we raise an error

    # Test whether error raises
    unique_labels = set(np.unique(np.asarray(get_data(img_labels))))
    unique_labels.remove(0)

    # labels given are less than n_regions=9
    provided_labels = [f"region_{x}" for x in "acfghi"]

    assert len(provided_labels) < len(unique_labels)

    with pytest.raises(ValueError):
        connected_label_regions(img_labels, labels=provided_labels)


def test_connected_label_regions_unknown_labels(
    img_labels, affine_eye, shape_3d_default
):
    """If unknown/negative integers are provided as labels in img_labels, \
    we raise an error and test the same whether error is raised.

    Introduce data type of float

    See issue: https://github.com/nilearn/nilearn/issues/2580
    """
    labels_data = get_data(img_labels)

    labels_data = np.zeros(shape_3d_default, dtype=np.float32)
    h0, h1, h2 = (x // 2 for x in shape_3d_default)
    labels_data[:h0, :h1, :h2] = 1
    labels_data[:h0, :h1, h2:] = 2
    labels_data[:h0, h1:, :h2] = 3
    labels_data[:h0, h1:, h2:] = -4
    labels_data[h0:, :h1, :h2] = 5
    labels_data[h0:, :h1, h2:] = 6
    labels_data[h0:, h1:, :h2] = np.nan
    labels_data[h0:, h1:, h2:] = np.inf

    neg_labels_img = Nifti1Image(labels_data, affine_eye)

    with pytest.raises(ValueError):
        connected_label_regions(labels_img=neg_labels_img)

    # If labels_img provided is 4D Nifti image, then test whether error is
    # raised or not. Since this function accepts only 3D image.
    labels_4d_data = np.zeros((*shape_3d_default, 2))
    labels_data[h0:, h1:, :h2] = 0
    labels_data[h0:, h1:, h2:] = 0
    labels_4d_data[..., 0] = labels_data
    labels_4d_data[..., 1] = labels_data
    labels_img_4d = Nifti1Image(labels_4d_data, affine_eye)

    with pytest.raises(DimensionError):
        connected_label_regions(labels_img=labels_img_4d)


def test_connected_label_regions_check_labels_string_without_list(
    img_labels, affine_eye, shape_3d_default
):
    """If labels (or names to regions) given is a string without a list \
    we expect it to be split to regions extracted and returned as list.
    """
    labels_in_str = "region_a"
    labels_img_in_str = generate_labeled_regions(
        shape=shape_3d_default, affine=affine_eye, n_regions=1
    )
    _, new_labels = connected_label_regions(
        labels_img_in_str, labels=labels_in_str
    )

    assert isinstance(new_labels, list)

    # If user has provided combination of labels, then function passes without
    # breaking and new labels are returned based upon given labels and should
    # be equal or more based on regions extracted
    combined_labels = [
        "region_a",
        "1",
        "region_b",
        "2",
        "region_c",
        "3",
        "region_d",
        "4",
        "region_e",
    ]
    _, new_labels = connected_label_regions(img_labels, labels=combined_labels)

    assert len(new_labels) >= len(combined_labels)
