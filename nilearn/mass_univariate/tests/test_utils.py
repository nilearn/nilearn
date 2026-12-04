"""Test for nilearn.mass_univariate._utils."""

import math
import re

import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal
from scipy.ndimage import generate_binary_structure

from nilearn.conftest import _rng
from nilearn.datasets import load_fsaverage_data
from nilearn.image import math_img
from nilearn.mass_univariate import _utils
from nilearn.mass_univariate.tests._testing import (
    get_tvalue_with_alternative_library,
)
from nilearn.surface.surface import at_least_2d


@pytest.fixture
def null() -> list[int]:
    """Return a dummy null distribution that can be reused across tests."""
    return [-10, -9, -9, -3, -2, -1, -1, 0, 1, 1, 1, 2, 3, 3, 4, 4, 7, 8, 8, 9]


@pytest.mark.parametrize(
    "two_sided_test, dh, true_max_tfce",
    [
        (
            False,
            "auto",
            5050,
        ),  # One-sided where positive cluster has highest TFCE
        (
            True,
            "auto",
            5555,
        ),  # Two-sided where negative cluster has highest TFCE
        (False, 1, 550),  # One-sided with preset dh
    ],
)
def test_calculate_tfce(two_sided_test, dh, true_max_tfce):
    """Test calculate_tfce."""
    arr4d = np.zeros((10, 10, 10, 1))
    bin_struct = generate_binary_structure(3, 1)

    # 10-voxel positive cluster, high intensity
    arr4d[:2, :2, :2, 0] = 10
    arr4d[0, 2, 0, 0] = 10
    arr4d[2, 0, 0, 0] = 10

    # 10-voxel negative cluster, higher intensity
    arr4d[3:5, 3:5, 3:5, 0] = -11
    arr4d[3, 5, 3, 0] = -11
    arr4d[5, 3, 3, 0] = -11

    test_tfce_arr4d = _utils.calculate_tfce(
        arr4d,
        bin_struct=bin_struct,
        E=1,
        H=1,
        dh=dh,
        two_sided_test=two_sided_test,
    )

    assert test_tfce_arr4d.shape == arr4d.shape
    assert np.max(np.abs(test_tfce_arr4d)) == true_max_tfce


@pytest.mark.parametrize(
    "test_values, expected_p_value", [(9, 0.95), (-9, 0.15), (0, 0.4)]
)
def test_null_to_p_float_1_tailed_lower_tailed(
    null, test_values, expected_p_value
):
    """Test null_to_p with single float input lower-tailed ."""
    assert math.isclose(
        _utils.null_to_p(test_values, null, alternative="smaller"),
        expected_p_value,
    )


@pytest.mark.parametrize(
    "test_values, expected_p_value", [(9, 0.05), (-9, 0.95), (0, 0.65)]
)
def test_null_to_p_float_1_tailed_upper_tailed(
    test_values, expected_p_value, null
):
    """Test null_to_p with single float input upper-tailed."""
    assert math.isclose(
        _utils.null_to_p(test_values, null, alternative="larger"),
        expected_p_value,
    )


@pytest.mark.parametrize(
    "test_values, expected_p_value",
    [
        (0, 0.95),
        (9, 0.2),
        (10, 0.05),
        (
            20,
            0.05,
        ),  # Still 0.05 because minimum valid p-value is 1 / len(null)
    ],
)
def test_null_to_p_float_2_tailed(test_values, expected_p_value, null):
    """Test null_to_p with single float input two-sided."""
    result = _utils.null_to_p(test_values, null, alternative="two-sided")
    assert result == _utils.null_to_p(
        test_values * -1, null, alternative="two-sided"
    )
    assert math.isclose(result, expected_p_value)


def test_null_to_p_float_error(null):
    """Check invalid alternative parameter."""
    with pytest.raises(ValueError, match="'alternative' must be one"):
        _utils.null_to_p(9, null, alternative="raise")


@pytest.mark.parametrize(
    "alternative, expected_p_value",
    [("two-sided", 1 / 10000), ("smaller", 1 - 1 / 10000)],
)
def test_null_to_p_float_with_extreme_values(
    alternative, expected_p_value, rng
):
    """Test that 1/n(null) is preserved with extreme values."""
    null = rng.normal(size=10000)

    result = _utils.null_to_p(20, null, alternative=alternative)
    assert math.isclose(
        result,
        expected_p_value,
    )


def test_null_to_p_array(rng):
    """Test null_to_p with 1d array input."""
    N = 10000
    nulldist = rng.normal(size=N)
    t = np.sort(rng.normal(size=N))
    p = np.sort(_utils.null_to_p(t, nulldist))

    assert p.shape == (N,)
    assert (p < 1).all()
    assert (p > 0).all()

    # Resulting distribution should be roughly uniform
    assert np.abs(p.mean() - 0.5) < 0.02
    assert np.abs(p.var() - 1 / 12) < 0.02


@pytest.fixture
def _arr4d() -> np.ndarray:
    _arr4d = np.zeros((10, 10, 10, 1))
    _arr4d[:2, :2, :2, 0] = 5  # 8-voxel cluster, high intensity
    _arr4d[7:, 7:, 7:, 0] = 1  # 27-voxel cluster, low intensity
    _arr4d[6, 6, 6, 0] = 1  # corner touching second cluster
    _arr4d[6, 6, 8, 0] = 1  # edge touching second cluster
    _arr4d[3:5, 3:5, 3:5, 0] = -10  # negative cluster, very high intensity
    _arr4d[5:6, 3:5, 3:5, 0] = 1  # cluster touching negative one
    return _arr4d


@pytest.mark.parametrize(
    "bin_struct, two_sided_test, true_size, true_mass",
    [
        (
            generate_binary_structure(3, 1),
            False,
            27,
            39.992,
        ),  # One-sided test: largest cluster doesn't have highest mass
        (
            generate_binary_structure(3, 1),
            True,
            27,
            79.992,
        ),  # Two-sided test where negative cluster has higher mass
        (
            generate_binary_structure(3, 2),
            True,
            28,
            79.992,
        ),  # Two-sided test with edge connectivity
        # should include edge-connected single voxel cluster
        (
            generate_binary_structure(3, 3),
            True,
            29,
            79.992,
        ),  # Two-sided test with corner connectivity
        # should include corner-connected single voxel cluster
    ],
)
def test_calculate_cluster_measures(
    _arr4d, bin_struct, two_sided_test, true_size, true_mass
):
    """Test calculate_cluster_measures.

    true_mass : (8 vox * 5 intensity) - (8 vox * 0.001 thresh)
    """
    test_size, test_mass = _utils.calculate_cluster_measures(
        _arr4d,
        threshold=0.001,
        bin_struct=bin_struct,
        two_sided_test=two_sided_test,
    )

    assert test_size[0] == true_size
    assert test_mass[0] == true_mass


@pytest.mark.parametrize(
    "hemi, two_sided_test, expected_max_size, expected_max_mass",
    [
        ("left", True, 4, 20.6),
        ("right", True, 3, 14.6),
        ("left", False, 3, 15.6),
        ("right", False, 2, 9.4),
    ],
)
def test_calculate_cluster_measures_on_surface_image(
    surf_img_1d, hemi, two_sided_test, expected_max_size, expected_max_mass
):
    """Check proper mass and size are returned on dummy real data."""
    surf_img_1d.data.parts["left"] = np.asarray([5.1, 5.2, 5.3, -5])
    surf_img_1d.data.parts["right"] = np.asarray([0, 4, 0, 5.4, -5.2])
    stat_img = at_least_2d(surf_img_1d)

    bin_struct = stat_img.mesh.parts[hemi]
    arr4d = stat_img.data.parts[hemi]

    test_size, test_mass = _utils.calculate_cluster_measures(
        arr4d,
        threshold=0.001,
        bin_struct=bin_struct,
        two_sided_test=two_sided_test,
    )

    assert test_size[0] == expected_max_size
    assert_array_almost_equal(test_mass[0], expected_max_mass, decimal=2)


@pytest.mark.parametrize(
    "hemi, expected_max_size, expected_max_mass",
    [
        ("left", 25, 0.69),
        ("right", 29, 1.02),
    ],
)
def test_calculate_cluster_measures_on_real_surface_image(
    hemi, expected_max_size, expected_max_mass
):
    """Check proper mass and size are returned on real real data.

    Check that the max size / mass of image X with two_sided_test=True
    corresponds to the max size / mass with with two_sided_test=False
    for either X of -X.
    """
    stat_img = at_least_2d(
        load_fsaverage_data(mesh_type="inflated", data_type="curvature")
    )

    threshold = 0.3

    max_size, max_mass = _utils.calculate_cluster_measures(
        stat_img.data.parts[hemi],
        threshold=threshold,
        bin_struct=stat_img.mesh.parts[hemi],
        two_sided_test=True,
    )

    assert_array_almost_equal(max_mass[0], expected_max_mass, decimal=2)
    assert max_size[0] == expected_max_size

    test_size_pos, test_mass_pos = _utils.calculate_cluster_measures(
        stat_img.data.parts[hemi],
        threshold=threshold,
        bin_struct=stat_img.mesh.parts[hemi],
        two_sided_test=False,
    )

    neg_stat_img = math_img("img * -1", img=stat_img)

    test_size_neg, test_mass_neg = _utils.calculate_cluster_measures(
        neg_stat_img.data.parts[hemi],
        threshold=threshold,
        bin_struct=stat_img.mesh.parts[hemi],
        two_sided_test=False,
    )

    assert max_size[0] in test_size_neg or max_size[0] in test_size_pos
    assert max_mass[0] in test_mass_neg or max_size[0] in test_mass_pos


def test_calculate_cluster_measures_on_empty_array():
    """Check that empty array have 0 mass and size."""
    test_size, test_mass = _utils.calculate_cluster_measures(
        np.zeros((10, 10, 10, 1)),
        threshold=0.001,
        bin_struct=generate_binary_structure(3, 1),
        two_sided_test=True,
    )

    true_size = 0
    true_mass = 0
    assert test_size[0] == true_size
    assert test_mass[0] == true_mass


@pytest.mark.parametrize("hemi", ["left", "right"])
@pytest.mark.parametrize("two_sided_test", [True, False])
def test_calculate_cluster_measures_on_empty_surface_image(
    surf_img_2d, hemi, two_sided_test
):
    """Check that empty array have 0 mass and size."""
    bin_struct = surf_img_2d(2).mesh.parts[hemi]
    arr4d = surf_img_2d(2).data.parts[hemi]
    arr4d = np.zeros(arr4d.shape)

    test_size, test_mass = _utils.calculate_cluster_measures(
        arr4d,
        threshold=0.1,
        bin_struct=bin_struct,
        two_sided_test=two_sided_test,
    )

    true_size = 0
    true_mass = 0
    assert test_size[0] == true_size
    assert test_mass[0] == true_mass


@pytest.mark.parametrize("shape", [(2, 3, 4), (1, 2, 3, 4)])
def test_normalize_matrix_on_axis_invalid_shape(shape):
    """Higher-dimensional arrays should produce the intended shape error."""
    message = (
        "This function only accepts 2D arrays. "
        f"An array of shape {shape!r} was passed."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        _utils.normalize_matrix_on_axis(np.ones(shape))


def test_t_score_with_covars_and_normalized_design_nocovar(rng):
    """Test t-scores computation without covariates."""
    # Normalized data
    n_samples = 50

    # generate data
    var1 = np.ones((n_samples, 1)) / np.sqrt(n_samples)
    var2 = rng.standard_normal((n_samples, 1))
    var2 = var2 / np.sqrt(np.sum(var2**2, 0))  # normalize

    # compute t-scores with nilearn routine
    t_val_own = _utils.t_score_with_covars_and_normalized_design(var1, var2)

    # compute t-scores with linalg or statsmodels
    t_val_alt = get_tvalue_with_alternative_library(var1, var2)
    assert_array_almost_equal(t_val_own, t_val_alt)


def test_t_score_with_covars_and_normalized_design_withcovar(rng):
    """Test t-scores computation with covariates."""
    # Normalized data
    n_samples = 50

    # generate data
    var1 = np.ones((n_samples, 1)) / np.sqrt(n_samples)  # normalized
    var2 = rng.standard_normal((n_samples, 1))
    var2 = var2 / np.sqrt(np.sum(var2**2, 0))  # normalize
    covars = np.eye(n_samples, 3)  # covars is orthogonal
    covars[3] = -1  # covars is orthogonal to var1
    covars = _utils.orthonormalize_matrix(covars)

    # nilearn t-score
    own_score = _utils.t_score_with_covars_and_normalized_design(
        var1,
        var2,
        covars,
    )

    # compute t-scores with linalg or statmodels
    ref_score = get_tvalue_with_alternative_library(var1, var2, covars)
    assert_array_almost_equal(own_score, ref_score)


@pytest.mark.parametrize("two_sided_test", [True, False])
@pytest.mark.parametrize(
    "dh",
    [
        1 / 49,
        0.1,
        0.9,
        "auto",
    ],
)
@pytest.mark.parametrize(
    "arr3d",
    [
        np.ones((10, 11), dtype="float"),
        _rng().random((10, 11), dtype="float"),
        _rng().normal(size=(10, 11)),
    ],
)
def test_return_score_threshs(arr3d, two_sided_test, dh):
    """Check that the range of thresholds to test.

    Also test for robustness to nan values.
    """
    arr3d[0, 0] = np.nan

    if dh == 0.9:
        with pytest.warns(UserWarning, match="Not enough steps for TFCE"):
            score_threshs = _utils._return_score_threshs(
                arr3d, dh=dh, two_sided_test=two_sided_test
            )
    else:
        score_threshs = _utils._return_score_threshs(
            arr3d, dh=dh, two_sided_test=two_sided_test
        )

    max_score = (
        np.nanmax(np.abs(arr3d)) if two_sided_test else np.nanmax(arr3d)
    )
    assert (score_threshs <= max_score).all()

    assert len(score_threshs) >= 10


def test_warning_n_steps_return_score_threshs():
    """Check that warning is thrown when less than 10 steps for TFCE."""
    arr3d = np.ones((10, 11), dtype="float")

    with pytest.warns(UserWarning, match="Setting it to 10"):
        score_threshs = _utils._return_score_threshs(
            arr3d, dh=0.9, two_sided_test=False
        )
        assert len(score_threshs) == 10

    with pytest.warns(UserWarning, match="Setting it to 1000"):
        score_threshs = _utils._return_score_threshs(
            arr3d, dh=0.0001, two_sided_test=False
        )
        assert len(score_threshs) == 1000
