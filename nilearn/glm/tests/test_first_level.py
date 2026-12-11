"""Test related to first level model."""

import itertools
import string
import unittest.mock
import warnings
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from nibabel import Nifti1Image, load
from numpy.testing import (
    assert_almost_equal,
    assert_array_almost_equal,
    assert_array_equal,
    assert_array_less,
)
from sklearn.cluster import KMeans

from nilearn._base import PACKAGE_DIRECTORY
from nilearn._utils.data_gen import (
    basic_paradigm,
    generate_fake_fmri_data_and_design,
    write_fake_fmri_data_and_design,
)
from nilearn._utils.helpers import is_matplotlib_installed
from nilearn.exceptions import MeshDimensionError
from nilearn.glm.contrasts import compute_fixed_effects
from nilearn.glm.first_level import FirstLevelModel, mean_scaling, run_glm
from nilearn.glm.first_level.design_matrix import (
    check_design_matrix,
    make_first_level_design_matrix,
)
from nilearn.glm.first_level.first_level import (
    _check_length_match,
    _check_run_tables,
    _check_trial_type,
    _list_valid_subjects,
    _yule_walker,
)
from nilearn.glm.regression import ARModel, OLSModel
from nilearn.glm.thresholding import DEFAULT_Z_THRESHOLD
from nilearn.image import get_data, iter_img, new_img_like
from nilearn.maskers import (
    NiftiLabelsMasker,
    NiftiMasker,
    NiftiSpheresMasker,
    SurfaceLabelsMasker,
    SurfaceMasker,
)
from nilearn.maskers._mixin import _MultiMixin
from nilearn.masking import intersect_masks
from nilearn.surface import SurfaceImage
from nilearn.surface.utils import assert_polymesh_equal


def _check_flm_post_fit(flm, img):
    if isinstance(img, SurfaceImage):
        assert isinstance(flm.mask_img_, SurfaceImage)
        assert isinstance(flm.masker_, SurfaceMasker)
    else:
        assert isinstance(flm.mask_img_, Nifti1Image)
        assert isinstance(flm.masker_, NiftiMasker)

    # multi maskers are used to compute an implicit mask
    # but should not be one of the fitted attribute
    assert not isinstance(flm.masker_, _MultiMixin)


@pytest.fixture
def fitted_model():
    """Return a fitted FirstLevelModel on fake data."""
    shapes, rk = [(10, 10, 10, 20)], 1
    _mask, fmri_imgs, design_matrices = generate_fake_fmri_data_and_design(
        shapes, rk
    )
    model = FirstLevelModel(minimize_memory=False)
    model.fit(fmri_imgs, design_matrices=design_matrices)
    return model


def test_glm_fit_unfitted_masker(shape_4d_default):
    """Raise error when using unfitted NiftiMasker as mask_img."""
    rk = 3
    mask, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes=[shape_4d_default], rk=rk
    )

    masker = NiftiMasker(mask)
    with pytest.raises(
        ValueError, match="NiftiMasker instance is not fitted yet"
    ):
        FirstLevelModel(mask_img=masker).fit(
            fmri_data[0], design_matrices=design_matrices[0]
        )


def test_glm_override_masker_param(shape_4d_default):
    """Check masker parameters overridden by the FirstLevelModel parameters.

    Give a fitted NiftiMasker with a None mask_img_ attribute
    and check that the masker parameters are overridden by the
    FirstLevelModel parameters.
    """
    rk = 3
    mask, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes=[shape_4d_default], rk=rk
    )
    masker = NiftiMasker(mask)
    masker.fit()
    masker.mask_img_ = None
    with pytest.warns(
        UserWarning,
        match=(
            "Overriding provided-default estimator parameters "
            "with provided masker parameters"
        ),
    ):
        FirstLevelModel(mask_img=masker).fit(
            fmri_data[0], design_matrices=design_matrices[0]
        )


def test_glm_mask_img_false_forwards_masker_params(shape_4d_default):
    """Check FLM parameters are passed to the masker when mask_img=False."""
    _, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes=[shape_4d_default]
    )
    flm = FirstLevelModel(mask_img=False, smoothing_fwhm=4).fit(
        fmri_data[0], design_matrices=design_matrices[0]
    )

    assert flm.mask_img is False
    assert flm.masker_.smoothing_fwhm == 4
    _check_flm_post_fit(flm, fmri_data[0])


def test_glm_fit_valid_mask_img(shape_4d_default):
    """Run fit on FLM with different valid masks."""
    rk = 3
    mask, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes=[shape_4d_default], rk=rk
    )

    # Give a fitted NiftiMasker
    masker = NiftiMasker(mask)
    masker.fit()
    flm = FirstLevelModel(mask_img=masker).fit(
        fmri_data[0], design_matrices=design_matrices[0]
    )
    assert flm.masker_ == masker
    _check_flm_post_fit(flm, fmri_data[0])

    flm = FirstLevelModel(mask_img=None).fit(
        fmri_data[0], design_matrices=design_matrices[0]
    )
    _check_flm_post_fit(flm, fmri_data[0])

    flm = FirstLevelModel(mask_img=mask).fit(
        fmri_data[0], design_matrices=design_matrices[0]
    )
    _check_flm_post_fit(flm, fmri_data[0])

    z1 = flm.compute_contrast(np.eye(rk)[:1])
    assert isinstance(z1, Nifti1Image)


def test_explicit_fixed_effects(shape_3d_default):
    """Test the fixed effects performed manually/explicitly."""
    shapes, rk = [(*shape_3d_default, 4), (*shape_3d_default, 5)], 3
    mask, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes, rk=rk
    )
    contrast = np.eye(rk)[1]

    # run 1
    multi_run_model = FirstLevelModel(mask_img=mask).fit(
        fmri_data[0], design_matrices=design_matrices[:1]
    )
    dic1 = multi_run_model.compute_contrast(contrast, output_type="all")

    # run 2
    multi_run_model.fit(fmri_data[1], design_matrices=design_matrices[1:])
    dic2 = multi_run_model.compute_contrast(contrast, output_type="all")

    # fixed effects model
    multi_run_model.fit(fmri_data, design_matrices=design_matrices)
    fixed_fx_dic = multi_run_model.compute_contrast(
        contrast, output_type="all"
    )

    contrasts = [dic1["effect_size"], dic2["effect_size"]]
    variance = [dic1["effect_variance"], dic2["effect_variance"]]

    fixed_fx_contrast, fixed_fx_variance, fixed_fx_stat, _ = (
        compute_fixed_effects(contrasts, variance, mask)
    )

    assert_almost_equal(
        get_data(fixed_fx_contrast), get_data(fixed_fx_dic["effect_size"])
    )
    assert_almost_equal(
        get_data(fixed_fx_variance), get_data(fixed_fx_dic["effect_variance"])
    )
    assert_almost_equal(
        get_data(fixed_fx_stat), get_data(fixed_fx_dic["stat"])
    )

    # ensure that using unbalanced effects size and variance images
    # raises an error
    with pytest.raises(
        ValueError,
        match=(
            r"The number of contrast images .* differs "
            r"from the number of variance images"
        ),
    ):
        compute_fixed_effects(contrasts * 2, variance, mask)

    # ensure that not providing the right number of dofs
    with pytest.raises(
        ValueError, match=r"degrees of freedom .* differs .* contrast images"
    ):
        compute_fixed_effects(contrasts, variance, mask, dofs=[100])


def test_explicit_fixed_effects_without_mask(shape_3d_default):
    """Test the fixed effects performed manually/explicitly with no mask."""
    shapes, rk = [(*shape_3d_default, 4), (*shape_3d_default, 5)], 3
    _, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes, rk=rk
    )
    contrast = np.eye(rk)[1]

    # run 1
    multi_run_model = FirstLevelModel().fit(
        fmri_data[0], design_matrices=design_matrices[:1]
    )
    dic1 = multi_run_model.compute_contrast(contrast, output_type="all")

    # run 2
    multi_run_model.fit(fmri_data[1], design_matrices=design_matrices[1:])
    dic2 = multi_run_model.compute_contrast(contrast, output_type="all")

    # fixed effects model
    multi_run_model.fit(fmri_data, design_matrices=design_matrices)
    fixed_fx_dic = multi_run_model.compute_contrast(
        contrast, output_type="all"
    )

    contrasts = [dic1["effect_size"], dic2["effect_size"]]
    variance = [dic1["effect_variance"], dic2["effect_variance"]]

    # test without mask variable
    fixed_fx_contrast, fixed_fx_variance, fixed_fx_stat, _ = (
        compute_fixed_effects(contrasts, variance)
    )
    assert_almost_equal(
        get_data(fixed_fx_contrast), get_data(fixed_fx_dic["effect_size"])
    )
    assert_almost_equal(
        get_data(fixed_fx_variance), get_data(fixed_fx_dic["effect_variance"])
    )
    assert_almost_equal(
        get_data(fixed_fx_stat), get_data(fixed_fx_dic["stat"])
    )


def test_high_level_glm_with_data(shape_3d_default):
    """High level test of GLM."""
    shapes, rk = [(*shape_3d_default, 5)], 3
    _, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes, rk=rk
    )

    multi_run_model = FirstLevelModel(mask_img=None).fit(
        fmri_data, design_matrices=design_matrices
    )
    n_voxels = get_data(multi_run_model.mask_img_).sum()
    z_image = multi_run_model.compute_contrast(np.eye(rk)[1])

    assert np.sum(get_data(z_image) != 0) == n_voxels
    assert get_data(z_image).std() < 3.0


def test_glm_target_shape_affine(shape_3d_default, affine_eye):
    """Check that target shape and affine are applied."""
    shapes, rk = [(*shape_3d_default, 5)], 3
    _, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes, rk=rk
    )

    model_1 = FirstLevelModel(mask_img=None).fit(
        fmri_data, design_matrices=design_matrices
    )

    assert model_1.mask_img_.shape == shape_3d_default

    z_image = model_1.compute_contrast(np.eye(rk)[1])

    assert z_image.shape == shape_3d_default

    model_2 = FirstLevelModel(
        mask_img=None, target_shape=(10, 11, 12), target_affine=affine_eye
    ).fit(fmri_data, design_matrices=design_matrices)
    assert model_2.mask_img_.shape != shape_3d_default
    assert model_2.mask_img_.shape == (10, 11, 12)

    z_image = model_2.compute_contrast(np.eye(rk)[1])

    assert z_image.shape != shape_3d_default
    assert z_image.shape == (10, 11, 12)


def test_high_level_glm_with_data_with_mask(shape_3d_default):
    """Test GLM can be run with mask."""
    shapes, rk = [(*shape_3d_default, 5)], 3
    mask, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes, rk=rk
    )

    multi_run_model = FirstLevelModel(mask_img=mask).fit(
        fmri_data, design_matrices=design_matrices
    )

    z_image = multi_run_model.compute_contrast(
        np.eye(rk)[:2], output_type="z_score"
    )
    p_value = multi_run_model.compute_contrast(
        np.eye(rk)[:2], output_type="p_value"
    )
    stat_image = multi_run_model.compute_contrast(
        np.eye(rk)[:2], output_type="stat"
    )
    effect_image = multi_run_model.compute_contrast(
        np.eye(rk)[:2], output_type="effect_size"
    )
    variance_image = multi_run_model.compute_contrast(
        np.eye(rk)[:2], output_type="effect_variance"
    )

    assert_array_equal(get_data(z_image) == 0.0, get_data(mask) == 0.0)
    assert (get_data(variance_image)[get_data(mask) > 0] > 0.001).all()

    all_images = multi_run_model.compute_contrast(
        np.eye(rk)[:2], output_type="all"
    )

    assert_array_equal(get_data(all_images["z_score"]), get_data(z_image))
    assert_array_equal(get_data(all_images["p_value"]), get_data(p_value))
    assert_array_equal(get_data(all_images["stat"]), get_data(stat_image))
    assert_array_equal(
        get_data(all_images["effect_size"]), get_data(effect_image)
    )
    assert_array_equal(
        get_data(all_images["effect_variance"]), get_data(variance_image)
    )


def test_fmri_inputs_type_data_smoke(tmp_path, shape_4d_default):
    """Test processing of FMRI inputs with path, str or nifti for data."""
    mask_file, fmri_files, design_files = write_fake_fmri_data_and_design(
        shapes=[shape_4d_default], file_path=tmp_path
    )
    FirstLevelModel(mask_img=mask_file).fit(
        fmri_files[0], design_matrices=design_files[0]
    )
    FirstLevelModel(mask_img=mask_file).fit(
        [Path(fmri_files[0])], design_matrices=design_files[0]
    )
    FirstLevelModel(mask_img=mask_file).fit(
        load(fmri_files[0]), design_matrices=design_files[0]
    )


def test_fmri_inputs_type_design_matrices_smoke(tmp_path, shape_4d_default):
    """Test processing of FMRI inputs with path, str for design matrix."""
    mask_file, fmri_files, design_files = write_fake_fmri_data_and_design(
        shapes=[shape_4d_default], file_path=tmp_path
    )
    FirstLevelModel(mask_img=mask_file).fit(
        fmri_files[0], design_matrices=design_files[0]
    )
    FirstLevelModel(mask_img=mask_file).fit(
        fmri_files[0], design_matrices=[pd.read_csv(design_files[0], sep="\t")]
    )
    FirstLevelModel(mask_img=mask_file).fit(
        fmri_files[0], design_matrices=[Path(design_files[0])]
    )


def test_high_level_glm_with_paths(tmp_path, shape_3d_default):
    """Test GLM can be run with files."""
    shapes, rk = [(*shape_3d_default, 5)], 3
    mask_file, fmri_files, design_files = write_fake_fmri_data_and_design(
        shapes, rk, file_path=tmp_path
    )
    multi_run_model = FirstLevelModel(mask_img=None).fit(
        fmri_files, design_matrices=design_files
    )
    z_image = multi_run_model.compute_contrast(np.eye(rk)[1])

    assert_array_equal(z_image.affine, load(mask_file).affine)
    assert get_data(z_image).std() < 3.0


def test_high_level_glm_null_contrasts(shape_3d_default):
    """Test contrast computation is resilient to 0 values."""
    shapes, rk = [(*shape_3d_default, 5), (*shape_3d_default, 6)], 3
    _, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes, rk
    )

    multi_run_model = FirstLevelModel(mask_img=None).fit(
        fmri_data, design_matrices=design_matrices
    )
    single_run_model = FirstLevelModel(mask_img=None).fit(
        fmri_data[0], design_matrices=design_matrices[0]
    )
    z1 = multi_run_model.compute_contrast(
        [np.eye(rk)[:1], np.zeros((1, rk))], output_type="stat"
    )
    z2 = single_run_model.compute_contrast(np.eye(rk)[:1], output_type="stat")

    np.testing.assert_almost_equal(get_data(z1), get_data(z2))


def test_high_level_glm_different_design_matrices():
    """Test can estimate a contrast when design matrices are different."""
    shapes, rk = ((7, 8, 7, 15), (7, 8, 7, 19)), 3
    mask, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes, rk
    )

    # add a column to the second design matrix
    design_matrices[1]["new"] = np.ones((19, 1))

    # Fit a glm with two runs and design matrices
    multi_run_model = FirstLevelModel(mask_img=mask).fit(
        fmri_data, design_matrices=design_matrices
    )
    z_joint = multi_run_model.compute_contrast(
        [np.eye(rk)[:1], np.eye(rk + 1)[:1]], output_type="effect_size"
    )
    assert z_joint.shape == (7, 8, 7)

    # compare the estimated effects to seprarately-fitted models
    model1 = FirstLevelModel(mask_img=mask).fit(
        fmri_data[0], design_matrices=design_matrices[0]
    )
    z1 = model1.compute_contrast(np.eye(rk)[:1], output_type="effect_size")
    model2 = FirstLevelModel(mask_img=mask).fit(
        fmri_data[1], design_matrices=design_matrices[1]
    )
    z2 = model2.compute_contrast(np.eye(rk + 1)[:1], output_type="effect_size")

    assert_almost_equal(get_data(z1) + get_data(z2), 2 * get_data(z_joint))


def test_high_level_glm_different_design_matrices_formulas():
    """Test can estimate a contrast when design matrices are different."""
    shapes, rk = ((7, 8, 7, 15), (7, 8, 7, 19)), 3
    mask, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes, rk
    )

    # make column names identical
    design_matrices[1].columns = design_matrices[0].columns
    # add a column to the second design matrix
    design_matrices[1]["new"] = np.ones((19, 1))

    # Fit a glm with two runs and design matrices
    multi_run_model = FirstLevelModel(mask_img=mask).fit(
        fmri_data, design_matrices=design_matrices
    )

    # Compute contrast with formulas
    cols_formula = tuple(design_matrices[0].columns[:2])
    formula = f"{cols_formula[0]}-{cols_formula[1]}"

    with pytest.warns(
        RuntimeWarning, match="The same contrast will be used for all"
    ):
        multi_run_model.compute_contrast(formula, output_type="effect_size")


def test_compute_contrast_num_contrasts(shape_4d_default):
    """Check error when computing contrast with invalid contrast matrix."""
    shapes, rk = [shape_4d_default, shape_4d_default, shape_4d_default], 3
    mask, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes, rk
    )

    # Fit a glm with 3 runs and design matrices
    multi_run_model = FirstLevelModel(mask_img=mask).fit(
        fmri_data, design_matrices=design_matrices
    )

    # raise when n_contrast != n_runs | 1
    with pytest.raises(
        ValueError, match=r"2 contrasts given, while there are 3 runs."
    ):
        multi_run_model.compute_contrast([np.eye(rk)[1]] * 2)

    multi_run_model.compute_contrast([np.eye(rk)[1]] * 3)

    with pytest.warns(
        RuntimeWarning, match="The same contrast will be used for all"
    ):
        multi_run_model.compute_contrast([np.eye(rk)[1]])


def test_run_glm_ols(rng):
    """Test run_glm with Ordinary Least Squares case."""
    n, p, q = 33, 80, 10
    X, Y = rng.standard_normal(size=(p, q)), rng.standard_normal(size=(p, n))

    labels, results = run_glm(Y, X, "ols")

    assert_array_equal(labels, np.zeros(n))
    assert list(results.keys()) == [0.0]
    assert results[0.0].theta.shape == (q, n)
    assert_almost_equal(results[0.0].theta.mean(), 0, 1)
    assert_almost_equal(results[0.0].theta.var(), 1.0 / p, 1)
    assert isinstance(results[labels[0]].model, OLSModel)


def test_run_glm_ar1(rng):
    """Test run_glm with AR(1) noise model."""
    n, p, q = 33, 80, 10
    X, Y = rng.standard_normal(size=(p, q)), rng.standard_normal(size=(p, n))

    labels, results = run_glm(Y, X, "ar1")

    assert len(labels) == n
    assert len(results.keys()) > 1
    tmp = sum(val.theta.shape[1] for val in results.values())
    assert tmp == n
    assert results[labels[0]].model.order == 1
    assert isinstance(results[labels[0]].model, ARModel)


def test_run_glm_ar3(rng):
    """Test run_glm with AR(3) noise model."""
    n, p, q = 33, 80, 10
    X, Y = rng.standard_normal(size=(p, q)), rng.standard_normal(size=(p, n))

    labels_ar3, results_ar3 = run_glm(Y, X, "ar3", bins=10)

    assert len(labels_ar3) == n
    assert len(results_ar3.keys()) > 1
    tmp = sum(val.theta.shape[1] for val in results_ar3.values())
    assert tmp == n
    assert isinstance(results_ar3[labels_ar3[0]].model, ARModel)
    assert results_ar3[labels_ar3[0]].model.order == 3
    assert len(results_ar3[labels_ar3[0]].model.rho) == 3


def test_run_glm_errors(rng):
    """Check correct errors are thrown for nonsense noise model requests."""
    n, p, q = 33, 80, 10
    X, Y = rng.standard_normal(size=(p, q)), rng.standard_normal(size=(p, n))

    with pytest.raises(ValueError, match="AR order must be positive"):
        run_glm(Y, X, "ar0")
    match = (
        "AR order must be a positive integer specified as arN, "
        "where N is an integer."
    )
    with pytest.raises(ValueError, match=match):
        run_glm(Y, X, "arfoo")
    with pytest.raises(ValueError, match=match):
        run_glm(Y, X, "arr3")
    with pytest.raises(ValueError, match=match):
        run_glm(Y, X, "ar1.2")
    with pytest.raises(ValueError, match=match):
        run_glm(Y, X, "ar")
    with pytest.raises(ValueError, match="Acceptable noise models are "):
        run_glm(Y, X, "3ar")


@pytest.mark.parametrize(
    "ar_vals", [[-0.2], [-0.2, -0.5], [-0.2, -0.5, -0.7, -0.3]]
)
def test_glm_ar_estimates(rng, ar_vals):
    """Test that Yule-Walker AR fits are correct."""
    n, p, q = 1, 500, 2
    X_orig = rng.standard_normal((p, q))
    Y_orig = rng.standard_normal((p, n))

    ar_order = len(ar_vals)
    ar_arg = f"ar{ar_order}"

    X = X_orig.copy()
    Y = Y_orig.copy()

    for idx, lag in itertools.product(range(1, len(Y)), range(ar_order)):
        Y[idx] += ar_vals[lag] * Y[idx - 1 - lag]

    # Test using run_glm
    labels, results = run_glm(Y, X, ar_arg, bins=100)

    assert len(labels) == n

    for lab in results:
        ar_estimate = lab.split("_")
        for lag in range(ar_order):
            assert_almost_equal(
                float(ar_estimate[lag]), ar_vals[lag], decimal=1
            )

    # Test using _yule_walker
    yw = _yule_walker(Y.T, ar_order)
    assert_almost_equal(yw[0], ar_vals, decimal=1)


def test_glm_ar_estimates_errors(rng):
    """Test Yule-Walker errors."""
    n, p = (1, 500)
    Y_orig = rng.standard_normal((p, n))

    with pytest.raises(TypeError, match="AR order must be an integer"):
        _yule_walker(Y_orig, 1.2)
    with pytest.raises(ValueError, match="AR order must be positive"):
        _yule_walker(Y_orig, 0)
    with pytest.raises(ValueError, match="AR order must be positive"):
        _yule_walker(Y_orig, -2)
    with pytest.raises(TypeError, match="at least 1 dim"):
        _yule_walker(np.array(0.0), 2)


@pytest.mark.parametrize("random_state", [3, np.random.RandomState(42)])
def test_glm_random_state(rng, random_state):
    """Test that the random state is passed to the run_glm."""
    n, p, q = 33, 80, 10
    X, Y = rng.standard_normal(size=(p, q)), rng.standard_normal(size=(p, n))

    with unittest.mock.patch.object(
        KMeans,
        "__init__",
        autospec=True,
        side_effect=KMeans.__init__,
    ) as spy_kmeans:
        run_glm(Y, X, "ar3", random_state=random_state)
        spy_kmeans.assert_called_once_with(
            unittest.mock.ANY,
            n_clusters=unittest.mock.ANY,
            n_init=unittest.mock.ANY,
            random_state=random_state,
        )


def test_scaling(rng):
    """Test the scaling function."""
    shape = (400, 10)
    u = rng.standard_normal(size=shape)
    mean = 100 * rng.uniform(size=shape[1]) + 1
    Y = u + mean
    Y_, mean_ = mean_scaling(Y)
    assert_almost_equal(Y_.mean(0), 0, 5)
    assert_almost_equal(mean_, mean, 0)
    assert Y.std() > 1


def test_fmri_inputs_shape(shape_4d_default):
    """Test different types of fit inputs.

    - func_img as list of single nifti, des as a single dataframe
    - func_img as single nifti, des as a list of single dataframe
    - both as lists of single nifti and single dataframe
    - both as lists of 2 nifti and 2 dataframe
    """
    mask, func_img, design_matrices = generate_fake_fmri_data_and_design(
        shapes=[shape_4d_default]
    )
    func_img = func_img[0]
    design_matrices = design_matrices[0]

    FirstLevelModel(mask_img=mask).fit(
        [func_img], design_matrices=design_matrices
    )

    FirstLevelModel(mask_img=mask).fit(
        func_img, design_matrices=[design_matrices]
    )

    FirstLevelModel(mask_img=mask).fit(
        [func_img], design_matrices=[design_matrices]
    )

    FirstLevelModel(mask_img=mask).fit(
        [func_img, func_img],
        design_matrices=[design_matrices, design_matrices],
    )


def test_fmri_inputs_design_matrices_csv(tmp_path, shape_4d_default):
    """Test design_matrices can be passed as csv."""
    mask_file, fmri_files, design_files = write_fake_fmri_data_and_design(
        shapes=[shape_4d_default], file_path=tmp_path
    )
    fmri_files = fmri_files[0]
    design_files = Path(design_files[0])
    pd.read_csv(design_files, sep="\t").to_csv(
        design_files.with_suffix(".csv"), index=False
    )
    FirstLevelModel(mask_img=mask_file).fit(
        [fmri_files], design_matrices=design_files
    )


def test_fmri_inputs_events_type(tmp_path):
    """Check events can be dataframe or pathlike to CSV / TSV."""
    n_timepoints = 30
    shapes = ((3, 4, 5, n_timepoints),)
    mask_file, fmri_files, _ = write_fake_fmri_data_and_design(
        shapes, file_path=tmp_path
    )

    events = basic_paradigm()
    FirstLevelModel(mask_img=mask_file, t_r=2.0).fit(
        fmri_files[0], events=events
    )

    events_file = tmp_path / "tmp.tsv"
    events.to_csv(events_file, index=False, sep="\t")
    FirstLevelModel(mask_img=mask_file, t_r=2.0).fit(
        fmri_files[0], events=events_file
    )


def test_fmri_inputs_with_confounds(tmp_path):
    """Test with confounds and, events."""
    n_timepoints = 30
    shapes = ((3, 4, 5, n_timepoints),)
    mask, fmri_data, _ = generate_fake_fmri_data_and_design(shapes)

    conf = pd.DataFrame([0] * n_timepoints, columns=["conf"])

    events = basic_paradigm()

    fmri_data = fmri_data[0]

    # Provide t_r, confounds, and events but no design matrix
    flm = FirstLevelModel(mask_img=mask, t_r=2.0).fit(
        fmri_data,
        confounds=conf,
        events=events,
    )
    assert "conf" in flm.design_matrices_[0]

    # confounds as files are OK
    conf.to_csv(tmp_path / "confounds.csv")
    flm = FirstLevelModel(mask_img=mask, t_r=2.0).fit(
        fmri_data,
        confounds=str(tmp_path / "confounds.csv"),
        events=events,
    )
    assert "conf" in flm.design_matrices_[0]

    flm = FirstLevelModel(mask_img=mask, t_r=2.0).fit(
        fmri_data,
        confounds=tmp_path / "confounds.csv",
        events=events,
    )
    assert "conf" in flm.design_matrices_[0]

    # list are OK
    FirstLevelModel(mask_img=mask, t_r=2.0).fit(
        fmri_data,
        confounds=[conf],
        events=events,
    )

    # test with confounds as numpy array
    flm = FirstLevelModel(mask_img=mask, t_r=2.0).fit(
        fmri_data,
        confounds=conf.to_numpy(),
        events=events,
    )
    assert "confound_0" in flm.design_matrices_[0]

    flm = FirstLevelModel(mask_img=mask, t_r=2.0).fit(
        fmri_data,
        confounds=[conf.to_numpy()],
        events=events,
    )
    assert "confound_0" in flm.design_matrices_[0]


def test_fmri_inputs_with_confounds_with_nan():
    """Test with confounds and, events."""
    confound_file = (
        PACKAGE_DIRECTORY
        / "interfaces"
        / "fmriprep"
        / "data"
        / "test_desc-confounds_regressors.tsv"
    )
    confounds = pd.read_csv(confound_file, sep="\t")
    confounds = confounds["framewise_displacement"]
    assert_array_equal(confounds.to_numpy()[0], np.nan)

    n_timepoints = len(confounds)
    shapes = ((3, 4, 5, n_timepoints),)
    mask, fmri_data, _ = generate_fake_fmri_data_and_design(shapes)

    events = basic_paradigm()

    fmri_data = fmri_data[0]

    with pytest.raises(
        ValueError, match="Extra regressors contain NaN values"
    ):
        FirstLevelModel(mask_img=mask, t_r=2.0).fit(
            fmri_data,
            confounds=confound_file,
            events=events,
        )


def test_fmri_inputs_confounds_ignored_with_design_matrix():
    """Test with confounds with design matrix.

    Confounds ignored if design matrix is passed
    """
    n_timepoints = 10
    shapes = ((3, 4, 5, n_timepoints),)
    mask, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes
    )

    conf = pd.DataFrame([0] * n_timepoints, columns=["conf"])

    fmri_data = fmri_data[0]

    design_matrices = design_matrices[0]
    n_col_in_design_matrices = len(design_matrices.columns)

    flm = FirstLevelModel(mask_img=mask).fit(
        fmri_data, confounds=conf, design_matrices=design_matrices
    )

    assert len(flm.design_matrices_[0].columns) == n_col_in_design_matrices


def test_fmri_inputs_errors(shape_4d_default):
    """Check raise errors when incompatible inputs are passed."""
    _, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes=[shape_4d_default]
    )

    fmri_data = fmri_data[0]
    design_matrices = design_matrices[0]

    # test mismatch number of image and events file
    match = r"len\(run_imgs\) .* does not match len\(events\) .*"
    with pytest.raises(ValueError, match=match):
        FirstLevelModel(mask_img=None, t_r=2.0).fit(
            [fmri_data, fmri_data], design_matrices
        )
    with pytest.raises(ValueError, match=match):
        FirstLevelModel(mask_img=None, t_r=2.0).fit(
            fmri_data, [design_matrices, design_matrices]
        )

    # At least paradigms or design have to be given
    with pytest.raises(
        ValueError,
        match="events or design matrices must be provided",
    ):
        FirstLevelModel(mask_img=None).fit(fmri_data)

    # If paradigms are given
    # then both t_r and slice time ref are required
    match = (
        "t_r not given to FirstLevelModel object to compute design from events"
    )
    with pytest.raises(ValueError, match=match):
        FirstLevelModel(mask_img=None).fit(fmri_data, design_matrices)
    with pytest.raises(ValueError, match=match):
        FirstLevelModel(mask_img=None, slice_time_ref=0.0).fit(
            fmri_data, design_matrices
        )
    with pytest.raises(
        ValueError,
        match=r"The provided events data has no onset column.",
    ):
        FirstLevelModel(mask_img=None, t_r=1.0).fit(fmri_data, design_matrices)


@pytest.mark.parametrize(
    "to_ignore",
    [{"slice_time_ref": 0.5}, {"t_r": 2}, {"hrf_model": "fir"}],
)
def test_parameter_attributes_ignored_with_design_matrix(
    shape_4d_default, to_ignore
):
    """Warn some parameters/attributes are ignored when using design matrix.

    Test that the warning is thrown if events are passed with design matrix.
    Also test with some of the non default value for some attributes
    """
    _, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes=[shape_4d_default]
    )

    fmri_data = fmri_data[0]
    design_matrices = design_matrices[0]

    with warnings.catch_warnings(record=True) as warning_list:
        FirstLevelModel().fit([fmri_data], design_matrices=[design_matrices])
    assert not warning_list, [str(x) for x in warning_list]

    with pytest.warns(UserWarning, match="If design matrices are supplied"):
        FirstLevelModel().fit(
            [fmri_data],
            design_matrices=[design_matrices],
            events=basic_paradigm(),
        )

    with pytest.warns(UserWarning, match="If design matrices are supplied"):
        FirstLevelModel(**to_ignore).fit(
            [fmri_data], design_matrices=[design_matrices]
        )


def test_fmri_inputs_errors_confounds(shape_4d_default):
    """Raise errors when incompatible inputs and confounds are passed."""
    mask, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes=[shape_4d_default]
    )

    conf = pd.DataFrame([0, 0])

    events = basic_paradigm()

    fmri_data = fmri_data[0]
    design_matrices = design_matrices[0]

    # confounds cannot be passed with design matrix
    with pytest.warns(UserWarning, match="If design matrices are supplied"):
        FirstLevelModel(mask_img=mask).fit(
            [fmri_data], design_matrices=[design_matrices], confounds=conf
        )

    # check that an error is raised if there is a
    # mismatch in the dimensions of the inputs
    with pytest.raises(ValueError, match="Rows in confounds does not match"):
        FirstLevelModel(mask_img=mask, t_r=2.0).fit(
            fmri_data, confounds=conf, events=events
        )

    # confounds rows do not match n_scans
    with pytest.raises(
        ValueError,
        match=(
            r"Rows in confounds does not match n_scans in run_img at index 0."
        ),
    ):
        FirstLevelModel(mask_img=None, t_r=2.0).fit(
            fmri_data, design_matrices, conf
        )


def test_first_level_design_creation(shape_4d_default):
    """Check that design matrices equals one built 'manually'."""
    # use enough scans for the number of regressors
    # to have residual degrees of freedom
    shape = (*shape_4d_default[:3], 20)
    mask, fmri_data, _ = generate_fake_fmri_data_and_design(shapes=[shape])

    t_r = 10
    slice_time_ref = 0.0
    drift_model = "polynomial"
    drift_order = 3

    model = FirstLevelModel(
        t_r=t_r,
        slice_time_ref=slice_time_ref,
        mask_img=mask,
        drift_model=drift_model,
        drift_order=drift_order,
    )
    events = basic_paradigm()
    model = model.fit(fmri_data[0], events)

    frame1, X1, names1 = check_design_matrix(model.design_matrices_[0])

    # check design computation is identical
    n_scans = get_data(fmri_data[0]).shape[3]
    start_time = slice_time_ref * t_r
    end_time = (n_scans - 1 + slice_time_ref) * t_r
    frame_times = np.linspace(start_time, end_time, n_scans)
    design = make_first_level_design_matrix(
        frame_times, events, drift_model=drift_model, drift_order=drift_order
    )

    frame2, X2, names2 = check_design_matrix(design)

    assert_array_equal(frame1, frame2)
    assert_array_equal(X1, X2)
    assert_array_equal(names1, names2)


@pytest.mark.ai_generated
def test_first_level_glm_computation(shape_4d_default):
    """Smoke test of FirstLevelModel.fit()."""
    # use enough scans for the number of regressors
    # to have residual degrees of freedom
    shape = (*shape_4d_default[:3], 20)
    mask, fmri_data, _ = generate_fake_fmri_data_and_design(shapes=[shape])
    # basic test based on basic_paradigm and glover hrf
    model = FirstLevelModel(
        t_r=10,
        slice_time_ref=0.0,
        mask_img=mask,
        drift_model="polynomial",
        drift_order=3,
    )
    events = basic_paradigm()
    model.fit(fmri_data[0], events)


def test_first_level_glm_computation_with_memory_caching(shape_4d_default):
    """Smoke test of FirstLevelModel.fit() with memory caching."""
    mask, fmri_data, _ = generate_fake_fmri_data_and_design(
        shapes=[shape_4d_default]
    )
    # initialize FirstLevelModel with memory option enabled
    model = FirstLevelModel(
        t_r=10.0,
        slice_time_ref=0.0,
        mask_img=mask,
        drift_model="polynomial",
        drift_order=3,
        memory="nilearn_cache",
        memory_level=1,
        minimize_memory=False,
    )
    events = basic_paradigm()
    model.fit(fmri_data[0], events)


def test_first_level_contrast_computation():
    """Check contrast_computation."""
    shapes = ((7, 8, 9, 10),)
    mask, fmri_data, _ = generate_fake_fmri_data_and_design(shapes)

    # Ordinary Least Squares case
    model = FirstLevelModel(
        t_r=10.0,
        slice_time_ref=0.0,
        mask_img=mask,
        drift_model="polynomial",
        drift_order=3,
    )
    c1, c2, cnull = np.eye(7)[0], np.eye(7)[1], np.zeros(7)

    # fit model
    # basic test based on basic_paradigm and glover hrf
    events = basic_paradigm()
    model = model.fit([fmri_data[0], fmri_data[0]], [events, events])

    # smoke test for different contrasts in fixed effects
    model.compute_contrast([c1, c2])

    # smoke test for same contrast in fixed effects
    model.compute_contrast([c2, c2])

    # smoke test for contrast that will be repeated
    for kwargs in [
        {},
        {"stat_type": "F"},
        {"stat_type": "t", "output_type": "z_score"},
        {"stat_type": "t", "output_type": "stat"},
        {"stat_type": "t", "output_type": "p_value"},
        {"output_type": "effect_size"},
        {"output_type": "effect_variance"},
    ]:
        model.compute_contrast(c2, **kwargs)

    # formula should work (passing variable name directly)
    for cn in ["c0", "c1", "c2"]:
        model.compute_contrast(cn)

    # smoke test for one null contrast in group
    model.compute_contrast([c2, cnull])


def test_first_level_contrast_computation_errors(shape_4d_default):
    """Test errors of FirstLevelModel.compute_contrast() ."""
    # use enough scans for the number of regressors
    # to have residual degrees of freedom
    shape = (*shape_4d_default[:3], 20)
    mask, fmri_data, _ = generate_fake_fmri_data_and_design(shapes=[shape])

    # Ordinary Least Squares case
    model = FirstLevelModel(
        t_r=10.0,
        slice_time_ref=0.0,
        mask_img=mask,
        drift_model="polynomial",
        drift_order=3,
    )
    c1, cnull = np.eye(7)[0], np.zeros(7)

    # asking for contrast before model fit gives error
    with pytest.raises(ValueError, match="not fitted yet"):
        model.compute_contrast(c1)

    # fit model
    # basic test based on basic_paradigm and glover hrf
    events = basic_paradigm()
    model = model.fit([fmri_data[0], fmri_data[0]], [events, events])

    # Check that an error is raised for invalid contrast_def
    with pytest.raises(
        ValueError, match="contrast_def must be an array or str or list"
    ):
        model.compute_contrast(37)

    # only passing null contrasts should give back a value error
    with pytest.raises(
        ValueError, match=r"All contrasts provided were null contrasts."
    ):
        model.compute_contrast(cnull)
    with pytest.raises(
        ValueError, match=r"All contrasts provided were null contrasts."
    ):
        model.compute_contrast([cnull, cnull])

    # passing wrong parameters
    match = ".* contrasts given, while there are .* runs."
    with pytest.raises(ValueError, match=match):
        model.compute_contrast([c1, c1, c1])
    with pytest.raises(ValueError, match=match):
        model.compute_contrast([])

    match = "'output_type' must be one of "
    with pytest.raises(ValueError, match=match):
        model.compute_contrast(c1, "", "")
    with pytest.raises(ValueError, match=match):
        model.compute_contrast(c1, "", [])

    with pytest.raises(
        ValueError,
        match="t contrasts cannot be empty",
    ):
        model.compute_contrast([c1, []])


def test_first_level_with_scaling(affine_eye):
    """Check running GLM with no scaling."""
    shapes, rk = [(3, 1, 1, 2)], 1
    fmri_data = [Nifti1Image(np.zeros((1, 1, 1, 2)) + 6, affine_eye)]
    design_matrices = [
        pd.DataFrame(
            np.ones((shapes[0][-1], rk)),
            columns=list(string.ascii_lowercase)[:rk],
        )
    ]
    fmri_glm = FirstLevelModel(
        noise_model="ols",
        signal_scaling=0,
        minimize_memory=True,
        mask_img=False,
    )

    # fit should not modify attribute set by init
    # as per sklearn convention
    assert fmri_glm.signal_scaling == 0
    assert not fmri_glm.standardize

    glm_parameters = fmri_glm.get_params()
    test_glm = FirstLevelModel(**glm_parameters)
    fmri_glm = fmri_glm.fit(fmri_data, design_matrices=design_matrices)
    test_glm = test_glm.fit(fmri_data, design_matrices=design_matrices)

    assert fmri_glm.mask_img is False
    assert glm_parameters["signal_scaling"] == 0


def test_first_level_with_no_signal_scaling(affine_eye):
    """Test to ensure that the FirstLevelModel works correctly \
       with a signal_scaling==False.

    In particular, that derived theta are correct for a
    constant design matrix with a single valued fmri image
    """
    shapes, rk = [(3, 1, 1, 2)], 1
    design_matrices = [
        pd.DataFrame(
            np.ones((shapes[0][-1], rk)),
            columns=list(string.ascii_lowercase)[:rk],
        )
    ]
    fmri_data = [Nifti1Image(np.zeros((1, 1, 1, 2)) + 6, affine_eye)]

    # Check error with invalid signal_scaling values
    with pytest.raises(ValueError, match="'signal_scaling' must be one of"):
        flm = FirstLevelModel(noise_model="ols", signal_scaling="foo")
        flm.fit(fmri_data, design_matrices=design_matrices)

    flm = FirstLevelModel(
        noise_model="ols", signal_scaling=False, mask_img=False
    )

    flm.fit(fmri_data, design_matrices=design_matrices)

    # trivial test of signal_scaling value
    assert flm.signal_scaling is False
    # assert that our design matrix has one constant
    assert flm.design_matrices_[0].equals(
        pd.DataFrame([1.0, 1.0], columns=["a"])
    )
    # assert that we only have one theta as there is only on voxel in our image
    assert flm.results_[0][0].theta.shape == (1, 1)
    # assert that the theta is equal to the one voxel value
    assert_almost_equal(flm.results_[0][0].theta[0, 0], 6.0, 2)

    # fit should not modify attribute set by init
    # as per sklearn convention
    assert flm.mask_img is False


@pytest.mark.ai_generated
def test_first_level_residuals(shape_4d_default):
    """Check of residuals properties."""
    mask, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes=[shape_4d_default]
    )

    for design_matrix in design_matrices:
        design_matrix[design_matrix.columns[0]] = 1

    model = FirstLevelModel(
        mask_img=mask, minimize_memory=False, noise_model="ols"
    )

    model.fit(fmri_data, design_matrices=design_matrices)

    residuals = model.residuals_[0]
    mean_residuals = model.masker_.transform(residuals).mean(0)

    assert_array_almost_equal(mean_residuals, 0)


@pytest.mark.ai_generated
@pytest.mark.parametrize("noise_model", ["ols", "ar1"])
def test_first_level_residuals_minimize_memory(shape_4d_default, noise_model):
    """Check residuals are the same whether data is stored or passed.

    With minimize_memory=False, data is stored during fit
    and residuals can be computed without passing the data.
    With minimize_memory=True, data must be passed.
    """
    mask, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes=[shape_4d_default]
    )

    model_full = FirstLevelModel(
        mask_img=mask, minimize_memory=False, noise_model=noise_model
    ).fit(fmri_data, design_matrices=design_matrices)
    model_min = FirstLevelModel(
        mask_img=mask, minimize_memory=True, noise_model=noise_model
    ).fit(fmri_data, design_matrices=design_matrices)

    expected = get_data(model_full.residuals_[0])

    assert_array_almost_equal(get_data(model_full.residuals()[0]), expected)
    assert_array_almost_equal(
        get_data(model_full.residuals(fmri_data)[0]), expected
    )
    assert_array_almost_equal(
        get_data(model_min.residuals(fmri_data)[0]), expected
    )


@pytest.mark.ai_generated
def test_first_level_residuals_minimize_memory_sample_mask(shape_4d_default):
    """Check sample masks are applied to data passed to compute residuals."""
    shape = (*shape_4d_default[:3], 20)
    mask, fmri_data, design_matrix = generate_fake_fmri_data_and_design(
        [shape]
    )
    sample_mask = np.arange(shape[3])[3:]

    model_full = FirstLevelModel(
        t_r=2.0, mask_img=mask, minimize_memory=False
    ).fit(fmri_data, design_matrices=design_matrix, sample_masks=sample_mask)
    model_min = FirstLevelModel(
        t_r=2.0, mask_img=mask, minimize_memory=True
    ).fit(fmri_data, design_matrices=design_matrix, sample_masks=sample_mask)

    residuals = model_min.residuals(fmri_data)[0]

    assert residuals.shape[-1] == shape[3] - 3
    assert_array_almost_equal(
        get_data(residuals), get_data(model_full.residuals_[0])
    )


@pytest.mark.ai_generated
def test_first_level_residuals_errors(shape_4d_default):
    """Check errors when accessing voxelwise attributes."""
    mask, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes=[shape_4d_default]
    )

    for design_matrix in design_matrices:
        design_matrix[design_matrix.columns[0]] = 1

    # With minimize_memory set to True
    # voxelwise attributes cannot be accessed
    # and data must be passed to compute residuals.
    model = FirstLevelModel(
        mask_img=mask, minimize_memory=True, noise_model="ols"
    )
    model.fit(fmri_data, design_matrices=design_matrices)

    for attribute in ["residuals_", "predicted_", "r_square_"]:
        with pytest.raises(
            AttributeError, match="To access voxelwise attributes"
        ):
            getattr(model, attribute)

    with pytest.raises(ValueError, match="must be passed as 'Y'"):
        model.residuals()
    with pytest.raises(ValueError, match="'Y' must contain one image per run"):
        model.residuals([fmri_data[0], fmri_data[0]])

    # Check that trying to access residuals without fitting
    # raises an error
    model = FirstLevelModel(
        mask_img=mask, minimize_memory=False, noise_model="ols"
    )

    model.fit(fmri_data, design_matrices=design_matrices)

    with pytest.raises(ValueError, match="'attribute' must be one of"):
        model._get_element_wise_model_attribute("foo", True)


@pytest.mark.ai_generated
@pytest.mark.parametrize(
    "shapes",
    [
        [(10, 10, 10, 25)],
        [(10, 10, 10, 25), (10, 10, 10, 100)],
    ],
)
def test_get_element_wise_attributes_should_return_as_many_as_design_matrices(
    shapes,
):
    """Check outputs _get_element_wise_model_attribute same shape as input."""
    mask, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes
    )

    for design_matrix in design_matrices:
        design_matrix[design_matrix.columns[0]] = 1

    model = FirstLevelModel(
        mask_img=mask, minimize_memory=False, noise_model="ols"
    )
    model.fit(fmri_data, design_matrices=design_matrices)

    assert len(
        model._get_element_wise_model_attribute("residuals", True)
    ) == len(shapes)


@pytest.mark.ai_generated
def test_first_level_predictions_r_square(shape_4d_default):
    """Check r_square gives sensible values."""
    mask, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes=[shape_4d_default]
    )

    for design_matrix in design_matrices:
        design_matrix[design_matrix.columns[0]] = 1

    model = FirstLevelModel(
        mask_img=mask,
        signal_scaling=False,
        minimize_memory=False,
        noise_model="ols",
    )
    model.fit(fmri_data, design_matrices=design_matrices)

    pred = model.predicted_[0]
    data = fmri_data[0]
    r_square_3d = model.r_square_[0]

    y_predicted = model.masker_.transform(pred)
    y_measured = model.masker_.transform(data)

    assert_almost_equal(np.mean(y_predicted - y_measured), 0)

    r_square_2d = model.masker_.transform(r_square_3d)
    assert_array_less(0.0, r_square_2d)


@pytest.mark.parametrize(
    "hrf_model",
    [
        "spm",
        "spm + derivative",
        "glover",
        lambda t_r, ov: np.ones(int(t_r * ov)),
    ],
)
@pytest.mark.parametrize("spaces", [False, True])
def test_first_level_hrf_model(hrf_model, spaces, shape_4d_default):
    """Ensure that FirstLevelModel runs without raising errors \
       for different values of hrf_model.

    In particular, one checks that it runs
    without raising errors when given a custom response function.
    When :meth:`~nilearn.glm.first_level.FirstLevelModel.compute_contrast`
    is used errors should be raised when event (ie condition) names are not
    valid identifiers.
    """
    # use enough scans for the number of regressors
    # to have residual degrees of freedom
    shape = (*shape_4d_default[:3], 30)
    mask, fmri_data, _ = generate_fake_fmri_data_and_design(shapes=[shape])

    events = basic_paradigm(condition_names_have_spaces=spaces)

    model = FirstLevelModel(t_r=2.0, mask_img=mask, hrf_model=hrf_model)

    model.fit(fmri_data, events)

    columns = model.design_matrices_[0].columns
    exp = f"{columns[0]}-{columns[1]}"
    try:
        model.compute_contrast(exp)
    except Exception:
        with pytest.raises(ValueError, match="invalid python identifiers"):
            model.compute_contrast(exp)


@pytest.mark.ai_generated
def test_glm_sample_mask(shape_4d_default):
    """Ensure the sample mask is performing correctly in GLM."""
    # use enough scans for the number of regressors
    # to have residual degrees of freedom
    shape = (*shape_4d_default[:3], 20)
    mask, fmri_data, design_matrix = generate_fake_fmri_data_and_design(
        [shape]
    )
    model = FirstLevelModel(t_r=2.0, mask_img=mask, minimize_memory=False)
    # censor the first three volumes
    sample_mask = np.arange(shape[3])[3:]
    model.fit(
        fmri_data, design_matrices=design_matrix, sample_masks=sample_mask
    )

    assert model.design_matrices_[0].shape[0] == shape[3] - 3
    assert model.predicted_[0].shape[-1] == shape[3] - 3


def test_check_trial_type_warning(tmp_path):
    """Check that warning is thrown when an events file has no trial_type."""
    events = pd.DataFrame({"onset": [0, 1, 2], "duration": [1, 1, 1]})
    event_file = tmp_path / "events.tsv"
    events.to_csv(event_file, sep="\t", index=False)
    with pytest.warns(UserWarning, match="No column named 'trial_type' found"):
        _check_trial_type([event_file])


def test_list_valid_subjects_with_toplevel_files(tmp_path):
    """Test that only subject directories are returned, not file names."""
    (tmp_path / "sub-01").mkdir()
    (tmp_path / "sub-02").mkdir()
    (tmp_path / "sub-01.html").touch()

    valid_subjects = _list_valid_subjects(tmp_path, None)
    assert valid_subjects == ["01", "02"]


def test_check_run_tables_errors():
    """Check high level wrapper keeps behavior."""
    with pytest.raises(ValueError, match=r"len.* does not match len.*"):
        _check_run_tables([""] * 2, [""], "")
    with pytest.raises(
        ValueError, match=r"Tables to load can only be TSV or CSV."
    ):
        _check_run_tables([""] * 2, [".csv", ".csv"], "")
    with pytest.raises(
        TypeError,
        match="can only be a pandas DataFrame, a Path object or a string",
    ):
        _check_run_tables([""] * 2, [[0], pd.DataFrame()], "")
    with pytest.raises(
        ValueError, match=r"Tables to load can only be TSV or CSV."
    ):
        _check_run_tables([""] * 2, [".csv", pd.DataFrame()], "")


def test_img_table_checks():
    """Check matching lengths."""
    with pytest.raises(ValueError, match=r"len.* does not match len.*"):
        _check_length_match([""] * 2, [""], "", "")


def test_error_runs_different_fov():
    """Check runs have same FOV: raise an error if not."""
    _, imgs, des_mat = generate_fake_fmri_data_and_design(
        shapes=[(10, 11, 12, 50), (20, 21, 22, 55)]
    )

    with pytest.raises(
        ValueError, match="Following field of view errors were detected"
    ):
        FirstLevelModel().fit(imgs, design_matrices=des_mat)


def test_mask_computed_on_all_runs():
    """Ensure mask of a GLM with several run is computed on all runs.

    - generate 2 runs with their design matrices
    - set data in different part of each run to 0
    - run GLM for each run separately or together
      and compare their mask (and their intersection)

    Regression test for https://github.com/nilearn/nilearn/issues/6253
    """
    mask, imgs, des_mat = generate_fake_fmri_data_and_design(
        shapes=[(10, 11, 12, 50), (10, 11, 12, 55)]
    )

    data1 = get_data(imgs[0])
    data1[6:, 6:, 6:, ...] = 0
    imgs[0] = new_img_like(imgs[0], data1)

    data2 = get_data(imgs[1])
    data2[:5, :5, :5, ...] = 0
    imgs[1] = new_img_like(imgs[1], data2)

    flm = FirstLevelModel().fit(imgs, design_matrices=des_mat)
    mask = flm.masker_.mask_img_
    n_voxel_both_run = np.sum(get_data(mask) > 0)

    flm1 = FirstLevelModel().fit(imgs[0], design_matrices=des_mat[0])
    mask1 = flm1.masker_.mask_img_
    n_voxel_run_1 = np.sum(get_data(mask1) > 0)

    flm2 = FirstLevelModel().fit(imgs[1], design_matrices=des_mat[1])
    mask2 = flm2.masker_.mask_img_
    n_voxel_run_2 = np.sum(get_data(mask2) > 0)

    new_mask = intersect_masks([mask1, mask2], threshold=1)
    n_voxel_intersection = np.sum(get_data(new_mask) > 0)

    assert n_voxel_both_run <= n_voxel_run_1
    assert n_voxel_both_run <= n_voxel_run_2
    assert n_voxel_intersection == n_voxel_both_run


# -----------------------surface tests--------------------------------------- #


def test_flm_fit_surface_image_default_mask_img(surface_glm_data):
    """Test FirstLevelModel with mask_img default."""
    img, des = surface_glm_data(5)
    model = FirstLevelModel()
    model.fit(img, design_matrices=des)

    assert isinstance(model.mask_img_, SurfaceImage)
    assert model.mask_img_.shape == (9,)
    assert isinstance(model.masker_, SurfaceMasker)
    sum_mask = (
        model.mask_img_.data.parts["left"].sum()
        + model.mask_img_.data.parts["right"].sum()
    )
    assert sum_mask == 9


def test_flm_fit_surface_image_mask_img_false(surface_glm_data):
    """Test FirstLevelModel with surface image and mask_img set to False."""
    img, des = surface_glm_data(5)
    model = FirstLevelModel(mask_img=False)
    model.fit(img, design_matrices=des)

    # fit should not modify attribute set by init
    # as per sklearn convention
    assert model.mask_img is False

    assert model.mask_img_.shape == (9,)
    _check_flm_post_fit(model, img)


def test_flm_fit_surface_image_one_hemisphere(
    surface_glm_data, drop_surf_img_part
):
    """Test FirstLevelModel with surface image with one hemisphere."""
    img, des = surface_glm_data(5)
    mini_img_one_hemi = drop_surf_img_part(img)
    model = FirstLevelModel(mask_img=False)
    model.fit(mini_img_one_hemi, design_matrices=des)

    # fit should not modify attribute set by init
    # as per sklearn convention
    assert model.mask_img is False

    assert model.mask_img_.shape == (4,)
    _check_flm_post_fit(model, mini_img_one_hemi)


@pytest.mark.parametrize("surf_mask_dim", [1, 2])
def test_flm_fit_surface_image_with_mask(
    surface_glm_data, surf_mask_dim, surf_mask_1d, surf_mask_2d
):
    """Test FirstLevelModel with surface mask."""
    surf_mask = surf_mask_1d if surf_mask_dim == 1 else surf_mask_2d()
    img, des = surface_glm_data(5)
    model = FirstLevelModel(mask_img=surf_mask)
    model.fit(img, design_matrices=des)

    assert model.mask_img_.shape == (9,)
    _check_flm_post_fit(model, img)


def test_error_flm_surface_mask_volume_image(
    surface_glm_data, surf_mask_1d, img_4d_rand_eye
):
    """Test error is raised when mask is a surface and data is in volume."""
    img, des = surface_glm_data(5)
    model = FirstLevelModel(mask_img=surf_mask_1d)
    with pytest.raises(
        TypeError, match=r"Mask and input images must be of compatible types."
    ):
        model.fit(img_4d_rand_eye, design_matrices=des)

    masker = SurfaceMasker().fit(img)
    model = FirstLevelModel(mask_img=masker)
    with pytest.raises(
        TypeError, match=r"Mask and input images must be of compatible types."
    ):
        model.fit(img_4d_rand_eye, design_matrices=des)


def test_error_flm_surface_different_mesh(surface_glm_data, flip_surf_img):
    """Test error is raised when surface images have different meshes."""
    img, des = surface_glm_data(5)

    img = list(iter_img(img))
    img[1] = flip_surf_img(img[1])

    model = FirstLevelModel()
    with pytest.raises(
        MeshDimensionError,
        match="Number of vertices do not match for between meshes",
    ):
        model.fit(img, design_matrices=des)


def test_error_flm_volume_mask_surface_image(surface_glm_data):
    """Test error is raised when mask is a volume and data is in surface."""
    shapes, rk = [(7, 8, 9, 15)], 3
    mask, _, _ = generate_fake_fmri_data_and_design(shapes, rk)

    img, des = surface_glm_data(5)
    model = FirstLevelModel(mask_img=mask)
    with pytest.raises(
        TypeError, match=r"Mask and input images must be of compatible types."
    ):
        model.fit(img, design_matrices=des)

    masker = NiftiMasker().fit(mask)
    model = FirstLevelModel(mask_img=masker)
    with pytest.raises(
        TypeError, match=r"Mask and input images must be of compatible types."
    ):
        model.fit(img, design_matrices=des)


def test_flm_with_surface_image_with_surface_masker(surface_glm_data):
    """Test FirstLevelModel with SurfaceMasker."""
    img, des = surface_glm_data(5)
    masker = SurfaceMasker().fit(img)
    model = FirstLevelModel(mask_img=masker)
    model.fit(img, design_matrices=des)

    assert model.mask_img_.shape == (9,)
    _check_flm_post_fit(model, img)


@pytest.mark.parametrize("surf_mask_dim", [1, 2])
def test_flm_with_surface_masker_with_mask(
    surface_glm_data, surf_mask_dim, surf_mask_1d, surf_mask_2d
):
    """Test FirstLevelModel with SurfaceMasker and mask image."""
    surf_mask = surf_mask_1d if surf_mask_dim == 1 else surf_mask_2d()
    img, des = surface_glm_data(5)
    masker = SurfaceMasker(mask_img=surf_mask).fit()
    model = FirstLevelModel(mask_img=masker)
    model.fit(img, design_matrices=des)

    assert model.mask_img_.shape == (9,)
    _check_flm_post_fit(model, img)


def test_flm_with_surface_data_no_design_matrix(surface_glm_data):
    """Smoke test FirstLevelModel with surface data and no design matrix."""
    img, _ = surface_glm_data(30)
    masker = SurfaceMasker().fit(img)
    model = FirstLevelModel(mask_img=masker, t_r=2.0)
    model.fit(img, events=basic_paradigm())


def test_flm_compute_contrast_with_surface_data(surface_glm_data):
    """Smoke test FirstLevelModel compute_contrast with surface data."""
    img, _ = surface_glm_data(30)
    masker = SurfaceMasker().fit(img)
    model = FirstLevelModel(mask_img=masker, t_r=2.0)
    events = basic_paradigm()
    model.fit([img, img], events=[events, events])
    result = model.compute_contrast("c0")

    assert isinstance(result, SurfaceImage)
    assert_polymesh_equal(img.mesh, result.mesh)


@pytest.mark.ai_generated
def test_flm_get_element_wise_model_attribute_with_surface_data(
    surface_glm_data,
):
    """Smoke test 'voxel wise' attribute with surface data."""
    img, _ = surface_glm_data(30)
    masker = SurfaceMasker().fit(img)
    model = FirstLevelModel(mask_img=masker, t_r=2.0, minimize_memory=False)
    events = basic_paradigm()
    model.fit([img, img], events=[events, events])

    assert len(model.residuals_) == 2
    assert model.residuals_[0].shape == img.shape
    assert len(model.residuals([img, img])) == 2
    assert len(model.predicted_) == 2
    assert model.predicted_[0].shape == img.shape
    assert len(model.r_square_) == 2
    assert model.r_square_[0].shape == (img.mesh.n_vertices, 1)


def test_fixed_effect_contrast_surface(surface_glm_data):
    """Smoke test of compute_fixed_effects with surface data."""
    mini_img, _ = surface_glm_data(30)
    masker = SurfaceMasker().fit(mini_img)
    model = FirstLevelModel(mask_img=masker, t_r=2.0)
    events = basic_paradigm()
    model.fit([mini_img, mini_img], events=[events, events])
    result = model.compute_contrast("c0")

    assert isinstance(result, SurfaceImage)

    result = model.compute_contrast("c0", output_type="all")
    effect = result["effect_size"]
    variance = result["effect_variance"]
    surf_mask_ = masker.mask_img_
    for mask in [
        SurfaceMasker(mask_img=masker.mask_img_),
        surf_mask_,
        None,
    ]:
        outputs = compute_fixed_effects(
            [effect, effect], [variance, variance], mask=mask
        )
        assert len(outputs) == 4
        for output in outputs:
            assert isinstance(output, SurfaceImage)


# -----------------------report tests----------------------- #


@pytest.mark.thread_unsafe
@pytest.mark.parametrize(
    "kwargs",
    [
        ({}),
        ({"height_control": None, "threshold": DEFAULT_Z_THRESHOLD}),
    ],
)
def test_generate_report_default(kwargs):
    """Make sure generate_report throws no warning by default,
    or when height_control=None and the future default threshold.
    """
    mask, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes=[(30, 31, 32, 33)], rk=3
    )

    flm = FirstLevelModel(mask_img=mask).fit(
        fmri_data[0], design_matrices=design_matrices[0]
    )

    contrasts = [
        np.asarray([1, 0, 0]),
        np.asarray([1, 1, 0]),
        np.asarray([1, 1, 1]),
    ]

    with warnings.catch_warnings(record=True) as warning_list:
        flm.generate_report(contrasts=contrasts, **kwargs)
        assert len(warning_list) == 0 if is_matplotlib_installed() else 2


@pytest.mark.thread_unsafe
@pytest.mark.parametrize("threshold", [4, DEFAULT_Z_THRESHOLD])
def test_generate_report_threshold_unused(threshold):
    """Make sure generate_report raises a single warning,
    about threshold not being used.
    """
    mask, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes=[(30, 31, 32, 33)], rk=3
    )

    flm = FirstLevelModel(mask_img=mask).fit(
        fmri_data[0], design_matrices=design_matrices[0]
    )

    contrasts = [
        np.asarray([1, 0, 0]),
        np.asarray([1, 1, 0]),
        np.asarray([1, 1, 1]),
    ]

    with warnings.catch_warnings(record=True) as warning_list:
        flm.generate_report(contrasts=contrasts, threshold=threshold)
        assert (
            sum(
                "'threshold' was set to 'None'" in str(warning.message)
                for warning in warning_list
            )
            == 1
        )


@pytest.mark.skipif(
    is_matplotlib_installed(),
    reason="This test is run only if matplotlib is not installed.",
)
def test_plot_predicted_signal_and_residuals_no_matplotlib(fitted_model):
    """Return only DataFrame with a warning if matplotlib is not installed."""
    with pytest.warns(ImportWarning, match="Matplotlib is not installed"):
        result, fig = fitted_model.plot_predicted_signal_and_residuals(
            coords=(1, 1, 1)
        )

    assert all(isinstance(x, pd.DataFrame) for x in result)
    assert set(result[0].columns) == {
        "(1, 1, 1); r=3.0mm; observed",
        "(1, 1, 1); r=3.0mm; predicted",
        "(1, 1, 1); r=3.0mm; residuals",
    }
    assert fig is None


def test_plot_predicted_signal_and_residuals_multiple_coords(fitted_model):
    """Test with multiple coords via NiftiSpheresMasker."""
    masker = NiftiSpheresMasker([(1, 1, 1), (7, 7, 7)], radius=1.0)
    df, _ = fitted_model.plot_predicted_signal_and_residuals(mask=masker)

    assert all(isinstance(x, pd.DataFrame) for x in df)
    assert df[0].columns.to_list() == [
        "(1, 1, 1); r=1.0mm; observed",
        "(1, 1, 1); r=1.0mm; predicted",
        "(1, 1, 1); r=1.0mm; residuals",
    ]
    assert df[1].columns.to_list() == [
        "(7, 7, 7); r=1.0mm; observed",
        "(7, 7, 7); r=1.0mm; predicted",
        "(7, 7, 7); r=1.0mm; residuals",
    ]


def test_plot_predicted_signal_and_residuals_mask_img(
    fitted_model, surface_glm_data, surf_label_img
):
    """Test passing mask img to rely on a label masker.

    We do it both with volume and surface data.
    """
    mask = NiftiLabelsMasker(fitted_model.mask_img_, labels=["Whole brain"])
    df, _ = fitted_model.plot_predicted_signal_and_residuals(mask=mask)

    assert all(isinstance(x, pd.DataFrame) for x in df)
    assert df[0].columns.to_list() == [
        "Whole brain; observed",
        "Whole brain; predicted",
        "Whole brain; residuals",
    ]

    img, des = surface_glm_data(5)
    model = FirstLevelModel(minimize_memory=False)
    model.fit(img, design_matrices=des)

    df, _ = model.plot_predicted_signal_and_residuals(mask=surf_label_img)

    assert all(isinstance(x, pd.DataFrame) for x in df)
    assert df[0].columns.to_list() == [
        "1; observed",
        "1; predicted",
        "1; residuals",
    ]


def test_plot_predicted_signal_and_residuals_warnings(fitted_model):
    """Test warnings."""
    masker = NiftiSpheresMasker([(1, 1, 1)], radius=1.0)
    coords = [(1, 1, 1)]
    with pytest.warns(
        UserWarning, match="You provided both 'mask' and 'coords'"
    ):
        fitted_model.plot_predicted_signal_and_residuals(
            mask=masker, coords=coords
        )


def test_plot_predicted_signal_and_residuals_minimize_memory_error(
    fitted_model,
):
    """Test minimize_memory errors."""
    fitted_model = deepcopy(fitted_model)
    with pytest.raises(ValueError, match="set 'minimize_memory' to 'False'"):
        fitted_model.minimize_memory = True
        fitted_model.plot_predicted_signal_and_residuals(coords=[(1, 1, 1)])


def test_plot_predicted_signal_and_residuals_errors(fitted_model):
    """Test plot_predicted_signal_and_residuals errors."""
    with pytest.raises(
        ValueError, match="Either 'mask' or 'coords' must be provided"
    ):
        fitted_model.plot_predicted_signal_and_residuals(
            coords=None, mask=None
        )

    with pytest.raises(TypeError, match="'mask' must be of type"):
        fitted_model.plot_predicted_signal_and_residuals(mask=1)


def test_plot_predicted_signal_and_residuals_surface_errors(
    fitted_model, surface_glm_data
):
    """Raise errors for inputs that do not match the type of data fitted."""
    img, des = surface_glm_data(5)
    surface_model = FirstLevelModel(minimize_memory=False)
    surface_model.fit(img, design_matrices=des)

    with pytest.raises(TypeError, match="'coords' cannot be used"):
        surface_model.plot_predicted_signal_and_residuals(coords=(1, 1, 1))

    for mask in [
        fitted_model.mask_img_,
        NiftiSpheresMasker([(1, 1, 1)]),
        NiftiLabelsMasker(fitted_model.mask_img_),
    ]:
        with pytest.raises(
            TypeError, match="Mask and input images must be of compatible"
        ):
            surface_model.plot_predicted_signal_and_residuals(mask=mask)

    for mask in [
        surface_model.mask_img_,
        SurfaceLabelsMasker(surface_model.mask_img_),
    ]:
        with pytest.raises(
            TypeError, match="Mask and input images must be of compatible"
        ):
            fitted_model.plot_predicted_signal_and_residuals(mask=mask)


@pytest.mark.ai_generated
@pytest.mark.parametrize("attribute", ["predicted", "r_square"])
def test_first_level_deprecated_voxelwise_attributes(
    shape_4d_default, attribute
):
    """Check deprecated voxelwise attributes warn and match new ones."""
    mask, fmri_data, design_matrices = generate_fake_fmri_data_and_design(
        shapes=[shape_4d_default]
    )
    model = FirstLevelModel(mask_img=mask, minimize_memory=False)
    model.fit(fmri_data, design_matrices=design_matrices)

    with pytest.warns(FutureWarning, match=f"'{attribute}' is deprecated"):
        deprecated = getattr(model, attribute)

    assert deprecated is getattr(model, f"{attribute}_")
