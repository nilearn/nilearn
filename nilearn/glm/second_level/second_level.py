"""Provide facilities to realize a second level analysis on lists of \
first level contrasts or directly on fitted first level models.
"""

import operator
import time
import warnings
from pathlib import Path
from typing import Any, Literal, Self, overload

import numpy as np
import pandas as pd
from joblib import Memory
from nibabel import Nifti1Image
from nibabel.funcs import four_to_three
from sklearn.base import clone
from sklearn.utils.estimator_checks import check_is_fitted

from nilearn._utils import logger
from nilearn._utils.docs import fill_doc
from nilearn._utils.glm import check_and_load_tables
from nilearn._utils.logger import find_stack_level, readable_time
from nilearn._utils.masker_validation import (
    check_compatibility_mask_and_images,
)
from nilearn._utils.param_validation import (
    check_is_of_allowed_type,
    check_parameter_in_allowed,
    check_params,
)
from nilearn.glm._base import BaseGLM
from nilearn.glm.contrasts import (
    compute_contrast,
    expression_to_contrast_vector,
)
from nilearn.glm.first_level import FirstLevelModel, run_glm
from nilearn.glm.first_level.design_matrix import (
    make_second_level_design_matrix,
)
from nilearn.glm.regression import RegressionResults, SimpleRegressionResults
from nilearn.image.image import (
    check_niimg,
    check_same_fov,
    concat_imgs,
    iter_img,
    mean_img,
    new_img_like,
)
from nilearn.maskers import NiftiMasker, SurfaceMasker
from nilearn.maskers.masker_validation import check_embedded_masker
from nilearn.mass_univariate import permuted_ols
from nilearn.nilearn_typing import (
    MemoryLevel,
    MemoryLike,
    NiimgLike,
    NJobs,
    SmoothingFwhm,
    TableLike,
    TargetAffine,
    TargetShape,
    Verbose,
)
from nilearn.surface.surface import SurfaceImage
from nilearn.surface.utils import check_polymesh_equal


def _input_type_error_message(second_level_input):
    return (
        "'second_level_input' must be either:\n"
        "- a pandas DataFrame,\n"
        "- a Niimg-like object\n"
        "- a pandas Series of Niimg-like object\n"
        "- a list of Niimg-like objects\n"
        "- a list of 2D SurfaceImage objects\n"
        "- a 3D SurfaceImage object\n"
        "- a list of FirstLevelModel objects.\n"
        f"Got {_return_type(second_level_input)} instead."
    )


def _check_second_level_input(
    second_level_input, design_matrix, confounds=None
) -> Literal[
    "df_object", "pd_series", "nii_object", "surf_img_object", "flm_object"
]:
    """Check second_level_input type."""
    if design_matrix is not None:
        check_is_of_allowed_type(
            design_matrix, (str, Path, pd.DataFrame), "design_matrix"
        )

    input_type = _check_input_type(second_level_input)
    _check_input_as_type(
        second_level_input,
        input_type,
        confounds is None,
        design_matrix is None,
    )

    return input_type


def _check_input_type(
    second_level_input,
) -> Literal[
    "df_object", "pd_series", "nii_object", "surf_img_object", "flm_object"
]:
    """Determine the type of input provided."""
    if isinstance(second_level_input, pd.DataFrame):
        return "df_object"
    if isinstance(second_level_input, pd.Series):
        return "pd_series"
    if isinstance(second_level_input, NiimgLike):
        return "nii_object"
    if isinstance(second_level_input, SurfaceImage):
        return "surf_img_object"
    if isinstance(second_level_input, list):
        return _check_input_type_when_list(second_level_input)
    raise TypeError(_input_type_error_message(second_level_input))


def _return_type(second_level_input):
    if isinstance(second_level_input, list):
        return [type(x) for x in second_level_input]
    else:
        return type(second_level_input)


def _check_input_type_when_list(
    second_level_input,
) -> Literal["flm_object", "nii_object", "surf_img_object"]:
    """Determine the type of input provided when it is a list."""
    if len(second_level_input) < 2:
        raise TypeError(
            "A second level model requires a list with at"
            " least two first level models or niimgs or surface images."
        )

    _check_all_elements_of_same_type(second_level_input)

    # Can now only check first element
    if isinstance(second_level_input[0], NiimgLike):
        return "nii_object"
    if isinstance(second_level_input[0], (FirstLevelModel)):
        return "flm_object"
    if isinstance(second_level_input[0], (SurfaceImage)):
        return "surf_img_object"
    raise TypeError(_input_type_error_message(second_level_input))


def _check_all_elements_of_same_type(data) -> None:
    for idx, input in enumerate(data):
        if not isinstance(input, type(data[0])):
            raise TypeError(
                f"Elements of 'second_level_input' must be of the same type."
                f" Got object type {type(input)} at idx {idx}."
            )


def _check_input_as_type(
    second_level_input,
    input_type,
    none_confounds: bool,
    none_design_matrix: bool,
) -> None:
    if input_type == "flm_object":
        _check_input_as_first_level_model(second_level_input, none_confounds)
    elif input_type == "pd_series":
        second_level_input = second_level_input.to_list()
        _check_input_as_nifti_images(second_level_input, none_design_matrix)
    elif input_type == "nii_object":
        _check_input_as_nifti_images(second_level_input, none_design_matrix)
    elif input_type == "surf_img_object":
        _check_input_as_surface_images(second_level_input, none_design_matrix)
    else:
        _check_input_as_dataframe(second_level_input)


INF = 1000 * np.finfo(np.float32).eps


def _check_input_as_first_level_model(
    second_level_input, none_confounds: bool
) -> None:
    """Check that all all first level models are valid.

    - must have been fit
    - must all have a subject label in case confounds are passed
    - for volumetric analysis
        - must all have the same affine / shape
          (checking all against those of the first model)
    """
    ref_affine = None
    ref_shape = None

    for model_idx, first_level in enumerate(second_level_input):
        if not first_level.__sklearn_is_fitted__():
            raise ValueError(
                f"Model {first_level.subject_label} "
                f"at index {model_idx} has not been fit yet."
            )
        if not none_confounds and first_level.subject_label is None:
            raise ValueError(
                "In case confounds are provided, "
                "first level objects need to provide "
                "the attribute 'subject_label' to match rows appropriately.\n"
                f"Model at idx {model_idx} does not provide it. "
                "To set it, you can do first_level.subject_label = '01'"
            )

        affine = None
        shape = None
        if isinstance(first_level.mask_img_, Nifti1Image):
            affine = first_level.mask_img_.affine
            shape = first_level.mask_img_.shape

        # take as reference the first values we found
        if ref_affine is None:
            ref_affine = affine
        if ref_shape is None:
            ref_shape = shape

        if ref_affine is not None and abs(affine - ref_affine).max() > INF:
            raise ValueError(
                "All first level models must have the same affine.\n"
                f"Model {first_level.subject_label} "
                f"at index {model_idx} has a different affine "
                "from the previous ones."
            )

        if shape != ref_shape:
            raise ValueError(
                "All first level models must have the same shape.\n"
                f"Model {first_level.subject_label} "
                f"at index {model_idx} has a different shape "
                "from the previous ones."
            )


def _check_input_as_dataframe(second_level_input) -> None:
    for col in ("subject_label", "map_name", "effects_map_path"):
        if col not in second_level_input.columns:
            raise ValueError(
                "'second_level_input' DataFrame must have"
                " columns 'subject_label', 'map_name' and"
                " 'effects_map_path'."
            )
    if not all(
        isinstance(_, str)
        for _ in second_level_input["subject_label"].tolist()
    ):
        raise ValueError("'subject_label' column must contain only strings.")


def _check_input_as_nifti_images(
    second_level_input, none_design_matrix: bool
) -> None:
    if isinstance(second_level_input, NiimgLike):
        second_level_input = [second_level_input]
    for i, niimg in enumerate(second_level_input):
        niimg = check_niimg(niimg=niimg, atleast_4d=True)
        if len(second_level_input) > 1 and niimg.shape[3] != 1:
            raise ValueError(
                "When passing a list of Nifti image, "
                "each image must be 3D, or 4D with single volume. "
                f"Got 'second_level_input[{i}].shape={niimg.shape}'."
            )
    if len(second_level_input) > 1:
        check_same_fov(*second_level_input, raise_error=True)
    if none_design_matrix:
        raise ValueError(
            "List of niimgs as 'second_level_input'"
            " require a design matrix to be provided."
        )


def _check_input_as_surface_images(
    second_level_input: SurfaceImage | list[SurfaceImage],
    none_design_matrix: bool,
) -> None:
    if isinstance(second_level_input, SurfaceImage) and (
        len(second_level_input.shape) == 1 or second_level_input.shape[1] == 1
    ):
        raise TypeError(
            "If a single SurfaceImage object is passed "
            "as 'second_level_input',"
            "it must be a 3D SurfaceImage."
        )

    if isinstance(second_level_input, list):
        for img in second_level_input:
            if len(img.shape) > 1 and img.shape[1] != 1:
                raise TypeError(
                    "List of SurfaceImage objects as 'second_level_input'"
                    " require all images to be 3D SurfaceImage."
                )

        for img in second_level_input[1:]:
            check_polymesh_equal(second_level_input[0].mesh, img.mesh)
        if none_design_matrix:
            raise ValueError(
                "List of SurfaceImage objects as 'second_level_input'"
                " require a design matrix to be provided."
            )


def _check_confounds(confounds) -> None:
    """Check confounds type."""
    if confounds is not None:
        if not isinstance(confounds, pd.DataFrame):
            raise TypeError("confounds must be a pandas DataFrame")
        if "subject_label" not in confounds.columns:
            raise ValueError(
                "confounds DataFrame must contain column 'subject_label'"
            )
        if len(confounds.columns) < 2:
            raise ValueError(
                "confounds should contain at least 2 columns"
                ' one called "subject_label" and the other'
                " with a given confound"
            )
        # Make sure subject_label contain strings
        if not all(
            isinstance(_, str) for _ in confounds["subject_label"].tolist()
        ):
            raise ValueError("subject_label column must contain only strings")


def _check_first_level_contrast(
    second_level_input, first_level_contrast
) -> None:
    if (
        isinstance(second_level_input, list)
        and isinstance(second_level_input[0], FirstLevelModel)
        and first_level_contrast is None
    ):
        raise ValueError(
            "If 'second_level_input' was a list of FirstLevelModel,"
            " then first_level_contrast is mandatory. "
            "It corresponds to the second_level_contrast argument "
            "of the compute_contrast method of FirstLevelModel."
        )


def _check_n_rows_desmat_vs_n_effect_maps(effect_maps, design_matrix) -> None:
    """Check design matrix and effect maps agree on number of rows."""
    if len(effect_maps) != design_matrix.shape[0]:
        raise ValueError(
            "'design_matrix' does not match the number of maps considered. "
            f"{design_matrix.shape[0]} rows in design matrix do not match "
            f"with {len(effect_maps)} maps."
        )


def _get_con_val(second_level_contrast, design_matrix):
    """Check the contrast and return con_val \
    when testing one contrast or more.
    """
    if second_level_contrast is None:
        if design_matrix.shape[1] == 1:
            second_level_contrast = np.ones([1])
        else:
            raise ValueError("No second-level contrast is specified.")
    if not isinstance(second_level_contrast, str):
        con_val = np.array(second_level_contrast)
        if np.all(con_val == 0) or len(con_val) == 0:
            raise ValueError(
                "Contrast is null. 'second_level_contrast' must be a valid "
                "contrast vector, a list/array of 0s and 1s, a string, or a "
                "string expression."
            )
    else:
        design_columns = design_matrix.columns.tolist()
        con_val = expression_to_contrast_vector(
            second_level_contrast, design_columns
        )
    return con_val


def _infer_effect_maps(second_level_input, contrast_def):
    """Deal with the different possibilities of second_level_input."""
    if isinstance(second_level_input, SurfaceImage):
        return list(iter_img(second_level_input))
    if isinstance(second_level_input, list) and isinstance(
        second_level_input[0], SurfaceImage
    ):
        return second_level_input

    if isinstance(second_level_input, pd.DataFrame):
        # If a Dataframe was given, we expect contrast_def to be in map_name
        def _is_contrast_def(x):
            return x["map_name"] == contrast_def

        is_con = second_level_input.apply(_is_contrast_def, axis=1)
        effect_maps = second_level_input[is_con]["effects_map_path"].tolist()

    elif isinstance(second_level_input, list) and isinstance(
        second_level_input[0], FirstLevelModel
    ):
        # Get the first level model maps
        effect_maps = []
        for model in second_level_input:
            effect_map = model.compute_contrast(
                contrast_def, output_type="effect_size"
            )
            effect_maps.append(effect_map)
    else:
        effect_maps = second_level_input

    # check niimgs
    for niimg in effect_maps:
        check_niimg(niimg, ensure_ndim=3)

    return effect_maps


def _process_second_level_input(second_level_input):
    """Process second_level_input."""
    if isinstance(second_level_input, pd.DataFrame):
        return _process_second_level_input_as_dataframe(second_level_input)
    elif hasattr(second_level_input, "__iter__") and isinstance(
        second_level_input[0], FirstLevelModel
    ):
        return _process_second_level_input_as_firstlevelmodels(
            second_level_input
        )
    elif (
        hasattr(second_level_input, "__iter__")
        and isinstance(second_level_input[0], SurfaceImage)
    ) or isinstance(second_level_input, SurfaceImage):
        return _process_second_level_input_as_surface_image(second_level_input)
    else:
        return mean_img(second_level_input), None


def _process_second_level_input_as_dataframe(second_level_input):
    """Process second_level_input provided as a pandas DataFrame."""
    sample_map = second_level_input["effects_map_path"][0]
    labels = second_level_input["subject_label"]
    subjects_label = labels.to_list()
    return sample_map, subjects_label


def _sort_input_dataframe(second_level_input):
    """Sort the pandas dataframe by subject_label to \
    avoid inconsistencies with the design matrix row order when \
    automatically extracting maps.
    """
    columns = second_level_input.columns.tolist()
    column_index = columns.index("subject_label")
    sorted_matrix = sorted(
        second_level_input.values, key=operator.itemgetter(column_index)
    )
    return pd.DataFrame(sorted_matrix, columns=columns)


def _process_second_level_input_as_firstlevelmodels(second_level_input):
    """Process second_level_input provided \
    as a list of FirstLevelModel objects.
    """
    sample_model = second_level_input[0]
    sample_condition = sample_model.design_matrices_[0].columns[0]
    sample_map = sample_model.compute_contrast(
        sample_condition, output_type="effect_size"
    )
    labels = [model.subject_label for model in second_level_input]
    return sample_map, labels


def _process_second_level_input_as_surface_image(second_level_input):
    """Compute mean image across sample maps.

    All should have the same underlying meshes.

    Returns
    -------
    sample_map: SurfaceImage with 3 dimensions

    None
    """
    if isinstance(second_level_input, SurfaceImage):
        return second_level_input, None

    second_level_input = [mean_img(x) for x in second_level_input]
    sample_map = concat_imgs(second_level_input)
    return sample_map, None


@fill_doc
class SecondLevelModel(BaseGLM):
    """Implement the :term:`General Linear Model<GLM>` for multiple \
    subject :term:`fMRI` data.

    Parameters
    ----------
    %(second_level_mask_img)s

    %(target_affine)s

        .. note::
            This parameter is passed to :func:`nilearn.image.resample_img`.

        .. note::
            This parameter is ignored when fitting surface images.

    %(target_shape)s

        .. note::
            This parameter is passed to :func:`nilearn.image.resample_img`.

        .. note::
            This parameter is ignored when fitting surface images.

    %(smoothing_fwhm)s

        .. note::
            This parameter is ignored when fitting surface images.

    %(memory)s

    %(memory_level1)s

    %(verbose0)s
        If 0, prints nothing.
        If 1, prints final computation time.
        If 2, prints masker computation details.

    %(n_jobs)s

    minimize_memory : :obj:`bool`, default=True
        Gets rid of some variables on the model fit results that are not
        necessary for contrast computation and would only be useful for
        further inspection of model details. This has an important impact
        on memory consumption.

    reports : :obj:`bool`, default=True
        If set to True, data is saved in order to produce a report.

        .. nilearn_versionadded:: 0.14.0

    Attributes
    ----------
    confounds_ : :obj:`pandas.DataFrame` or None
        Confounds used to fit the GLM.

    design_matrix_ : :obj:`pandas.DataFrame`
        Design matrix used to fit the GLM.

    labels_ : array of shape ``(n_elements_,)``
        a map of values on voxels / vertices
        used to identify the corresponding model

    masker_ :  :obj:`~nilearn.maskers.NiftiMasker` or \
            :obj:`~nilearn.maskers.SurfaceMasker`
        Masker used to filter and mask data during fit.
        If :obj:`~nilearn.maskers.NiftiMasker`
        or :obj:`~nilearn.maskers.SurfaceMasker` is given in
        ``mask_img`` parameter, this is a copy of it.
        Otherwise, a masker is created using the value of ``mask_img`` and
        other NiftiMasker/SurfaceMasker
        related parameters as initialization.

    memory_ : joblib memory cache

    n_elements_ : :obj:`int`
        The number of voxels or vertices in the mask.

        .. nilearn_versionadded:: 0.12.1

    results_ : :obj:`dict`,
        with keys corresponding to the different labels values.
        Values are SimpleRegressionResults corresponding
        to the voxels or vertices,
        if minimize_memory is True,
        RegressionResults if minimize_memory is False

    second_level_input_ : :obj:`list` of \
        :class:`~nilearn.glm.first_level.FirstLevelModel` objects or \
        :class:`pandas.DataFrame` or \
        :obj:`list` of 3D Niimg-like objects or \
        :obj:`list` of :class:`~nilearn.surface.SurfaceImage` objects or \
        :obj:`pandas.Series` of Niimg-like objects.
        Input used to fit the GLM.
    """

    memory: MemoryLike
    memory_level: MemoryLevel
    minimize_memory: bool
    n_jobs: NJobs
    smoothing_fwhm: SmoothingFwhm
    target_affine: TargetAffine
    target_shape: TargetShape
    verbose: Verbose

    def __str__(self):
        return "Second Level Model"

    def __init__(
        self,
        mask_img=None,
        target_affine: TargetAffine = None,
        target_shape: TargetShape = None,
        smoothing_fwhm: SmoothingFwhm = None,
        memory: MemoryLike = None,
        memory_level: MemoryLevel = 1,
        verbose: Verbose = 0,
        n_jobs: NJobs = 1,
        minimize_memory: bool = True,
        reports: bool = True,
    ):
        self.mask_img = mask_img
        self.target_affine = target_affine
        self.target_shape = target_shape
        self.smoothing_fwhm = smoothing_fwhm
        self.memory = memory
        self.memory_level = memory_level
        self.verbose = verbose
        self.n_jobs = n_jobs
        self.minimize_memory = minimize_memory

        self.reports = reports
        self._reset_report()

    @fill_doc
    def fit(
        self,
        second_level_input: list[FirstLevelModel]
        | pd.DataFrame
        | pd.Series
        | NiimgLike
        | list[NiimgLike]
        | SurfaceImage
        | list[SurfaceImage],
        confounds: pd.DataFrame | None = None,
        design_matrix: TableLike | None = None,
    ) -> Self:
        """Fit the second-level :term:`GLM`.

        1. create design matrix
        2. do a masker job: fMRI_data -> Y
        3. fit regression to (Y, X)

        Parameters
        ----------
        %(second_level_input)s

        %(second_level_confounds)s

        %(second_level_design_matrix)s
        """
        check_params(self.__dict__)
        self.second_level_input_ = None
        self.confounds_ = None
        self.labels_: np.ndarray | None = None
        self.results_: dict | None = None

        self._fit_cache()

        # check second_level_input
        _check_second_level_input(
            second_level_input, design_matrix, confounds=confounds
        )

        _check_confounds(confounds)

        self._reset_report()

        if isinstance(second_level_input, pd.DataFrame):
            second_level_input = _sort_input_dataframe(second_level_input)
        if isinstance(second_level_input, Nifti1Image):
            check_niimg(second_level_input, ensure_ndim=4)
            second_level_input = four_to_three(second_level_input)
        self.second_level_input_ = second_level_input

        self.confounds_ = confounds

        sample_map, subjects_label = _process_second_level_input(
            second_level_input
        )

        # Report progress
        t0 = time.time()
        logger.log(
            "Fitting second level model. Take a deep breath.\r",
            verbose=self.verbose,
        )

        # Create and set design matrix, if not given
        if design_matrix is None:
            design_matrix = make_second_level_design_matrix(
                subjects_label, confounds
            )
        elif isinstance(design_matrix, (str, Path, pd.DataFrame)):
            design_matrix = check_and_load_tables(
                design_matrix, "design_matrix"
            )[0]
        self.design_matrix_ = design_matrix

        if isinstance(self.second_level_input_, list):
            # for some input we can make an early check
            # between number of inputs
            # and number of rows in the design matrix
            # for other type of inputs this check
            # will be done when computing contrasts
            _check_n_rows_desmat_vs_n_effect_maps(
                self.second_level_input_, self.design_matrix_
            )

        masker_type: Literal["nii", "surface", "multi_nii", "multi_surface"]
        masker_type = "nii"
        if not self._is_volume_glm() or isinstance(sample_map, SurfaceImage):
            masker_type = "surface"

        check_compatibility_mask_and_images(self.mask_img, sample_map)
        self.masker_ = check_embedded_masker(self, masker_type)
        self.masker_.memory_level = self.memory_level

        with warnings.catch_warnings():
            # ignore warning in case the masker
            # was initialized with a mask image
            warnings.filterwarnings(
                "ignore",
                message=r".*Generation of a mask.*",
            )
            self.masker_.fit(sample_map)

        self.n_elements_ = self.masker_.n_elements_

        # Report progress
        logger.log(
            "\nComputation of second level model done in "
            f"{readable_time(time.time() - t0)}.\n",
            verbose=self.verbose,
        )

        self._report_content["reports_at_fit_time"] = self.reports
        if self.reports:
            self._reporting_data = {}

        return self

    def __sklearn_is_fitted__(self) -> bool:
        return (
            hasattr(self, "second_level_input_")
            and self.second_level_input_ is not None
        )

    @fill_doc
    def compute_contrast(
        self,
        second_level_contrast=None,
        first_level_contrast=None,
        second_level_stat_type=None,
        output_type="z_score",
    ):
        """Generate different outputs corresponding to \
        the contrasts provided e.g. z_map, t_map, effects and variance.

        Parameters
        ----------
        %(second_level_contrast)s

        %(first_level_contrast)s

        second_level_stat_type : {'t', 'F'} or None, default=None
            Type of the second level contrast.

        output_type : {'z_score', 'stat', 'p_value', \
                      :term:`'effect_size'<Parameter Estimate>`, \
                      'effect_variance', 'all'}, default='z_score'
            Type of the output map.

        Returns
        -------
        output_image : :class:`~nibabel.nifti1.Nifti1Image`
            The desired output image(s).
            If ``output_type == 'all'``,
            then the output is a dictionary of images,
            keyed by the type of image.
        """
        check_is_fitted(self)

        # check first_level_contrast
        _check_first_level_contrast(
            self.second_level_input_, first_level_contrast
        )

        # check contrast and obtain con_val
        con_val = _get_con_val(second_level_contrast, self.design_matrix_)

        # check output type
        # 'all' is assumed to be the final entry;
        # if adding more, place before 'all'
        valid_types = [
            "z_score",
            "stat",
            "p_value",
            "effect_size",
            "effect_variance",
            "all",
        ]
        check_parameter_in_allowed(output_type, valid_types, "output_type")

        # Get effect_maps appropriate for chosen contrast
        effect_maps = _infer_effect_maps(
            self.second_level_input_, first_level_contrast
        )

        _check_n_rows_desmat_vs_n_effect_maps(effect_maps, self.design_matrix_)

        # Fit an Ordinary Least Squares regression for parametric statistics
        Y = self.masker_.transform(effect_maps)
        if self.memory_:
            mem_glm = self._cache(run_glm, ignore=["n_jobs"])
        else:
            mem_glm = run_glm
        labels, results = mem_glm(
            Y,
            self.design_matrix_.values,
            n_jobs=self.n_jobs,
            noise_model="ols",
        )

        # We save memory if inspecting model details is not necessary
        if self.minimize_memory:
            for key in results:
                results[key] = SimpleRegressionResults(results[key])
        self.labels_ = labels
        self.results_ = results

        # We compute contrast object
        if self.memory_:
            mem_contrast = self._cache(compute_contrast)
        else:
            mem_contrast = compute_contrast
        contrast = mem_contrast(
            self.labels_, self.results_, con_val, second_level_stat_type
        )

        output_types = (
            valid_types[:-1] if output_type == "all" else [output_type]
        )

        outputs = {}
        for output_type_ in output_types:
            # We get desired output from contrast object
            estimate_ = getattr(contrast, output_type_)()
            # Prepare the returned images
            output = self.masker_.inverse_transform(estimate_)
            contrast_name = str(con_val)
            if not isinstance(output, SurfaceImage):
                output.header["descrip"] = (
                    f"{output_type} of contrast {contrast_name}"
                )
            outputs[output_type_] = output

        return outputs if output_type == "all" else output

    @fill_doc
    def _make_stat_maps(
        self, contrasts, output_type="z_score", first_level_contrast=None
    ):
        """Given a model and contrasts, return the corresponding z-maps.

        Parameters
        ----------
        contrasts : Dict[str, ndarray or str]
            Dict of contrasts for a first or second level model.
            Corresponds to the contrast_def for the FirstLevelModel
            (nilearn.glm.first_level.FirstLevelModel.compute_contrast)
            & second_level_contrast for a SecondLevelModel
            (nilearn.glm.second_level.SecondLevelModel.compute_contrast)

        output_type : :obj:`str`, default='z_score'
            The type of statistical map to retain from the contrast.

            .. nilearn_versionadded:: 0.9.2

        %(first_level_contrast)s

            .. nilearn_versionadded:: 0.12.0

        Returns
        -------
        statistical_maps : Dict[str, niimg] or Dict[str, Dict[str, niimg]]
            Dict of statistical z-maps keyed to contrast names/titles.

        See Also
        --------
        nilearn.glm.second_level.SecondLevelModel.compute_contrast
        """
        return {
            contrast_name: self.compute_contrast(
                contrast_data,
                output_type=output_type,
                first_level_contrast=first_level_contrast,
            )
            for contrast_name, contrast_data in contrasts.items()
        }

    def _get_element_wise_model_attribute(
        self,
        attribute: Literal[
            "residuals",
            "normalized_residuals",
            "predicted",
            "SSE",
            "r_square",
            "MSE",
        ],
        result_as_time_series: bool,
    ):
        """Transform RegressionResults instances within a dictionary \
        (whose keys represent the autoregressive coefficient under the 'ar1' \
        noise model or only 0.0 under 'ols' noise_model and values are the \
        RegressionResults instances) into input nifti space.

        Parameters
        ----------
        attribute : {"residuals", "normalized_residuals", "predicted", \
                    "SSE", "r_square", "MSE"}
            an attribute of a RegressionResults instance.

        result_as_time_series : :obj:`bool`
            whether the RegressionResult attribute has a value
            per timepoint of the input nifti image.

        Returns
        -------
        output : :obj:`list`
            A list of Nifti1Image(s).
        """
        check_is_fitted(self)
        # check if valid attribute is being accessed.
        all_attributes = dict(vars(RegressionResults)).keys()
        possible_attributes = [
            prop for prop in all_attributes if "__" not in prop
        ]
        check_parameter_in_allowed(attribute, possible_attributes, "attribute")

        if self.minimize_memory:
            raise AttributeError(
                "To access voxelwise attributes like "
                "R-squared, residuals, and predictions, "
                "the `SecondLevelModel`-object needs to store "
                "there attributes. "
                "To do so, set `minimize_memory` to `False` "
                "when initializing the `SecondLevelModel`-object."
            )

        if (
            not hasattr(self, "labels_")
            or not hasattr(self, "results_")
            or self.labels_ is None
            or self.results_ is None
        ):
            raise ValueError(
                "The model has no results. No contrast has been computed yet."
            )

        if result_as_time_series:
            voxelwise_attribute = np.zeros(
                (self.design_matrix_.shape[0], len(self.labels_))
            )
        else:
            voxelwise_attribute = np.zeros((1, len(self.labels_)))

        for label_ in self.results_:
            label_mask = self.labels_ == label_
            voxelwise_attribute[:, label_mask] = getattr(
                self.results_[label_], attribute
            )
        return self.masker_.inverse_transform(voxelwise_attribute)


@overload
def non_parametric_inference(
    second_level_input: list[FirstLevelModel]
    | pd.DataFrame
    | pd.Series
    | NiimgLike
    | list[NiimgLike]
    | SurfaceImage
    | list[SurfaceImage],
    confounds: pd.DataFrame | None = ...,
    design_matrix: TableLike | None = ...,
    second_level_contrast=...,
    first_level_contrast=...,
    mask=...,
    smoothing_fwhm=...,
    model_intercept=...,
    n_perm=...,
    two_sided_test=...,
    random_state=...,
    n_jobs=...,
    verbose=...,
    threshold: None = ...,
    tfce: Literal[False] = ...,
    exchangeability_blocks=...,
) -> Nifti1Image | SurfaceImage: ...


@overload
def non_parametric_inference(
    second_level_input: list[FirstLevelModel]
    | pd.DataFrame
    | pd.Series
    | NiimgLike
    | list[NiimgLike]
    | SurfaceImage
    | list[SurfaceImage],
    confounds: pd.DataFrame | None = ...,
    design_matrix: TableLike | None = ...,
    second_level_contrast=...,
    first_level_contrast=...,
    mask=...,
    smoothing_fwhm=...,
    model_intercept=...,
    n_perm=...,
    two_sided_test=...,
    random_state=...,
    n_jobs=...,
    verbose=...,
    threshold=...,
    tfce: bool = ...,
    exchangeability_blocks=...,
) -> dict[str, Nifti1Image | SurfaceImage]: ...


@fill_doc
def non_parametric_inference(  # numpydoc ignore=RT05
    second_level_input: list[FirstLevelModel]
    | pd.DataFrame
    | pd.Series
    | NiimgLike
    | list[NiimgLike]
    | SurfaceImage
    | list[SurfaceImage],
    confounds: pd.DataFrame | None = None,
    design_matrix: TableLike | None = None,
    second_level_contrast=None,
    first_level_contrast=None,
    mask=None,
    smoothing_fwhm=None,
    model_intercept=True,
    n_perm=10000,
    two_sided_test=False,
    random_state=None,
    n_jobs=1,
    verbose=0,
    threshold=None,
    tfce=False,
    exchangeability_blocks=None,
) -> Nifti1Image | SurfaceImage | dict[str, Nifti1Image | SurfaceImage]:
    """Generate p-values corresponding to the contrasts provided \
    based on permutation testing.

    This function is a light wrapper around
    :func:`~nilearn.mass_univariate.permuted_ols`, with additional steps to
    ensure compatibility with the :mod:`~nilearn.glm.second_level` module.

    Parameters
    ----------
    %(second_level_input)s

    %(second_level_confounds)s

    %(second_level_design_matrix)s

    %(second_level_contrast)s

    %(first_level_contrast)s

        .. nilearn_versionadded:: 0.9.0

    %(second_level_mask)s

    %(smoothing_fwhm)s

        .. warning::

            Smoothing is not implemented for surface data.

    model_intercept : :obj:`bool`, default=True
        If ``True``, a constant column is added to the confounding variates
        unless the tested variate is already the intercept.

    %(n_perm)s

    %(two_sided_test)s

    %(random_state)s
        Use this parameter to have the same permutations in each
        computing units.

    %(n_jobs)s

    %(verbose0)s

    threshold : None or :obj:`float`, default=None
        Cluster-forming threshold in p-scale.
        This is only used for cluster-level inference.
        If None, no cluster-level inference will be performed.

        .. nilearn_versionadded:: 0.9.2

        .. warning::

            Performing cluster-level inference will increase the computation
            time of the permutation procedure.

        .. warning::

            Cluster analysis are not implemented for surface data.

    %(tfce)s

        .. nilearn_versionadded:: 0.9.2

        .. warning::

            TFCE analysis are not implemented for surface data.

    exchangeability_blocks : array-like, shape=(n_samples,), default=None
        Labels identifying groups of rows in ``second_level_input`` that may
        be exchanged. Permutations are restricted to rows within the same
        block. For sign-flipping tests, one sign is drawn per block and
        applied to all rows in that block. The labels must follow the row
        order of the inputs and design matrix. If None, samples are
        unrestricted.

        .. nilearn_versionadded:: 0.15.0

    Returns
    -------
    neg_log10_vfwe_pvals_img : :class:`~nibabel.nifti1.Nifti1Image`
        The image which contains negative logarithm of the
        voxel-level FWER-corrected p-values.

        .. note::
            This is returned if ``threshold`` is None (the default).

    outputs : :obj:`dict`
        Output images, organized in a dictionary.
        Each image is 3D/4D, with the potential fourth dimension corresponding
        to the regressors.

        .. note::
            This is returned if ``tfce`` is True or ``threshold`` is not None.

        .. nilearn_versionadded:: 0.9.2

        Here are the keys:

        =============== =======================================================
        key             description
        =============== =======================================================
        t               T-statistics associated with the significance test of
                        the n_regressors explanatory variates against the
                        n_descriptors target variates.
        logp_max_t      Negative log10 family-wise error rate-corrected
                        p-values corrected based on the distribution of maximum
                        t-statistics from permutations.
        size            Cluster size values associated with the significance
                        test of the n_regressors explanatory variates against
                        the n_descriptors target variates.

                        Returned only if ``threshold`` is not ``None``.
        logp_max_size   Negative log10 family-wise error rate-corrected
                        p-values corrected based on the distribution of maximum
                        cluster sizes from permutations.
                        This map is generated through cluster-level methods, so
                        the values in the map describe the significance of
                        clusters, rather than individual voxels.

                        Returned only if ``threshold`` is not ``None``.
        mass            Cluster mass values associated with the significance
                        test of the n_regressors explanatory variates against
                        the n_descriptors target variates.

                        Returned only if ``threshold`` is not ``None``.
        logp_max_mass   Negative log10 family-wise error rate-corrected
                        p-values corrected based on the distribution of maximum
                        cluster masses from permutations.
                        This map is generated through cluster-level methods, so
                        the values in the map describe the significance of
                        clusters, rather than individual voxels.

                        Returned only if ``threshold`` is not ``None``.
        tfce            :term:`TFCE` values associated
                        with the significance test of
                        the n_regressors explanatory variates against the
                        n_descriptors target variates.

                        Returned only if ``tfce`` is ``True``.
        logp_max_tfce   Negative log10 family-wise error rate-corrected
                        p-values corrected based on the distribution of maximum
                        TFCE values from permutations.

                        Returned only if ``tfce`` is ``True``.
        =============== =======================================================

    See Also
    --------
    :func:`~nilearn.mass_univariate.permuted_ols` : For more information on \
        the permutation procedure.

    References
    ----------
    .. footbibliography::
    """
    check_params(locals())
    _check_second_level_input(second_level_input, design_matrix)
    _check_confounds(confounds)

    if verbose is False:
        verbose = 0
    if verbose is True:
        verbose = 1

    if isinstance(second_level_input, pd.DataFrame):
        second_level_input = _sort_input_dataframe(second_level_input)
    sample_map, subjects_label = _process_second_level_input(
        second_level_input
    )

    if design_matrix is None:
        design_matrix = make_second_level_design_matrix(
            subjects_label, confounds
        )
    else:
        design_matrix = check_and_load_tables(design_matrix, "design_matrix")[
            0
        ]

    # Report progress
    t0 = time.time()
    logger.log("Fitting second level model...", verbose=verbose)

    # Learn the mask. Assume the first level imgs have been masked.
    if isinstance(mask, (NiftiMasker, SurfaceMasker)):
        masker = clone(mask)
        if masker.standardize is True:
            masker.standardize = "zscore_sample"
        elif masker.standardize is False:
            masker.standardize = None
        if smoothing_fwhm is not None and masker.smoothing_fwhm is not None:
            warnings.warn(
                "Parameter 'smoothing_fwhm' of the masker overridden.",
                stacklevel=find_stack_level(),
            )
            masker.smoothing_fwhm = smoothing_fwhm

    elif isinstance(sample_map, SurfaceImage):
        masker = SurfaceMasker(
            mask_img=mask,
            smoothing_fwhm=smoothing_fwhm,
            memory=Memory(None),
            verbose=max(0, verbose - 1),
            memory_level=1,
            # TODO (nilearn >= 0.15) remove standardize=None
            standardize=None,
        )
    else:
        masker = NiftiMasker(
            mask_img=mask,
            smoothing_fwhm=smoothing_fwhm,
            memory=Memory(None),
            verbose=max(0, verbose - 1),
            memory_level=1,
            # TODO (nilearn >= 0.15) remove standardize=None
            standardize=None,
        )

    with warnings.catch_warnings():
        # ignore warning in case the masker
        # was initialized with a mask image
        warnings.filterwarnings(
            "ignore",
            message=r".*Generation of a mask.*",
        )
        masker.fit(sample_map)

    # Report progress
    logger.log(
        "\nComputation of second level model done in "
        f"{readable_time(time.time() - t0)}\n",
        verbose=verbose,
    )

    # Check and obtain the contrast
    contrast = _get_con_val(second_level_contrast, design_matrix)
    # Get first-level effect_maps
    effect_maps = _infer_effect_maps(second_level_input, first_level_contrast)

    _check_n_rows_desmat_vs_n_effect_maps(effect_maps, design_matrix)

    # Obtain design matrix vars
    var_names = design_matrix.columns.tolist()

    # Obtain tested_var
    column_mask = [bool(val) for val in contrast]
    tested_var = np.dot(design_matrix, contrast)

    # Remove tested var from remaining var names
    var_names = [
        var
        for var, mask in zip(var_names, column_mask, strict=False)
        if not mask
    ]

    # Obtain confounding vars
    # No other vars in design matrix by default
    confounding_vars = None
    if var_names:
        # Use remaining vars as confounding vars
        confounding_vars = np.asarray(design_matrix[var_names])

    if isinstance(masker, NiftiMasker):
        return _non_parametric_inference_volume(
            tested_var,
            effect_maps,
            confounding_vars,
            model_intercept,
            n_perm,
            two_sided_test,
            random_state,
            n_jobs,
            verbose,
            masker,
            threshold,
            tfce,
            exchangeability_blocks,
        )

    else:
        return _non_parametric_inference_surface(
            tested_var,
            effect_maps,
            confounding_vars,
            model_intercept,
            n_perm,
            two_sided_test,
            random_state,
            n_jobs,
            verbose,
            masker,
            threshold,
            tfce,
            exchangeability_blocks,
        )


def _non_parametric_inference_volume(
    tested_var,
    effect_maps,
    confounding_vars,
    model_intercept: bool,
    n_perm: int,
    two_sided_test: bool,
    random_state,
    n_jobs: int,
    verbose: int,
    masker: NiftiMasker,
    threshold,
    tfce: bool,
    exchangeability_blocks,
):
    """Run non parametric inference on volume data.

    For parameters description see non_parametric_inference.
    """
    # Mask data
    target_vars = masker.transform(effect_maps)

    # Perform massively univariate analysis with permuted OLS
    outputs: dict[str, Any] = permuted_ols(
        tested_var,
        target_vars,
        confounding_vars=confounding_vars,
        model_intercept=model_intercept,
        n_perm=n_perm,
        two_sided_test=two_sided_test,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=max(0, verbose - 1),
        masker=masker,
        threshold=threshold,
        tfce=tfce,
        exchangeability_blocks=exchangeability_blocks,
    )

    neg_log10_vfwe_pvals_img = masker.inverse_transform(
        np.ravel(outputs["logp_max_t"])
    )

    if (not tfce) and (threshold is None):
        return neg_log10_vfwe_pvals_img

    t_img = masker.inverse_transform(np.ravel(outputs["t"]))

    out = {
        "t": t_img,
        "logp_max_t": neg_log10_vfwe_pvals_img,
    }

    include = []
    if tfce:
        include.extend(["tfce", "logp_max_tfce"])
    if threshold is not None:
        include.extend(["logp_max_size", "logp_max_mass", "size", "mass"])
    for k in include:
        out[k] = masker.inverse_transform(np.ravel(outputs[k]))

    return out


def _non_parametric_inference_surface(
    tested_var,
    effect_maps,
    confounding_vars,
    model_intercept: bool,
    n_perm: int,
    two_sided_test: bool,
    random_state,
    n_jobs: int,
    verbose: int,
    masker: SurfaceMasker,
    threshold,
    tfce: bool,
    exchangeability_blocks=None,
):
    """Run non parametric inference on surface data.

    Inference is run on each hemisphere separately.
    But we keep track of the result in a separate variable.

    For parameters description see non_parametric_inference.
    """
    if tfce:
        raise NotImplementedError("TFCE not implemented yet for surface data.")

    effect_maps = concat_imgs(effect_maps, verbose=verbose)

    # To keep track of the result of each hemisphere
    data = {
        k: {
            "left": np.zeros(effect_maps.data.parts["left"].shape),
            "right": np.zeros(effect_maps.data.parts["right"].shape),
        }
        for k in [
            "logp_max_t",
            "t",
            "logp_max_size",
            "logp_max_mass",
            "size",
            "mass",
        ]
    }

    # We create a mask that omits one hemisphere.
    for hemi in ["left", "right"]:
        if hemi == "left":
            mask_left = masker.mask_img_.data.parts["left"].astype(bool)
            hemi_empty = not np.any(mask_left.ravel())
            mask_right = np.zeros(
                masker.mask_img_.data.parts["right"].shape, dtype=bool
            )
        else:
            mask_left = np.zeros(
                masker.mask_img_.data.parts["left"].shape, dtype=bool
            )
            mask_right = masker.mask_img_.data.parts["right"].astype(bool)
            hemi_empty = not np.any(mask_right.ravel())

        if hemi_empty:
            continue

        single_hemi_mask = new_img_like(
            effect_maps, {"left": mask_left, "right": mask_right}
        )
        single_hemi_masker = SurfaceMasker(
            mask_img=single_hemi_mask, standardize=None
        ).fit()

        target_vars = single_hemi_masker.transform(effect_maps)

        # Perform massively univariate analysis with permuted OLS
        outputs: dict[str, Any] = permuted_ols(
            tested_var,
            target_vars,
            confounding_vars=confounding_vars,
            model_intercept=model_intercept,
            n_perm=n_perm,
            two_sided_test=two_sided_test,
            random_state=random_state,
            n_jobs=n_jobs,
            verbose=max(0, verbose - 1),
            masker=single_hemi_masker,
            threshold=threshold,
            tfce=tfce,
        )

        for k in [
            "logp_max_t",
            "t",
            "logp_max_size",
            "logp_max_mass",
            "size",
            "mass",
        ]:
            if k in [
                "logp_max_size",
                "logp_max_mass",
                "size",
                "mass",
            ] and (threshold is None or not tfce):
                continue
            tmp = single_hemi_masker.inverse_transform(np.ravel(outputs[k]))
            data[k][hemi] = tmp.data.parts[hemi]

    neg_log10_vfwe_pvals_img = new_img_like(effect_maps, data["logp_max_t"])

    if threshold is None:  # and (not tfce)
        return neg_log10_vfwe_pvals_img

    t_img = new_img_like(effect_maps, data["t"])

    out = {
        "t": t_img,
        "logp_max_t": neg_log10_vfwe_pvals_img,
    }

    # TODO when implementing TFCE
    # if tfce:
    #     out["tfce"] = masker.inverse_transform(np.ravel(outputs["tfce"]))
    #     out["logp_max_tfce"] = masker.inverse_transform(
    #         np.ravel(outputs["logp_max_tfce"]),
    #     )

    include = []
    # TODO when implementing TFCE
    # if tfce:
    #     include.extend(["tfce", "logp_max_tfce"])
    if threshold is not None:
        include.extend(["logp_max_size", "logp_max_mass", "size", "mass"])
    for k in include:
        out[k] = new_img_like(effect_maps, data[k])

    return out
