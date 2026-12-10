"""Transformer for computing ROI signals."""

import warnings
from copy import deepcopy
from typing import Any, ClassVar, Literal

import numpy as np
from nibabel import Nifti1Image
from sklearn.base import ClassNamePrefixFeaturesOutMixin
from sklearn.utils.estimator_checks import check_is_fitted

from nilearn._utils.docs import fill_doc
from nilearn._utils.helpers import is_matplotlib_installed
from nilearn._utils.logger import find_stack_level
from nilearn._utils.niimg import (
    apply_mask_to_maps_img,
    find_non_empty_maps,
)
from nilearn._utils.param_validation import (
    check_parameter_in_allowed,
)
from nilearn.image import (
    check_niimg,
    clean_img,
    get_data,
    index_img,
    new_img_like,
    resample_img,
)
from nilearn.image.image import check_same_fov
from nilearn.maskers._mixin import _MaskerReportDefaults
from nilearn.maskers._utils import compute_middle_image
from nilearn.maskers.base_masker import (
    BaseMasker,
    check_displayed_maps,
    filter_and_extract,
    mask_logger,
    sanitize_displayed_maps,
)
from nilearn.masking import load_mask_img
from nilearn.nilearn_typing import (
    ColormapLike,
    DataFrameLike,
    Detrend,
    DType,
    HighPass,
    LowPass,
    MemoryLevel,
    MemoryLike,
    NiimgLike,
    Signals,
    SingleConfound,
    SmoothingFwhm,
    Standardize,
    StandardizeConfounds,
    Tr,
    Verbose,
)


class _ExtractionFunctor:
    func_name = "nifti_maps_masker_extractor"

    def __init__(self, maps_img_, mask_img_):
        self.maps_img_ = maps_img_
        self.mask_img_ = mask_img_

    def __call__(self, imgs):
        from nilearn.regions import signal_extraction

        return signal_extraction.img_to_signals_maps(
            imgs,
            self.maps_img_,
            mask_img=self.mask_img_,
        )


@fill_doc
class NiftiMapsMasker(ClassNamePrefixFeaturesOutMixin, BaseMasker):
    """Class for extracting data from Niimg-like objects \
       using maps of potentially overlapping brain regions.

    NiftiMapsMasker is useful when data from overlapping volumes should be
    extracted (contrarily to :class:`nilearn.maskers.NiftiLabelsMasker`).

    Use case:
    summarize brain signals from large-scale networks
    obtained by prior PCA or :term:`ICA`.

    .. note::
        Inf or NaN present in the given input images are automatically
        put to zero rather than considered as missing data.

    For more details on the definitions of maps in Nilearn,
    see the :ref:`region` section.

    Parameters
    ----------
    maps_img : 4D niimg-like object or None, default=None
        See :ref:`extracting_data`.
        Set of continuous maps. One representative time course per map is
        extracted using least square regression.

    mask_img : 3D niimg-like object or None, default=None
        See :ref:`extracting_data`.
        Mask to apply to regions before extracting signals.

    allow_overlap : :obj:`bool`, default=True
        If False, an error is raised if the maps overlaps (ie at least two
        maps have a non-zero value for the same voxel).

    %(smoothing_fwhm)s

    %(standardize_none)s

    %(standardize_confounds)s

    high_variance_confounds : :obj:`bool`, default=False
        If True, high variance confounds are computed on provided image with
        :func:`nilearn.image.high_variance_confounds` and default parameters
        and regressed out.

    %(detrend)s

    %(low_pass)s

    %(high_pass)s

    %(t_r)s

    %(dtype)s

    resampling_target : {"data", "mask", "maps", None}, default="data"
        Defines which image gives the final shape/size.

        - ``"data"`` means that the atlas is resampled
          to the shape of the data if needed
        - ``"mask"`` means that the ``maps_img`` and images provided
          to ``fit()`` are
          resampled to the shape and affine of ``mask_img``
        - ``"maps"`` means the ``mask_img`` and images provided
          to ``fit()`` are
          resampled to the shape and affine of ``maps_img``
        - ``None`` means no resampling: if shapes and affines do not match,
          a :obj:`ValueError` is raised.

    %(memory)s

    %(memory_level)s

    %(verbose0)s

    reports : :obj:`bool`, default=True
        If set to True, data is saved in order to produce a report.

    %(cmap)s
        default="CMRmap_r"
        Only relevant for the report figures.

    %(clean_args)s

        .. nilearn_versionadded:: 0.12.0

    Attributes
    ----------
    %(clean_args_)s

    maps_img_ : :obj:`nibabel.nifti1.Nifti1Image`
        The maps mask of the data.

    %(nifti_mask_img_)s

    memory_ : joblib memory cache

    n_elements_ : :obj:`int`
        The number of overlapping maps in the mask.
        This is equivalent to the number of volumes in the mask image.

        .. nilearn_versionadded:: 0.9.2

    See Also
    --------
    nilearn.maskers.NiftiMasker
    nilearn.maskers.NiftiLabelsMasker

    Notes
    -----
    If resampling_target is set to "maps", every 3D image processed by
    transform() will be resampled to the shape of maps_img. It may lead to a
    very large memory consumption if the voxel number in maps_img is large.
    """

    _REPORT_DEFAULTS: ClassVar[_MaskerReportDefaults] = {
        "description": (
            "This report shows the spatial maps provided to the mask."
        ),
        "number_of_maps": 0,
    }
    _template_name = "body_nifti_maps_masker.jinja"

    # memory and memory_level are used by CacheMixin.

    def __init__(
        self,
        maps_img: NiimgLike | None = None,
        mask_img: NiimgLike | None = None,
        allow_overlap: bool = True,
        smoothing_fwhm: SmoothingFwhm = None,
        standardize: Standardize = None,
        standardize_confounds: StandardizeConfounds = True,
        high_variance_confounds: bool = False,
        detrend: Detrend = False,
        low_pass: LowPass = None,
        high_pass: HighPass = None,
        t_r: Tr = None,
        dtype: DType = None,
        resampling_target: Literal["data", "mask", "maps"] | None = "data",
        memory: MemoryLike = None,
        memory_level: MemoryLevel = 0,
        verbose: Verbose = 0,
        reports: bool = True,
        cmap: ColormapLike = "CMRmap_r",
        clean_args: dict[str, Any] | None = None,
    ):
        self.maps_img = maps_img
        self.mask_img = mask_img

        # Maps Masker parameter
        self.allow_overlap = allow_overlap

        # Parameters for image.smooth
        self.smoothing_fwhm = smoothing_fwhm

        # Parameters for clean()
        self.standardize = standardize
        self.standardize_confounds = standardize_confounds
        self.high_variance_confounds = high_variance_confounds
        self.detrend = detrend
        self.low_pass = low_pass
        self.high_pass = high_pass
        self.t_r = t_r
        self.dtype = dtype
        self.clean_args = clean_args

        # Parameters for resampling
        self.resampling_target = resampling_target

        # Parameters for joblib
        self.memory = memory
        self.memory_level = memory_level
        self.verbose = verbose

        self.reports = reports
        self.cmap = cmap

        self._reset_report()

    def _run_report_checks(self, **kwargs):
        super()._run_report_checks(**kwargs)

        if self._has_report_data():
            displayed_maps = kwargs.get("displayed_maps", 10)
            check_displayed_maps(displayed_maps)

            maps_image = self._reporting_data["maps_image"]
            n_maps = get_data(maps_image).shape[-1]

            self, maps_to_be_displayed = sanitize_displayed_maps(
                self, displayed_maps, n_maps
            )

            self._report_content["number_of_maps"] = n_maps
            self._report_content["displayed_maps"] = maps_to_be_displayed

            img = self._reporting_data["images"]

            if img is None:
                msg = (
                    f"No image provided to fit in {self.__class__.__name__}. "
                    "Plotting only spatial maps for reporting."
                )
                self._append_report_warning(msg)

            elif self._reporting_data["dim"] == 5:
                msg = (
                    "A list of 4D subject images were provided to fit. "
                    "Only first subject is shown in the report."
                )
                self._append_report_warning(msg)

    def _load_report_displays(self) -> list:
        """Return a list of all displays to be rendered.

        Returns
        -------
        displays : :obj:`list`
            A list of all displays to be rendered.
        """
        if not self._has_report_data():
            return [None]

        return self._create_figure_for_report()

    def _create_figure_for_report(self) -> list:
        """Generate figure to include in the report.

        Returns
        -------
        list of :class:`~matplotlib.figure.Figure` or None
        """
        if not is_matplotlib_installed():
            return [None]

        from nilearn.plotting import (
            cm,
            find_xyz_cut_coords,
            plot_img,
            plot_stat_map,
        )

        maps_image = self._reporting_data["maps_image"]

        maps_to_be_displayed = self._report_content["displayed_maps"]

        img = self._reporting_data["images"]

        embedded_images = []

        for component in maps_to_be_displayed:
            if img is None:
                display = plot_stat_map(
                    index_img(maps_image, component),
                    cmap=cm.black_blue,  # type: ignore[attr-defined]
                )
            else:
                # Find the cut coordinates
                cut_coords = find_xyz_cut_coords(
                    index_img(maps_image, component)
                )
                display = plot_img(
                    img,
                    cut_coords=cut_coords,
                    black_bg=False,
                    cmap=self.cmap,
                )
                display.add_overlay(
                    index_img(maps_image, component),
                    cmap=cm.black_blue,  # type: ignore[attr-defined]
                )
            embedded_images.append(display)
            display.close()

        return embedded_images

    def _fit(self, imgs=None):
        check_parameter_in_allowed(
            self.resampling_target,
            ("mask", "maps", "data", None),
            "resampling_target",
        )

        if self.mask_img is None and self.resampling_target == "mask":
            raise ValueError(
                "resampling_target has been set to 'mask' but no mask "
                "has been provided.\n"
                "Set resampling_target to something else or provide a mask."
            )

        # Load images
        maps_img = self.maps_img
        if hasattr(self, "_maps_img"):
            # This is for RegionExtractor that first modifies
            # maps_img before passing to its parent fit method.
            maps_img = self._maps_img

        mask_logger("load_regions", maps_img, verbose=self.verbose)

        self.maps_img_ = deepcopy(maps_img)
        self.maps_img_ = check_niimg(self.maps_img_, atleast_4d=True)
        self.maps_img_ = clean_img(
            self.maps_img_,
            detrend=False,
            standardize=None,
            ensure_finite=True,
        )

        # Drop empty maps so that later steps
        # only report maps removed by resampling or masking.
        maps_data = get_data(self.maps_img_)
        non_empty_maps = find_non_empty_maps(maps_data)
        if len(non_empty_maps) == 0:
            raise ValueError("maps_img contains no map.")

        empty_maps = set(range(maps_data.shape[-1])).difference(non_empty_maps)
        if empty_maps:
            warnings.warn(
                "The following maps are empty and were removed: "
                f"{empty_maps}. "
                f"Out of {maps_data.shape[-1]} maps, the "
                "map image only contains "
                f"{len(non_empty_maps)} non-empty maps.",
                stacklevel=find_stack_level(),
            )
            self.maps_img_ = new_img_like(
                self.maps_img_, maps_data[..., sorted(non_empty_maps)]
            )

        if imgs is not None:
            imgs_ = check_niimg(imgs)

        # Check shapes and affines for resample.
        if self.resampling_target is None:
            images = {"maps": self.maps_img_}
            if self.mask_img_ is not None:
                images["mask"] = self.mask_img_
            if imgs is not None:
                images["data"] = imgs_
            check_same_fov(raise_error=True, **images)

        ref_img = None
        if self.resampling_target == "data":
            if imgs is not None:
                ref_img = imgs_
            else:
                # TODO (nilearn >= 0.17.0) change to an exception
                warnings.warn(
                    (
                        "resampling_target='data' was requested "
                        "but no image was passed at fit time. "
                        "To avoid this warning, "
                        "either change the resamping target "
                        "or pass image to the fit method. "
                        "This warning will become an exception "
                        "in version 0.17.0. "
                    ),
                    stacklevel=2,
                    category=FutureWarning,
                )
        elif self.resampling_target == "mask":
            ref_img = self.mask_img_
        elif self.resampling_target == "maps":
            ref_img = self.maps_img_

        if ref_img is not None:
            if self.resampling_target != "maps" and not check_same_fov(
                ref_img, self.maps_img_
            ):
                mask_logger("resample_regions", verbose=self.verbose)

                maps_before = find_non_empty_maps(get_data(self.maps_img_))

                with warnings.catch_warnings():
                    # in case all voxel maps contains same value,
                    # it will be seen as a binary image
                    # silence warnings for this
                    # as user cannot change the interpolation type
                    warnings.filterwarnings(
                        action="ignore",
                        category=UserWarning,
                        message=(
                            "Resampling binary images "
                            "with continuous or linear interpolation"
                        ),
                    )
                    self.maps_img_ = self._cache(resample_img)(
                        self.maps_img_,
                        interpolation="linear",
                        target_shape=ref_img.shape[:3],
                        target_affine=ref_img.affine,
                    )

                    maps_after = find_non_empty_maps(get_data(self.maps_img_))

                    maps_diff = maps_before.difference(maps_after)

                    # Raising a warning if any map is emptied by resampling
                    if maps_diff:
                        if len(maps_after) == 0:
                            raise ValueError(
                                "No map left after resampling maps_img."
                            )

                        warnings.warn(
                            "After resampling the maps image, "
                            "maps with the following indices were "
                            f"removed: {maps_diff}. "
                            f"Out of {len(maps_before)} maps, the "
                            "resampled map image only contains "
                            f"{len(maps_after)} non-empty maps.",
                            stacklevel=find_stack_level(),
                        )
                        self.maps_img_ = new_img_like(
                            self.maps_img_,
                            get_data(self.maps_img_)[..., sorted(maps_after)],
                        )

            if self.mask_img_ is not None and not check_same_fov(
                ref_img, self.mask_img_
            ):
                mask_logger("resample_mask", verbose=self.verbose)

                self.mask_img_ = resample_img(
                    self.mask_img_,
                    target_affine=ref_img.affine,
                    target_shape=ref_img.shape[:3],
                    interpolation="nearest",
                    copy=True,
                )

                # Just check that the mask is valid
                load_mask_img(self.mask_img_)

        # We have the case of resampling_target == "data"
        # but no image was passed at fit time
        # we still need to put the mask and the maps on the same grid
        elif (
            self.resampling_target == "data"
            and imgs is None
            and self.mask_img_ is not None
            and not check_same_fov(self.maps_img_, self.mask_img_)
        ):
            mask_logger("resample_mask", verbose=self.verbose)

            self.mask_img_ = resample_img(
                self.mask_img_,
                target_affine=self.maps_img_.affine,
                target_shape=self.maps_img_.shape[:3],
                interpolation="nearest",
                copy=True,
            )

            # Just check that the mask is valid
            load_mask_img(self.mask_img_)

        # Mask and maps are now on the same grid:
        # drop the maps that are fully excluded by the mask
        # so that n_elements_ does not change at transform time.
        if self.mask_img_ is not None:
            maps_data, _, _ = apply_mask_to_maps_img(
                self.mask_img_, self.maps_img_
            )
            self.maps_img_ = new_img_like(self.maps_img_, maps_data)

        self._report_content["reports_at_fit_time"] = self.reports
        if self.reports:
            self._reporting_data = {
                "maps_image": self.maps_img_,
                "mask": self.mask_img_,
                "dim": None,
                "images": imgs,
            }
            if imgs is not None:
                imgs, dims = compute_middle_image(imgs)
                self._reporting_data["images"] = imgs
                self._reporting_data["dim"] = dims

        # The number of elements is equal to the number of volumes
        self.n_elements_ = self.maps_img_.shape[3]

        mask_logger("fit_done", verbose=self.verbose)

        return self

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "maps_img_") and hasattr(self, "n_elements_")

    @fill_doc
    def fit_transform(
        self,
        imgs,
        y: None = None,
        confounds: SingleConfound
        | DataFrameLike
        | list[SingleConfound | DataFrameLike]
        | None = None,
        sample_mask=None,
    ) -> Signals:
        """Prepare and perform signal extraction.

        Parameters
        ----------
        imgs : 3D/4D Niimg-like object
            See :ref:`extracting_data`.
            Images to process.
            If a 3D niimg is provided, a 1D array is returned.

        %(y_dummy)s

        %(confounds_clean_img)s

        %(sample_mask)s

            .. nilearn_versionadded:: 0.8.0

        Returns
        -------
        %(signals_transform_nifti)s
        """
        del y
        return self.fit(imgs).transform(
            imgs, confounds=confounds, sample_mask=sample_mask
        )

    @fill_doc
    def transform_single_imgs(
        self,
        imgs,
        confounds: SingleConfound
        | DataFrameLike
        | list[SingleConfound | DataFrameLike]
        | None = None,
        sample_mask=None,
    ):
        """Extract signals from a single 4D niimg.

        Parameters
        ----------
        imgs : 3D/4D Niimg-like object
            See :ref:`extracting_data`.
            Images to process.

        %(confounds_clean_img)s

        %(sample_mask)s

            .. nilearn_versionadded:: 0.8.0

        Returns
        -------
        %(signals_transform_nifti)s
        """
        check_is_fitted(self)

        # imgs passed at transform time may be different
        # from those passed at fit time.
        # So it may be needed to resample mask and maps,
        # if 'data' is the resampling target.
        # We handle the resampling of maps and mask separately because the
        # affine of the maps and mask images should not impact the extraction
        # of the signal.
        #
        # Any resampling of the mask or maps is not 'kept' after transform,
        # to avoid modifying the masker after fit.
        #
        # If the resampling target is different,
        # then resampling was already done at fit time
        # (e.g resampling of the mask image to the maps image
        # if the target was 'maps'),
        # or resampling of the data will be done at extract time.

        mask_img_ = self.mask_img_
        maps_img_ = self.maps_img_

        imgs_ = check_niimg(imgs, atleast_4d=True)

        if self.resampling_target is None:
            images = {"maps": maps_img_, "data": imgs_}
            if mask_img_ is not None:
                images["mask"] = mask_img_
            check_same_fov(raise_error=True, **images)
        elif self.resampling_target == "maps":
            ref_img = self.maps_img_
            if not check_same_fov(ref_img, imgs_):
                warnings.warn(
                    (
                        "Resampling images at transform time...\n"
                        "To avoid this warning, make sure to resample the "
                        "images you want to transform to the shape of the "
                        "maps or set resampling_target to 'data'."
                    ),
                    stacklevel=find_stack_level(),
                )
        elif self.resampling_target == "data":
            ref_img = imgs_

            if not check_same_fov(ref_img, maps_img_):
                warnings.warn(
                    (
                        "Resampling maps at transform time...\n"
                        "To avoid this warning, make sure to pass the images "
                        "you want to transform to fit() first, "
                        "or directly use fit_transform()."
                    ),
                    stacklevel=find_stack_level(),
                )
                with warnings.catch_warnings():
                    # in case all voxel maps contains same value,
                    # it will be seen as a binary image
                    # silence warnings for this
                    # as user cannot change the interpolation type
                    warnings.filterwarnings(
                        action="ignore",
                        category=UserWarning,
                        message=(
                            "Resampling binary images "
                            "with continuous or linear interpolation"
                        ),
                    )
                    maps_img_ = self._cache(resample_img)(
                        self.maps_img_,
                        interpolation="linear",
                        target_shape=ref_img.shape[:3],
                        target_affine=ref_img.affine,
                    )
                    maps_data = get_data(maps_img_)
                    if np.all(maps_data == 0):
                        raise ValueError(
                            "No map left after resampling maps_img."
                        )

            if self.mask_img_ is not None and not check_same_fov(
                ref_img,
                self.mask_img_,
            ):
                warnings.warn(
                    (
                        "Resampling mask at transform time...\n"
                        "To avoid this warning, make sure to pass the images "
                        "you want to transform to fit() first, "
                        "or directly use fit_transform()."
                    ),
                    stacklevel=find_stack_level(),
                )
                mask_img_ = self._cache(resample_img)(
                    self.mask_img_,
                    interpolation="nearest",
                    target_shape=ref_img.shape[:3],
                    target_affine=ref_img.affine,
                )

        if not self.allow_overlap:
            # Check if there is an overlap.

            # If float, we set low values to 0
            data = get_data(maps_img_)
            dtype = data.dtype
            if dtype.kind == "f":
                data[data < np.finfo(dtype).eps] = 0.0

            # Check the overlaps
            if np.any(np.sum(data > 0.0, axis=3) > 1):
                raise ValueError(
                    "Overlap detected in the maps. The overlap may be "
                    "due to the atlas itself or possibly introduced by "
                    "resampling."
                )

        target_dtype = self._get_target_dtype(imgs_)

        # Remove imgs_ from memory before loading the same image
        # in filter_and_extract.
        del imgs_

        target_shape = None
        target_affine = None
        if self.resampling_target != "data":
            target_shape = maps_img_.shape[:3]
            target_affine = maps_img_.affine

        params = self._get_masker_params(ignore=["resampling_target"])
        params["target_shape"] = target_shape
        params["target_affine"] = target_affine
        params["clean_kwargs"] = self.clean_args_

        sklearn_output_config = getattr(self, "_sklearn_output_config", None)

        region_signals, extracted_maps = self._cache(
            filter_and_extract,
            ignore=["verbose", "memory", "memory_level"],
        )(
            # Images
            imgs,
            _ExtractionFunctor(
                maps_img_,
                mask_img_,
            ),
            # Pre-treatments
            params,
            confounds=confounds,
            sample_mask=sample_mask,
            # Caching
            memory=self.memory_,
            memory_level=self.memory_level,
            # kwargs
            verbose=self.verbose,
            sklearn_output_config=sklearn_output_config,
        )

        # we update some attributes
        # that may have been changed by resampling or masking
        if len(extracted_maps) != self.n_elements_:
            warnings.warn(
                (
                    "Due to masking/resampling done at transform time, "
                    "more maps were dropped. "
                    "The extracted data will not have the shape "
                    "expected by 'inverse_transform()'. "
                    "To avoid this issue use 'fit_transform()'."
                ),
                stacklevel=find_stack_level(),
            )

        # if target_dtype is still None, self.dtype is None: no explicit
        # dtype was requested, so keep the dtype produced by the
        # extraction/cleaning pipeline (e.g. float after standardize)
        # instead of forcing it back to the source image's dtype.
        return (
            region_signals
            if target_dtype is None
            else region_signals.astype(target_dtype)
        )

    @fill_doc
    def inverse_transform(self, region_signals: Signals) -> Nifti1Image:
        """Compute :term:`voxel` signals from region signals.

        Any mask given at initialization is taken into account.

        Parameters
        ----------
        %(region_signals_inv_transform)s

        Returns
        -------
        %(img_inv_transform_nifti)s
        """
        from nilearn.regions import signal_extraction

        check_is_fitted(self)

        region_signals = self._check_array(region_signals)

        mask_logger("inverse_transform", verbose=self.verbose)

        img = signal_extraction.signals_to_img_maps(
            region_signals,
            self.maps_img_,
            mask_img=self.mask_img_,
        )

        img = self._post_process_inverse_transform(region_signals, img)

        return img
