"""Transformer for computing ROI signals."""

import warnings
from copy import deepcopy
from typing import Any, ClassVar, Literal

import numpy as np
import pandas as pd
from nibabel import Nifti1Image
from sklearn.utils.estimator_checks import check_is_fitted

from nilearn._utils.docs import fill_doc
from nilearn._utils.helpers import is_matplotlib_installed
from nilearn._utils.logger import find_stack_level
from nilearn._utils.niimg import safe_get_data
from nilearn._utils.param_validation import (
    check_parameter_in_allowed,
    check_reduction_strategy,
)
from nilearn.image import (
    check_niimg,
    check_niimg_3d,
    get_data,
    load_img,
    resample_img,
)
from nilearn.image.image import check_same_fov
from nilearn.maskers._mixin import (
    _LabelMaskerMixin,
    _MaskerReportDefaults,
)
from nilearn.maskers._utils import compute_middle_image
from nilearn.maskers.base_masker import (
    BaseMasker,
    filter_and_extract,
    mask_logger,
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
    ReductionStrategy,
    Signals,
    SingleConfound,
    SmoothingFwhm,
    Standardize,
    StandardizeConfounds,
    TableLike,
    Tr,
    Verbose,
)
from nilearn.reporting.mixin import DEFAULT_ENGINE


class _ExtractionFunctor:
    func_name = "nifti_labels_masker_extractor"

    def __init__(
        self,
        labels_img,
        background_label,
        strategy,
        mask_img,
    ):
        self.labels_img = labels_img
        self.background_label = background_label
        self.strategy = strategy
        self.mask_img = mask_img

    def __call__(self, imgs):
        from nilearn.regions.signal_extraction import img_to_signals_labels

        signals, labels, masked_labels_img = img_to_signals_labels(
            imgs,
            self.labels_img,
            background_label=self.background_label,
            strategy=self.strategy,
            mask_img=self.mask_img,
        )
        return signals, (labels, masked_labels_img)


@fill_doc
class NiftiLabelsMasker(_LabelMaskerMixin, BaseMasker):
    """Class for extracting data from Niimg-like objects \
       using labels of non-overlapping brain regions.

    NiftiLabelsMasker is useful when data from non-overlapping volumes should
    be extracted (contrarily to :class:`nilearn.maskers.NiftiMapsMasker`).

    Use case:
    summarize brain signals from clusters that were obtained by prior
    K-means or Ward clustering.

    For more details on the definitions of labels in Nilearn,
    see the :ref:`region` section.

    Parameters
    ----------
    labels_img : Niimg-like object or None, default=None
        See :ref:`extracting_data`.
        Region definitions, as one image of labels.

    labels : :obj:`list` of :obj:`str`, or None, default=None
        Full labels corresponding to the labels image.
        This is used to improve reporting quality if provided.
        Mutually exclusive with ``lut``.

        "Background" can be included in this list of labels
        to denote which values in the image should be considered
        background value.

        .. warning::
            The labels must be consistent with the label values
            provided through ``labels_img``.
            If too many labels are passed,
            a warning is thrown and extra labels are dropped.
            If too few labels are passed,
            extra regions will get the 'unknown' label.

    %(masker_lut)s

    background_label : :obj:`int` or :obj:`float`, default=0
        Label used in labels_img to represent background.

        .. warning:::

            This value must be consistent with label values and image provided.

    mask_img : Niimg-like object or None, default=None
        See :ref:`extracting_data`.
        Mask to apply to regions before extracting signals.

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

    resampling_target : {"data", "labels", None}, default="data"
        Defines which image gives the final shape/size.

        - ``"data"`` means the atlas is resampled
          to the shape of the data if needed.
        - ``"labels"`` means that the ``mask_img`` and images provided
          to ``fit()`` are resampled to the shape and affine of ``labels_img``.
        - ``None`` means no resampling:
          if shapes and affines do not match, a :obj:`ValueError` is raised.

    %(memory)s

    %(memory_level1)s

    %(verbose0)s

    %(strategy)s

    reports : :obj:`bool`, default=True
        If set to True, data is saved in order to produce a report.

    %(cmap)s
        default=None
        Only relevant for the report figures.

        When using ``"matplotlib"`` as an engine to create reports,
        ``cmap`` will be used for the background image:
        in this case, if ``None`` is passed, then the ``"CMRmap_r"`` colormap
        will be used for the background image.
        When using ``"brainsprite"`` as an engine to create reports,
        ``cmap`` will be used for the label image:
        in this case, if ``None`` is passed, then the ``"tab20"`` colormap
        will be used for the label image.

    %(clean_args)s

        .. nilearn_versionadded:: 0.12.0

    Attributes
    ----------
    %(clean_args_)s

    labels_img_ : :obj:`nibabel.nifti1.Nifti1Image`
        The labels image,
        resampled to the data (if ``resampling_target="data"``)
        and with the mask applied (if any).
        The region in ``labels_img_``
        that takes the value ``region_ids_[i]``
        is used to compute the signal in ``region_signal[:, i]``.

    lut_ : :obj:`pandas.DataFrame`
        Look-up table derived from the ``labels`` or ``lut``
        or from the values of the label image.

    %(nifti_mask_img_)s

    memory_ : joblib memory cache

    See Also
    --------
    nilearn.maskers.NiftiMasker
    """

    _REPORT_DEFAULTS: ClassVar[_MaskerReportDefaults] = {
        "description": (
            "This report shows the regions defined by the labels of the mask."
        ),
        "number_of_regions": 0,
    }
    _template_name = "body_nifti_labels_masker.jinja"

    _allowed_engines = (DEFAULT_ENGINE, "brainsprite")

    def __init__(
        self,
        labels_img: NiimgLike | None = None,
        labels: list[str] | None = None,
        lut: TableLike | None = None,
        background_label: int | float = 0,
        mask_img: NiimgLike | None = None,
        smoothing_fwhm: SmoothingFwhm = None,
        standardize: Standardize = None,
        standardize_confounds: StandardizeConfounds = True,
        high_variance_confounds: bool = False,
        detrend: Detrend = False,
        low_pass: LowPass = None,
        high_pass: HighPass = None,
        t_r: Tr = None,
        dtype: DType = None,
        resampling_target: Literal["data", "labels"] | None = "data",
        memory: MemoryLike = None,
        memory_level: MemoryLevel = 1,
        verbose: Verbose = 0,
        strategy: ReductionStrategy = "mean",
        reports: bool = True,
        cmap: ColormapLike = None,
        clean_args: dict[str, Any] | None = None,
    ):
        self.labels_img = labels_img
        self.background_label = background_label

        self.labels = labels
        self.lut = lut

        self.mask_img = mask_img

        # Parameters for smooth_array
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

        # Parameters for reports
        self.reports = reports
        self.cmap = cmap

        self.strategy = strategy

        self._reset_report()

    @property
    def _region_id_name(self):
        """Return dictionary used to store region names and
        the corresponding region ids as keys.
        """
        check_is_fitted(self)
        lut = self.lut_
        return (
            lut.loc[lut["name"] != "Background"]
            .set_index("index")["name"]
            .to_dict()
        )

    def _post_masking_atlas(self, visualize=False):
        """
        Find the masked atlas before transform and return it.

        Also return the removed region ids and names.
        if visualize is True, plot the masked atlas.
        """
        labels_data = safe_get_data(self.labels_img_, ensure_finite=True)
        labels_data = labels_data.copy()
        mask_data = safe_get_data(self.mask_img_, ensure_finite=True)
        mask_data = mask_data.copy()
        region_ids_before_masking = np.unique(labels_data).tolist()
        # apply the mask to the atlas
        labels_data[np.logical_not(mask_data)] = self.background_label
        region_ids_after_masking = np.unique(labels_data).tolist()
        masked_atlas = Nifti1Image(
            labels_data.astype(np.int32), self.labels_img_.affine
        )
        removed_region_ids = [
            region_id
            for region_id in region_ids_before_masking
            if region_id not in region_ids_after_masking
        ]
        removed_region_names = [
            self._region_id_name[region_id]
            for region_id in removed_region_ids
            if region_id != self.background_label
        ]
        display = None
        if visualize:
            from nilearn.plotting import plot_roi

            display = plot_roi(masked_atlas, title="Masked atlas")

        return masked_atlas, removed_region_ids, removed_region_names, display

    def _run_report_checks(self, **kwargs):

        super()._run_report_checks(**kwargs)

        if self._has_report_data():
            img = self._reporting_data["images"]

            if img is None:
                msg = (
                    f"No image provided to fit in {self.__class__.__name__}. "
                    "Plotting ROIs of label image on the "
                    "MNI152Template for reporting."
                )
                self._append_report_warning(msg)

            elif self._reporting_data["dim"] == 5:
                msg = (
                    "A list of 4D subject images were provided to fit. "
                    "Only first subject is shown in the report."
                )
                self._append_report_warning(msg)

    def _load_report_displays(self):
        """Return a figure to be rendered.

        Returns
        -------
        :class:`~matplotlib.figure.Figure` or None
        """
        if not self._has_report_data():
            return None

        labels_image = self._reporting_data["labels_image"]

        table = self.lut_.copy()

        table = table[["index", "name"]]

        table["index"] = table["index"].astype(int)

        table = table.rename(
            columns={"name": "region name", "index": "label value"}
        )

        labels_image = load_img(labels_image, dtype="int32")
        labels_image_data = get_data(labels_image)
        labels_image_affine = labels_image.affine

        voxel_volume = np.abs(np.linalg.det(labels_image_affine[:3, :3]))

        new_columns: dict[str, Any] = {
            "size (in mm^3)": [],
            "relative size (in %)": [],
        }
        for label in table["label value"].to_list():
            size = len(labels_image_data[labels_image_data == label])
            new_columns["size (in mm^3)"].append(round(size * voxel_volume))

            new_columns["relative size (in %)"].append(
                round(
                    size
                    / len(
                        labels_image_data[
                            labels_image_data != self.background_label
                        ]
                    )
                    * 100,
                    2,
                )
            )

        table = pd.concat([table, pd.DataFrame(new_columns)], axis=1)

        table = table[table["label value"] != self.background_label]

        self._report_content["summary"] = table
        self._report_content["number_of_regions"] = self.n_elements_

        return self._create_figure_for_report(labels_image)

    def _create_figure_for_report(self, labels_image):
        """Generate figure to include in the report.

        Returns
        -------
        list of :class:`~matplotlib.figure.Figure` or None
        """
        cmap = self.cmap

        if (
            self._report_content.get("engine") is not None
            and self._report_content["engine"] == "brainsprite"
        ):
            bg_img = self._reporting_data["images"]
            if bg_img is None:
                from nilearn.plotting.image.utils import load_anat

                bg_img, _, _, _ = load_anat()
            stat_map_img = self._reporting_data["labels_image"]

            if cmap is None:
                cmap = "tab20"

            self._create_brainsprite(
                bg_img=bg_img, stat_map_img=stat_map_img, cmap=cmap
            )
            return None

        if not is_matplotlib_installed():
            return None

        import matplotlib.pyplot as plt

        from nilearn.plotting import find_xyz_cut_coords, plot_img, plot_roi

        # compute the cut coordinates on the label image in case
        # we have a functional image
        cut_coords = find_xyz_cut_coords(
            labels_image, activation_threshold=0.5
        )

        img = self._reporting_data["images"]

        if cmap is None:
            cmap = "CMRmap_r"

        # If we have a func image to show in the report, use it
        if img is not None:
            display = plot_img(
                img,
                cut_coords=cut_coords,
                black_bg=False,
                cmap=cmap,
            )
            plt.close()
            display.add_contours(labels_image, filled=False, linewidths=3)

        # Otherwise, simply plot the ROI of the label image
        # and give a warning to the user
        else:
            display = plot_roi(labels_image)
            plt.close()

        # If we have a mask, show its contours
        if self._reporting_data["mask"] is not None:
            display.add_contours(
                self._reporting_data["mask"],
                filled=False,
                colors="g",
                linewidths=3,
            )

        return display

    def _fit(self, imgs=None):
        check_reduction_strategy(self.strategy)
        check_parameter_in_allowed(
            self.resampling_target,
            ("labels", "data", None),
            "resampling_target",
        )

        mask_logger("load_regions", self.labels_img, verbose=self.verbose)

        self.labels_img_ = deepcopy(self.labels_img)
        self.labels_img_ = check_niimg_3d(self.labels_img_)

        if self.labels:
            if self.lut is not None:
                raise ValueError(
                    "Pass either labels "
                    "or a lookup table (lut) to the masker, "
                    "but not both."
                )
            self._check_labels()
            if "background" in self.labels:
                idx = self.labels.index("background")
                self.labels[idx] = "Background"

        if np.all(get_data(self.labels_img_) == self.background_label):
            raise ValueError("Image has no label.")

        self.lut_ = self._generate_lut()
        self._original_region_ids = self.lut_["index"].to_list()

        imgs_ = (
            check_niimg(imgs, atleast_4d=True) if imgs is not None else None
        )
        ref_img = self._resample_at_fit(imgs_)
        self._apply_mask_to_labels(ref_img)
        self._filter_lut_to_surviving_labels()
        self._set_report_data_at_fit(imgs)

        mask_logger("fit_done", verbose=self.verbose)

        return self

    def _resample_at_fit(self, imgs_):
        """Handle resampling of labels and mask at fit time."""
        if self.resampling_target is None:
            images = {"labels": self.labels_img_}
            if self.mask_img_ is not None:
                images["mask"] = self.mask_img_
            if imgs_ is not None:
                images["data"] = imgs_
            check_same_fov(raise_error=True, **images)
            return self.labels_img_

        ref_img = None
        if self.resampling_target == "data":
            if imgs_ is not None:
                ref_img = imgs_
            else:
                warnings.warn(
                    (
                        "resampling_target='data' was requested "
                        "but no image was passed at fit time. "
                        "To avoid this warning, "
                        "either change the resampling target "
                        "or pass image to the fit method. "
                        "This warning will become an exception "
                        "in version 0.17.0."
                    ),
                    stacklevel=find_stack_level(),
                    category=FutureWarning,
                )
        elif self.resampling_target == "labels":
            ref_img = self.labels_img_

        if (
            self.resampling_target == "data"
            and imgs_ is not None
            and not check_same_fov(imgs_, self.labels_img_)
        ):
            mask_logger("resample_regions", verbose=self.verbose)
            self.labels_img_ = self._resample_labels(imgs_)

        if (
            self.mask_img_ is not None
            and ref_img is not None
            and not check_same_fov(ref_img, self.mask_img_)
        ):
            mask_logger("resample_mask", verbose=self.verbose)
            self.mask_img_ = self._cache(resample_img, func_memory_level=2)(
                self.mask_img_,
                interpolation="nearest",
                target_shape=ref_img.shape[:3],
                target_affine=ref_img.affine,
            )
            load_mask_img(self.mask_img_)

        return ref_img

    def _apply_mask_to_labels(self, ref_img):
        """Apply mask_img_ to labels_img_ if present on reference grid."""
        # TODO (nilearn >= 0.17.0)
        # ref_img cannot be None anymore once passing no image at fit time
        # with resampling_target='data' raises an error.
        if self.mask_img_ is None or ref_img is None:
            return

        labels_data = safe_get_data(
            self.labels_img_, ensure_finite=True
        ).copy()
        mask_data = safe_get_data(self.mask_img_, ensure_finite=True).astype(
            bool
        )
        labels_before_mask = {int(label) for label in np.unique(labels_data)}
        labels_data[~mask_data] = self.background_label
        labels_after_mask = {int(label) for label in np.unique(labels_data)}
        labels_diff = labels_before_mask.difference(labels_after_mask)

        if labels_diff:
            if len(labels_after_mask) <= 1:
                raise ValueError(
                    "No label left after applying mask to the labels image."
                )
            warnings.warn(
                "After applying mask to the labels image, "
                "the following labels were removed: "
                f"{labels_diff}. "
                f"Out of {len(labels_before_mask)} labels, the "
                "masked labels image only contains "
                f"{len(labels_after_mask)} labels "
                "(including background).",
                stacklevel=find_stack_level(),
            )
        self.labels_img_ = Nifti1Image(
            labels_data.astype(np.int32), self.labels_img_.affine
        )

    def _filter_lut_to_surviving_labels(self):
        """Filter self.lut_ to only contain
        surviving labels in labels_img_.
        """
        labels_surviving = set(np.unique(safe_get_data(self.labels_img_)))
        surviving_non_bg = [
            x
            for x in self._original_region_ids
            if x in labels_surviving and x != self.background_label
        ]
        if self.background_label in labels_surviving:
            desired_order = [self.background_label, *surviving_non_bg]
        else:
            desired_order = surviving_non_bg

        mask = self.lut_["index"].isin(desired_order)
        filtered_lut = self.lut_[mask]
        self.lut_ = (
            filtered_lut.set_index("index").loc[desired_order].reset_index()
        )

    def _set_report_data_at_fit(self, imgs):
        """Initialize reporting data at fit time."""
        self._report_content["reports_at_fit_time"] = self.reports
        if not self.reports:
            return

        self._reporting_data = {
            "labels_image": self.labels_img_,
            "mask": self.mask_img_,
            "dim": None,
            "images": imgs,
        }
        if imgs is not None:
            mid_imgs, dims = compute_middle_image(imgs)
            self._reporting_data["images"] = mid_imgs
            self._reporting_data["dim"] = dims

    def _check_labels(self):
        """Check labels.

        - checks that labels is a list of strings.
        """
        labels = self.labels
        if not isinstance(labels, list):
            raise TypeError(
                f"'labels' must be a list. Got: {labels.__class__.__name__}",
            )
        if not all(isinstance(x, str) for x in labels):
            types_labels = {x.__class__.__name__ for x in labels}
            raise TypeError(
                "All elements of 'labels' must be a string.\n"
                f"Got a list of {types_labels}",
            )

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
        """Prepare and perform signal extraction from regions.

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

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "labels_img_") and hasattr(self, "lut_")

    @property
    def region_atlas_(self) -> Nifti1Image:
        """Return regions definition as labels after applying the mask.

        The labels correspond to the indices in ``region_ids_``.
        The region in ``region_atlas_``
        that takes the value ``region_ids_[i]``
        is used to compute the signal in ``region_signal[:, i]``.

        .. nilearn_versionadded:: 0.15.0

        .. nilearn_deprecated:: 0.15.0

            ``region_atlas_`` is deprecated
            and will be removed in Nilearn 0.17.0.
            Use ``labels_img_`` instead.
        """
        # TODO (nilearn >= 0.17.0) remove this property
        check_is_fitted(self)
        warnings.warn(
            (
                "'region_atlas_' is deprecated "
                "and will be removed in Nilearn 0.17.0.\n"
                "Use 'labels_img_' instead."
            ),
            category=FutureWarning,
            stacklevel=find_stack_level(),
        )
        return self.labels_img_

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
        # So it may be needed to resample mask and labels,
        # if 'data' is the resampling target.
        # We handle the resampling of labels and mask separately because the
        # affine of the labels and mask images should not impact the extraction
        # of the signal.
        #
        # Any resampling of the mask or labels is not 'kept' after transform,
        # to avoid modifying the masker after fit.
        #
        # If the resampling target is different,
        # then resampling was already done at fit time
        # (e.g resampling of the mask image to the labels image
        # if the target was 'labels'),
        # or resampling of the data will be done at extract time.
        labels_img_ = self.labels_img_
        mask_img_ = self.mask_img_
        if self.resampling_target == "data":
            imgs_ = check_niimg(imgs, atleast_4d=True)
            if not check_same_fov(
                imgs_,
                labels_img_,
            ):
                warnings.warn(
                    (
                        "Resampling labels at transform time...\n"
                        "To avoid this warning, make sure to pass the images "
                        "you want to transform to fit() first, "
                        "or directly use fit_transform()."
                    ),
                    stacklevel=find_stack_level(),
                )
                labels_img_ = self._resample_labels(imgs_)

            if (mask_img_ is not None) and (
                not check_same_fov(
                    imgs_,
                    mask_img_,
                )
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
                mask_img_ = self._cache(resample_img, func_memory_level=2)(
                    mask_img_,
                    interpolation="nearest",
                    target_shape=imgs_.shape[:3],
                    target_affine=imgs_.affine,
                )
                labels_data = get_data(labels_img_)
                mask_data = get_data(mask_img_).astype(bool)
                masked_labels_data = labels_data[mask_data, ...]
                if np.all(masked_labels_data == 0):
                    raise ValueError(
                        "No label left after applying mask "
                        "to the labels image."
                    )

            # Remove imgs_ from memory before loading the same image
            # in filter_and_extract.
            del imgs_

        target_shape = None
        target_affine = None
        if self.resampling_target == "labels":
            imgs_ = check_niimg(imgs, atleast_4d=True)
            if not check_same_fov(labels_img_, imgs_):
                warnings.warn(
                    (
                        "Resampling images at transform time...\n"
                        "To avoid this warning, make sure to resample the "
                        "images you want to transform to the shape of the "
                        "maps or set resampling_target to 'data'."
                    ),
                    stacklevel=find_stack_level(),
                )
            del imgs_

            target_shape = labels_img_.shape[:3]
            target_affine = labels_img_.affine

        params = self._get_masker_params(ignore=["resampling_target"])
        params["target_shape"] = target_shape
        params["target_affine"] = target_affine
        params["clean_kwargs"] = self.clean_args_

        sklearn_output_config = getattr(self, "_sklearn_output_config", None)

        region_signals, (ids, _) = self._cache(
            filter_and_extract,
            ignore=["verbose", "memory", "memory_level"],
        )(
            # Images
            imgs,
            _ExtractionFunctor(
                labels_img_,
                self.background_label,
                self.strategy,
                mask_img_,
            ),
            # Pre-processing
            params,
            confounds=confounds,
            sample_mask=sample_mask,
            # Caching
            memory=self.memory_,
            memory_level=self.memory_level,
            verbose=self.verbose,
            sklearn_output_config=sklearn_output_config,
        )

        if len(ids) != self.n_elements_:
            warnings.warn(
                (
                    "Due to masking/resampling done at transform time, "
                    "more labels were dropped. "
                    "The extracted data will not have the shape "
                    "expected by 'inverse_transform()'. "
                    "To avoid this issue use 'fit_transform()'."
                ),
                stacklevel=find_stack_level(),
            )

        imgs = load_img(imgs)

        target_dtype = self._get_target_dtype(imgs)

        # target_dtype is None: no explicit dtype was requested,
        # so keep the dtype produced by the extraction/cleaning pipeline
        # (e.g. float after standardize)
        # instead of forcing it back to the source image's dtype.
        return (
            region_signals
            if target_dtype is None
            else region_signals.astype(target_dtype)
        )

    def _resample_labels(self, imgs_):
        labels_before_resampling = set(
            np.unique(safe_get_data(self.labels_img_))
        )
        labels_img_ = self._cache(resample_img, func_memory_level=2)(
            self.labels_img_,
            interpolation="nearest",
            target_shape=imgs_.shape[:3],
            target_affine=imgs_.affine,
        )

        # labels_after_resampling also include the background value,
        # so its minimum value should be 1
        labels_after_resampling = set(np.unique(safe_get_data(labels_img_)))
        # (using <= for some weird edge cases
        # where we would not even get some background voxels)
        if len(labels_after_resampling) <= 1:
            raise ValueError(
                "No label left after resampling the labels image."
            )
        if labels_diff := labels_before_resampling.difference(
            labels_after_resampling
        ):
            warnings.warn(
                "After resampling the label image to the data image, "
                f"the following labels were removed: {labels_diff}. "
                "Label image only contains "
                f"{len(labels_after_resampling)} labels "
                "(including background).",
                stacklevel=find_stack_level(),
            )

        return labels_img_

    @fill_doc
    def inverse_transform(self, signals: Signals) -> Nifti1Image:
        """Compute :term:`voxel` signals from region signals.

        Any mask given at initialization is taken into account.

        .. nilearn_versionchanged:: 0.9.2

            This method now supports 1D arrays, which will produce 3D images.

        Parameters
        ----------
        %(signals_inv_transform)s

        Returns
        -------
        %(img_inv_transform_nifti)s
        """
        from nilearn.regions import signal_extraction

        check_is_fitted(self)

        signals = self._check_array(signals)

        mask_logger("inverse_transform", verbose=self.verbose)

        img = signal_extraction.signals_to_img_labels(
            signals,
            self.labels_img_,
            mask_img=None,
            background_label=self.background_label,
        )

        img = self._post_process_inverse_transform(signals, img)

        return img
