"""Extract data from a SurfaceImage, averaging over atlas regions."""

import warnings
from copy import deepcopy
from typing import Any, ClassVar, Self

import numpy as np
from scipy import ndimage
from sklearn.utils.estimator_checks import check_is_fitted

from nilearn import DEFAULT_SEQUENTIAL_CMAP
from nilearn._utils.docs import fill_doc
from nilearn._utils.helpers import is_matplotlib_installed
from nilearn._utils.logger import find_stack_level
from nilearn._utils.masker_validation import (
    check_compatibility_mask_and_images,
)
from nilearn._utils.param_validation import (
    check_params,
    check_reduction_strategy,
)
from nilearn.image import mean_img
from nilearn.maskers._mixin import (
    _LabelMaskerMixin,
    _MaskerReportDefaults,
)
from nilearn.maskers.base_masker import _BaseSurfaceMasker, mask_logger
from nilearn.nilearn_typing import (
    ColormapLike,
    DataFrameLike,
    Detrend,
    DType,
    HighPass,
    LowPass,
    MemoryLevel,
    MemoryLike,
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
from nilearn.surface.surface import (
    SurfaceImage,
    at_least_2d,
    check_surf_img,
    get_data,
)
from nilearn.surface.utils import check_polymesh_equal


def signals_to_surf_img_labels(
    signals: np.ndarray,
    labels: np.ndarray,
    labels_img: SurfaceImage,
    background_label=0,
) -> SurfaceImage:
    """Transform signals to surface image labels."""
    labels = labels[labels != background_label]

    data = {}
    for part_name, labels_part in labels_img.data.parts.items():
        data[part_name] = np.zeros(
            (labels_part.shape[0], signals.shape[0]),
            dtype=signals.dtype,
        )
        for label_idx, label in enumerate(labels):
            data[part_name][labels_part == label] = signals[:, label_idx].T
    return SurfaceImage(mesh=labels_img.mesh, data=data)


@fill_doc
class SurfaceLabelsMasker(_LabelMaskerMixin, _BaseSurfaceMasker):
    """Extract data from a SurfaceImage, averaging over atlas regions.

    .. nilearn_versionadded:: 0.11.0

    Parameters
    ----------
    labels_img : :obj:`~nilearn.surface.SurfaceImage` object
        Region definitions, as one image of labels.
        The data for each hemisphere
        is of shape (n_vertices_per_hemisphere, n_regions).

    labels : :obj:`list` of :obj:`str`, default=None
        Mutually exclusive with ``lut``.
        Labels corresponding to the labels image.
        This is used to improve reporting quality if provided.

        "Background" can be included in this list of labels
        to denote which values in the image should be considered
        background value.

        .. warning::
            If the labels are not be consistent with the label values
            provided through ``labels_img``,
            excess labels will be dropped,
            and missing labels will be labeled ``'unknown'``.

    %(masker_lut)s

    background_label : :obj:`int` or :obj:`float`, default=0
        Label used in labels_img to represent background.

        .. warning::

            This value must be consistent with label values
            and image provided.

    mask_img : :obj:`~nilearn.surface.SurfaceImage` object or None, \
            default=None
        Mask to apply to labels_img before extracting signals. Defines the \
        overall area of the brain to consider. The data for each \
        hemisphere is of shape (n_vertices_per_hemisphere, n_regions).

    %(smoothing_fwhm)s
        This parameter is not implemented yet.

    %(standardize_none)s

    %(standardize_confounds)s

    %(detrend)s

    high_variance_confounds : :obj:`bool`, default=False
        If True, high variance confounds are computed on provided image with
        :func:`nilearn.image.high_variance_confounds` and default parameters
        and regressed out.

    %(low_pass)s

    %(high_pass)s

    %(t_r)s

    %(dtype)s

        ..versionadded:: 0.14.0

    %(memory)s

    %(memory_level1)s

    %(verbose0)s

    %(strategy)s

    reports : :obj:`bool`, default=True
        If set to True, data is saved in order to produce a report.

    %(cmap)s
        default="inferno"
        Only relevant for the report figures.

    %(clean_args)s

    Attributes
    ----------
    %(clean_args_)s

    labels_img_ : :obj:`nibabel.nifti1.Nifti1Image`
        The labels image after fitting.
        If a mask_img was used,
        then masked vertices will have the background value.

    lut_ : :obj:`pandas.DataFrame`
        Look-up table derived from the ``labels`` or ``lut``
        or from the values of the label image.

    mask_img_ : A 1D binary :obj:`~nilearn.surface.SurfaceImage` or None.
        The mask of the data.
        If no ``mask_img`` was passed at masker construction,
        then ``mask_img_`` is ``None``, otherwise
        is the resulting binarized version of ``mask_img``
        where each vertex is ``True`` if all values across samples
        (for example across timepoints) is finite value different from 0.

    memory_ : joblib memory cache
    """

    _REPORT_DEFAULTS: ClassVar[_MaskerReportDefaults] = {
        "description": (
            "This report shows the input surface image overlaid "
            "with the outlines of the mask. "
            "We recommend to inspect the report for the overlap "
            "between the mask and the input image. "
        ),
        "n_vertices": {},
        "number_of_regions": 0,
    }

    def __init__(
        self,
        labels_img: SurfaceImage | None = None,
        labels: list[str] | None = None,
        lut: TableLike | None = None,
        background_label: int | float = 0,
        mask_img: SurfaceImage | None = None,
        smoothing_fwhm: SmoothingFwhm = None,
        standardize: Standardize = None,
        standardize_confounds: StandardizeConfounds = True,
        detrend: Detrend = False,
        high_variance_confounds: bool = False,
        low_pass: LowPass = None,
        high_pass: HighPass = None,
        t_r: Tr = None,
        dtype: DType = None,
        memory: MemoryLike = None,
        memory_level: MemoryLevel = 1,
        verbose: Verbose = 0,
        strategy: ReductionStrategy = "mean",
        reports: bool = True,
        cmap: ColormapLike = DEFAULT_SEQUENTIAL_CMAP,
        clean_args: dict[str, Any] | None = None,
    ):
        self.labels_img = labels_img
        self.labels = labels
        self.lut = lut
        self.background_label = background_label
        self.mask_img = mask_img
        self.smoothing_fwhm = smoothing_fwhm
        self.standardize = standardize
        self.standardize_confounds = standardize_confounds
        self.high_variance_confounds = high_variance_confounds
        self.detrend = detrend
        self.low_pass = low_pass
        self.high_pass = high_pass
        self.t_r = t_r
        self.dtype = dtype
        self.memory = memory
        self.memory_level = memory_level
        self.verbose = verbose
        self.reports = reports
        self.strategy = strategy
        self.cmap = cmap
        self.clean_args = clean_args

        self._reset_report()

    @fill_doc
    def fit(self, imgs=None, y: None = None) -> Self:
        """Prepare signal extraction from regions.

        Parameters
        ----------
        imgs : :obj:`~nilearn.surface.SurfaceImage` object or None, \
               default=None

        %(y_dummy)s

        Returns
        -------
        SurfaceLabelsMasker object
        """
        del y
        check_params(self.__dict__)
        self._check_dtype()

        # Reset report
        # in case where the masker was previously fitted
        self._reset_report()

        if imgs is not None:
            mask_logger("load_data", img=imgs, verbose=self.verbose)

            self._check_imgs(imgs)
            check_surf_img(imgs)

            if isinstance(imgs, SurfaceImage) and any(
                hemi.ndim > 2 for hemi in imgs.data.parts.values()
            ):
                raise ValueError(
                    "should only be SurfaceImage should 1D or 2D."
                )
            elif hasattr(imgs, "__iter__"):
                for i, x in enumerate(imgs):
                    x.data._check_n_samples(1, f"imgs[{i}]")

        return self._fit(imgs)

    def _fit(self, imgs):
        """Keep private to call it with MultiSurfaceLabelsMasker too."""
        check_reduction_strategy(self.strategy)

        if self.labels_img is None:
            raise ValueError(
                "Please provide a labels_img to the masker. For example, "
                "masker = SurfaceLabelsMasker(labels_img=labels_img)"
            )

        if self.labels and self.lut is not None:
            raise ValueError(
                "Pass either labels or a lookup table (lut) to the masker, "
                "but not both."
            )

        if np.all(get_data(self.labels_img) == self.background_label):
            raise ValueError("Image has no label.")

        self._fit_cache()

        mask_logger("load_regions", self.labels_img, verbose=self.verbose)

        self.labels_img_ = deepcopy(self.labels_img)

        self.mask_img_ = self._load_mask(imgs)
        if self.mask_img_ is not None:
            check_polymesh_equal(self.labels_img_.mesh, self.mask_img.mesh)

            # apply mask to label image
            for k in self.labels_img_.data.parts:
                mask = self.mask_img_.data.parts[k]
                self.labels_img_.data.parts[k][np.logical_not(mask)] = (
                    self.background_label
                )

            labels_after_mask = {
                int(x) for x in np.unique(get_data(self.labels_img_))
            }
            if labels_after_mask == {self.background_label}:
                raise ValueError("Image has no label left after masking.")

            labels_before_mask = {
                int(x) for x in np.unique(get_data(self.labels_img))
            }

            labels_diff = labels_before_mask - labels_after_mask
            if labels_diff:
                warnings.warn(
                    "After applying mask to the labels image, "
                    "the following labels were "
                    f"removed: {labels_diff}. "
                    f"Out of {len(labels_before_mask)} labels, the "
                    "masked labels image only contains "
                    f"{len(labels_after_mask)} labels "
                    "(including background).",
                    stacklevel=find_stack_level(),
                )

        self.lut_ = self._generate_lut()

        if self.clean_args is None:
            self.clean_args_ = {}
        else:
            self.clean_args_ = self.clean_args

        self._report_content["reports_at_fit_time"] = self.reports
        if self.reports:
            for part in self.labels_img_.data.parts:
                self._report_content["n_vertices"][part] = (
                    self.labels_img_.mesh.parts[part].n_vertices
                )

            self._reporting_data = self._generate_reporting_data()

        mask_logger("fit_done", verbose=self.verbose)

        return self

    def _generate_reporting_data(self):
        for part in self.labels_img_.data.parts:
            size = []
            relative_size = []

            table = self.lut_.copy()

            part_data = self.labels_img_.data.parts[part]
            n_non_background_vertices = np.sum(
                part_data != self.background_label
            )

            for _, row in table.iterrows():
                n_vertices = part_data == row["index"]
                size.append(n_vertices.sum())
                tmp = n_vertices.sum() / n_non_background_vertices * 100
                relative_size.append(f"{tmp:.2}")

            table["size"] = size
            table["relative size"] = relative_size

            self._report_content["summary"][part] = table

        return {
            "labels_image": self.labels_img_,
            "images": None,
        }

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "lut_") and hasattr(self, "mask_img_")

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
        """Extract signals from surface object.

        Parameters
        ----------
        imgs : imgs : :obj:`~nilearn.surface.SurfaceImage` object or \
              iterable of :obj:`~nilearn.surface.SurfaceImage`
            Images to process.
            Mesh and data for both hemispheres.

        %(confounds_clean_img)s

        %(sample_mask)s

        Returns
        -------
        %(signals_transform_surface)s
        """
        check_is_fitted(self)

        check_compatibility_mask_and_images(self.labels_img_, imgs)
        check_polymesh_equal(self.labels_img_.mesh, imgs.mesh)

        if isinstance(imgs, SurfaceImage) and any(
            hemi.ndim > 2 for hemi in imgs.data.parts.values()
        ):
            raise ValueError("SurfaceImage should only be 1D or 2D.")
        elif hasattr(imgs, "__iter__"):
            for i, x in enumerate(imgs):
                x.data._check_n_samples(1, f"imgs[{i}]")

        imgs = at_least_2d(imgs)

        imgs = self._smooth(imgs)

        img_data = get_data(imgs)

        target_datatype = (
            np.float32 if img_data.dtype == np.float32 else np.float64
        )

        img_data = img_data.astype(target_datatype)

        n_samples = 1 if len(img_data.shape) == 1 else img_data.shape[1]

        region_signals = np.ndarray(
            (n_samples, self.n_elements_), dtype=target_datatype
        )
        # adapted from nilearn.regions.signal_extraction.img_to_signals_labels
        # iterate over time points and apply reduction function over labels.
        labels_data = get_data(self.labels_img_)

        index = self.labels_
        if self.background_label in index:
            index.pop(index.index(self.background_label))

        reduction_function = getattr(ndimage, self.strategy)

        mask_logger("extracting", verbose=self.verbose)

        for n, sample in enumerate(np.rollaxis(img_data, -1)):
            tmp = np.asarray(
                reduction_function(sample, labels=labels_data, index=index)
            )
            region_signals[n] = tmp

        target_dtype = self._get_target_dtype(imgs)

        region_signals = self._clean(region_signals, confounds, sample_mask)

        # target_dtype is None: no explicit dtype was requested,
        # so keep the dtype produced by the extraction/cleaning pipeline
        # (e.g. float after standardize)
        # instead of forcing it back to the source image's dtype.
        return (
            region_signals
            if target_dtype is None
            else region_signals.astype(target_dtype)
        )

    @fill_doc
    def inverse_transform(self, signals: Signals) -> SurfaceImage:
        """Transform extracted signal back to surface image.

        Parameters
        ----------
        %(signals_inv_transform)s

        Returns
        -------
        %(img_inv_transform_surface)s
        """
        check_is_fitted(self)

        return_1D = hasattr(signals, "ndim") and signals.ndim < 2

        signals = self._check_array(signals)

        mask_logger("inverse_transform", verbose=self.verbose)

        imgs = signals_to_surf_img_labels(
            signals,
            np.asarray(self.labels_),
            self.labels_img_,
            self.background_label,
        )

        return self._post_process_inverse_transform(signals, imgs, return_1D)

    def _load_report_displays(self) -> str | None:
        """Load displays needed for report.

        Returns
        -------
        displays : :obj:`list`
            A list of all displays to be rendered.
        """
        # Handle the edge case where this function is called
        # without matplolib or
        # with a masker having report capabilities disabled
        if not is_matplotlib_installed() or not self._has_report_data():
            return None

        from nilearn.reporting.utils import figure_to_png_base64

        fig = self._create_figure_for_report()

        if not fig:
            return None

        return figure_to_png_base64(fig)

    def _create_figure_for_report(self) -> list:
        """Create a figure of the contours of label image.

        If transform() was applied to an image,
        this image is used as background
        on which the contours are drawn.

        Returns
        -------
        list of :class:`~matplotlib.figure.Figure` or None
        """
        roi_map = self._reporting_data["labels_image"]

        img = self._reporting_data["images"]
        vmin = None
        vmax = None
        if img:
            img = mean_img(img)
            vmin, vmax = img.data._get_min_max()

        return self._generate_figure(
            img, roi_map=roi_map, vmin=vmin, vmax=vmax
        )
