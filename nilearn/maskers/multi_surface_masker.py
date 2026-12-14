"""Extract data from multiple 2D surface objects."""

from typing import Any, Self

import numpy as np
from sklearn.utils.estimator_checks import check_is_fitted

from nilearn import DEFAULT_SEQUENTIAL_CMAP
from nilearn._utils.docs import fill_doc
from nilearn._utils.masker_validation import (
    check_compatibility_mask_and_images,
)
from nilearn._utils.param_validation import check_params
from nilearn.maskers._mixin import _MultiMixin
from nilearn.maskers.base_masker import mask_logger
from nilearn.maskers.surface_masker import SurfaceMasker
from nilearn.nilearn_typing import (
    ColormapLike,
    DataFrameLike,
    Detrend,
    DType,
    HighPass,
    LowPass,
    MemoryLevel,
    MemoryLike,
    NJobs,
    SingleConfound,
    SmoothingFwhm,
    Standardize,
    StandardizeConfounds,
    Tr,
    Verbose,
)
from nilearn.surface.surface import SurfaceImage
from nilearn.surface.utils import check_polymesh_equal


@fill_doc
class MultiSurfaceMasker(_MultiMixin, SurfaceMasker):
    """Extract time-series from multiple SurfaceImage objects.

    MultiSurfaceMasker is useful when dealing with image sets from multiple
    subjects.

    .. versionadded:: 0.13.0

    Parameters
    ----------
    mask_img : :obj:`~nilearn.surface.SurfaceImage` or None, default=None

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

    %(n_jobs)s

    %(verbose0)s

    reports : :obj:`bool`, default=True
        If set to True, data is saved in order to produce a report.

    %(cmap)s
        default="inferno"
        Only relevant for the report figures.

    %(clean_args)s

    Attributes
    ----------
    %(clean_args_)s

    mask_img_ : A 1D binary :obj:`~nilearn.surface.SurfaceImage`
        The mask of the data, or the one computed from ``imgs`` passed to fit.
        If a ``mask_img`` is passed at masker construction,
        then ``mask_img_`` is the resulting binarized version of it
        where each vertex is ``True`` if all values across samples
        (for example across timepoints) is finite value different from 0.

    memory_ : joblib memory cache

    n_elements_ : :obj:`int` or None
        number of vertices included in mask
    """

    def __init__(
        self,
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
        n_jobs: NJobs = 1,
        verbose: Verbose = 0,
        reports: bool = True,
        cmap: ColormapLike = DEFAULT_SEQUENTIAL_CMAP,
        clean_args: dict[str, Any] | None = None,
    ):
        super().__init__(
            # Mask is provided or computed
            mask_img=mask_img,
            smoothing_fwhm=smoothing_fwhm,
            standardize=standardize,
            standardize_confounds=standardize_confounds,
            high_variance_confounds=high_variance_confounds,
            detrend=detrend,
            low_pass=low_pass,
            high_pass=high_pass,
            t_r=t_r,
            dtype=dtype,
            memory=memory,
            memory_level=memory_level,
            verbose=verbose,
            reports=reports,
            cmap=cmap,
            clean_args=clean_args,
        )
        self.n_jobs = n_jobs

    @fill_doc
    def fit(self, imgs=None, y: None = None) -> Self:
        """Prepare signal extraction from regions.

        Parameters
        ----------
        imgs : :obj:`~nilearn.surface.SurfaceImage` or \
              :obj:`list` of :obj:`~nilearn.surface.SurfaceImage` or \
              :obj:`tuple` of :obj:`~nilearn.surface.SurfaceImage` or None, \
              default = None
            Mesh and data for both hemispheres.

        %(y_dummy)s

        Returns
        -------
        SurfaceMasker object
        """
        del y
        check_params(self.__dict__)
        self._check_dtype()

        # Reset report
        # in case where the masker was previously fitted
        self._reset_report()

        if imgs is not None:
            self._check_imgs(imgs)

        return self._fit(imgs)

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
        """Extract signals from fitted surface object.

        Parameters
        ----------
        imgs : imgs : :obj:`~nilearn.surface.SurfaceImage` object or \
              iterable of :obj:`~nilearn.surface.SurfaceImage`
            Images to process.
            Mesh and data for both hemispheres/parts.

        %(confounds_clean_img)s

        %(sample_mask)s

        Returns
        -------
        %(signals_transform_surface)s
        """
        check_is_fitted(self)

        check_compatibility_mask_and_images(self.mask_img_, imgs)
        check_polymesh_equal(self.mask_img_.mesh, imgs.mesh)

        if isinstance(imgs, SurfaceImage) and any(
            hemi.ndim > 2 for hemi in imgs.data.parts.values()
        ):
            raise ValueError("should only be SurfaceImage should 1D or 2D.")
        elif hasattr(imgs, "__iter__"):
            for i, x in enumerate(imgs):
                x.data._check_n_samples(1, f"imgs[{i}]")

        imgs = self._smooth(imgs)

        if self.reports:
            self._reporting_data["images"] = imgs

        mask_logger("extracting", verbose=self.verbose)

        output = np.empty((1, self.n_elements_))
        if len(imgs.shape) == 2:
            output = np.empty((imgs.shape[1], self.n_elements_))
        for part_name, (start, stop) in self._slices.items():
            mask = self.mask_img_.data.parts[part_name].ravel()
            output[:, start:stop] = imgs.data.parts[part_name][mask].T

        target_dtype = self._get_target_dtype(imgs)

        output = self._clean(output, confounds, sample_mask)

        # target_dtype is None: no explicit dtype was requested,
        # so keep the dtype produced by the extraction/cleaning pipeline
        # (e.g. float after standardize)
        # instead of forcing it back to the source image's dtype.
        return output if target_dtype is None else output.astype(target_dtype)
