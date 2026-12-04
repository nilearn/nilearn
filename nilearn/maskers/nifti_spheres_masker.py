"""Transformer for computing seeds signals.

Mask nifti images by spherical volumes for seed-region analyses
"""

import contextlib
import numbers
import warnings
from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np
from nibabel import Nifti1Image
from scipy import sparse
from sklearn import neighbors
from sklearn.base import ClassNamePrefixFeaturesOutMixin
from sklearn.utils.estimator_checks import check_is_fitted

from nilearn._utils.docs import fill_doc
from nilearn._utils.helpers import is_matplotlib_installed
from nilearn._utils.logger import find_stack_level
from nilearn._utils.niimg import img_data_dtype
from nilearn._utils.versions import sparray_context
from nilearn.datasets import load_mni152_template
from nilearn.image import load_img, resample_img
from nilearn.image.image import (
    check_niimg_3d,
    check_niimg_4d,
    safe_get_data,
)
from nilearn.image.resampling import coord_transform
from nilearn.maskers._mixin import _MaskerReportDefaults
from nilearn.maskers._utils import compute_middle_image
from nilearn.maskers.base_masker import (
    BaseMasker,
    check_displayed_maps,
    filter_and_extract,
    mask_logger,
    sanitize_displayed_maps,
)
from nilearn.masking import apply_mask_fmri, load_mask_img, unmask
from nilearn.nilearn_typing import (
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


def apply_mask_and_get_affinity(
    seeds, niimg, radius, allow_overlap, mask_img=None
):
    """Get only the rows which are occupied by sphere \
    at given seed locations and the provided radius.

    Rows are in target_affine and target_shape space.

    Parameters
    ----------
    seeds : :obj:`list` of triplets of coordinates in native space
        Seed definitions. List of coordinates of the seeds in the same space
        as target_affine.

    niimg : 3D/4D Niimg-like object
        See :ref:`extracting_data`.
        Images to process.
        If a 3D niimg is provided, a singleton dimension will be added to
        the output to represent the single scan in the niimg.

    radius : :obj:`float`
        Indicates, in millimeters, the radius for the sphere around the seed.

    allow_overlap : :obj:`bool`
        If False, a ValueError is raised if VOIs overlap

    mask_img : Niimg-like object or None, default=None
        Mask to apply to regions before extracting signals. If niimg is None,
        mask_img is used as a reference space in which the spheres 'indices are
        placed.

    Returns
    -------
    X : numpy.ndarray
        Signal for each brain voxel in the (masked) niimgs
        with shape: (number of scans, number of voxels).

    A : scipy.sparse.lil_matrix
        Contains the boolean indices for each sphere
        with shape: (number of seeds, number of voxels).
    """
    seeds = list(seeds)

    # Compute world coordinates of all in-mask voxels.
    if niimg is None:
        mask, affine = load_mask_img(mask_img)
        # Get coordinate for all voxels inside of mask
        mask_coords = np.asarray(np.nonzero(mask)).T.tolist()
        X = None

    elif mask_img is not None:
        affine = niimg.affine
        mask_img = check_niimg_3d(mask_img)
        mask_img = resample_img(
            mask_img,
            target_affine=affine,
            target_shape=niimg.shape[:3],
            interpolation="nearest",
        )
        mask, _ = load_mask_img(mask_img)
        mask_coords = list(zip(*np.where(mask != 0), strict=False))

        X = apply_mask_fmri(niimg, mask_img)

    else:
        affine = niimg.affine
        if np.isnan(np.sum(safe_get_data(niimg))):
            warnings.warn(
                "The imgs you have fed into fit_transform() contains NaN "
                "values which will be converted to zeroes.",
                stacklevel=find_stack_level(),
            )
            X = safe_get_data(niimg, True).reshape([-1, niimg.shape[3]]).T
        else:
            X = safe_get_data(niimg).reshape([-1, niimg.shape[3]]).T

        mask_coords = list(np.ndindex(niimg.shape[:3]))

    # For each seed, get coordinates of nearest voxel
    nearests = []
    for sx, sy, sz in seeds:
        nearest = np.round(coord_transform(sx, sy, sz, np.linalg.inv(affine)))
        nearest = nearest.astype(int)
        nearest = (nearest[0], nearest[1], nearest[2])
        try:
            nearests.append(mask_coords.index(nearest))
        except ValueError:
            nearests.append(None)

    mask_coords = np.asarray(list(zip(*mask_coords, strict=False)))
    mask_coords = coord_transform(
        mask_coords[0], mask_coords[1], mask_coords[2], affine
    )
    mask_coords = np.asarray(mask_coords).T

    clf = neighbors.NearestNeighbors(radius=radius)
    with sparray_context():
        A = clf.fit(mask_coords).radius_neighbors_graph(seeds)
    # older sklearn versions return a sparse matrix
    A = sparse.lil_array(A)
    for i, nearest in enumerate(nearests):
        if nearest is None:
            continue

        A[i, nearest] = True

    # Include the voxel containing the seed itself if not masked
    mask_coords = mask_coords.astype(int).tolist()
    for i, seed in enumerate(seeds):
        with contextlib.suppress(ValueError):  # if seed is not in the mask
            A[i, mask_coords.index(list(map(int, seed)))] = True

    sphere_sizes = np.asarray(A.tocsr().sum(axis=1)).ravel()
    empty_spheres = np.nonzero(sphere_sizes == 0)[0]
    if len(empty_spheres) != 0:
        raise ValueError(f"These spheres are empty: {empty_spheres}")

    if (not allow_overlap) and np.any(A.sum(axis=0) >= 2):
        raise ValueError("Overlap detected between spheres")

    return X, A


def _iter_signals_from_spheres(
    seeds, niimg, radius, allow_overlap, mask_img=None
):
    """Iterate over spheres.

    Parameters
    ----------
    seeds : :obj:`list` of triplets of coordinates in native space
        Seed definitions. List of coordinates of the seeds in the same space
        as the images (typically MNI or TAL).

    niimg : 3D/4D Niimg-like object
        See :ref:`extracting_data`.
        Images to process.
        If a 3D niimg is provided, a singleton dimension will be added to
        the output to represent the single scan in the niimg.

    radius : :obj:`float`
        Indicates, in millimeters, the radius for the sphere around the seed.

    allow_overlap : :obj:`bool`
        If False, an error is raised if the maps overlaps (ie at least two
        maps have a non-zero value for the same voxel).

    mask_img : Niimg-like object or None, default=None
        See :ref:`extracting_data`.
        Mask to apply to regions before extracting signals.
    """
    X, A = apply_mask_and_get_affinity(
        seeds, niimg, radius, allow_overlap, mask_img=mask_img
    )
    for row in A.rows:
        yield X[:, row]


class _ExtractionFunctor:
    func_name = "nifti_spheres_masker_extractor"

    def __init__(self, seeds_, radius, mask_img, allow_overlap, dtype):
        self.seeds_ = seeds_
        self.radius = radius
        self.mask_img = mask_img
        self.allow_overlap = allow_overlap
        self.dtype = dtype

    def __call__(self, imgs):
        n_seeds = len(self.seeds_)

        imgs = check_niimg_4d(imgs, dtype=self.dtype)

        signals = np.empty(
            (imgs.shape[3], n_seeds), dtype=img_data_dtype(imgs)
        )
        for i, sphere in enumerate(
            _iter_signals_from_spheres(
                self.seeds_,
                imgs,
                self.radius,
                self.allow_overlap,
                mask_img=self.mask_img,
            )
        ):
            signals[:, i] = np.mean(sphere, axis=1)

        return signals, None


@fill_doc
class NiftiSpheresMasker(ClassNamePrefixFeaturesOutMixin, BaseMasker):
    """Class for masking of Niimg-like objects using seeds.

    NiftiSpheresMasker is useful when data from given seeds should be
    extracted.

    Use case:
    summarize brain signals from seeds that were obtained from prior knowledge.

    Parameters
    ----------
    seeds : :obj:`tuple` or :obj:`list` of :obj:`tuple`, or None, \
            default=None
        Seed definitions. Triplet or list of triplets of coordinates
        of the seeds in the same space as the images (typically MNI or TAL).

        .. nilearn_versionchanged:: 0.15.0

            A single triplet of coordinates can be passed.

    radius : :obj:`float` | None, default=None
        Indicates, in millimeters, the radius for the sphere around the seed.
        By default signal is extracted on a single voxel.

    mask_img : Niimg-like object, default=None
        See :ref:`extracting_data`.
        Mask to apply to regions before extracting signals.

    allow_overlap : :obj:`bool`, default=False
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

    %(memory)s

    %(memory_level1)s

    %(verbose0)s

    reports : :obj:`bool`, default=True
         If set to True, data is saved in order to produce a report.

    %(clean_args)s

        .. nilearn_versionadded:: 0.12.0

    Attributes
    ----------
    %(clean_args_)s

    %(nifti_mask_img_)s

    memory_ : joblib memory cache

    n_elements_ : :obj:`int`
        The number of seeds in the masker.

        .. nilearn_versionadded:: 0.9.2

    seeds_ : :obj:`list` of :obj:`list`
        The coordinates of the seeds in the masker.

    See Also
    --------
    nilearn.maskers.NiftiMasker
    """

    _REPORT_DEFAULTS: ClassVar[_MaskerReportDefaults] = {
        "description": (
            "This report shows the regions defined "
            "by the spheres of the masker."
        ),
        "number_of_maps": 0,
    }
    _template_name = "body_nifti_spheres_masker.jinja"

    # memory and memory_level are used by CacheMixin.
    def __init__(
        self,
        seeds: Sequence[float]
        | Sequence[Sequence[float]]
        | np.ndarray
        | None = None,
        radius: float | None = None,
        mask_img: NiimgLike | None = None,
        allow_overlap: bool = False,
        smoothing_fwhm: SmoothingFwhm = None,
        standardize: Standardize = None,
        standardize_confounds: StandardizeConfounds = True,
        high_variance_confounds: bool = False,
        detrend: Detrend = False,
        low_pass: LowPass = None,
        high_pass: HighPass = None,
        t_r: Tr = None,
        dtype: DType = None,
        memory: MemoryLike = None,
        memory_level: MemoryLevel = 1,
        verbose: Verbose = 0,
        reports: bool = True,
        clean_args: dict[str, Any] | None = None,
    ):
        self.seeds = seeds
        self.mask_img = mask_img
        self.radius = radius
        self.allow_overlap = allow_overlap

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

        # Parameters for joblib
        self.memory = memory
        self.memory_level = memory_level

        # Parameters for reporting
        self.reports = reports
        self.verbose = verbose

        self._reset_report()

    def _run_report_checks(self, **kwargs):
        super()._run_report_checks(**kwargs)

        if self._has_report_data():
            displayed_spheres = kwargs.get("displayed_spheres", 10)
            check_displayed_maps(displayed_spheres, "displayed_spheres")

            seeds = self._reporting_data["seeds"]
            self._report_content["number_of_maps"] = len(seeds)

            self, spheres_to_be_displayed = sanitize_displayed_maps(
                self,
                displayed_spheres,
                len(seeds),
                var_name="sphere",
            )

            # offset spheres_to_be_displayed by 1
            # as the default image is a glass brain with all the spheres
            tmp = [0]
            tmp.extend((np.asarray(spheres_to_be_displayed) + 1).tolist())
            self._report_content["displayed_maps"] = tmp

            spheres_names = self.get_feature_names_out()
            self._report_content["name_maps"] = [""] + [
                f"Sphere {i + 1}<br>{spheres_names[i]}"
                for i in spheres_to_be_displayed
            ]

            img = self._reporting_data["images"]
            if img is None:
                msg = (
                    "No image provided to fit in NiftiSpheresMasker. "
                    "Spheres are plotted on top of the MNI152 template."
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

        seeds = self._reporting_data["seeds"]
        img = self._reporting_data["images"]
        if img is None:
            img = load_mni152_template()
            positions = seeds
        else:
            positions = [
                np.round(
                    coord_transform(
                        seed[0],
                        seed[1],
                        seed[2],
                        np.linalg.inv(img.affine),
                    )
                ).astype(int)
                for seed in seeds
            ]

        columns = [
            "seed number",
            "coordinates",
            "position",
            "radius",
            "size (in mm^3)",
            "size (in voxels)",
            "relative size (in %)",
        ]
        regions_summary: dict[str, Any] = {c: [] for c in columns}

        radius = 1.0 if self.radius is None else self.radius

        for idx, seed in enumerate(seeds):
            regions_summary["seed number"].append(idx)
            regions_summary["coordinates"].append(str(seed))
            regions_summary["position"].append(positions[idx])
            regions_summary["radius"].append(radius)
            regions_summary["size (in voxels)"].append("not implemented")
            regions_summary["size (in mm^3)"].append(
                round(4.0 / 3.0 * np.pi * radius**3, 2)
            )
            regions_summary["relative size (in %)"].append("not implemented")

        self._report_content["summary"] = regions_summary

        return self._create_figure_for_report()

    def _create_figure_for_report(self) -> list:
        """Generate figure to include in the report.

        Returns
        -------
        list of :class:`~matplotlib.figure.Figure` or None
        """
        if not is_matplotlib_installed():
            return [None]

        from nilearn.plotting import plot_img, plot_markers

        seeds = self._reporting_data["seeds"]
        radius = 1.0 if self.radius is None else self.radius

        display = plot_markers(
            [1 for _ in seeds], seeds, node_size=20 * radius, colorbar=False
        )
        embedded_images = [display]
        display.close()

        img = self._reporting_data["images"]
        if img is None:
            img = load_mni152_template()

        for idx, seed in enumerate(seeds):
            if idx + 1 in self._report_content["displayed_maps"]:
                display = plot_img(img, cut_coords=seed, cmap="gray")
                display.add_markers(
                    marker_coords=[seed],
                    marker_color="g",
                    marker_size=20 * radius,
                )
                embedded_images.append(display)
                display.close()

        assert len(embedded_images) == len(
            self._report_content["displayed_maps"]
        )

        return embedded_images

    def _fit(self, imgs):
        error = (
            "Seeds must be a triplet of coordinates "
            "or a list of triplets of coordinates in native space.\n"
        )

        if imgs is not None:
            if self.reports:
                if self.mask_img_ is not None:
                    resampl_imgs = self._cache(resample_img)(
                        imgs,
                        target_affine=self.mask_img_.affine,
                        copy=False,
                        interpolation="nearest",
                    )
                else:
                    resampl_imgs = imgs

                # Store 1 timepoint to pass to reporter
                resampl_imgs, _ = compute_middle_image(resampl_imgs)
        elif self.reports:  # imgs not provided to fit
            resampl_imgs = None

        if not hasattr(self.seeds, "__iter__"):
            raise ValueError(
                f"{error}Given seed list is of type: {type(self.seeds)}"
            )

        seeds = list(self.seeds)
        # Allow a single triplet of coordinates to be passed
        if len(seeds) == 3 and all(
            isinstance(x, numbers.Number) for x in seeds
        ):
            seeds = [seeds]
        if len(seeds) == 0:
            raise ValueError(f"{error}Got an empty list of seeds.")

        self.seeds_ = []
        # Check seeds and convert them to lists if needed
        for i, seed in enumerate(seeds):
            # Check the type first
            if not hasattr(seed, "__len__"):
                raise ValueError(
                    f"{error}Seed #{i} is not a valid triplet of coordinates. "
                    f"It is of type {seed.__class__.__name__}."
                )
            # Convert to list because it is easier to process
            seed = (
                seed.tolist() if isinstance(seed, np.ndarray) else list(seed)
            )
            # Check the length
            if len(seed) != 3:
                raise ValueError(
                    f"{error}Seed #{i} is of length {len(seed)} instead of 3."
                )

            self.seeds_.append(seed)

        self._report_content["reports_at_fit_time"] = self.reports
        if self.reports:
            self._reporting_data = {
                "seeds": self.seeds_,
                "mask": self.mask_img_,
                "images": resampl_imgs,
            }

        self.n_elements_ = len(self.seeds_)

        mask_logger("fit_done", verbose=self.verbose)

        return self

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
        return hasattr(self, "seeds_") and hasattr(self, "n_elements_")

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

        params = self._get_masker_params()
        params["clean_kwargs"] = self.clean_args_

        sklearn_output_config = getattr(self, "_sklearn_output_config", None)

        signals, _ = self._cache(
            filter_and_extract, ignore=["verbose", "memory", "memory_level"]
        )(
            imgs,
            _ExtractionFunctor(
                self.seeds_,
                self.radius,
                self.mask_img,
                self.allow_overlap,
                self.dtype,
            ),
            # Pre-processing
            params,
            confounds=confounds,
            sample_mask=sample_mask,
            dtype=self.dtype,
            sklearn_output_config=sklearn_output_config,
            # Caching
            memory=self.memory_,
            memory_level=self.memory_level,
            # kwargs
            verbose=self.verbose,
        )

        imgs = load_img(imgs)

        target_dtype = self._get_target_dtype(imgs)

        if target_dtype is not None:
            # if target_dtype is None here, self.dtype is None: no
            # explicit dtype was requested, so keep the dtype produced by
            # the extraction/cleaning pipeline (e.g. float after
            # standardize) instead of forcing it back to the source
            # image's dtype.
            signals = signals.astype(target_dtype)

        if self.n_elements_ == 1:
            return signals
        else:
            return np.atleast_1d(signals)

    def get_feature_names_out(self, input_features=None) -> list[str]:
        """Get output feature names for transformation.

        Parameters
        ----------
        input_features : default=None
            Only for sklearn API compatibility.
        """
        del input_features
        radius_suffix = ""
        if self.radius is not None:
            radius_suffix = f"; r={np.round(self.radius, decimals=1)}mm"
        check_is_fitted(self)
        seeds = np.round(np.asarray(self.seeds_), decimals=1)
        return [str(tuple(x)) + radius_suffix for x in seeds.tolist()]

    @fill_doc
    def inverse_transform(self, region_signals: Signals) -> Nifti1Image:
        """Compute :term:`voxel` signals from spheres signals.

        Any mask given at initialization is taken into account. Throws an error
        if ``mask_img==None``

        Parameters
        ----------
        %(region_signals_inv_transform)s

        Returns
        -------
        %(img_inv_transform_nifti)s
        """
        check_is_fitted(self)

        region_signals = self._check_array(region_signals)

        mask_logger("inverse_transform", verbose=self.verbose)

        if self.mask_img_ is not None:
            mask = check_niimg_3d(self.mask_img_)
        else:
            raise ValueError(
                "Please provide mask_img at initialization to "
                "provide a reference for the inverse_transform."
            )

        _, adjacency = apply_mask_and_get_affinity(
            self.seeds_, None, self.radius, self.allow_overlap, mask_img=mask
        )
        adjacency = adjacency.tocsr()
        # Compute overlap scaling for mean signal:
        if self.allow_overlap:
            n_adjacent_spheres = np.asarray(adjacency.sum(axis=0)).ravel()
            scale = 1 / np.maximum(1, n_adjacent_spheres)
            adjacency = adjacency @ sparse.diags_array(scale)

        img = (adjacency.T @ region_signals.T).T

        img = unmask(img, self.mask_img_)

        img = self._post_process_inverse_transform(region_signals, img)

        return img
