"""Utilities to compute and operate on brain masks."""

import numbers
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, get_args, overload

import numpy as np
from joblib import Parallel, delayed
from nibabel import Nifti1Image
from numpy.typing import ArrayLike
from scipy.ndimage import binary_dilation, binary_erosion

from nilearn._utils import logger
from nilearn._utils.cache_mixin import cache
from nilearn._utils.docs import fill_doc
from nilearn._utils.logger import find_stack_level
from nilearn._utils.ndimage import get_border_data, largest_connected_component
from nilearn._utils.niimg import ensure_finite_data, safe_get_data
from nilearn._utils.numpy_conversions import as_ndarray
from nilearn._utils.param_validation import check_params
from nilearn.datasets import (
    load_mni152_gm_template,
    load_mni152_template,
    load_mni152_wm_template,
)
from nilearn.exceptions import MaskWarning
from nilearn.image.image import (
    check_niimg,
    check_niimg_3d,
    check_same_fov,
    get_data,
    new_img_like,
    smooth_img,
)
from nilearn.image.resampling import resample_to_img
from nilearn.nilearn_typing import NiimgLike
from nilearn.surface.surface import SurfaceImage, find_surface_clusters
from nilearn.surface.surface import get_data as get_surface_data
from nilearn.surface.utils import check_polymesh_equal

__all__ = [
    "apply_mask",
    "compute_background_mask",
    "compute_brain_mask",
    "compute_epi_mask",
    "compute_multi_background_mask",
    "compute_multi_brain_mask",
    "compute_multi_epi_mask",
    "intersect_masks",
    "unmask",
]


@overload
def load_mask_img(
    mask_img: NiimgLike,
    allow_empty: bool = ...,
) -> tuple[np.ndarray, np.ndarray]: ...


@overload
def load_mask_img(
    mask_img: SurfaceImage,
    allow_empty: bool = ...,
) -> tuple[SurfaceImage, None]: ...


def load_mask_img(
    mask_img: NiimgLike | SurfaceImage,
    allow_empty: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[SurfaceImage, None]:
    """Check that a mask is valid.

    This checks if it contains two values including 0 and load it.

    Parameters
    ----------
    mask_img : Niimg-like object or a :obj:`~nilearn.surface.SurfaceImage`
        See :ref:`extracting_data`.
        The mask to check.

    allow_empty : :obj:`bool`, default=False
        Allow loading an empty mask (full of 0 values).

    Returns
    -------
    mask : :class:`numpy.ndarray` or :obj:`~nilearn.surface.SurfaceImage`
        Boolean version of the input.
        Returns a :class:`numpy.ndarray` if Niimg-like object
        was passed as input
        or :obj:`~nilearn.surface.SurfaceImage`
        if :obj:`~nilearn.surface.SurfaceImage` was passed as input.

    mask_affine : None or (4,4) array-like
        Affine of the mask if Niimg-like object was passed as input,
        None otherwise.
    """
    if not isinstance(mask_img, (*get_args(NiimgLike), SurfaceImage)):
        raise TypeError(
            "'img' should be a 3D/4D Niimg-like object or a SurfaceImage. "
            f"Got {mask_img.__class__.__name__}."
        )

    affine = None
    if isinstance(mask_img, NiimgLike):
        loaded_img = check_niimg_3d(mask_img)
        affine = loaded_img.affine
        mask = safe_get_data(loaded_img, ensure_finite=True)
    else:
        mask_img.data._check_ndims(1)
        mask = get_surface_data(mask_img, ensure_finite=True)

    values = np.unique(mask)

    if len(values) == 1:
        # We accept a single value if it is not 0 (full true mask).
        if values[0] == 0 and not allow_empty:
            raise ValueError(
                "The mask is invalid as it is empty: it masks all data."
            )
    elif len(values) == 2:
        # If there are 2 different values, one of them must be 0 (background)
        if 0 not in values:
            raise ValueError(
                "Background of the mask must be represented with 0. "
                f"Given mask contains: {values}."
            )
    else:
        # If there are more than 2 values, the mask is invalid
        raise ValueError(
            f"Given mask is not made of 2 values: {values}. "
            "Cannot interpret as true or false."
        )

    mask = as_ndarray(mask, dtype=bool)

    if isinstance(mask_img, NiimgLike):
        if TYPE_CHECKING:
            assert affine is not None
        return mask, affine

    for hemi in mask_img.data.parts:
        mask_img.data.parts[hemi] = as_ndarray(
            mask_img.data.parts[hemi], dtype=bool
        )

    return mask_img, None


def extrapolate_out_mask(data, mask, iterations=1):
    """Extrapolate values outside of the mask."""
    if iterations > 1:
        data, mask = extrapolate_out_mask(
            data, mask, iterations=iterations - 1
        )
    new_mask = binary_dilation(mask)
    larger_mask = np.zeros(np.array(mask.shape) + 2, dtype=bool)
    larger_mask[1:-1, 1:-1, 1:-1] = mask
    # Use nans as missing value: ugly
    masked_data = np.zeros(larger_mask.shape + data.shape[3:])
    masked_data[1:-1, 1:-1, 1:-1] = data.copy()
    masked_data[np.logical_not(larger_mask)] = np.nan
    outer_shell = larger_mask.copy()
    outer_shell[1:-1, 1:-1, 1:-1] = np.logical_xor(new_mask, mask)
    outer_shell_x, outer_shell_y, outer_shell_z = np.where(outer_shell)
    extrapolation = []
    for i, j, k in [
        (1, 0, 0),
        (-1, 0, 0),
        (0, 1, 0),
        (0, -1, 0),
        (0, 0, 1),
        (0, 0, -1),
    ]:
        this_x = outer_shell_x + i
        this_y = outer_shell_y + j
        this_z = outer_shell_z + k
        extrapolation.append(masked_data[this_x, this_y, this_z])

    extrapolation = np.array(extrapolation)
    extrapolation = np.nansum(extrapolation, axis=0) / np.sum(
        np.isfinite(extrapolation), axis=0
    )
    ensure_finite_data(extrapolation, verbose=0)
    new_data = np.zeros_like(masked_data)
    new_data[outer_shell] = extrapolation
    new_data[larger_mask] = masked_data[larger_mask]
    return new_data[1:-1, 1:-1, 1:-1], new_mask


#
# Utilities to compute masks
#
@overload
def intersect_masks(
    mask_imgs: Sequence[NiimgLike],
    threshold: float = ...,
    connected: bool = ...,
) -> Nifti1Image: ...


@overload
def intersect_masks(
    mask_imgs: Sequence[SurfaceImage],
    threshold: float = ...,
    connected: bool = ...,
) -> SurfaceImage: ...


@fill_doc
def intersect_masks(
    mask_imgs: Sequence[NiimgLike] | Sequence[SurfaceImage],
    threshold: float = 0.5,
    connected: bool = True,
) -> Nifti1Image | SurfaceImage:
    """Compute intersection of several masks.

    Given a list of input mask images, generate the output image which
    is the threshold-level intersection of the inputs.

    Parameters
    ----------
    mask_imgs : :obj:`list` of Niimg-like objects \
                or :obj:`list` of :obj:`~nilearn.surface.SurfaceImage`
        See :ref:`extracting_data`.
        3D individual masks with same shape and affine,
        or 1D surface masks with the same mesh.
        Volume and surface masks cannot be mixed.

        .. nilearn_versionchanged:: 0.15.0

            Added support for :obj:`~nilearn.surface.SurfaceImage`.

    threshold : :obj:`float`, default=0.5
        Gives the level of the intersection, must be within [0, 1].
        threshold=1 corresponds to keeping the intersection of all
        masks, whereas threshold=0 is the union of all masks.

    %(connected)s
        default=True.
        For surface masks, the largest connected component
        is kept for each part (hemisphere) of the mesh.

    Returns
    -------
    grp_mask : 3D :class:`nibabel.nifti1.Nifti1Image` \
               or :obj:`~nilearn.surface.SurfaceImage`
        Intersection of all masks.

    Examples
    --------
    >>> import numpy as np
    >>> from nibabel import Nifti1Image
    >>> from nilearn.masking import intersect_masks
    >>>
    >>> mask1 = np.array([[[0, 1, 1], [0, 1, 1], [0, 1, 1]]])
    >>> mask_img1 = Nifti1Image(mask1, affine=np.eye(4), dtype=np.int32)
    >>>
    >>> mask2 = np.array([[[0, 0, 0], [0, 1, 1], [1, 0, 0]]])
    >>> mask_img2 = Nifti1Image(mask2, affine=np.eye(4), dtype=np.int32)
    >>>
    >>> # Compute union with threshold=0
    >>> mask_union = intersect_masks(
    ...     [mask_img1, mask_img2], threshold=0, connected=True
    ... )
    >>> # Check output
    >>> mask_union.get_fdata()
    array([[[0., 1., 1.],
            [0., 1., 1.],
            [1., 1., 1.]]])
    >>>
    >>> # Compute intersection with threshold=1
    >>> mask_intersection = intersect_masks(
    ...     [mask_img1, mask_img2], threshold=1, connected=True
    ... )
    >>> # Check output
    >>> mask_intersection.get_fdata()
    array([[[0., 0., 0.],
            [0., 1., 1.],
            [0., 0., 0.]]])
    """
    check_params(locals())

    if threshold > 1:
        raise ValueError("The threshold should be smaller than 1")
    if threshold < 0:
        raise ValueError("The threshold should be greater than 0")
    threshold = min(threshold, 1 - 1.0e-7)

    if len(mask_imgs) == 0:
        raise ValueError("No mask provided for intersection")

    surf_masks = [x for x in mask_imgs if isinstance(x, SurfaceImage)]
    if len(surf_masks) == len(mask_imgs):
        return _intersect_surface_masks(
            surf_masks,
            threshold=threshold,
            connected=connected,
        )

    mask_types = [
        f"mask_imgs[{i}] = {x.__class__.__name__}"
        for i, x in enumerate(mask_imgs)
        if not isinstance(x, NiimgLike)
    ]
    if mask_types:
        raise TypeError(
            "All masks must be either 3D Niimg-like objects "
            "or SurfaceImage objects. "
            f"Got: {', '.join(mask_types)}."
        )

    grp_mask: np.ndarray | None = None

    # load all masks once
    loaded_images: list[Nifti1Image] = [check_niimg_3d(x) for x in mask_imgs]

    kwargs = {"raise_error": True}
    check_same_fov(*mask_imgs, **kwargs)

    _, ref_affine = load_mask_img(loaded_images[0], allow_empty=True)

    for this_mask in loaded_images:
        mask, _ = load_mask_img(this_mask, allow_empty=True)

        if grp_mask is None:
            # We use int here because there may be a lot of masks to merge
            grp_mask = as_ndarray(mask, dtype=int)
        else:
            # If this_mask is floating point and grp_mask is integer, numpy 2
            # casting rules raise an error for in-place addition. Hence we do
            # it long-hand.
            # XXX should the masks be coerced to int before addition?
            grp_mask += mask

    if TYPE_CHECKING:
        assert isinstance(grp_mask, np.ndarray)
    grp_mask = grp_mask > (threshold * len(list(mask_imgs)))

    if np.any(grp_mask > 0) and connected:
        grp_mask = largest_connected_component(grp_mask)
    grp_mask = as_ndarray(grp_mask, dtype=np.int8)
    return new_img_like(check_niimg_3d(mask_imgs[0]), grp_mask, ref_affine)


def _intersect_surface_masks(
    mask_imgs: Sequence[SurfaceImage], threshold: float, connected: bool
) -> SurfaceImage:
    """Compute intersection of several surface masks.

    See intersect_masks for details.
    """
    ref_mesh = mask_imgs[0].mesh
    for this_mask in mask_imgs[1:]:
        check_polymesh_equal(ref_mesh, this_mask.mesh)

    grp_mask = {
        hemi: np.zeros(mesh.n_vertices, dtype=int)
        for hemi, mesh in ref_mesh.parts.items()
    }
    for this_mask in mask_imgs:
        # work on a copy as load_mask_img modifies surface images in place
        this_mask = SurfaceImage(
            mesh=ref_mesh,
            data={
                hemi: np.array(data, copy=True)
                for hemi, data in this_mask.data.parts.items()
            },
        )
        mask, _ = load_mask_img(this_mask, allow_empty=True)
        for hemi, data in mask.data.parts.items():
            grp_mask[hemi] += data

    for hemi, data in grp_mask.items():
        hemi_mask = data > (threshold * len(mask_imgs))
        if np.any(hemi_mask) and connected:
            clusters, labels = find_surface_clusters(
                ref_mesh.parts[hemi], hemi_mask
            )
            largest = clusters["index"].to_numpy()[
                clusters["size"].to_numpy().argmax()
            ]
            hemi_mask = labels == largest
        grp_mask[hemi] = as_ndarray(hemi_mask, dtype=np.int8)

    return SurfaceImage(mesh=ref_mesh, data=grp_mask)


def _post_process_mask(
    mask, affine, opening=2, connected=True, warning_msg=""
):
    """Perform post processing on mask.

    Performs opening and keep only largest connected component is
    ``connected=True``.
    """
    if opening:
        opening = int(opening)
        mask = binary_erosion(mask, iterations=opening)
    mask_any = mask.any()
    if not mask_any:
        warnings.warn(
            f"Computed an empty mask. {warning_msg}",
            MaskWarning,
            stacklevel=find_stack_level(),
        )
    if connected and mask_any:
        mask = largest_connected_component(mask)
    if opening:
        mask = binary_dilation(mask, iterations=2 * opening)
        mask = binary_erosion(mask, iterations=opening)
    return mask, affine


@fill_doc
def compute_epi_mask(
    epi_img,
    lower_cutoff=0.2,
    upper_cutoff=0.85,
    connected=True,
    opening=2,
    exclude_zeros=False,
    ensure_finite=True,
    target_affine=None,
    target_shape=None,
    memory=None,
    verbose=0,
) -> Nifti1Image:
    """Compute a brain mask from :term:`fMRI` data in 3D or \
    4D :class:`numpy.ndarray`.

    This is based on an heuristic proposed by T.Nichols:
    find the least dense point of the histogram, between fractions
    ``lower_cutoff`` and ``upper_cutoff`` of the total image histogram.

    .. note::

        In case of failure, it is usually advisable to
        increase ``lower_cutoff``.

    Parameters
    ----------
    epi_img : Niimg-like object
        See :ref:`extracting_data`.
        :term:`EPI` image, used to compute the mask.
        3D and 4D images are accepted.

        .. note::
            If a 3D image is given, we suggest to use the mean image.

    %(lower_cutoff)s
        default=0.2.

    %(upper_cutoff)s
        default=0.85.

    %(connected)s
        default=True.

    %(opening)s
        default=2.

    ensure_finite : :obj:`bool`, default=True
        If ensure_finite is True, the non-finite values (NaNs and infs)
        found in the images will be replaced by zeros

    exclude_zeros : :obj:`bool`, default=False
        Consider zeros as missing values for the computation of the
        threshold. This option is useful if the images have been
        resliced with a large padding of zeros.

    %(target_affine)s

        .. note::
            This parameter is passed to :func:`nilearn.image.resample_img`.

    %(target_shape)s

        .. note::
            This parameter is passed to :func:`nilearn.image.resample_img`.

    %(memory)s

    %(verbose0)s

    Returns
    -------
    mask : :class:`nibabel.nifti1.Nifti1Image`
        The brain mask (3D image).

    Examples
    --------
    >>> import numpy as np
    >>> from nibabel import Nifti1Image
    >>> from nilearn.masking import compute_epi_mask
    >>>
    >>> # Let's create an image where only the center contains data.
    >>> data = data = np.random.default_rng(42).normal(size=(9, 9, 9))
    >>> data[3:-2, 3:-2, 3:-2] = 10
    >>> data[5:6, 5:6, 5:6] = 11
    >>> img = Nifti1Image(data, affine=np.eye(4))
    >>>
    >>> # Let's extract a mask from it
    >>> # and confirm we only have 1 an 0 in it.
    >>> img_mask = compute_epi_mask(img, opening=False)
    >>> np.unique(img_mask.get_fdata())
    array([0., 1.])
    >>>
    >>> # The number of voxels in the mask should be close
    >>> # to the number of voxels with data in the original image.
    >>> np.sum(img.get_fdata() > 2)
    np.int64(76)
    >>> np.sum(img_mask.get_fdata() > 0)
    np.int64(73)
    """
    check_params(locals())
    logger.log("EPI mask computation", verbose)

    # Delayed import to avoid circular imports
    from nilearn.image.image import compute_mean

    mean_epi, affine = cache(compute_mean, memory)(
        epi_img,
        target_affine=target_affine,
        target_shape=target_shape,
        smooth=(1 if opening else False),
    )

    if ensure_finite:
        # Get rid of memmapping
        mean_epi = as_ndarray(mean_epi)
        # SPM tends to put NaNs in the data outside the brain
        ensure_finite_data(mean_epi, verbose=0)
    sorted_input = np.sort(np.ravel(mean_epi))
    if exclude_zeros:
        sorted_input = sorted_input[sorted_input != 0]
    lower_cutoff = int(np.floor(lower_cutoff * len(sorted_input)))
    upper_cutoff = min(
        int(np.floor(upper_cutoff * len(sorted_input))), len(sorted_input) - 1
    )

    delta = (
        sorted_input[lower_cutoff + 1 : upper_cutoff + 1]
        - sorted_input[lower_cutoff:upper_cutoff]
    )
    ia = delta.argmax()
    threshold = 0.5 * (
        sorted_input[ia + lower_cutoff] + sorted_input[ia + lower_cutoff + 1]
    )

    mask = mean_epi >= threshold

    mask, affine = _post_process_mask(
        mask,
        affine,
        opening=opening,
        connected=connected,
        warning_msg="Are you sure that input "
        "data are EPI images not detrended. ",
    )
    return new_img_like(epi_img, mask, affine)


@fill_doc
def compute_multi_epi_mask(
    epi_imgs,
    lower_cutoff=0.2,
    upper_cutoff=0.85,
    connected=True,
    opening=2,
    threshold=0.5,
    target_affine=None,
    target_shape=None,
    exclude_zeros=False,
    n_jobs=1,
    memory=None,
    verbose=0,
) -> Nifti1Image:
    """Compute a common mask for several runs or subjects of :term:`fMRI` data.

    Uses the mask-finding algorithms to extract masks for each run
    or subject, and then keep only the main connected component of the
    a given fraction of the intersection of all the masks.

    Parameters
    ----------
    epi_imgs : :obj:`list` of Niimg-like objects
        See :ref:`extracting_data`.
        A list of arrays, each item being a subject or a run.
        3D and 4D images are accepted.

        .. note::

            If 3D images are given, we suggest to use the mean image
            of each run.

    threshold : :obj:`float`, default=0.5
        The inter-run threshold: the fraction of the
        total number of runs in for which a :term:`voxel` must be
        in the mask to be kept in the common mask.
        threshold=1 corresponds to keeping the intersection of all
        masks, whereas threshold=0 is the union of all masks.

    %(lower_cutoff)s
        default=0.2.
    %(upper_cutoff)s
        default=0.85.
    %(connected)s
        default=True.
    %(opening)s
        default=2.
    exclude_zeros : :obj:`bool`, default=False
        Consider zeros as missing values for the computation of the
        threshold. This option is useful if the images have been
        resliced with a large padding of zeros.
    %(target_affine)s

        .. note::
            This parameter is passed to :func:`nilearn.image.resample_img`.

    %(target_shape)s

        .. note::
            This parameter is passed to :func:`nilearn.image.resample_img`.

    %(memory)s

    %(n_jobs)s

    %(verbose0)s

    Returns
    -------
    mask : 3D :class:`nibabel.nifti1.Nifti1Image`
        The brain mask.
    """
    check_params(locals())
    if len(epi_imgs) == 0:
        raise TypeError(
            f"An empty object - {epi_imgs!r} - was passed instead of an "
            "image or a list of images"
        )
    masks = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(compute_epi_mask)(
            epi_img,
            lower_cutoff=lower_cutoff,
            upper_cutoff=upper_cutoff,
            connected=connected,
            opening=opening,
            exclude_zeros=exclude_zeros,
            target_affine=target_affine,
            target_shape=target_shape,
            memory=memory,
        )
        for epi_img in epi_imgs
    )

    mask = intersect_masks(masks, connected=connected, threshold=threshold)
    return mask


@fill_doc
def compute_background_mask(
    data_imgs,
    border_size=2,
    connected=False,
    opening=False,
    target_affine=None,
    target_shape=None,
    memory=None,
    verbose=0,
) -> Nifti1Image:
    """Compute a brain mask for the images by guessing \
    the value of the background from the border of the image.

    Parameters
    ----------
    data_imgs : Niimg-like object
        See :ref:`extracting_data`.
        Images used to compute the mask. 3D and 4D images are accepted.

        .. note::

            If a 3D image is given, we suggest to use the mean image.

    %(border_size)s
        default=2.

    %(connected)s
        default=False.

    %(opening)s
        default=False.

    %(target_affine)s

        .. note::
            This parameter is passed to :func:`nilearn.image.resample_img`.

    %(target_shape)s

        .. note::
            This parameter is passed to :func:`nilearn.image.resample_img`.

    %(memory)s

    %(verbose0)s

    Returns
    -------
    mask : :class:`nibabel.nifti1.Nifti1Image`
        The brain mask (3D image).

    Examples
    --------
    >>> import numpy as np
    >>> from nibabel import Nifti1Image
    >>> from nilearn.masking import compute_background_mask
    >>>
    >>> data = np.random.default_rng(42).random((2,3,4))
    >>>
    >>> # Set background to zero:
    >>> data[0:3, 0:2, 0:3] = 0
    >>> data.round(decimals=3)
    array([[[0.   , 0.   , 0.   , 0.697],
            [0.   , 0.   , 0.   , 0.786],
            [0.128, 0.45 , 0.371, 0.927]],
           [[0.   , 0.   , 0.   , 0.227],
            [0.   , 0.   , 0.   , 0.632],
            [0.758, 0.355, 0.971, 0.893]]])
    >>>
    >>> img = Nifti1Image(data, affine=np.eye(4))
    >>>
    >>> background_mask = compute_background_mask(img)
    >>>
    >>> background_mask.get_fdata()
    array([[[0., 0., 0., 1.],
            [0., 0., 0., 1.],
            [1., 1., 1., 1.]],
           [[0., 0., 0., 1.],
            [0., 0., 0., 1.],
            [1., 1., 1., 1.]]])
    """
    check_params(locals())
    logger.log("Background mask computation", verbose)

    data_imgs = check_niimg(data_imgs)

    # Delayed import to avoid circular imports
    from nilearn.image.image import compute_mean

    data, affine = cache(compute_mean, memory)(
        data_imgs,
        target_affine=target_affine,
        target_shape=target_shape,
        smooth=False,
    )

    if np.isnan(get_border_data(data, border_size)).any():
        # We absolutely need to cater for NaNs as a background:
        # SPM does that by default
        mask = np.logical_not(np.isnan(data))
    else:
        background = np.median(get_border_data(data, border_size))
        mask = data != background

    mask, affine = _post_process_mask(
        mask,
        affine,
        opening=opening,
        connected=connected,
        warning_msg="Are you sure that input "
        "images have a homogeneous background.",
    )
    return new_img_like(data_imgs, mask, affine)


@fill_doc
def compute_multi_background_mask(
    data_imgs,
    border_size=2,
    connected=True,
    opening=2,
    threshold=0.5,
    target_affine=None,
    target_shape=None,
    n_jobs=1,
    memory=None,
    verbose=0,
) -> Nifti1Image:
    """Compute a common mask for several runs or subjects of data.

    Uses the mask-finding algorithms to extract masks for each run
    or subject, and then keep only the main connected component of the
    a given fraction of the intersection of all the masks.

    Parameters
    ----------
    data_imgs : :obj:`list` of Niimg-like objects
        See :ref:`extracting_data`.
        A list of arrays, each item being a subject or a run.
        3D and 4D images are accepted.

        .. note::
            If 3D images are given, we suggest to use the mean image
            of each run.

    threshold : :obj:`float`, default=0.5
        The inter-run threshold: the fraction of the
        total number of runs in for which a :term:`voxel` must be
        in the mask to be kept in the common mask.
        threshold=1 corresponds to keeping the intersection of all
        masks, whereas threshold=0 is the union of all masks.

    %(border_size)s
        default=2.

    %(connected)s
        default=True.

    %(opening)s

    %(target_affine)s

        .. note::
            This parameter is passed to :func:`nilearn.image.resample_img`.

    %(target_shape)s

        .. note::
            This parameter is passed to :func:`nilearn.image.resample_img`.

    %(memory)s

    %(n_jobs)s

    %(verbose0)s

    Returns
    -------
    mask : 3D :class:`nibabel.nifti1.Nifti1Image`
        The brain mask.
    """
    check_params(locals())
    if len(data_imgs) == 0:
        raise TypeError(
            f"An empty object - {data_imgs!r} - was passed instead of an "
            "image or a list of images"
        )
    masks = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(compute_background_mask)(
            img,
            border_size=border_size,
            connected=connected,
            opening=opening,
            target_affine=target_affine,
            target_shape=target_shape,
            memory=memory,
        )
        for img in data_imgs
    )

    mask = intersect_masks(masks, connected=connected, threshold=threshold)
    return mask


@fill_doc
def compute_brain_mask(
    target_img,
    threshold=0.5,
    connected=True,
    opening=2,
    memory=None,
    verbose=0,
    mask_type="whole-brain",
) -> Nifti1Image:
    """Compute the whole-brain, grey-matter or white-matter mask.

    This mask is calculated using MNI152 1mm-resolution template mask onto the
    target image.

    Parameters
    ----------
    target_img : Niimg-like object
        See :ref:`extracting_data`.
        Images used to compute the mask. 3D and 4D images are accepted.
        Only the shape and affine of ``target_img`` will be used here.

    threshold : :obj:`float`, default=0.5
        The value under which the :term:`MNI` template is cut off.
    %(connected)s
        default=True.
    %(opening)s
        default=2.
    %(memory)s
    %(verbose0)s
    %(mask_type)s

        .. nilearn_versionadded:: 0.8.1

    Returns
    -------
    mask : :class:`nibabel.nifti1.Nifti1Image`
        The whole-brain mask (3D image).
    """
    check_params(locals())
    logger.log(f"Template {mask_type} mask computation", verbose)

    target_img = check_niimg(target_img)

    if mask_type == "whole-brain":
        template = load_mni152_template(resolution=1)
    elif mask_type == "gm":
        template = load_mni152_gm_template(resolution=1)
    elif mask_type == "wm":
        template = load_mni152_wm_template(resolution=1)
    else:
        raise ValueError(
            f"Unknown mask type {mask_type}. "
            "Only 'whole-brain', 'gm' or 'wm' are accepted."
        )

    resampled_template = cache(resample_to_img, memory)(template, target_img)

    mask = (get_data(resampled_template) >= threshold).astype("int8")

    warning_message = (
        f"{mask_type} mask is empty, "
        "lower the threshold or check your input FOV"
    )
    mask, affine = _post_process_mask(
        mask,
        target_img.affine,
        opening=opening,
        connected=connected,
        warning_msg=warning_message,
    )

    return new_img_like(target_img, mask, affine)


@fill_doc
def compute_multi_brain_mask(
    target_imgs,
    threshold=0.5,
    connected=True,
    opening=2,
    memory=None,
    verbose=0,
    mask_type="whole-brain",
) -> Nifti1Image:
    """Compute the whole-brain, grey-matter or white-matter mask \
    for a list of images.

    The mask is calculated through the resampling of the corresponding
    MNI152 template mask onto the target image.

    .. nilearn_versionadded:: 0.8.1

    Parameters
    ----------
    target_imgs : :obj:`list` of Niimg-like object
        See :ref:`extracting_data`.
        Images used to compute the mask. 3D and 4D images are accepted.

        .. note::
            The images in this list must be of same shape and affine.
            The mask is calculated with the first element of the list
            for only the shape/affine of the image is used for this
            masking strategy.

    threshold : :obj:`float`, default=0.5
        The value under which the :term:`MNI` template is cut off.

    %(connected)s
        default=True.

    %(opening)s
        default=2.

    %(mask_type)s

    %(memory)s

    %(verbose0)s

    Returns
    -------
    mask : :class:`nibabel.nifti1.Nifti1Image`
        The brain mask (3D image).

    See Also
    --------
    nilearn.masking.compute_brain_mask
    """
    check_params(locals())
    if len(target_imgs) == 0:
        raise TypeError(
            f"An empty object - {target_imgs!r} - was passed instead of an "
            "image or a list of images"
        )

    # Check images in the list have the same FOV without loading them in memory
    _ = list(check_niimg(target_imgs, return_iterator=True))

    mask = compute_brain_mask(
        target_imgs[0],
        threshold=threshold,
        connected=connected,
        opening=opening,
        memory=memory,
        verbose=verbose,
        mask_type=mask_type,
    )
    return mask


#
# Time series extraction
#


@fill_doc
def apply_mask(
    imgs, mask_img, dtype="f", smoothing_fwhm=None, ensure_finite=True
) -> np.ndarray:
    """Extract signals from images using specified mask.

    Read the time series from the given image object, using the mask.

    Parameters
    ----------
    imgs : :obj:`list` of 4D Niimg-like objects or 2D SurfaceImage
        See :ref:`extracting_data`.
        Images to be masked.
        List of lists of 3D Niimg-like or 2D surface images are also accepted.

    mask_img : Niimg-like or SurfaceImage object
        See :ref:`extracting_data`.
        Mask array with True value where a voxel / vertex should be used.

    dtype : numpy dtype or 'f', default="f"
        The dtype of the output, if 'f', any float output is acceptable
        and if the data is stored on the disk as floats the data type
        will not be changed.

    %(smoothing_fwhm)s

        .. note::

            Implies ensure_finite=True when applied to volume data.

    ensure_finite : :obj:`bool`, default=True
        If ensure_finite is True, the non-finite values (NaNs and
        infs) found in the images will be replaced by zeros.

    Returns
    -------
    run_series : :class:`numpy.ndarray`
        2D array of series with shape
        (image number, :term:`voxel` / vertex number).

    Notes
    -----
    When using smoothing, ``ensure_finite`` is set to True, as non-finite
    values would spread across the image.
    """
    check_params(locals())
    if not isinstance(imgs, SurfaceImage):
        mask_img = check_niimg_3d(mask_img)
        mask, mask_affine = load_mask_img(mask_img)
        mask_img = new_img_like(mask_img, mask, mask_affine)
    else:
        mask, mask_affine = load_mask_img(mask_img)
        mask_img = mask
    return apply_mask_fmri(
        imgs,
        mask_img,
        dtype=dtype,
        smoothing_fwhm=smoothing_fwhm,
        ensure_finite=ensure_finite,
    )


def apply_mask_fmri(
    imgs, mask_img, dtype="f", smoothing_fwhm=None, ensure_finite=True
) -> np.ndarray:
    """Perform similar action to :func:`nilearn.masking.apply_mask`.

    The only difference with :func:`nilearn.masking.apply_mask` is that
    some costly checks on ``mask_img`` are not performed: ``mask_img`` is
    assumed to contain only two different values (this is checked for in
    :func:`nilearn.masking.apply_mask`, not in this function).
    """
    if isinstance(imgs, SurfaceImage) and isinstance(mask_img, SurfaceImage):
        check_polymesh_equal(mask_img.mesh, imgs.mesh)

        imgs = smooth_img(imgs, fwhm=smoothing_fwhm)

        mask_data = as_ndarray(get_surface_data(mask_img), dtype=bool)
        series = get_surface_data(imgs)

        if dtype == "f":
            dtype = series.dtype if series.dtype.kind == "f" else np.float32

        series = as_ndarray(series, dtype=dtype, order="C", copy=True)
        del imgs  # frees a lot of memory

        return series[mask_data].T

    mask_img = check_niimg_3d(mask_img)
    mask_affine = mask_img.affine
    mask_data = as_ndarray(get_data(mask_img), dtype=bool)

    if smoothing_fwhm is not None:
        ensure_finite = True

    imgs_img = check_niimg(imgs)
    affine = imgs_img.affine[:3, :3]

    if not np.allclose(mask_affine, imgs_img.affine):
        raise ValueError(
            f"Mask affine:\n{mask_affine}\n is different from img affine:"
            f"\n{imgs_img.affine}"
        )

    if mask_data.shape != imgs_img.shape[:3]:
        raise ValueError(
            f"Mask shape: {mask_data.shape!s}\n is different from img shape:"
            f"{imgs_img.shape[:3]!s}"
        )

    # All the following has been optimized for C order.
    # Time that may be lost in conversion here is regained multiple times
    # afterward, especially if smoothing is applied.
    series = safe_get_data(imgs_img)

    if dtype == "f":
        dtype = series.dtype if series.dtype.kind == "f" else np.float32

    series = as_ndarray(series, dtype=dtype, order="C", copy=True)
    del imgs  # frees a lot of memory

    # Delayed import to avoid circular imports
    from nilearn.image.image import smooth_array

    smooth_array(
        series,
        affine,
        fwhm=smoothing_fwhm,
        ensure_finite=ensure_finite,
        copy=False,
    )
    return series[mask_data].T


def _unmask_3d(X, mask, order="C"):
    """Take masked data and bring them back to 3D (space only).

    Parameters
    ----------
    X : :class:`numpy.ndarray`
        Masked data. shape: (features,)

    mask : Niimg-like object
        See :ref:`extracting_data`.
        Mask. mask.ndim must be equal to 3, and dtype *must* be bool.

    order : "F" or "C", default='C'
        Data ordering in output array. This function is slightly faster with
        Fortran ordering.
    """
    if mask.dtype != bool:
        raise TypeError("mask must be a boolean array")
    if X.ndim != 1:
        raise TypeError("X must be a 1-dimensional array")
    n_features = mask.sum()
    if X.shape[0] != n_features:
        raise TypeError(f"X must be of shape (samples, {n_features}).")

    data = np.zeros(
        (mask.shape[0], mask.shape[1], mask.shape[2]),
        dtype=X.dtype,
        order=order,
    )
    data[mask] = X
    return data


def _unmask_4d(X, mask, order="C"):
    """Take masked data and bring them back to 4D.

    Parameters
    ----------
    X : :class:`numpy.ndarray`
        Masked data. shape: (samples, features)

    mask : :class:`numpy.ndarray`
        Mask. mask.ndim must be equal to 4, and dtype *must* be bool.

    order : "F" or "C", default='C'
        Data ordering in output array. This function is slightly faster with
        Fortran ordering.

    Returns
    -------
    data : :class:`numpy.ndarray`
        Unmasked data with
        shape: (mask.shape[0], mask.shape[1], mask.shape[2], X.shape[0]).
    """
    if mask.dtype != bool:
        raise TypeError("mask must be a boolean array")
    if X.ndim != 2:
        raise TypeError("X must be a 2-dimensional array")
    n_features = mask.sum()
    if X.shape[1] != n_features:
        raise TypeError(f"X must be of shape (samples, {n_features}).")

    data = np.zeros((*mask.shape, X.shape[0]), dtype=X.dtype, order=order)
    data[mask, :] = X.T
    return data


@overload
def unmask(
    X: ArrayLike,
    mask_img: NiimgLike,
    order: Literal["F", "C"] = "F",
) -> Nifti1Image: ...


@overload
def unmask(
    X: list[ArrayLike],
    mask_img: NiimgLike,
    order: Literal["F", "C"] = "F",
) -> list[Nifti1Image]: ...


def unmask(
    X: ArrayLike | list[ArrayLike],
    mask_img: NiimgLike,
    order: Literal["F", "C"] = "F",
) -> Nifti1Image | list[Nifti1Image]:
    """Take masked data and bring them back into 3D/4D.

    This function can be applied to a list of masked data.

    Parameters
    ----------
    X : :class:`numpy.ndarray` (or :obj:`list` of)
        Masked data. shape: (samples #, features #).
        If X is one-dimensional, it is assumed that samples# == 1.

    mask_img : Niimg-like object
        See :ref:`extracting_data`.
        Must be 3-dimensional.

    order : "F" or "C", default='F'
        Data ordering in output array. This function is slightly faster with
        Fortran ordering.

    Returns
    -------
    data : :class:`nibabel.nifti1.Nifti1Image` \
        or list of :class:`nibabel.nifti1.Nifti1Image`
        Unmasked data. Depending on the shape of X, data can have
        different shapes:

        - X.ndim == 2:
          Shape: (mask.shape[0], mask.shape[1], mask.shape[2], X.shape[0])
        - X.ndim == 1:
          Shape: (mask.shape[0], mask.shape[1], mask.shape[2])

    Examples
    --------
    >>> import numpy as np
    >>> import nibabel as nib
    >>> from nilearn.masking import unmask
    >>> from nilearn.image import get_data
    >>>
    >>> # Define a 2x2x1 mask, so that it can be displayed in 2D.
    >>> # The two nonzero entries mark the in-mask voxels.
    >>> mask_data = np.array([[[1], [0]],
    ...                       [[1], [0]]])
    >>> mask_img = nib.Nifti1Image(mask_data.astype("uint8"), np.eye(4))
    >>> get_data(mask_img)[:, :, 0]
    array([[1, 0],
           [1, 0]], dtype=uint8)
    >>>
    >>> # Provide previously masked data as a 1D array and bring it back to 3D.
    >>> signal_1d = np.array([10.0, 20.0])
    >>> image_3d = unmask(signal_1d, mask_img)
    >>> get_data(image_3d)[:, :, 0]
    array([[10.,  0.],
           [20.,  0.]])
    """
    # Handle lists. This can be a list of other lists / arrays, or a list or
    # numbers. In the latter case skip.
    if isinstance(X, list) and not isinstance(X[0], numbers.Number):
        return [unmask(x, mask_img, order=order) for x in X]

    # The code after this block assumes that X is an ndarray; ensure this
    X = np.asanyarray(X)

    mask_img = check_niimg_3d(mask_img)
    mask, affine = load_mask_img(mask_img)

    if np.ndim(X) == 2:
        unmasked = _unmask_4d(X, mask, order=order)
    elif np.ndim(X) == 1:
        unmasked = _unmask_3d(X, mask, order=order)
    else:
        raise TypeError(
            f"Masked data X must be 2D or 1D array; got shape: {X.shape!s}"
        )

    return new_img_like(mask_img, unmasked, affine, copy_header=False)


def unmask_from_to_3d_array(w, mask):
    """Unmask an image into whole brain, \
    with off-mask :term:`voxels<voxel>` set to 0.

    Used as a stand-alone function in low-level decoding (SpaceNet) and
    clustering (ReNA) functions.

    Parameters
    ----------
    w : :class:`numpy.ndarray`, shape (n_features,)
      The image to be unmasked.

    mask : :class:`numpy.ndarray`
      The mask used in the unmasking operation. It is required that
      ``mask.sum() == n_features``.

    Returns
    -------
    out : 3D :class:`numpy.ndarray` (same shape as `mask`)
        The unmasked version of `w`.
    """
    if mask.sum() != len(w):
        raise ValueError("Expecting mask.sum() == len(w).")
    out = np.zeros(mask.shape, dtype=w.dtype)
    out[mask] = w
    return out
