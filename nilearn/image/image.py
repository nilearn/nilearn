"""
Preprocessing functions for images.

See also nilearn.signal.
"""

import collections.abc
import glob
import itertools
import math
import warnings
from collections.abc import Iterable, Iterator
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeGuard, overload

import numpy as np
import pandas as pd
from joblib import Memory, Parallel, delayed
from nibabel import Nifti1Image, Nifti1Pair, load, spatialimages
from nibabel.fileslice import is_fancy
from nibabel.spatialimages import SpatialImage
from numpy.testing import assert_array_equal
from scipy.ndimage import gaussian_filter1d, generate_binary_structure, label
from scipy.stats import scoreatpercentile

from nilearn import EXPAND_PATH_WILDCARDS, signal
from nilearn._utils import logger
from nilearn._utils.cache_mixin import cache
from nilearn._utils.dataframes import is_dataframe, is_series, to_pandas
from nilearn._utils.docs import fill_doc
from nilearn._utils.helpers import stringify_path
from nilearn._utils.logger import find_stack_level
from nilearn._utils.masker_validation import (
    check_compatibility_mask_and_images,
)
from nilearn._utils.niimg import (
    _get_data,
    ensure_finite_data,
    has_non_finite,
    load_niimg,
    repr_niimgs,
    safe_get_data,
)
from nilearn._utils.numpy_conversions import as_ndarray
from nilearn._utils.param_validation import (
    check_is_of_allowed_type,
    check_params,
    check_threshold,
)
from nilearn._utils.path_finding import resolve_globbing
from nilearn.exceptions import NON_FINITE_VALUES_DETECTED, DimensionError
from nilearn.nilearn_typing import (
    ClusterThreshold,
    DataFrameLike,
    HighPass,
    ImgIndex,
    LowPass,
    NiimgLike,
    Scalar,
    SingleConfound,
    Standardize,
    Tr,
    Verbose,
)
from nilearn.surface.surface import (
    FileMesh,
    PolyData,
    SurfaceImage,
    at_least_2d,
    compute_adjacency_matrix,
    find_surface_clusters,
)
from nilearn.surface.surface import get_data as get_surface_data
from nilearn.surface.utils import assert_polymesh_equal, check_polymesh_equal


def _is_iterable_not_str(imgs: object) -> TypeGuard[Iterable[Any]]:
    return isinstance(imgs, collections.abc.Iterable) and not isinstance(
        imgs, str
    )


def is_volume_image(imgs) -> bool:
    """Return True if specified ``imgs`` is of type NiimgLike, SpatialImage, or
    an iterable of those; False otherwise.

    Parameters
    ----------
    imgs : object
        object to check if volume image

    Returns
    -------
    bool
        True if volume object or iterable of volume objects, False otherwise.
    """
    if not (
        isinstance(imgs, (NiimgLike, SpatialImage))
        or (hasattr(imgs, "__iter__"))
    ):
        return False

    if _is_iterable_not_str(imgs):
        for x in imgs:
            if not is_volume_image(x):
                return False
    return True


def is_empty_volume(img) -> bool:
    """Check if the specified Nifti image ``img`` is empty.

    Empty means any dimension of image data has length 0.

    Parameters
    ----------
    img : :class:`nibabel.nifti1.Nifti1Image`
        Should be a loaded nifti image.

    Returns
    -------
    bool
        True if the image is empty; False otherwise.
    """
    return 0 in img.dataobj.shape


def _get_imgs_as_filenames(imgs, wildcards=True):
    if wildcards and EXPAND_PATH_WILDCARDS:
        # Expand user path
        expanded_niimg = str(Path(imgs).expanduser())
        # Ascending sorting
        filenames = sorted(glob.glob(expanded_niimg))

        # processing filenames matching globbing expression
        if len(filenames) >= 1 and glob.has_magic(imgs):
            imgs = filenames  # iterable case
        # niimg is an existing filename
        elif [expanded_niimg] == filenames:
            imgs = filenames[0]
        # No files found by glob
        elif glob.has_magic(imgs):
            # No files matching the glob expression, warn the user
            message = (
                "No files matching the entered niimg expression: "
                f"'{imgs}'.\n"
                "You may have left wildcards usage activated: "
                "please set the global constant "
                "'nilearn.EXPAND_PATH_WILDCARDS' to False "
                "to deactivate this behavior."
            )
            raise ValueError(message)
        else:
            raise ValueError(f"File not found: '{imgs}'")
    elif not Path(imgs).exists():
        raise ValueError(f"File not found: '{imgs}'")
    return imgs


def check_volume_for_fit(imgs) -> None:
    """Check if specified ``imgs`` is a non-empty volume image or iterable of
    non-empty volume images.

    Parameters
    ----------
    imgs : object
        object to check if volume image

    Raises
    ------
    TypeError
        If image or iterable of images are not NiftiLike objects.
    ValueError
        If image or iterable of images are filenames but not found or empty
    image.
    """
    if not is_volume_image(imgs):
        raise TypeError(
            "input should be a NiftiLike object "
            "or an iterable of NiftiLike object. "
            f"Got: {imgs.__class__.__name__}"
        )

    imgs = stringify_path(imgs)
    if isinstance(imgs, str):
        imgs = _get_imgs_as_filenames(imgs)

    if hasattr(imgs, "__iter__") and not isinstance(imgs, str):
        for img in imgs:
            check_volume_for_fit(img)
    else:
        imgs = load_niimg(imgs)

        if is_empty_volume(imgs):
            raise ValueError("The image is empty.")


def get_data(img: NiimgLike | SpatialImage) -> np.ndarray:
    """Get the image data as a :class:`numpy.ndarray`.

    Parameters
    ----------
    img : Niimg-like object or iterable of Niimg-like objects
        See :ref:`extracting_data`.
        Besides :class:`~nibabel.nifti1.Nifti1Image`, any other
        :class:`~nibabel.spatialimages.SpatialImage` subtype accepted
        by nibabel (e.g. :class:`~nibabel.nifti2.Nifti2Image`,
        :class:`~nibabel.freesurfer.mghformat.MGHImage`,
        :class:`~nibabel.analyze.AnalyzeImage`) is also accepted.

    Returns
    -------
    :class:`numpy.ndarray`
        3D or 4D numpy array depending on the shape of `img`. This function
        preserves the type of the image data.
        If `img` is an in-memory Nifti image
        it returns the image data array itself -- not a copy.

    Examples
    --------
    >>> import numpy as np
    >>> from nibabel import Nifti1Image
    >>> from nilearn.image import get_data
    >>> img = Nifti1Image(
    ...     np.arange(24).reshape((2, 3, 4)), affine=np.eye(4), dtype=np.int32
    ... )
    >>> data = get_data(img)
    >>> data
    array([[[ 0,  1,  2,  3],
            [ 4,  5,  6,  7],
            [ 8,  9, 10, 11]],
           [[12, 13, 14, 15],
            [16, 17, 18, 19],
            [20, 21, 22, 23]]])
    """
    img = check_niimg(img)
    return _get_data(img)


def high_variance_confounds(
    imgs, n_confounds=5, percentile=2.0, detrend=True, mask_img=None
) -> np.ndarray:
    """Return confounds extracted from input signals with highest variance.

    Parameters
    ----------
    imgs : 4D Niimg-like or 2D SurfaceImage object
        See :ref:`extracting_data`.

    mask_img : Niimg-like or SurfaceImage object, or None, default=None
        If not provided, all voxels / vertices are used.
        If provided, confounds are extracted
        from voxels / vertices inside the mask.
        See :ref:`extracting_data`.

    n_confounds : :obj:`int`, default=5
        Number of confounds to return.

    percentile : :obj:`float`, default=2.0
        Highest-variance signals percentile to keep before computing the
        singular value decomposition, 0. <= `percentile` <= 100.
        `mask_img.sum() * percentile / 100` must be greater than `n_confounds`.

    detrend : :obj:`bool`, default=True
        If True, detrend signals before processing.

    Returns
    -------
    :class:`numpy.ndarray`
        Highest variance confounds. Shape: *(number_of_scans, n_confounds)*.

    See Also
    --------
    nilearn.signal.high_variance_confounds

    Notes
    -----
    This method is related to what has been published in the literature
    as 'CompCor' (Behzadi NeuroImage 2007).

    The implemented algorithm does the following:

    - Computes the sum of squares for each signal (no mean removal).
    - Keeps a given percentile of signals with highest variance (percentile).
    - Computes an SVD of the extracted signals.
    - Returns a given number (n_confounds) of signals from the SVD with
      highest singular values.
    """
    from nilearn import masking

    check_compatibility_mask_and_images(mask_img, imgs)

    if mask_img is not None:
        if isinstance(imgs, SurfaceImage):
            check_polymesh_equal(mask_img.mesh, imgs.mesh)
        sigs = masking.apply_mask(imgs, mask_img)

    # Load the data only if it doesn't need to be masked
    # Not using apply_mask here saves memory in most cases.
    elif isinstance(imgs, SurfaceImage):
        sigs = as_ndarray(get_surface_data(imgs))
        sigs = np.reshape(sigs, (-1, sigs.shape[-1])).T
    else:
        imgs = check_niimg_4d(imgs)
        sigs = as_ndarray(_get_data(imgs))
        sigs = np.reshape(sigs, (-1, sigs.shape[-1])).T

    del imgs  # help reduce memory consumption

    return signal.high_variance_confounds(
        sigs, n_confounds=n_confounds, percentile=percentile, detrend=detrend
    )


def _fast_smooth_array(arr):
    """Perform simple smoothing.

    Less computationally expensive than applying a Gaussian filter.

    Only the first three dimensions of the array will be smoothed. The
    filter uses [0.2, 1, 0.2] weights in each direction and use a
    normalization to preserve the local average value.

    Parameters
    ----------
    arr : :class:`numpy.ndarray`
        4D array, with image number as last dimension. 3D arrays are
        also accepted.

    Returns
    -------
    :class:`numpy.ndarray`
        Smoothed array.

    Notes
    -----
    Rather than calling this function directly, users are encouraged
    to call the high-level function :func:`smooth_img` with
    `fwhm='fast'`.
    """
    neighbor_weight = 0.2
    # 6 neighbors in 3D if not on an edge
    n_neighbors = 6
    # This scale ensures that a uniform array stays uniform
    # except on the array edges
    scale = 1 + n_neighbors * neighbor_weight

    # Need to copy because the smoothing is done in multiple statements
    # and there does not seem to be an easy way to do it in place
    smoothed_arr = arr.copy()
    weighted_arr = neighbor_weight * arr

    smoothed_arr[:-1] += weighted_arr[1:]
    smoothed_arr[1:] += weighted_arr[:-1]
    smoothed_arr[:, :-1] += weighted_arr[:, 1:]
    smoothed_arr[:, 1:] += weighted_arr[:, :-1]
    smoothed_arr[:, :, :-1] += weighted_arr[:, :, 1:]
    smoothed_arr[:, :, 1:] += weighted_arr[:, :, :-1]
    smoothed_arr /= scale

    return smoothed_arr


@fill_doc
def smooth_array(
    arr,
    affine,
    fwhm=None,
    ensure_finite: bool = True,
    copy: bool = True,
    verbose: Verbose = 1,
) -> np.ndarray:
    """Smooth images by applying a Gaussian filter.

    Apply a Gaussian filter along the three first dimensions of `arr`.

    Parameters
    ----------
    arr : :class:`numpy.ndarray`
        4D array, with image number as last dimension. 3D arrays are also
        accepted.

    affine : :class:`numpy.ndarray`
        (4, 4) matrix, giving affine transformation for image. (3, 3) matrices
        are also accepted (only these coefficients are used).
        If `fwhm='fast'`, the affine is not used and can be None.

    %(fwhm)s

    %(ensure_finite)s
        No warning is emitted if ``verbose`` is 0.
        Filtering then spreads those values over neighboring voxels.

        .. nilearn_versionchanged:: 0.15.0

            A warning is now emitted by default when values are replaced.

    copy : :obj:`bool`, default=True
        If True, input array is not modified. True by default: the filtering
        is not performed in-place.
    %(verbose)s
        Whether to warn when ``ensure_finite`` replaces values.

        .. nilearn_versionadded:: 0.15.0

    Returns
    -------
    :class:`numpy.ndarray`
        Filtered `arr`.

    Notes
    -----
    This function is most efficient with arr in C order.
    """
    # Here, we have to investigate use cases of fwhm. Particularly, if fwhm=0.
    # See issue #1537
    if isinstance(fwhm, (int, float)) and (fwhm == 0.0):
        warnings.warn(
            f"The parameter 'fwhm' for smoothing is specified as {fwhm}. "
            "Setting it to None (no smoothing will be performed).",
            stacklevel=find_stack_level(),
        )
        fwhm = None
    if arr.dtype.kind in ("i", "u"):
        if arr.dtype in (np.int64, np.uint64):
            arr = arr.astype(np.float64)
        else:
            arr = arr.astype(np.float32)  # We don't need crazy precision.
    if copy:
        arr = arr.copy()
    if ensure_finite:
        # SPM tends to put NaNs in the data outside the brain
        ensure_finite_data(arr, verbose=verbose)
    if isinstance(fwhm, str) and (fwhm == "fast"):
        arr = _fast_smooth_array(arr)
    elif fwhm is not None:
        fwhm = np.asarray([fwhm]).ravel()
        fwhm = np.asarray([0.0 if elem is None else elem for elem in fwhm])
        affine = affine[:3, :3]  # Keep only the scale part.
        fwhm_over_sigma_ratio = np.sqrt(8 * np.log(2))  # FWHM to sigma.
        vox_size = np.sqrt(np.sum(affine**2, axis=0))
        sigma = fwhm / (fwhm_over_sigma_ratio * vox_size)
        for n, s in enumerate(sigma):
            if s > 0.0:
                gaussian_filter1d(arr, s, output=arr, axis=n)
    return arr


@overload
def smooth_img(
    imgs: SurfaceImage, fwhm, ensure_finite: bool = ...
) -> SurfaceImage: ...


@overload
def smooth_img(
    imgs: NiimgLike, fwhm, ensure_finite: bool = ...
) -> Nifti1Image: ...


@overload
def smooth_img(
    imgs: Iterable[SurfaceImage], fwhm, ensure_finite: bool = ...
) -> list[SurfaceImage]: ...


@overload
def smooth_img(
    imgs: Iterable[NiimgLike], fwhm, ensure_finite: bool = ...
) -> list[Nifti1Image]: ...


@fill_doc
def smooth_img(
    imgs, fwhm, ensure_finite: bool = True
) -> Nifti1Image | SurfaceImage | list[Nifti1Image] | list[SurfaceImage]:
    """Smooth images by applying a Gaussian filter.

    Apply a Gaussian filter along the three first dimensions of `arr`.
    By default, non-finite values in the input image are replaced by zeros
    and a warning is emitted; pass ``ensure_finite=False`` to keep them.

    Parameters
    ----------
    imgs : Niimg-like object, :obj:`~nilearn.surface.SurfaceImage`, \
           or iterable of Niimg-like objects or \
           :obj:`~nilearn.surface.SurfaceImage`.
        Image(s) to smooth (see :ref:`extracting_data`
        for a detailed description of the valid input types).

    %(fwhm)s

    %(ensure_finite)s
        Smoothing then spreads those values over neighboring
        voxels or vertices.

        .. nilearn_versionadded:: 0.15.0

    Returns
    -------
    :obj:`~nibabel.nifti1.Nifti1Image`, :obj:`~nilearn.surface.SurfaceImage`, \
        :obj:`list` of :obj:`~nibabel.nifti1.Nifti1Image`, or :obj:`list` \
        of :obj:`~nilearn.surface.SurfaceImage`
        Smoothed input image(s) or surface(s).
        A :obj:`list` is returned if ``imgs`` was passed as an iterable.

    Examples
    --------
    >>> # Let's first create a Nifti1Image.
    >>> import numpy as np
    >>> from nibabel import Nifti1Image
    >>> data = np.array([[[0.0, 0.0, 0.0],
    ...                   [0.0, 3.0, 0.0],
    ...                   [0.0, 0.0, 0.0]]])
    >>> img = Nifti1Image(data, affine=np.eye(4))
    >>>
    >>> # Now we can smooth the image.
    >>> from nilearn.image import smooth_img, get_data
    >>> smoothed_img = smooth_img(img, fwhm=2)
    >>> data = get_data(smoothed_img)
    >>> data
    array([[[0.20943692, 0.37378672, 0.20943692],
        [0.37378672, 0.66710546, 0.37378672],
        [0.20943692, 0.37378672, 0.20943692]]])
    """
    is_surface = False
    single_img = True

    imgs = stringify_path(imgs)

    if isinstance(imgs, SurfaceImage):
        is_surface = True
    elif hasattr(imgs, "__iter__") and not isinstance(imgs, str):
        single_img = False
        if all(isinstance(x, SurfaceImage) for x in imgs):
            is_surface = True

    if single_img:
        imgs = [imgs]

    ret = []
    if is_surface:
        if fwhm is not None:
            if hasattr(fwhm, "__iter__"):
                raise TypeError("For surface data, 'fwhm' must be a scalar.")
            elif isinstance(fwhm, (int, float)) and (fwhm == 0.0):
                warnings.warn(
                    "The parameter 'fwhm' for smoothing "
                    f"is specified as {fwhm}. "
                    "Setting it to None (no smoothing will be performed).",
                    stacklevel=find_stack_level(),
                )
                fwhm = None
        for img in imgs:
            iterations = _mris_fwhm_to_niters(fwhm, img)
            ret.append(_smooth_surface_img(img, iterations, ensure_finite))

    else:
        for img in imgs:
            img = check_niimg(img)
            affine = img.affine
            # ``copy=True`` keeps the cleaning and the filtering off the
            # input image's array.
            filtered = smooth_array(
                _get_data(img),
                affine,
                fwhm=fwhm,
                ensure_finite=ensure_finite,
                copy=True,
            )
            ret.append(new_img_like(img, filtered, affine))

    return ret[0] if single_img else ret


@fill_doc
def _smooth_surface_img(
    img: SurfaceImage,
    iterations: list[int],
    ensure_finite: bool = True,
):
    """Smooth values along the surface.

    Parameters
    ----------
    img : SurfaceImage
        The surface to be smoothed.
        In the case of 2D data, each sample is smoothed independently.

    iterations : :obj:`tuple` of :obj:`int` >=0
        The number of times to repeat the smoothing operation
        (it must be a positive value).
        One value per mesh in the image.

    %(ensure_finite)s

    Returns
    -------
    smoothed_imgs : SurfaceImage
        SurfaceImage with smoothed data at each vertex.
    """
    # First, calculate the center and surround weights for the
    # center-surround knob.
    center_weight = 0.5
    surround_weight = 1 - center_weight

    # Calculate the adjacency matrix either weighting
    # by inverse distance or not weighting (ones)
    # Warn once for the image rather than once per hemisphere, and clean
    # before the ``n_iter == 0`` shortcut so that the guarantee holds
    # whatever ``fwhm`` is. Left as is, a single non-finite vertex is
    # spread over its neighbors by the smoothing iterations.
    if ensure_finite and any(
        has_non_finite(part)[0] for part in img.data.parts.values()
    ):
        warnings.warn(
            f"{NON_FINITE_VALUES_DETECTED} "
            "These values will be replaced with zeros.",
            RuntimeWarning,
            stacklevel=find_stack_level(),
        )

    new_data = {}
    for hemi, n_iter in zip(img.mesh.parts, iterations, strict=False):
        mesh = img.mesh.parts[hemi]
        # ``copy=True`` keeps the input image's data untouched.
        data = (
            ensure_finite_data(img.data.parts[hemi], verbose=0, copy=True)
            if ensure_finite
            else np.array(img.data.parts[hemi], copy=True)
        )

        if n_iter == 0:
            new_data[hemi] = data
            continue

        matrix = compute_adjacency_matrix(mesh, values="ones")

        # We need to normalize the matrix columns, and we can do this now by
        # normalizing everything but the diagonal to the surround weight, then
        # adding the center weight along the diagonal.
        colsums = matrix.sum(axis=1)
        colsums = np.asarray(colsums).flatten()
        matrix = matrix.multiply(surround_weight / colsums[:, None])
        # Add in the diagonal.
        matrix.setdiag(center_weight)

        # Run the iterations of smoothing.
        tmp = data
        for _ in range(n_iter):
            tmp = matrix.dot(tmp)

        # Convert back into numpy array.
        new_data[hemi] = np.reshape(np.asarray(tmp), np.shape(data))

    return new_img_like(img, new_data)


def _mris_fwhm_to_niters(fwhm: Scalar, img: SurfaceImage) -> list[int]:
    """Convert a desired FWHM to number of smoothing iterations for surface.

    Adapted from freesurfer
    https://github.com/freesurfer/freesurfer/blob/dev/utils/mrisutils.cpp#L1102

    Parameters
    ----------
    fwhm : :obj:`float` or :obj:`int` or None
        Full width at half maximum (in mm)

    img : surface image

    Returns
    -------
    niters: list of number of smoothing iterations (one per mesh in the image)
    """
    if fwhm is None:
        fwhm = 0

    # Convert FWHM to standard deviation of Gaussian kernel
    std_kernel = fwhm / math.sqrt(math.log(256.0))

    niters = []
    for mesh in img.mesh.parts.values():
        if fwhm == 0:
            niters.append(0)
            continue

        if isinstance(mesh, FileMesh):
            mesh = mesh.loaded()

        # Compute average vertex area
        avg_vertex_area = mesh._area / mesh.n_vertices

        # Compute number of iterations using empirical formula
        niters.append(
            math.floor(
                1.14 * (4 * math.pi * std_kernel**2) / (7 * avg_vertex_area)
                + 0.5
            )
        )

    return niters


@fill_doc
def _crop_img_to(img, slices, copy=True, copy_header=True):
    """Crop an image to a smaller size.

    Crop `img` to size indicated by slices and adjust affine accordingly.

    Parameters
    ----------
    img : Niimg-like object
        Image to be cropped.
        If slices has less entries than `img` has dimensions,
        the slices will be applied to the first `len(slices)` dimensions
        (See :ref:`extracting_data`).

    slices : :obj:`list` of slices
        Defines the range of the crop.
        E.g. [slice(20, 200), slice(40, 150), slice(0, 100)] defines a cube.

    copy : :obj:`bool`, default=True
        Specifies whether cropped data is to be copied or not.

    %(copy_header)s

        .. nilearn_versionadded:: 0.11.0

    Returns
    -------
    Nifti1Image
        Cropped version of the input image.

    offset : :obj:`list`, optional
        List of tuples representing the number of voxels removed
        (before, after) the cropped volumes, i.e.:
        *[(x1_pre, x1_post), (x2_pre, x2_post), ..., (xN_pre, xN_post)]*.
    """
    img = check_niimg(img)
    data = _get_data(img)

    affine = img.affine

    cropped_data = data[tuple(slices)]
    if copy:
        cropped_data = cropped_data.copy()

    linear_part = affine[:3, :3]
    old_origin = affine[:3, 3]
    new_origin_voxel = np.array([s.start for s in slices])
    new_origin = old_origin + linear_part.dot(new_origin_voxel)

    new_affine = np.eye(4)
    new_affine[:3, :3] = linear_part
    new_affine[:3, 3] = new_origin

    return new_img_like(img, cropped_data, new_affine, copy_header=copy_header)


@fill_doc
def crop_img(
    img,
    rtol=1e-8,
    copy: bool = True,
    pad: bool = True,
    return_offset: bool = False,
    copy_header: bool = True,
) -> Nifti1Image | tuple[Nifti1Image, tuple[slice, ...]]:
    """Crop an image as much as possible.

    Will crop `img`, removing as many zero entries as possible without
    touching non-zero entries.
    Will leave one :term:`voxel` of zero padding
    around the obtained non-zero area in order
    to avoid sampling issues later on.

    Parameters
    ----------
    img : Niimg-like object
        Image to be cropped (see :ref:`extracting_data` for a detailed
        description of the valid input types).

    rtol : :obj:`float`, default=1e-08
        relative tolerance (with respect to maximal absolute value of the
        image), under which values are considered negligible and thus
        croppable.

    copy : :obj:`bool`, default=True
        Specifies whether cropped data is copied or not.

    pad : :obj:`bool`, default=True
        Toggles adding 1-voxel of 0s around the border.

    return_offset : :obj:`bool`, default=False
        Specifies whether to return the voxels from the
        original image that are kept in the output.

    %(copy_header)s

        .. nilearn_versionadded:: 0.11.0

    Returns
    -------
    cropped_im : Nifti1Image
        Cropped version of the input image
        If the specified image is empty, the original image will be returned.

    offset :  tuple of :py:class:`slice`
        Returned if ``return_offset=True``.
        Represents the voxels from the original
        image kept in the cropped volume.
        For example:

        .. code-block:: python

            [
                slice(dim1_first_voxel, dim1_last_voxel - 1, None),
                slice(dim2_first_voxel, dim2_last_voxel - 1, None),
                ...,
                slice(dimN_first_voxel, dimN_last_voxel - 1, None),
            ]

    Examples
    --------
    >>> import numpy as np
    >>> from nibabel import Nifti1Image
    >>>
    >>> affine = np.diag((4, 3, 2, 1))
    >>> data = np.zeros((5, 6, 7))
    >>> data[2:4, 1:5, 3:6] = 1
    >>> data[1, 1:5, 3:6] = 0.49
    >>>
    >>> img = Nifti1Image(data, affine=affine)
    >>> img.shape
    (5, 6, 7)
    >>>
    >>> cropped_img, offset = crop_img(img, return_offset=True)
    >>>
    >>> cropped_img.shape
    (5, 6, 5)
    >>> offset
    (slice(0, 5, None), slice(0, 6, None), slice(2, 7, None))
    """
    check_params(locals())

    img = check_niimg(img)
    data = _get_data(img)
    # cast to float to avoid overflow with (unsigned) integer data
    infinity_norm = max(-float(data.min()), float(data.max()))
    passes_threshold = np.logical_or(
        data < -rtol * infinity_norm, data > rtol * infinity_norm
    )

    if data.ndim == 4:
        passes_threshold = np.any(passes_threshold, axis=-1)
    coords = np.array(np.where(passes_threshold))

    # Sets full range if no data are found along the axis
    if coords.shape[1] == 0:
        start, end = np.array([0, 0, 0]), np.array(data.shape[:3])
        pad = False
        warnings.warn(
            f"No values above {rtol}. Returning original image.",
            stacklevel=find_stack_level(),
        )
    else:
        start = coords.min(axis=1)
        end = coords.max(axis=1) + 1

    # pad with one voxel to avoid resampling problems
    if pad:
        start = np.maximum(start - 1, 0)
        end = np.minimum(end + 1, data.shape[:3])

    slices = list(map(slice, [int(x) for x in start], [int(x) for x in end]))[
        :3
    ]
    cropped_im = _crop_img_to(img, slices, copy=copy, copy_header=copy_header)
    return (cropped_im, tuple(slices)) if return_offset else cropped_im


def compute_mean(imgs, target_affine=None, target_shape=None, smooth=False):
    """Compute the mean of the images over time or the 4th dimension.

    See mean_img for details about the API.
    """
    from nilearn.image.resampling import resample_img

    input_repr = repr_niimgs(imgs, shorten=True)

    imgs = check_niimg(imgs)
    mean_data = safe_get_data(imgs)
    affine = imgs.affine
    # Free memory ASAP
    del imgs
    if mean_data.ndim not in (3, 4):
        raise ValueError(
            "Computation expects 3D or 4D images, "
            f"but {mean_data.ndim} dimensions were given ({input_repr})"
        )
    if mean_data.ndim == 4:
        mean_data = mean_data.mean(axis=-1)
    else:
        mean_data = mean_data.copy()
    mean_data = resample_img(
        Nifti1Image(mean_data, affine),
        target_affine=target_affine,
        target_shape=target_shape,
        copy=False,
    )
    affine = mean_data.affine
    mean_data = get_data(mean_data)

    if smooth:
        nan_mask = np.isnan(mean_data)
        # The NaNs are restored right after smoothing, so do not report a
        # replacement that this function undoes.
        mean_data = smooth_array(
            mean_data,
            affine=np.eye(4),
            fwhm=smooth,
            ensure_finite=True,
            copy=False,
            verbose=0,
        )
        mean_data[nan_mask] = np.nan

    return mean_data, affine


def _compute_surface_mean(imgs: SurfaceImage) -> SurfaceImage:
    """Compute mean of a single surface image over its 2nd dimension."""
    data: PolyData | dict[str, np.ndarray]
    if len(imgs.shape) < 2 or imgs.shape[1] < 2:
        data = imgs.data
    else:
        data = {
            part: np.mean(value, axis=1).astype(float)
            for part, value in imgs.data.parts.items()
        }
    return new_img_like(imgs, data=data)


def _is_surface_img_or_iterable(
    imgs: object,
) -> TypeGuard[SurfaceImage | Iterable[SurfaceImage]]:
    return isinstance(imgs, SurfaceImage) or (
        isinstance(imgs, collections.abc.Iterable)
        and all(isinstance(x, SurfaceImage) for x in imgs)
    )


@overload
def mean_img(
    imgs: SurfaceImage | Iterable[SurfaceImage],
    target_affine=...,
    target_shape=...,
    verbose=...,
    n_jobs=...,
    copy_header: bool = ...,
) -> SurfaceImage: ...


@overload
def mean_img(
    imgs: NiimgLike | Iterable[NiimgLike],
    target_affine=...,
    target_shape=...,
    verbose=...,
    n_jobs=...,
    copy_header: bool = ...,
) -> Nifti1Image: ...


@fill_doc
def mean_img(
    imgs: NiimgLike
    | SurfaceImage
    | Iterable[NiimgLike]
    | Iterable[SurfaceImage],
    target_affine=None,
    target_shape=None,
    verbose=0,
    n_jobs=1,
    copy_header=True,
) -> Nifti1Image | SurfaceImage:
    """Compute the mean over images.

    This can be a mean over time or the 4th dimension for a volume,
    or the 2nd dimension for a surface image.

    Note that if list of 4D volume images (or 2D surface images)
    are given,
    the mean of each image is computed separately,
    and the resulting mean is computed after.

    Parameters
    ----------
    imgs : Niimg-like or :obj:`~nilearn.surface.SurfaceImage` object, or \
           iterable of Niimg-like or :obj:`~nilearn.surface.SurfaceImage`.
        Images to be averaged over 'time'
        (see :ref:`extracting_data`
        for a detailed description of the valid input types).

    %(target_affine)s
        Ignored for :obj:`~nilearn.surface.SurfaceImage`.

    %(target_shape)s
        Ignored for :obj:`~nilearn.surface.SurfaceImage`.

    %(verbose0)s

    n_jobs : :obj:`int`, default=1
        The number of CPUs to use to do the computation (-1 means
        'all CPUs').
        Ignored for :obj:`~nilearn.surface.SurfaceImage`.

    %(copy_header)s

        .. nilearn_versionadded:: 0.11.0

    Returns
    -------
    :obj:`~nibabel.nifti1.Nifti1Image` or :obj:`~nilearn.surface.SurfaceImage`
        Mean image.

    See Also
    --------
    nilearn.image.math_img : For more general operations on images.

    Examples
    --------
    >>> import numpy as np
    >>> from nibabel import Nifti1Image
    >>> # Create a 4D image with one volume of ones and one of zeros
    >>> shape = (2, 2, 2, 1)
    >>> img = Nifti1Image(np.concatenate([np.ones(shape),
    ...                                   np.zeros(shape)],
    ...                                  axis=-1),
    ...                   affine=np.eye(4),
    ...                   dtype=np.int32)
    >>>
    >>> # Compute the mean image and get its content as a numpy array
    >>> from nilearn.image import mean_img
    >>> mean_image = mean_img(img)
    >>> mean_image.get_fdata()
    array([[[0.5, 0.5],
            [0.5, 0.5]],
           [[0.5, 0.5],
            [0.5, 0.5]]])
    """
    check_params(locals())
    if _is_surface_img_or_iterable(imgs):
        surface_imgs = (
            imgs if isinstance(imgs, collections.abc.Iterable) else [imgs]
        )
        all_means = concat_imgs(
            [_compute_surface_mean(x) for x in surface_imgs]
        )
        return _compute_surface_mean(all_means)

    niimgs = stringify_path(imgs)
    if isinstance(niimgs, str) or not isinstance(
        niimgs, collections.abc.Iterable
    ):
        niimgs = [niimgs]

    imgs_iter = iter(niimgs)
    first_img = check_niimg(next(imgs_iter))

    # Compute the first mean to retrieve the reference
    # target_affine and target_shape if_needed
    n_imgs = 1
    running_mean, first_affine = compute_mean(
        first_img, target_affine=target_affine, target_shape=target_shape
    )

    if target_affine is None or target_shape is None:
        target_affine = first_affine
        target_shape = running_mean.shape[:3]

    for this_mean in Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(compute_mean)(
            n, target_affine=target_affine, target_shape=target_shape
        )
        for n in imgs_iter
    ):
        n_imgs += 1
        # compute_mean returns (mean_img, affine)
        this_mean = this_mean[0]
        running_mean += this_mean

    running_mean = running_mean / float(n_imgs)
    return new_img_like(
        first_img, running_mean, target_affine, copy_header=copy_header
    )


def swap_img_hemispheres(img) -> Nifti1Image:
    """Perform swapping of hemispheres in the indicated NIfTI image.

       Use case: synchronizing ROIs across hemispheres.

    Parameters
    ----------
    img : Niimg-like object
        Images to swap (see :ref:`extracting_data` for a detailed description
        of the valid input types).

    Returns
    -------
    :class:`~nibabel.nifti1.Nifti1Image`
        Hemispherically swapped image.

    Notes
    -----
    Assumes that the image is sagitally aligned.

    Should be used with caution (confusion might be caused with
    radio/neuro conventions)

    Note that this does not require a change of the affine matrix.

    Examples
    --------

    .. plot::

        >>> from nilearn.plotting import plot_stat_map, show
        >>> from nilearn.datasets import load_sample_motor_activation_image
        >>> from nilearn.image import swap_img_hemispheres
        >>>
        >>> motor_activation_image = load_sample_motor_activation_image()
        >>>
        >>> swapped_image = swap_img_hemispheres(motor_activation_image)
        >>>
        >>> fig1 = plot_stat_map(motor_activation_image, title="original")
        >>> fig2 = plot_stat_map(
        ...     swapped_image, title="swapped", cut_coords=fig1.cut_coords
        ... )
        >>>
        >>> show()
    """
    from nilearn.image import reorder_img

    # Check input is really a path to a nifti file or a nifti object
    img = check_niimg_3d(img)

    # get nifti in x-y-z order
    img = reorder_img(img)

    # create swapped nifti object
    out_img = new_img_like(img, get_data(img)[::-1], img.affine)

    return out_img


@overload
def index_img(imgs: SurfaceImage, index: ImgIndex) -> SurfaceImage: ...


@overload
def index_img(imgs: NiimgLike, index: ImgIndex) -> Nifti1Image: ...


def index_img(
    imgs: NiimgLike | SurfaceImage, index: ImgIndex
) -> Nifti1Image | SurfaceImage:
    """Index into an image in the last dimension.

    Common use cases include extracting an image out of `img` or
    creating a 4D (or 2D for surface) image
    whose data is a subset of `img` data.

    Parameters
    ----------
    imgs : 4D Niimg-like object or 2D :obj:`~nilearn.surface.SurfaceImage`
        See :ref:`extracting_data`.

    index : :obj:`int`, :obj:`slice`, :obj:`range`, :obj:`list` of \
            :obj:`int` or :obj:`bool`, :class:`numpy.ndarray`, \
            :class:`pandas.Series`, polars.Series, \
            :class:`pandas.DataFrame` or polars.DataFrame
        Used for indexing the data array in the last dimension.
        Integers select positions, booleans act as a mask.
        Dataframes must have a single column.

        .. nilearn_versionchanged:: 0.15.0

            Added support for polars dataframes and series,
            and for pandas dataframes with surface images.
            Dataframes with more than one column now raise a ``ValueError``.

    Returns
    -------
    :obj:`~nibabel.nifti1.Nifti1Image` or :obj:`~nilearn.surface.SurfaceImage`
        Indexed image.

    See Also
    --------
    nilearn.image.concat_imgs
    nilearn.image.iter_img

    Examples
    --------
    >>> # First we concatenate two MNI152 images to create a 4D-image.
    >>> from nilearn import datasets
    >>> from nilearn.image import concat_imgs, index_img
    >>> joint_mni_image = concat_imgs(
    ...     [datasets.load_mni152_template(), datasets.load_mni152_template()]
    ... )
    >>> print(joint_mni_image.shape)
    (197, 233, 189, 2)
    >>>
    >>> # We can now select one slice from the last dimension of this 4D-image.
    >>> single_mni_image = index_img(joint_mni_image, 1)
    >>> print(single_mni_image.shape)
    (197, 233, 189)
    >>>
    >>> # We can also select multiple frames using the `slice` constructor.
    >>> five_mni_images = concat_imgs([datasets.load_mni152_template()] * 5)
    >>> five_mni_images.shape
    (197, 233, 189, 5)
    >>> first_three_images = index_img(five_mni_images, slice(0, 3))
    >>> first_three_images.shape
    (197, 233, 189, 3)
    """
    if is_dataframe(index) or is_series(index):
        pandas_index = to_pandas(index)
        if (
            isinstance(pandas_index, pd.DataFrame)
            and pandas_index.shape[1] != 1
        ):
            raise ValueError(
                "A dataframe used as 'index' must have a single column. "
                f"Got {pandas_index.shape[1]} columns: "
                f"{list(pandas_index.columns)}."
            )
        index = pandas_index.to_numpy().flatten()

    if isinstance(imgs, SurfaceImage):
        imgs.data._check_ndims(2, var_name="imgs")
        return new_img_like(imgs, data=_extract_data(imgs, index))

    imgs = check_niimg_4d(imgs)
    return _index_img(imgs, index)


def _extract_data(img: SurfaceImage, index) -> dict[Any, np.ndarray]:
    """Extract data of a SurfaceImage a specified indices.

    Parameters
    ----------
    img : SurfaceImage object

    index : Any type compatible with numpy array indexing
        Used for indexing the 2D data array in the 2nd dimension.

    Returns
    -------
    a dict where each value contains the data extracted
    for each part
    """
    check_is_of_allowed_type(img, (SurfaceImage,), "img")
    mesh = img.mesh
    data = img.data
    data._check_parts()

    if isinstance(index, np.ndarray):
        return {hemi: data.parts[hemi][:, index].copy() for hemi in data.parts}

    if isinstance(index, int):
        last_dim = 1
    elif isinstance(index, slice):
        start, stop, step = index.indices(data._n_samples)
        last_dim = max(0, (stop - start + (step - 1)) // step)
    elif all(isinstance(x, bool) for x in index):
        last_dim = sum(index)
    else:
        last_dim = len(index)

    return {
        hemi: data.parts[hemi][:, index]
        .copy()
        .reshape(mesh.parts[hemi].n_vertices, last_dim)
        for hemi in data.parts
    }


def _index_img(img: Nifti1Image, index):
    """Helper function for check_niimg_4d."""  # noqa: D401
    # catch too-large negative indices
    if isinstance(index, int):
        n = img.shape[3]
        if index < -n or index >= n:
            raise IndexError(
                f"Integer index {index} out of range for last dimension"
                f" with size {n}"
            )

    if is_fancy(index):
        data = _get_data(img)[:, :, :, index]
    else:
        # this should be faster
        data = _get_data(img.slicer[..., index])

    return new_img_like(img, data, img.affine)


@overload
def iter_img(imgs: SurfaceImage) -> Iterator[SurfaceImage]: ...


@overload
def iter_img(imgs: NiimgLike) -> Iterator[Nifti1Image]: ...


def iter_img(imgs) -> Iterator[Nifti1Image | SurfaceImage]:
    """Iterate over images.

    Could be along the 4th dimension for 4D Niimg-like object
    or the 2nd dimension for 2D Surface images..

    Parameters
    ----------
    imgs : 4D Niimg-like object or :obj:`~nilearn.surface.SurfaceImage`
        See :ref:`extracting_data`.

    Returns
    -------
    Iterator of :class:`~nibabel.nifti1.Nifti1Image` \
        or :obj:`~nilearn.surface.SurfaceImage`

    See Also
    --------
    nilearn.image.index_img

    Examples
    --------
    >>> import numpy as np
    >>> from nibabel import Nifti1Image
    >>> from nilearn.image import iter_img
    >>>
    >>> # Create dummy 4D image.
    >>> affine = np.eye(4)
    >>> data = np.ones((3, 3, 3, 2))
    >>>
    >>> # Set different values for each 3D image in 4D series.
    >>> for i in range(data.shape[-1]):
    ...     data[:, :, :, i] = data[:, :, :, i] * i
    >>>
    >>> # Create 4D Nifti Image and print the shape of the data.
    >>> img_4d = Nifti1Image(data, affine)
    >>> f"{img_4d.__class__.__name__} with shape= {img_4d.shape}"
    'Nifti1Image with shape= (3, 3, 3, 2)'
    >>>
    >>> # iter_img creates a generator object.
    >>> all_images = iter_img(img_4d)
    >>> type(all_images)
    <class 'generator'>
    >>>
    >>> # Let's check its content.
    >>> [f"{x.__class__.__name__} with shape= {x.shape}" for x in all_images]
    ['Nifti1Image with shape= (3, 3, 3)', 'Nifti1Image with shape= (3, 3, 3)']
    """
    if isinstance(imgs, SurfaceImage):
        imgs = at_least_2d(imgs)
        output = (index_img(imgs, i) for i in range(imgs.shape[1]))
        return output
    return check_niimg_4d(imgs, return_iterator=True)


def _downcast_from_int64_if_possible(data):
    """Try to downcast to int32 if possible.

    If `data` is 64-bit ints and can be converted to (signed) int 32,
    return an int32 copy, otherwise return `data` itself.
    """
    if data.dtype not in (np.int64, np.uint64):
        return data
    img_min, img_max = np.min(data), np.max(data)
    type_info = np.iinfo(np.int32)
    can_cast = type_info.min <= img_min and type_info.max >= img_max
    if can_cast:
        warnings.warn(
            "Data array used to create a new image contains 64-bit ints. "
            "This is likely due to creating the array with numpy and "
            "passing `int` as the `dtype`. Many tools such as FSL and SPM "
            "cannot deal with int64 in Nifti images, so for compatibility the "
            "data has been converted to int32.",
            stacklevel=find_stack_level(),
        )
        return data.astype("int32")
    warnings.warn(
        "Data array used to create a new image contains 64-bit ints, and "
        "some values too large to store in 32-bit ints. The resulting image "
        "thus contains 64-bit ints, which may cause some compatibility issues "
        "with some other tools or an error when saving the image to a "
        "Nifti file.",
        stacklevel=find_stack_level(),
    )
    return data


def _copy_header(header_to_copy, data):
    """Return a copy of a header."""
    header = header_to_copy.copy()
    if _is_iterable_not_str(header):
        if "scl_slope" in header:
            header["scl_slope"] = 0.0
        if "scl_inter" in header:
            header["scl_inter"] = 0.0
        # 'glmax' is removed for Nifti2Image. Modify only if 'glmax' is
        # available in header. See issue #1611
        if "glmax" in header:
            header["glmax"] = 0.0
        if "cal_max" in header:
            header["cal_max"] = np.max(data) if data.size > 0 else 0.0
        if "cal_min" in header:
            header["cal_min"] = np.min(data) if data.size > 0 else 0.0
    return header


@overload
def new_img_like(
    ref_niimg: SurfaceImage,
    data,
    affine=...,
    copy_header: bool = ...,
) -> SurfaceImage: ...


@overload
def new_img_like(
    ref_niimg: NiimgLike | Iterable[NiimgLike],
    data,
    affine=...,
    copy_header: bool = ...,
) -> Nifti1Image: ...


@fill_doc
def new_img_like(
    ref_niimg, data, affine=None, copy_header=True
) -> Nifti1Image | SurfaceImage:
    """Create a new image of the same class as the reference image.

    Parameters
    ----------
    ref_niimg : Niimg-like object or :obj:`~nilearn.surface.SurfaceImage`
        Reference image. The new image will be of the same type.

    data : :class:`numpy.ndarray`, :obj:`~nilearn.surface.PolyData`, \
           or :obj:`dict` of  \
           :obj:`numpy.ndarray`, \
           :obj:`str`, \
           :obj:`pathlib.Path`

        Data to be stored in the image. If data dtype is a boolean, then data
        is cast to 'uint8' by default.

        .. nilearn_versionchanged:: 0.9.2
            Changed default dtype casting of booleans from 'int8' to 'uint8'.

        If ``ref_niimg`` is a Niimg-like object,
        then data must be a :class:`numpy.ndarray`.

    affine : 4x4 :class:`numpy.ndarray`, default=None
        Transformation matrix.
        Ignored for :obj:`~nilearn.surface.SurfaceImage`.

    %(copy_header)s

    Returns
    -------
    Niimg-like or :obj:`~nilearn.surface.SurfaceImage` object
        A loaded image with the same file type (and, optionally, header)
        as the reference image.

    Examples
    --------
    >>> import numpy as np
    >>> from nibabel import Nifti1Image
    >>> from nilearn.image import new_img_like
    >>>
    >>> # create a Nifti1Image
    >>> data1 = np.array([[[0., 0.2, 0.8],
    ...                   [1.5, 3.0, 0.1],
    ...                   [0.4, 2.2, 0.0]]])
    >>> affine = np.diag((4, 3, 2, 1))
    >>> img1 = Nifti1Image(data1, affine, dtype=np.int32)
    >>>
    >>> # create a new image from data2, and we would like to create an
    >>> # image of the same type with img_1.
    >>> data2 = np.array([[[0., 0.5, 0.3],
    ...                   [2.5, 2.0, 0.2],
    ...                   [0.1, 0.2, 1.0]]])
    >>> img2 = new_img_like(img1, data2)
    >>> type(img2)
    <class 'nibabel.nifti1.Nifti1Image'>
    >>> np.allclose(img1.affine, img2.affine)
    True
    """
    check_params(locals())

    if isinstance(ref_niimg, SurfaceImage):
        mesh = ref_niimg.mesh
        return SurfaceImage(
            mesh=deepcopy(mesh),
            data=data,
        )
    elif not is_volume_image(ref_niimg):
        raise TypeError(
            f"The reference image should be a niimg. {ref_niimg!r} was passed"
        )
    # Hand-written loading code to avoid too much memory consumption
    ref_niimg = stringify_path(ref_niimg)

    check_plain_iter = hasattr(ref_niimg, "__iter__") and not (
        isinstance(ref_niimg, str) or hasattr(ref_niimg, "get_fdata")
    )
    if check_plain_iter:
        ref_niimg = ref_niimg[0]
        ref_niimg = stringify_path(ref_niimg)

    check_data_affine = not (
        hasattr(ref_niimg, "get_fdata") and hasattr(ref_niimg, "affine")
    )
    if check_data_affine:
        ref_niimg = load(ref_niimg)

    if affine is None:
        affine = ref_niimg.affine
    if data.dtype == bool:
        data = as_ndarray(data, dtype=np.uint8)
    else:
        data = _downcast_from_int64_if_possible(data)
    header = None
    if copy_header and ref_niimg.header is not None:
        header = _copy_header(header_to_copy=ref_niimg.header, data=data)
    klass = ref_niimg.__class__
    if klass is Nifti1Pair:
        # Nifti1Pair is an internal class, without a to_filename,
        # we shouldn't return it
        klass = Nifti1Image
    return klass(data, affine, header=header)


@fill_doc
def _apply_cluster_size_threshold(arr, cluster_threshold, copy=True):
    """Apply cluster-extent thresholding to voxel-wise thresholded array.

    Parameters
    ----------
    arr : :obj:`numpy.ndarray` of shape (X, Y, Z)
        3D array that has been thresholded at the voxel level.

    %(cluster_threshold)s

    copy : :obj:`bool`, default=True
        Whether to copy the array before modifying it or not.

    Returns
    -------
    arr : :obj:`numpy.ndarray` of shape (X, Y, Z)
        Cluster-extent thresholded array.

    Notes
    -----
    Clusters are defined in a bi-sided manner;
    both negative and positive clusters are evaluated,
    but this is done separately for each sign.

    Clusters are defined using 6-connectivity, also known as NN1 (in AFNI) or
    "faces" connectivity.
    """
    check_params(locals())
    assert arr.ndim == 3

    if copy:
        arr = arr.copy()

    # Define array for 6-connectivity, aka NN1 or "faces"
    bin_struct = generate_binary_structure(3, 1)

    for sign in np.unique(np.sign(arr)):
        # Binarize using one-sided cluster-defining threshold
        binarized = ((arr * sign) > 0).astype(int)

        # Apply cluster threshold
        label_map = label(binarized, bin_struct)[0]
        clust_ids = sorted(np.unique(label_map)[1:])
        for c_val in clust_ids:
            if np.sum(label_map == c_val) < cluster_threshold:
                arr[label_map == c_val] = 0

    return arr


@overload
def threshold_img(
    img: SurfaceImage,
    threshold,
    cluster_threshold: ClusterThreshold = ...,
    two_sided: bool = ...,
    mask_img=...,
    copy: bool = ...,
    copy_header: bool = ...,
) -> SurfaceImage: ...


@overload
def threshold_img(
    img: NiimgLike,
    threshold,
    cluster_threshold: ClusterThreshold = ...,
    two_sided: bool = ...,
    mask_img=...,
    copy: bool = ...,
    copy_header: bool = ...,
) -> Nifti1Image: ...


@fill_doc
def threshold_img(
    img: SurfaceImage | NiimgLike,
    threshold: float | str,
    cluster_threshold: ClusterThreshold = 0,
    two_sided: bool = True,
    mask_img: SurfaceImage | NiimgLike | None = None,
    copy: bool = True,
    copy_header: bool = True,
) -> SurfaceImage | Nifti1Image:
    """Threshold the given input image, mostly statistical or atlas images.

    Thresholding can be done based on direct image intensities or selection
    threshold with given percentile.

    - If ``threshold`` is a :obj:`float`:

      we threshold the image based on image intensities.

      - When ``two_sided`` is True:

        The given value should be within the range of minimum and maximum
        intensity of the input image.
        All intensities in the interval ``(-threshold, threshold)`` will be
        set to zero.

      - When ``two_sided`` is False:

        - If the threshold is negative:

          It should be greater than the minimum intensity of the input data.
          All intensities greater than the specified threshold will be set to
          zero.
          All other intensities keep their original values.

        - If the threshold is positive:

          then it should be less than the maximum intensity of the input data.
          All intensities less than the specified threshold will be set to
          zero.
          All other intensities keep their original values.

    - If threshold is :obj:`str`:

      The number part should be in interval ``[0, 100]``.
      We threshold the image based on the score obtained using this percentile
      on the image data.
      The percentile rank is computed using
      :func:`scipy.stats.scoreatpercentile`.

      - When ``two_sided`` is True:

        The score is calculated on the absolute values of data.

      - When ``two_sided`` is False:

        The score is calculated only on the non-negative values of data.

    .. nilearn_versionadded:: 0.2

    .. nilearn_versionchanged:: 0.9.0
        New ``cluster_threshold`` and ``two_sided`` parameters added.

    .. nilearn_versionchanged:: 0.12.0
        Add support for SurfaceImage.

    Parameters
    ----------
    img : a 3D/4D Niimg-like object or a :obj:`~nilearn.surface.SurfaceImage`
        Image containing statistical or atlas maps which should be thresholded.

    threshold : :obj:`float` or :obj:`str`
        Threshold that is used to set certain voxel intensities to zero.
        If threshold is float, it should be within the range of minimum and the
        maximum intensity of the data.
        If `two_sided` is True, threshold cannot be negative.
        If threshold is :obj:`str`,
        the given string should be
        within the range of ``"0%%"`` to ``"100%%"``.

    cluster_threshold : :obj:`float` or :obj:`int`, default=0
        Cluster size threshold, in voxels / vertices.
        In the returned thresholded map,
        sets of connected voxels / vertices (``clusters``)
        with size smaller than this number
        will be removed.

        .. nilearn_versionadded:: 0.9.0

    two_sided : :obj:`bool`, default=True
        Whether the thresholding should yield both positive and negative
        part of the maps.

        .. nilearn_versionadded:: 0.9.0

    mask_img : Niimg-like object or a :obj:`~nilearn.surface.SurfaceImage` \
        or None, default=None
        Mask image applied to mask the input data.
        If None, no masking will be applied.

    copy : :obj:`bool`, default=True
        If True, input array is not modified. True by default: the filtering
        is not performed in-place.

    %(copy_header)s

        .. nilearn_versionadded:: 0.11.0

    Returns
    -------
    :obj:`~nibabel.nifti1.Nifti1Image` \
        or a :obj:`~nilearn.surface.SurfaceImage`
        Thresholded image of the given input image.

    Raises
    ------
    ValueError
        If threshold is of type str but is not a non-negative number followed
        by the percent sign.
        If threshold is a negative float and `two_sided` is True.
    TypeError
        If threshold is neither float nor a string in correct percentile
        format.

    See Also
    --------
    nilearn.glm.threshold_stats_img :
        Threshold a statistical image using the alpha value, optionally with
        false positive control.

    Examples
    --------
    >>> import numpy as np
    >>> from nibabel import Nifti1Image
    >>> # Create a 3D "statistical map" with a mix of values
    >>> data = np.array([[[0., 0.2, 0.8],
    ...                   [1.5, 3.0, 0.1],
    ...                   [0.4, 2.2, 0.0]]])
    >>> img = Nifti1Image(data, affine=np.eye(4), dtype=np.int32)
    >>>
    >>> # Threshold: voxels with intensity < 1.0 are set to zero
    >>> from nilearn.image import threshold_img
    >>> thresholded_img = threshold_img(img, threshold=1.0, two_sided=False)
    >>> thresholded_img.get_fdata()
    array([[[0. , 0. , 0. ],
            [1.5, 3. , 0. ],
            [0. , 2.2, 0. ]]])
    """
    check_params(locals())

    if not isinstance(img, (NiimgLike, SurfaceImage)):
        raise TypeError(
            "'img' should be a 3D/4D Niimg-like object or a SurfaceImage. "
            f"Got {img.__class__.__name__}."
        )

    if isinstance(img, NiimgLike):
        if mask_img is not None and not isinstance(mask_img, NiimgLike):
            raise TypeError(
                "If 'img' is a Niimg-like object, "
                "'mask_img' should also be "
                "a 3D Niimg-like object. "
                f"Got {mask_img.__class__.__name__}."
            )
        return _threshold_img_volume(
            img=img,
            threshold=threshold,
            cluster_threshold=cluster_threshold,
            two_sided=two_sided,
            mask_img=mask_img,
            copy=copy,
            copy_header=copy_header,
        )

    if mask_img is not None and not isinstance(mask_img, SurfaceImage):
        raise TypeError(
            "If 'img' is a SurfaceImage object, "
            "'mask_img' should also be "
            "a SurfaceImage object. "
            f"Got {mask_img.__class__.__name__}."
        )

    return _threshold_img_surface(
        img=img,
        threshold=threshold,
        cluster_threshold=cluster_threshold,
        two_sided=two_sided,
        mask_img=mask_img,
        copy=copy,
    )


def _threshold_img_volume(
    img: NiimgLike,
    threshold: float | str,
    cluster_threshold: ClusterThreshold = 0,
    two_sided: bool = True,
    mask_img: NiimgLike | None = None,
    copy: bool = True,
    copy_header: bool = False,
) -> Nifti1Image:
    """Handle thresholding for volume (Niimg-like) images."""
    from nilearn.image.resampling import resample_img
    from nilearn.masking import load_mask_img

    img = check_niimg(img)
    img_data = safe_get_data(img, ensure_finite=True, copy_data=copy)
    affine = img.affine
    img_data_for_cutoff = img_data

    if mask_img is not None:
        mask_img = check_niimg_3d(mask_img)
        if not check_same_fov(img, mask_img):
            mask_img = resample_img(
                mask_img,
                target_affine=affine,
                target_shape=img.shape[:3],
                interpolation="nearest",
            )
        mask_data, _ = load_mask_img(mask_img)
        img_data_for_cutoff = img_data_for_cutoff[mask_data != 0.0]
        img_data[mask_data == 0.0] = 0.0

    cutoff_threshold = check_threshold(
        threshold,
        img_data_for_cutoff,
        percentile_func=scoreatpercentile,
        name="threshold",
        two_sided=two_sided,
    )

    img_data = _apply_threshold(img_data, two_sided, cutoff_threshold)

    expand = img_data.ndim == 3
    if expand:
        img_data = img_data[:, :, :, None]
    if cluster_threshold > 0:
        for i_vol in range(img_data.shape[3]):
            img_data[..., i_vol] = _apply_cluster_size_threshold(
                img_data[..., i_vol],
                cluster_threshold,
            )
    if expand:
        img_data = img_data[:, :, :, 0]

    return new_img_like(img, img_data, affine, copy_header=copy_header)


def _threshold_img_surface(
    img: SurfaceImage,
    threshold: float | str,
    cluster_threshold: ClusterThreshold = 0,
    two_sided: bool = True,
    mask_img: SurfaceImage | None = None,
    copy: bool = True,
) -> SurfaceImage:
    """Handle thresholding for SurfaceImage objects."""
    from nilearn.masking import load_mask_img

    if copy:
        img = deepcopy(img)
    img_data = get_surface_data(img, ensure_finite=True)
    img_data_for_cutoff = img_data

    if mask_img is not None:
        check_polymesh_equal(mask_img.mesh, img.mesh)
        mask_img, _ = load_mask_img(mask_img)
        mask_data = get_surface_data(mask_img)
        img_data_for_cutoff = img_data_for_cutoff[mask_data != 0.0]
        for hemi in mask_img.data.parts:
            mask = mask_img.data.parts[hemi]
            img.data.parts[hemi][mask == 0.0] = 0.0

    cutoff_threshold = check_threshold(
        threshold,
        img_data_for_cutoff,
        percentile_func=scoreatpercentile,
        name="threshold",
        two_sided=two_sided,
    )

    img_data = _apply_threshold(img, two_sided, cutoff_threshold)

    if cluster_threshold > 0:
        for hemi in img_data.data.parts:
            clusters, labels = find_surface_clusters(
                img_data.mesh.parts[hemi], img_data.data.parts[hemi]
            )
            exclude_labels = set(
                clusters.loc[clusters["size"] < cluster_threshold, "index"]
            )
            exclude = np.isin(labels, list(exclude_labels))
            img_data.data.parts[hemi][exclude] = 0

    return new_img_like(img, img_data.data)


def _apply_threshold(img_data, two_sided, cutoff_threshold):
    """Apply a given threshold to an 'image'.

    If the image is a Surface applies to each part.

    Parameters
    ----------
    img_data : np.ndarray or SurfaceImage

    two_sided : :obj:`bool`, default=True
        Whether the thresholding should yield both positive and negative
        part of the maps.

    cutoff_threshold : :obj:`int`
        Effective threshold returned by check_threshold.

    Returns
    -------
    np.ndarray or SurfaceImage
    """
    if isinstance(img_data, SurfaceImage):
        for hemi, value in img_data.data.parts.items():
            img_data.data.parts[hemi] = _apply_threshold(
                value, two_sided, cutoff_threshold
            )
        return img_data

    if two_sided:
        mask = (-cutoff_threshold < img_data) & (img_data < cutoff_threshold)
    elif cutoff_threshold >= 0:
        mask = img_data < cutoff_threshold
    else:
        mask = img_data > cutoff_threshold

    img_data[mask] = 0.0

    return img_data


def _are_all_surface_images(
    imgs: dict[str, Any],
) -> TypeGuard[dict[str, SurfaceImage]]:
    return all(isinstance(x, SurfaceImage) for x in imgs.values())


def _math_img_surface(
    formula: str, imgs: dict[str, SurfaceImage]
) -> SurfaceImage:
    """Apply a math formula onto surface images, returns SurfaceImage."""
    first_img = next(iter(imgs.values()))
    for image in imgs.values():
        assert_polymesh_equal(first_img.mesh, image.mesh)

    # Computing input data as a dictionary of numpy arrays.
    data_dict = {k: {} for k in first_img.data.parts}
    for key, surf_img in imgs.items():
        for k, v in surf_img.data.parts.items():
            data_dict[k][key] = v

    # Add a reference to numpy in the kwargs of eval
    # so that numpy functions can be called from there.
    result = {}
    try:
        for k in data_dict:
            result[k] = eval(formula, {**data_dict[k], "np": np})
    except Exception as exc:
        exc.args = (
            f"Input formula couldn't be processed, you provided '{formula}',",
            *exc.args,
        )
        raise

    return new_img_like(first_img, result)


def _math_img_volume(
    formula: str,
    imgs: dict[str, Nifti1Image],
    copy_header_from: str | None = None,
) -> Nifti1Image:
    """Apply a math formula onto volumes images, returns Nifti1Image."""
    if copy_header_from is not None and copy_header_from not in imgs:
        raise ValueError(
            f"{copy_header_from=} but '{copy_header_from}' "
            "is missing from 'imgs' that contains: "
            f"{imgs.keys()}"
        )

    # Computing input data as a dictionary of numpy arrays. Keep a reference
    # niimg for building the result as a new niimg.
    data_dict: dict[str, Any | dict[str, Any]] = {}
    for key, img in imgs.items():
        data_dict[key] = safe_get_data(img)

    # Add a reference to numpy in the kwargs of eval so that numpy functions
    # can be called from there.
    data_dict["np"] = np
    try:
        result = eval(formula, data_dict)
    except Exception as exc:
        exc.args = (
            f"Input formula couldn't be processed, you provided '{formula}',",
            *exc.args,
        )
        raise

    if copy_header_from is None:
        return new_img_like(img, result, img.affine, copy_header=False)

    niimg = check_niimg(imgs[copy_header_from])
    # only copy the header if the result and the input image to copy the
    # header from have the same shape
    if result.ndim != niimg.ndim:
        raise ValueError(
            "Cannot copy the header. "
            "The result of the formula has a different number of "
            "dimensions than the image to copy the header from."
        )
    return new_img_like(niimg, result, niimg.affine)


@overload
def math_img(
    formula: str,
    copy_header_from: str | None = None,
    **imgs: SurfaceImage,
) -> SurfaceImage: ...


@overload
def math_img(
    formula: str,
    copy_header_from: str | None = None,
    **imgs: NiimgLike,
) -> Nifti1Image: ...


def math_img(
    formula: str,
    copy_header_from: str | None = None,
    **imgs: NiimgLike | SurfaceImage,
) -> SurfaceImage | Nifti1Image:
    """Interpret a numpy based string formula using niimg in named parameters.

    .. nilearn_versionadded:: 0.2.3

    Parameters
    ----------
    formula : :obj:`str`
        The mathematical formula to apply to image internal data. It can use
        numpy imported as 'np'.

    copy_header_from : :obj:`str` or None, default=None
        The header of this image will be copied to the result of the formula.
        Note that the result image and the image to copy the header from,
        should have the same number of dimensions.
        If None, the default
        :class:`~nibabel.nifti1.Nifti1Header` is used.

        .. note:

            It is technically possible to pass an image
            to copy the header from,
            but that is unused in the formula.

            .. code-block:: python

                math_img("img1 + img2",
                         copy_header_from="img3",
                         img1=anat1,
                         img2=anat2,
                         img3=anat3)

        Ignored for :obj:`~nilearn.surface.SurfaceImage`.

        .. nilearn_versionadded:: 0.10.4

    imgs : images (:class:`~nibabel.nifti1.Nifti1Image` or file names \
           or :obj:`~nilearn.surface.SurfaceImage` object)
        Keyword arguments corresponding to the variables in the formula as
        images.
        All input images should have the same 'geometry':

        - shape and affine for volume data
        - mesh (coordinates and faces) for surface data

    Returns
    -------
    :class:`~nibabel.nifti1.Nifti1Image` \
    or :obj:`~nilearn.surface.SurfaceImage` object
        Result of the formula as an image.
        Note that the dimension of the result image
        can be smaller than the input image.
        For volume image input, the affine is the same as the input images.
        For surface image input, the mesh is the same as the input images.

    See Also
    --------
    nilearn.image.mean_img : To simply compute the mean of multiple images

    Notes
    -----
    This function is the Python equivalent of ImCal in SPM or fslmaths
    in FSL.

    Examples
    --------
    >>> # Let's load an image using nilearn datasets module.
    >>> from nilearn import datasets
    >>> anatomical_image = datasets.load_mni152_template()
    >>>
    >>> # Now we can use any numpy function on this image.
    >>> from nilearn.image import math_img
    >>> log_img = math_img("np.log(img)", img=anatomical_image)
    >>>
    >>> # We can also apply mathematical operations on several images.
    >>> result_img = math_img("img1 + img2",
    ...                       img1=anatomical_image, img2=log_img)

    The result image will have the same shape and affine as the input images;
    but might have different header information, specifically the TR value,
    see :gh:`2645`.

    We can also copy the header from one of the input images using
    ``copy_header_from``.

    >>> result_img_with_header = math_img("img1 + img2",
    ...                                   img1=anatomical_image,
    ...                                   img2=log_img,
    ...                                   copy_header_from="img1")
    """
    img_missing_from_formula = [
        x for x in imgs if x not in formula and x != copy_header_from
    ]
    if img_missing_from_formula:
        warnings.warn(
            f"Some images ({img_missing_from_formula}) "
            f"are not mentioned in the {formula=}.",
            stacklevel=find_stack_level(),
        )

    if _are_all_surface_images(imgs):
        if copy_header_from is not None:
            warnings.warn(
                (
                    "'copy_header_from' is not used with SurfaceImage. "
                    f"Got: {copy_header_from=}"
                ),
                stacklevel=find_stack_level(),
            )

        return _math_img_surface(formula=formula, imgs=imgs)
    else:
        try:
            niimgs: dict[str, Nifti1Image] = {
                k: check_niimg(v) for k, v in imgs.items()
            }
            check_same_fov(*list(niimgs.values()), raise_error=True)
        except Exception as exc:
            exc.args = (
                "Input images cannot be compared, "
                f"you provided '{imgs.values()}',",
                *exc.args,
            )
            raise
        return _math_img_volume(
            formula=formula, imgs=niimgs, copy_header_from=copy_header_from
        )


@overload
def binarize_img(
    img: SurfaceImage,
    threshold=0.0,
    mask_img: SurfaceImage | NiimgLike | None = ...,
    two_sided: bool = ...,
    copy_header: bool = ...,
) -> SurfaceImage: ...


@overload
def binarize_img(
    img: NiimgLike,
    threshold=0.0,
    mask_img: SurfaceImage | NiimgLike | None = ...,
    two_sided: bool = ...,
    copy_header: bool = ...,
) -> Nifti1Image: ...


@fill_doc
def binarize_img(
    img: SurfaceImage | NiimgLike,
    threshold=0.0,
    mask_img: SurfaceImage | NiimgLike | None = None,
    two_sided: bool = False,
    copy_header: bool = True,
) -> SurfaceImage | Nifti1Image:
    """Binarize an image such that its values are either 0 or 1.

    .. nilearn_versionadded:: 0.8.1

    Parameters
    ----------
    img : a 3D/4D Niimg-like object or :obj:`~nilearn.surface.SurfaceImage`
        Image which should be binarized.

    threshold : :obj:`float` or :obj:`str`, default=0.0
        If float, we threshold the image based on image intensities meaning
        voxels which have intensities greater than this value will be kept.
        The given value should be within the range of minimum and
        maximum intensity of the input image.
        If string, it should finish with percent sign e.g. "80%%" and we
        threshold based on the score obtained using this percentile on
        the image data. The voxels which have intensities greater than
        this score will be kept. The given string should be
        within the range of "0%%" to "100%%".

    mask_img : Niimg-like object or :obj:`~nilearn.surface.SurfaceImage`, \
               default=None
        Mask image applied to mask the input data.
        If None, no masking will be applied.

    two_sided : :obj:`bool`, default=False
        If `True`, threshold is applied to the absolute value of the image.
        If `False`, threshold is applied to the original value of the image.

        .. nilearn_versionadded:: 0.10.3

        .. nilearn_versionchanged:: 0.13.0

            Default was changed to False.

     %(copy_header)s

        .. nilearn_versionadded:: 0.11.0

    Returns
    -------
    :class:`~nibabel.nifti1.Nifti1Image` or \
        :obj:`~nilearn.surface.SurfaceImage`
        Binarized version of the given input image. Output dtype is int8.

    See Also
    --------
    nilearn.image.threshold_img : To simply threshold but not binarize images.

    Examples
    --------
    >>> # Let's load an image using nilearn datasets module
    >>> from nilearn import datasets
    >>> anatomical_image = datasets.load_mni152_template()
    >>>
    >>> # Now we binarize it, generating a pseudo brainmask
    >>> from nilearn.image import binarize_img
    >>> img = binarize_img(anatomical_image)
    """
    check_params(locals())

    thresholded_img = threshold_img(
        img,
        threshold,
        mask_img=mask_img,
        two_sided=two_sided,
        copy_header=copy_header,
    )
    # surface images have no header to copy
    copy_header_from = (
        None if isinstance(thresholded_img, SurfaceImage) else "img"
    )
    return math_img(
        "img.astype(bool).astype('int8')",
        img=thresholded_img,
        copy_header_from=copy_header_from,
    )


@overload
def clean_img(
    imgs: SurfaceImage,
    runs: np.ndarray | None = ...,
    detrend: bool = ...,
    standardize: Standardize = ...,
    confounds: SingleConfound
    | DataFrameLike
    | list[SingleConfound | DataFrameLike]
    | None = ...,
    low_pass: LowPass = ...,
    high_pass: HighPass = ...,
    t_r: Tr = ...,
    ensure_finite: bool = ...,
    mask_img: SurfaceImage | None = ...,
    **kwargs,
) -> SurfaceImage: ...


@overload
def clean_img(
    imgs: NiimgLike | list[NiimgLike],
    runs: np.ndarray | None = ...,
    detrend: bool = ...,
    standardize: Standardize = ...,
    confounds: SingleConfound
    | DataFrameLike
    | list[SingleConfound | DataFrameLike]
    | None = ...,
    low_pass: LowPass = ...,
    high_pass: HighPass = ...,
    t_r: Tr = ...,
    ensure_finite: bool = ...,
    mask_img: NiimgLike | None = ...,
    **kwargs,
) -> Nifti1Image: ...


@fill_doc
def clean_img(
    imgs: SurfaceImage | NiimgLike | list[NiimgLike],
    runs: np.ndarray | None = None,
    detrend: bool = True,
    standardize: Standardize = "zscore_sample",
    confounds: SingleConfound
    | DataFrameLike
    | list[SingleConfound | DataFrameLike]
    | None = None,
    low_pass: LowPass = None,
    high_pass: HighPass = None,
    t_r: Tr = None,
    ensure_finite: bool = False,
    mask_img: SurfaceImage | NiimgLike | None = None,
    **kwargs,
) -> SurfaceImage | Nifti1Image:
    """Improve :term:`SNR` on masked :term:`fMRI` signals.

    This function can do several things on the input signals, in
    the following order:

    - detrend
    - low- and high-pass filter
    - remove confounds
    - standardize

    Low-pass filtering improves specificity.

    High-pass filtering should be kept small, to keep some sensitivity.

    Filtering is only meaningful on evenly-sampled signals.

    According to Lindquist et al. (2018), removal of confounds will be done
    orthogonally to temporal filters (low- and/or high-pass filters), if both
    are specified.

    .. nilearn_versionadded:: 0.2.5

    Parameters
    ----------
    imgs : 4D image Niimg-like object or \
           2D :obj:`~nilearn.surface.SurfaceImage`
        The signals in the last dimension are filtered (see
        :ref:`extracting_data` for a detailed description of the valid input
        types).

    runs : :class:`numpy.ndarray`, default=``None``
        Add a run level to the cleaning process. Each run will be
        cleaned independently. Must be a 1D array of n_samples elements.

        .. warning::

            'runs' replaces 'sessions' after release 0.10.0.
            Using 'session' will result in an error after release 0.10.0.

    detrend : :obj:`bool`, default=True
        If detrending should be applied on timeseries
        (before confound removal).

    %(standardize_zscore)s

    %(confounds_clean_img)s

        .. nilearn_versionchanged:: 0.15.0

            Added support for polars dataframes.

    %(low_pass)s

    %(high_pass)s

    t_r : :obj:`float`, :obj:`int` or None, default=None
        Repetition time, in second (sampling period). Set to None if not
        specified. Mandatory if used together with `low_pass` or `high_pass`.

    ensure_finite : :obj:`bool`, default=False
        If True, the non-finite values (NaNs and infs) found in the images
        will be replaced by zeros.

    mask_img : Niimg-like object or :obj:`~nilearn.surface.SurfaceImage`,\
               default=None
        If provided, signal is only cleaned from voxels inside the mask.
        If mask is provided, it should have same shape and affine as imgs.
        If not provided, all voxels / verrices are used.
        See :ref:`extracting_data`.

    kwargs : :obj:`dict`
        Keyword arguments to be passed to functions called
        within this function.
        Kwargs prefixed with ``'clean__'`` will be passed to
        :func:`~nilearn.signal.clean`.
        Within :func:`~nilearn.signal.clean`, kwargs prefixed with
        ``'butterworth__'`` will be passed to the Butterworth filter
        (i.e., ``clean__butterworth__``).

    Returns
    -------
    Niimg-like object or :obj:`~nilearn.surface.SurfaceImage`
        Input images, cleaned. Same shape as `imgs`.

    See Also
    --------
        nilearn.signal.clean

    Notes
    -----
    Confounds removal is based on a projection on the orthogonal
    of the signal space from :footcite:t:`Friston1994`.

    Orthogonalization between temporal filters and confound removal is based on
    suggestions in :footcite:t:`Lindquist2018`.

    References
    ----------
    .. footbibliography::

    Examples
    --------

    .. plot::

        >>> import numpy as np
        >>> from nibabel import Nifti1Image
        >>>
        >>> from nilearn.image import clean_img
        >>>
        >>> # Create a nifti image where each voxel
        >>> # contains a noisy sine wave with an extra linear trend.
        >>> t = np.linspace(1, 30, 100)
        >>> signal = np.sin(t) * 2 + t - 10
        >>> signal += np.random.default_rng(42).normal(size=t.shape)
        >>> raw_data = np.broadcast_to(signal, (2, 2, 2, 100))
        >>> raw_img = Nifti1Image(raw_data, affine=np.eye(4))
        >>>
        >>> # Clean the image with a low pass filter.
        >>> cleaned_img = clean_img(raw_img,
        ...                         low_pass=0.2,
        ...                         t_r = 1,
        ...                         standardize=None)
        >>>
        >>> # Plot the results
        >>> from matplotlib import pyplot as plt
        >>>
        >>> cleaned_data = cleaned_img.get_fdata()
        >>> fig = plt.plot(t, raw_data[1, 1, 1], color="red")
        >>> fig = plt.plot(t, cleaned_data[1, 1, 1], color="green")
        >>> leg = plt.legend(["raw", "cleaned"])
        >>> plt.show()
    """
    check_params(locals())
    # Avoid circular import
    from nilearn import masking

    # Check if t_r is set, otherwise propose t_r from imgs header
    if (low_pass is not None or high_pass is not None) and t_r is None:
        # We raise an error, instead of using the header's t_r as this
        # value is considered to be non-reliable
        extra = ""
        if not isinstance(imgs, SurfaceImage):
            imgs_ = check_niimg_4d(imgs)

            if TYPE_CHECKING:
                # dirty type narrowing for static type checking
                assert isinstance(imgs, Nifti1Image)

            extra = (
                f"imgs header suggest it to be {imgs.header.get_zooms()[3]}"
            )
        raise ValueError(
            "Repetition time (t_r) must be specified for filtering. "
            "You specified None. "
            f"{extra}"
        )

    clean_kwargs = {
        k[7:]: v for k, v in kwargs.items() if k.startswith("clean__")
    }

    check_compatibility_mask_and_images(mask_img, imgs)

    if isinstance(imgs, SurfaceImage):
        imgs.data._check_ndims(2, "imgs")

        data = {}
        # Clean signal
        for p, v in imgs.data.parts.items():
            data[p] = signal.clean(
                v.T,
                runs=runs,
                detrend=detrend,
                standardize=standardize,
                confounds=confounds,
                low_pass=low_pass,
                high_pass=high_pass,
                t_r=t_r,
                ensure_finite=ensure_finite,
                **clean_kwargs,
            )
            data[p] = data[p].T

        if isinstance(mask_img, SurfaceImage):
            mask_img = masking.load_mask_img(mask_img)[0]
            for hemi in mask_img.data.parts:
                mask = mask_img.data.parts[hemi]
                data[hemi][mask == 0.0, ...] = 0.0

        return new_img_like(imgs, data)

    imgs_ = check_niimg_4d(imgs)

    # Prepare signal for cleaning
    if mask_img is not None:
        signals = masking.apply_mask(imgs_, mask_img)
    else:
        signals = _get_data(imgs_).reshape(-1, imgs_.shape[-1]).T

    # Clean signal
    data = signal.clean(
        signals,
        runs=runs,
        detrend=detrend,
        standardize=standardize,
        confounds=confounds,
        low_pass=low_pass,
        high_pass=high_pass,
        t_r=t_r,
        ensure_finite=ensure_finite,
        **clean_kwargs,
    )

    # Put results back into Niimg-like object
    if isinstance(mask_img, NiimgLike):
        return masking.unmask(data, mask_img)
    # Derive the retained-timepoint count from signal.clean's own output
    # rather than the raw sample_mask kwarg's shape: sample_mask accepts
    # either an index array (len == n_kept) or a boolean array
    # (len == n_scans), and signal.clean converts a boolean mask to indices
    # internally, so reading the untouched kwarg's shape undercounts how
    # many volumes were actually scrubbed whenever it was passed as boolean.
    sample_shape = (*imgs_.shape[:3], data.shape[0])
    return new_img_like(imgs_, data.T.reshape(sample_shape))


@fill_doc
def load_img(
    img: NiimgLike, wildcards: bool = True, dtype=None
) -> Nifti1Image:
    """Load a Niimg-like object from filenames or list of filenames.

    .. nilearn_versionadded:: 0.2.5

    Parameters
    ----------
    img : Niimg-like object
        If string, consider it as a path to NIfTI image and
        call `nibabel.load()`on it.
        The '~' symbol is expanded to the user home folder.
        If it is an object, check if affine attribute is present, raise
        `TypeError` otherwise.
        See :ref:`extracting_data`.

    wildcards : :obj:`bool`, default=True
        Use `img` as a regular expression to get a list of matching input
        filenames.
        If multiple files match, the returned list is sorted using an ascending
        order.
        If no file matches the regular expression, a `ValueError` exception is
        raised.

    %(dtype)s

    Returns
    -------
    3D/4D Niimg-like object
        Result can be :class:`~nibabel.nifti1.Nifti1Image` or the input, as-is.
        It is guaranteed that
        the returned object has an affine attributes and that
        nilearn.image.get_data returns its data.
    """
    return check_niimg(img, wildcards=wildcards, dtype=dtype)


@overload
def concat_imgs(
    niimgs: SurfaceImage | Iterable[SurfaceImage],
    dtype=...,
    ensure_ndim=...,
    memory=...,
    memory_level=...,
    auto_resample=...,
    verbose=...,
) -> SurfaceImage: ...


@overload
def concat_imgs(
    niimgs: NiimgLike | Iterable[NiimgLike],
    dtype=...,
    ensure_ndim=...,
    memory=...,
    memory_level=...,
    auto_resample=...,
    verbose=...,
) -> Nifti1Image: ...


@fill_doc
def concat_imgs(
    niimgs,
    dtype=np.float32,
    ensure_ndim=None,
    memory=None,
    memory_level=0,
    auto_resample=False,
    verbose=0,
) -> Nifti1Image | SurfaceImage:
    """Concatenate a list of images of varying lengths.

    The image list can contain:

    - Niimg-like objects of varying dimensions (i.e., 3D or 4D)
      as well as different 3D shapes and affines,
      as they will be matched to the first image in the list
      if ``auto_resample=True``.

    - surface images of varying dimensions (i.e., 1D or 2D)
      but with same number of vertices

    Parameters
    ----------
    niimgs : iterable of Niimg-like objects, or glob pattern, \
             or :obj:`list` or :obj:`tuple` \
             of :obj:`~nilearn.surface.SurfaceImage` object
        See :ref:`extracting_data`.
        Images to concatenate.

    dtype : numpy dtype, default=np.float32
        The dtype of the returned image.

    ensure_ndim : :obj:`int`, default=None
        Indicate the dimensionality of the expected niimg. An
        error is raised if the niimg is of another dimensionality.
        Ignored for :obj:`~nilearn.surface.SurfaceImage`.

    auto_resample : :obj:`bool`, default=False
        Converts all images to the space of the first one.
        Ignored for :obj:`~nilearn.surface.SurfaceImage`.

    %(verbose0)s

    %(memory)s
        Ignored for :obj:`~nilearn.surface.SurfaceImage`.

    %(memory_level)s
        Ignored for :obj:`~nilearn.surface.SurfaceImage`.

    Returns
    -------
    concatenated : :obj:`~nibabel.nifti1.Nifti1Image` \
                   or :obj:`~nilearn.surface.SurfaceImage`
        A single image.

    See Also
    --------
    nilearn.image.index_img

    Examples
    --------
    >>> import numpy as np
    >>> from nibabel import Nifti1Image
    >>>
    >>> # Two 3D images, each (2, 2, 1)
    >>> img1 = Nifti1Image(np.zeros((2, 2, 1)), affine=np.eye(4))
    >>> img2 = Nifti1Image(np.ones((2, 2, 1)), affine=np.eye(4))
    >>>
    >>> # concat_imgs stacks them along a new 4th dimension
    >>> from nilearn.image import concat_imgs
    >>> concatenated_img = concat_imgs([img1, img2])
    >>> concatenated_img.shape
    (2, 2, 1, 2)
    """
    check_params(locals())

    if isinstance(niimgs, (tuple, list)) and len(niimgs) == 0:
        raise TypeError("Cannot concatenate empty objects.")

    if isinstance(niimgs, (tuple, list)) and all(
        isinstance(x, SurfaceImage) for x in niimgs
    ):
        if len(niimgs) == 1:
            if dtype is None:
                return niimgs[0]

            return new_img_like(
                niimgs[0],
                data={
                    part: data.astype(dtype)
                    for part, data in niimgs[0].data.parts.items()
                },
            )

        niimgs = list(niimgs)
        for i, img in enumerate(niimgs):
            check_polymesh_equal(img.mesh, niimgs[0].mesh)
            niimgs[i] = at_least_2d(img)

        if dtype is None:
            dtype = get_surface_data(niimgs[0]).dtype

        output_data = {}
        for part in niimgs[0].data.parts:
            tmp = [img.data.parts[part] for img in niimgs]
            output_data[part] = np.concatenate(tmp, axis=1).astype(dtype)

        return new_img_like(niimgs[0], data=output_data)

    if memory is None:
        memory = Memory(location=None)

    target_fov = "first" if auto_resample else None

    # We remove one to the dimensionality because of the list is one dimension.
    ndim = None
    if ensure_ndim is not None:
        ndim = ensure_ndim - 1

    # If niimgs is a string, use glob to expand it to the matching filenames.
    niimgs = resolve_globbing(niimgs)

    # First niimg is extracted to get information and for new_img_like
    first_niimg = None

    iterator, literator = itertools.tee(iter(niimgs))
    try:
        first_niimg = check_niimg(next(literator), ensure_ndim=ndim)
    except StopIteration as e:
        raise TypeError("Cannot concatenate empty objects") from e
    except DimensionError as exc:
        # Keep track of the additional dimension in the error
        exc.increment_stack_counter()
        raise

    # If no particular dimensionality is asked, we force consistency wrt the
    # first image
    if ndim is None:
        ndim = len(first_niimg.shape)

    if ndim not in [3, 4]:
        raise TypeError(
            "Concatenated images must be 3D or 4D. You gave a "
            f"list of {ndim}D images"
        )

    lengths = [first_niimg.shape[-1] if ndim == 4 else 1]
    for niimg in literator:
        # We check the dimensionality of the niimg
        try:
            niimg = check_niimg(
                niimg,
                ensure_ndim=ndim,  # type: ignore[arg-type]
            )
        except DimensionError as exc:
            # Keep track of the additional dimension in the error
            exc.increment_stack_counter()
            raise
        lengths.append(niimg.shape[-1] if ndim == 4 else 1)

    target_shape = first_niimg.shape[:3]
    if dtype is None:
        dtype = _get_data(first_niimg).dtype
    data: np.ndarray = np.ndarray(
        (*target_shape, sum(lengths)), order="F", dtype=dtype
    )
    cur_4d_index = 0
    for index, (size, niimg) in enumerate(
        zip(
            lengths,
            iter_check_niimg(
                iterator,
                atleast_4d=True,
                target_fov=target_fov,
                memory=memory,
                memory_level=memory_level,
            ),
            strict=False,
        )
    ):
        nii_str = (
            f"image {niimg}" if isinstance(niimg, str) else f"image #{index}"
        )
        logger.log(f"Concatenating {index + 1}: {nii_str}", verbose)

        data[..., cur_4d_index : cur_4d_index + size] = _get_data(niimg)
        cur_4d_index += size

    return new_img_like(first_niimg, data, first_niimg.affine)


@overload
def largest_connected_component_img(imgs: NiimgLike) -> Nifti1Image: ...


@overload
def largest_connected_component_img(
    imgs: list[NiimgLike] | tuple[NiimgLike, ...],
) -> list[Nifti1Image]: ...


def largest_connected_component_img(
    imgs,
) -> Nifti1Image | list[Nifti1Image]:
    """Return the largest connected component of an image or list of images.

    .. nilearn_versionadded:: 0.3.1

    Parameters
    ----------
    imgs : Niimg-like object or iterable of Niimg-like objects (3D)
        Image(s) to extract the largest connected component from.
        See :ref:`extracting_data`.

    Returns
    -------
    :obj:`~nibabel.nifti1.Nifti1Image` or :obj:`list` of \
        :obj:`~nibabel.nifti1.Nifti1Image`
        Image or list of images containing the largest connected component.

    Notes
    -----
    **Handling big-endian in given Nifti image**
    This function changes the existing byte-ordering information to new byte
    order, if the dtype in given Nifti image has non-native data type.
    This operation is done internally to avoid big-endian issues with
    scipy ndimage module.

    Examples
    --------
    >>> import numpy as np
    >>> from nibabel import Nifti1Image
    >>>
    >>> # Create a simple 3D image with two components.
    >>> shape = (2, 2, 1)
    >>> img = Nifti1Image(
    ...     np.concatenate(
    ...         [
    ...             np.ones(shape),
    ...             np.zeros(shape),
    ...             np.ones(shape),
    ...             np.ones(shape),
    ...         ],
    ...         axis=-1,
    ...     ),
    ...     affine=np.eye(4),
    ...     dtype=np.int32,
    ... )
    >>> img.get_fdata()
    array([[[1., 0., 1., 1.],
            [1., 0., 1., 1.]],
           [[1., 0., 1., 1.],
            [1., 0., 1., 1.]]])
    >>> from nilearn.image import largest_connected_component_img
    >>> largest_cc_image = largest_connected_component_img(img)
    >>> largest_cc_image.get_fdata()
    array([[[0., 0., 1., 1.],
            [0., 0., 1., 1.]],
           [[0., 0., 1., 1.],
            [0., 0., 1., 1.]]])
    """
    from nilearn._utils.ndimage import largest_connected_component

    imgs = stringify_path(imgs)
    if hasattr(imgs, "__iter__") and not isinstance(imgs, str):
        single_img = False
    else:
        single_img = True
        imgs = [imgs]

    ret = []
    for img in imgs:
        img = check_niimg_3d(img)
        affine = img.affine
        largest_component = largest_connected_component(safe_get_data(img))
        ret.append(new_img_like(img, largest_component, affine))

    return ret[0] if single_img else ret


def copy_img(img) -> Nifti1Image:
    """Copy an image to a nibabel.Nifti1Image.

    Parameters
    ----------
    img : image
        nibabel SpatialImage object to copy.

    Returns
    -------
    img_copy : :obj:`~nibabel.nifti1.Nifti1Image`
        Copy of input (data, affine and header).

    Examples
    --------
    >>> from nilearn.image import copy_img
    >>> import numpy as np
    >>> from nibabel import Nifti1Image
    >>>
    >>> # Create a dummy image.
    >>> affine = np.eye(4)
    >>> data = np.ones((3, 3, 3))
    >>> img_3d = Nifti1Image(data, affine)
    >>>
    >>> # Copy the image vs reference assignment.
    >>> img_3d_copy = copy_img(img_3d)
    >>>
    >>> # Use reference assignment.
    >>> # This is not copying, img_3d_notcopy points to the
    >>> # same object as img_3d!.
    >>> img_3d_notcopy = img_3d
    >>>
    >>> # Show initial dtypes; they are all the same.
    >>> img_3d.get_data_dtype()
    dtype('<f8')
    >>> img_3d_copy.get_data_dtype()
    dtype('<f8')
    >>> img_3d_notcopy.get_data_dtype()
    dtype('<f8')
    >>>
    >>> # Change the dtype in the original image.
    >>> img_3d.set_data_dtype("uint8")
    >>>
    >>> # Show the new dtypes.
    >>> img_3d.get_data_dtype()
    dtype('uint8')
    >>>
    >>> # img_3d_copy was copied
    >>> # before the change and keeps the original dtype
    >>> img_3d_copy.get_data_dtype()
    dtype('<f8')
    >>>
    >>> # img_3d_notcopy refers to the same object as img_3d.
    >>> # Hence its dtype has changed.
    >>> img_3d_notcopy.get_data_dtype()
    dtype('uint8')
    """
    check_is_of_allowed_type(img, (spatialimages.SpatialImage,), "img")
    return new_img_like(
        img, safe_get_data(img, copy_data=True), img.affine.copy()
    )


def _check_fov(img, affine, shape) -> bool:
    """Return True if img's field of view correspond to given \
    shape and affine, False elsewhere.
    """
    return img.shape[:3] == shape and np.allclose(img.affine, affine)


def check_same_fov(*args, **kwargs) -> bool:
    """Return True if provided images have the same field of view (shape and \
    affine) and return False or raise an error elsewhere, depending on the \
    `raise_error` argument.

    This function can take an unlimited number of
    images as arguments or keyword arguments and raise a user-friendly
    ValueError if asked.

    Parameters
    ----------
    args : NiimgLike
        Images to be checked. Images passed without keywords will be labeled
        as img_#1 in the error message (replace 1 with the appropriate index).

    kwargs : images or raise_error
        Images to be checked. In case of error, images will be referenced by
        their keyword name in the error message.

        raise_error : :obj:`bool`, optional
            If True, an error will be raised in case of error.
    """
    raise_error = kwargs.pop("raise_error", False)
    for i, arg in enumerate(args):
        kwargs[f"img_#{i}"] = arg

    errors = []
    for (a_name, a_img), (b_name, b_img) in itertools.combinations(
        kwargs.items(), 2
    ):
        if isinstance(a_img, (str, Path)):
            a_img = load(a_img)
        if isinstance(b_img, (str, Path)):
            b_img = load(b_img)

        if a_img.shape[:3] != b_img.shape[:3]:
            errors.append((a_name, b_name, "shape"))
        if not np.allclose(a_img.affine, b_img.affine):
            errors.append((a_name, b_name, "affine"))

    if errors and raise_error:
        raise ValueError(
            "Following field of view errors were detected:\n"
            + "\n".join(
                [
                    f"- {e[0]} and {e[1]} do not have the same {e[2]}"
                    for e in errors
                ]
            )
        )

    return not errors


def check_imgs_equal(img1, img2) -> bool:
    """Check if 2 NiftiImages have same fov and data."""
    if not check_same_fov(img1, img2, raise_error=False):
        return False

    data_img1 = safe_get_data(img1)
    data_img2 = safe_get_data(img2)

    try:
        assert_array_equal(data_img1, data_img2)
        return True
    except AssertionError:
        return False
    except Exception as e:
        raise e


@fill_doc
def iter_check_niimg(
    niimgs,
    ensure_ndim=None,
    atleast_4d=False,
    target_fov=None,
    dtype=None,
    memory=None,
    memory_level=0,
):
    """Iterate over a list of niimgs and do sanity checks and resampling.

    Parameters
    ----------
    niimgs : :obj:`list` of niimg or glob pattern or itertools.tee instance
        Images to iterate over.

    ensure_ndim : :obj:`int`, default=None
        If specified, an error is raised if the data does not have the
        required dimension.

    atleast_4d : :obj:`bool`, default=False
        If True, any 3D image is converted to a 4D single scan.

    target_fov : :obj:`tuple` of affine and shape, or None, default=None
       If specified, images are resampled to this field of view.

    %(dtype)s

    %(memory)s
        default=None
        If ``None`` is passed will default to ``Memory(location=None)``.

    %(memory_level)s

    See Also
    --------
        check_niimg, check_niimg_3d, check_niimg_4d
    """
    check_params(locals())

    # avoid circular import
    from nilearn.image.resampling import resample_img

    if memory is None:
        memory = Memory(location=None)
    # If niimgs is a string, use glob to expand it to the matching filenames.
    niimgs = resolve_globbing(niimgs)

    ref_fov = None
    resample_to_first_img = False
    ndim_minus_one = ensure_ndim - 1 if ensure_ndim is not None else None
    if target_fov is not None and target_fov != "first":
        ref_fov = target_fov

    i = -1
    for i, niimg in enumerate(niimgs):
        if isinstance(niimg, SurfaceImage):
            # TODO do some checks
            yield niimg

        else:
            try:
                niimg = check_niimg(
                    niimg,
                    ensure_ndim=ndim_minus_one,
                    atleast_4d=atleast_4d,
                    dtype=dtype,
                )
                if i == 0:
                    ndim_minus_one = len(niimg.shape)
                    if ref_fov is None:
                        ref_fov = (niimg.affine, niimg.shape[:3])
                        resample_to_first_img = True

                if not _check_fov(niimg, ref_fov[0], ref_fov[1]):
                    if target_fov is None:
                        raise ValueError(
                            f"Field of view of image #{i} is different from "
                            "reference FOV.\n"
                            f"Reference affine:\n{ref_fov[0]!r}\n"
                            f"Image affine:\n{niimg.affine!r}\n"
                            f"Reference shape:\n{ref_fov[1]!r}\n"
                            f"Image shape:\n{niimg.shape!r}\n"
                        )

                    if resample_to_first_img:
                        warnings.warn(
                            "Affine is different across subjects."
                            " Realignment on first subject "
                            "affine forced",
                            stacklevel=find_stack_level(),
                        )
                    niimg = cache(
                        resample_img,
                        memory,
                        func_memory_level=2,
                        memory_level=memory_level,
                    )(
                        niimg,
                        target_affine=ref_fov[0],
                        target_shape=ref_fov[1],
                    )
                yield niimg
            except DimensionError as exc:
                # Keep track of the additional dimension in the error
                exc.increment_stack_counter()
                raise
            except TypeError as exc:
                img_name = (
                    f" ({niimg}) " if isinstance(niimg, (str, Path)) else ""
                )

                exc.args = (
                    f"Error encountered while loading image #{i}{img_name}",
                    *exc.args,
                )
                raise

    # Raising an error if input generator is empty.
    if i == -1:
        raise ValueError("Input niimgs list is empty.")


# ensure_ndim = 3 always returns a NiftiImage
@overload
def check_niimg(
    niimg,
    ensure_ndim: Literal[3] = ...,
    atleast_4d: Literal[False] = ...,
    dtype=...,
    return_iterator: Literal[False] = ...,
    wildcards=...,
) -> Nifti1Image: ...


# ensure_ndim = 4 with return_iterator=False always returns a NiftiImage
@overload
def check_niimg(
    niimg,
    ensure_ndim: Literal[4] = ...,
    atleast_4d=...,
    dtype=...,
    return_iterator: Literal[False] = ...,
    wildcards=...,
) -> Nifti1Image: ...


# ensure_ndim = 4 with return_iterator=True
# always returns an iterator NiftiImage
@overload
def check_niimg(
    niimg,
    ensure_ndim: Literal[4] = ...,
    atleast_4d=...,
    dtype=...,
    return_iterator: Literal[True] = ...,
    wildcards=...,
) -> Iterator[Nifti1Image]: ...


# return_iterator=False always returns a NiftiImage
@overload
def check_niimg(
    niimg,
    ensure_ndim: Literal[3, 4] | None = ...,
    atleast_4d=...,
    dtype=...,
    return_iterator: Literal[False] = ...,
    wildcards=...,
) -> Nifti1Image: ...


@fill_doc
def check_niimg(
    niimg: Any,
    ensure_ndim: Literal[3, 4] | None = None,
    atleast_4d: bool = False,
    dtype: Any = None,
    return_iterator: bool = False,
    wildcards: bool = True,
) -> Nifti1Image | Iterable[Nifti1Image]:
    """Check that niimg is a proper 3D/4D niimg.

    Turn filenames into objects.

    Parameters
    ----------
    niimg : Niimg-like object
        See :ref:`extracting_data`.
        If niimg is a string or :obj:`pathlib.Path`,
        consider it as a path to Nifti image
        and call nibabel.load on it.
        The ``'~'`` symbol is expanded to the user home folder.
        If it is an object, check if the affine attribute present
        and that :func:`nilearn.image.get_data` returns a result,
        raise :obj:`TypeError` otherwise.

    ensure_ndim : {3, 4, None}, default=None
        Indicate the dimensionality of the expected niimg.
        An error is raised if the niimg is of another dimensionality.

    atleast_4d : :obj:`bool`, default=False
        Indicates if a 3d image should be turned into a single-scan 4d niimg.

    %(dtype)s

    return_iterator : :obj:`bool`, default=False
        Returns an iterator on the content of the niimg file input.

    wildcards : :obj:`bool`, default=True
        Use niimg as a regular expression
        to get a list of matching input filenames.
        If multiple files match,
        the returned list is sorted using an ascending order.
        If no file matches the regular expression,
        a :obj:`ValueError` exception is raised.

    Returns
    -------
    result : 3D/4D Niimg-like object
        Result can be nibabel.Nifti1Image or the input, as-is.
        It is guaranteed that the returned object
        has an affine attribute
        and that its data can be retrieved
        with :func:`nilearn.image.get_data`.

    See Also
    --------
        check_niimg_3d, check_niimg_4d

    Notes
    -----
    In nilearn, special care has been taken to make image manipulation easy.
    This method is a kind of pre-requisite
    for any data processing method in Nilearn
    because it checks if data have a correct format
    and loads them if necessary.

    Its application is idempotent.

    Examples
    --------
    >>> # Let's create a 3D Nifti1Image.
    >>> import numpy as np
    >>> from nibabel import Nifti1Image
    >>> img_3d = Nifti1Image(
    ...     np.arange(24).reshape((2, 3, 4)), affine=np.eye(4), dtype=np.int32
    ... )
    >>>
    >>> # We can check the image.
    >>> from nilearn.image import check_niimg
    >>> checked_img = check_niimg(img_3d)
    >>>
    >>> # We can get the data of the image.
    >>> from nilearn.image import get_data
    >>> data = get_data(checked_img)
    >>> data
    array([[[ 0,  1,  2,  3],
            [ 4,  5,  6,  7],
            [ 8,  9, 10, 11]],
           [[12, 13, 14, 15],
            [16, 17, 18, 19],
            [20, 21, 22, 23]]])
    >>>
    >>> # We can also check the image specifying the expected dimension.
    >>> # For example, for a 3D image.
    >>> from nilearn.image import check_niimg
    >>> checked_img = check_niimg(img_3d, ensure_ndim=3)
    >>>
    >>> # Let's check to ensure the same image to be 4D.
    >>> from nilearn.image import check_niimg
    >>> checked_img = check_niimg(img_3d, ensure_ndim=4)
    Traceback (most recent call last):
      ...
    nilearn.exceptions.DimensionError: Input data has incompatible
    dimensionality: Expected dimension is 4D and you provided a 3D image.
    See https://nilearn.github.io/stable/manipulating_images/input_output.html.
    """
    if not is_volume_image(niimg):
        raise TypeError(
            "input should be a NiftiLike object "
            "or an iterable of NiftiLike object. "
            f"Got: {niimg.__class__.__name__}"
        )

    niimg = stringify_path(niimg)

    if isinstance(niimg, str):
        niimg = _get_imgs_as_filenames(niimg, wildcards)

    # in case of an iterable
    if hasattr(niimg, "__iter__") and not isinstance(niimg, str):
        if return_iterator:
            return iter_check_niimg(
                niimg, ensure_ndim=ensure_ndim, dtype=dtype
            )
        return concat_imgs(niimg, ensure_ndim=ensure_ndim, dtype=dtype)

    # Otherwise, it should be a filename or a SpatialImage, we load it
    niimg = load_niimg(niimg, dtype=dtype)

    if ensure_ndim == 3 and len(niimg.shape) == 4 and niimg.shape[3] == 1:
        # "squeeze" the image.
        data = safe_get_data(niimg)
        affine = niimg.affine
        niimg = new_img_like(niimg, data[:, :, :, 0], affine)

    if len(niimg.shape) == 3:
        # This a rare edge case where return_iterator is True
        # but the input image is 3D.
        if return_iterator and not atleast_4d:
            raise DimensionError(len(niimg.shape), required_dimension=4)

        if atleast_4d:
            data = _get_data(niimg).view()
            data = data.reshape((*data.shape, 1))
            niimg = new_img_like(niimg, data, niimg.affine)

    if ensure_ndim is not None and len(niimg.shape) != ensure_ndim:
        raise DimensionError(len(niimg.shape), ensure_ndim)

    if return_iterator:
        return (_index_img(niimg, i) for i in range(niimg.shape[3]))

    return niimg


@fill_doc
def check_niimg_3d(niimg: Any, dtype: Any = None) -> Nifti1Image:
    """Check that niimg is a proper 3D niimg-like object and load it.

    Parameters
    ----------
    niimg : Niimg-like object
        See :ref:`extracting_data`.
        If niimg is a string, consider it as a path to Nifti image and
        call nibabel.load on it.
        If it is an object, check if the affine attribute present and that
        :func:`nilearn.image.get_data` returns a result,
        raise :obj:`TypeError` otherwise.

    %(dtype)s

    Returns
    -------
    result : 3D Niimg-like object
        Result can be nibabel.Nifti1Image or the input, as-is.
        It is guaranteed that the returned object has an affine attribute
        and that its data can be retrieved
        with :func:`nilearn.image.get_data`.

    Notes
    -----
    In nilearn, special care has been taken to make image manipulation easy.
    This method is a kind of pre-requisite
    for any data processing method in Nilearn
    because it checks if data have a correct format
    and loads them if necessary.

    Its application is idempotent.

    Examples
    --------
    >>> # Let's create a 3D Nifti1Image.
    >>> import numpy as np
    >>> from nibabel import Nifti1Image
    >>> img_3d = Nifti1Image(
    ...     np.arange(24).reshape((2, 3, 4)), affine=np.eye(4), dtype=np.int32
    ... )
    >>>
    >>> # We can check if img_3d is a proper 3D image.
    >>> from nilearn.image import check_niimg_3d
    >>> checked_img = check_niimg_3d(img_3d)
    >>>
    >>> # We can get the data of the image.
    >>> from nilearn.image import get_data
    >>> data = get_data(checked_img)
    >>> data
    array([[[ 0,  1,  2,  3],
            [ 4,  5,  6,  7],
            [ 8,  9, 10, 11]],
           [[12, 13, 14, 15],
            [16, 17, 18, 19],
            [20, 21, 22, 23]]])
    >>>
    >>> # We can try it with a 4D image.
    >>> img_4d = Nifti1Image(
    ...     np.arange(24).reshape((2, 3, 2, 2)),
    ...     affine=np.eye(4),
    ...     dtype=np.int32,
    ... )
    >>>
    >>> # Let's see the result for img_4d.
    >>> checked_img = check_niimg_3d(img_4d)
    Traceback (most recent call last):
      ...
    nilearn.exceptions.DimensionError: Input data has incompatible
    dimensionality: Expected dimension is 3D and you provided a 4D image.
    See https://nilearn.github.io/stable/manipulating_images/input_output.html.
    """
    return check_niimg(niimg, ensure_ndim=3, dtype=dtype)


@overload
def check_niimg_4d(
    niimg: Any,
    return_iterator: Literal[False] = ...,
    dtype: Any = ...,
) -> Nifti1Image: ...


@overload
def check_niimg_4d(
    niimg: Any,
    return_iterator: Literal[True] = ...,
    dtype: Any = ...,
) -> Iterator[Nifti1Image]: ...


@fill_doc
def check_niimg_4d(
    niimg: Any,
    return_iterator: Literal[False, True] = False,
    dtype: Any = None,
) -> Nifti1Image | Iterator[Nifti1Image]:
    """Check that niimg is a proper 4D niimg-like object and load it.

    Parameters
    ----------
    niimg : 4D Niimg-like object
        See :ref:`extracting_data`.
        If ``niimgs`` is an iterable, checks if data is really 4D.
        Then, considering that it is a list of niimg and load them one by one.
        If ``niimgs`` is a string,
        consider it as a path to Nifti image
        and call nibabel.load on it.
        If it is an object, check if the affine attribute present
        and that :func:`nilearn.image.get_data` returns a result,
        raise :obj:`TypeError` otherwise.

    return_iterator : :obj:`bool`, default=False
        If True, an iterator of 3D images is returned.
        This reduces the memory usage when ``niimgs`` contains 3D images.
        If False, a single 4D image is returned.
        When ``niimgs`` contains 3D images they are concatenated together.

    %(dtype)s.

    Returns
    -------
    niimg: 4D nibabel.Nifti1Image or iterator of 3D nibabel.Nifti1Image

    Notes
    -----
    This function is the equivalent to :func:`nilearn.image.check_niimg_3d()`
    for Niimg-like objects with a run level.

    Its application is idempotent.

    Examples
    --------
    >>> # Let's create a 4D Nifti1Image
    >>> import numpy as np
    >>> from nibabel import Nifti1Image
    >>> img_4d = Nifti1Image(
    ...     np.arange(24).reshape((2, 3, 2, 2)),
    ...     affine=np.eye(4),
    ...     dtype=np.int32,
    ... )
    >>>
    >>> # We can check if img_4d is a proper 4D image.
    >>> from nilearn.image import check_niimg_4d
    >>> checked_img = check_niimg_4d(img_4d)
    >>>
    >>> # Now let's try with a 3D image.
    >>> from nibabel import Nifti1Image
    >>> img_3d = Nifti1Image(
    ...     np.arange(24).reshape((2, 3, 4)), affine=np.eye(4), dtype=np.int32
    ... )
    >>> checked_img = check_niimg_4d(img_3d)
    Traceback (most recent call last):
      ...
    nilearn.exceptions.DimensionError: Input data has incompatible
    dimensionality: Expected dimension is 4D and you provided a 3D image.
    See https://nilearn.github.io/stable/manipulating_images/input_output.html.
    """
    ensure_ndim: Literal[4] = 4
    return check_niimg(
        niimg,
        ensure_ndim=ensure_ndim,
        return_iterator=return_iterator,
        dtype=dtype,
    )


def get_indices_from_image(image) -> np.ndarray:
    """Return unique values in a label image."""
    if isinstance(image, NiimgLike):
        img = check_niimg(image)
        data = safe_get_data(img)
    elif isinstance(image, SurfaceImage):
        data = get_surface_data(image)
    elif isinstance(image, np.ndarray):
        data = image
    else:
        raise TypeError(
            "Image to extract indices from must be one of: "
            "Niimg-Like, SurfaceImage, numpy array. "
            f"Got {image.__class__.__name__}"
        )

    labels_present = np.unique(data)

    return labels_present[np.isfinite(labels_present)]
