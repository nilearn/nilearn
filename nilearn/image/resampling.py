"""Utilities to resample a Niimg-like object.

See http://nilearn.github.io/stable/manipulating_images/input_output.html
"""

import numbers
import warnings
from typing import Literal, overload

import numpy as np
from nibabel import Nifti1Image
from scipy import linalg
from scipy.ndimage import affine_transform, find_objects

from nilearn._utils.docs import fill_doc
from nilearn._utils.helpers import stringify_path
from nilearn._utils.logger import find_stack_level
from nilearn._utils.niimg import _get_data, has_non_finite, is_binary_data
from nilearn._utils.numpy_conversions import as_ndarray
from nilearn._utils.param_validation import (
    check_parameter_in_allowed,
    check_params,
)
from nilearn.image import (
    check_niimg,
    check_niimg_3d,
    copy_img,
    crop_img,
    new_img_like,
)
from nilearn.nilearn_typing import (
    CopyHeader,
    NiimgLike,
    TargetAffine,
    TargetShape,
)

###############################################################################
# Affine utils


def to_matrix_vector(transform):
    """Split an homogeneous transform into its matrix and vector components.

    The transformation must be represented in homogeneous coordinates.
    It is split into its linear transformation matrix and translation vector
    components.

    This function does not normalize the matrix. This means that for it to be
    the inverse of from_matrix_vector, transform[-1, -1] must equal 1, and
    transform[-1, :-1] must equal 0.

    Parameters
    ----------
    transform : numpy.ndarray
        Homogeneous transform matrix. Example: a (4, 4) transform representing
        linear transformation and translation in 3 dimensions.

    Returns
    -------
    matrix, vector : numpy.ndarray
        The matrix and vector components of the transform matrix.  For
        an (N, N) transform, matrix will be (N-1, N-1) and vector will be
        a 1D array of shape (N-1,).

    See Also
    --------
    from_matrix_vector
    """
    ndimin = transform.shape[0] - 1
    ndimout = transform.shape[1] - 1
    matrix = transform[0:ndimin, 0:ndimout]
    vector = transform[0:ndimin, ndimout]
    return matrix, vector


def from_matrix_vector(matrix, vector):
    """Combine a matrix and vector into a homogeneous transform.

    Combine a rotation matrix and translation vector into a transform
    in homogeneous coordinates.

    Parameters
    ----------
    matrix : numpy.ndarray
        An (N, N) array representing the rotation matrix.

    vector : numpy.ndarray
        A (1, N) array representing the translation.

    Returns
    -------
    xform : numpy.ndarray
        An (N+1, N+1) transform matrix.

    See Also
    --------
    nilearn.resampling.to_matrix_vector
    """
    nin, nout = matrix.shape
    t = np.zeros((nin + 1, nout + 1), matrix.dtype)
    t[0:nin, 0:nout] = matrix
    t[nin, nout] = 1.0
    t[0:nin, nout] = vector
    return t


@overload
def coord_transform(
    x: float,
    y: float,
    z: float,
    affine: np.ndarray,
) -> tuple[float, float, float]: ...


@overload
def coord_transform(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    affine: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


def coord_transform(
    x: float | np.ndarray,
    y: float | np.ndarray,
    z: float | np.ndarray,
    affine: np.ndarray,
) -> tuple[float, float, float] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert the x, y, z coordinates from one image space to another space.

    Parameters
    ----------
    x : number or ndarray (any shape)
        The x coordinates in the input space.

    y : number or ndarray (same shape as x)
        The y coordinates in the input space.

    z : number or ndarray
        The z coordinates in the input space.

    affine : 2D 4x4 ndarray
        Affine that maps from input to output space.

    Returns
    -------
    x : number or ndarray (same shape as input)
        The x coordinates in the output space.

    y : number or ndarray (same shape as input)
        The y coordinates in the output space.

    z : number or ndarray (same shape as input)
        The z coordinates in the output space.

    .. warning::

        The x, y and z have their output space (e.g. MNI) coordinate ordering,
        not 3D numpy image ordering.

    Examples
    --------
    >>> # Transform data from coordinates to brain space.
    >>> # The "affine" matrix can be found
    >>> # as the ".affine" attribute of a nifti image,
    >>> # or using the "get_affine()" method for older nibabel installations
    >>>
    >>> from nilearn import datasets, image
    >>>
    >>> niimg = datasets.load_mni152_template()
    >>>
    >>> # Find the MNI coordinates of the voxel (50, 50, 50)
    >>> image.coord_transform(50, 50, 50, niimg.affine)
    (-48.0, -84.0, -22.0)
    """
    squeeze = not hasattr(x, "__iter__")
    return_number = isinstance(x, numbers.Number)

    x_as_array = np.asanyarray(x)
    shape = x_as_array.shape

    coords = np.c_[
        np.atleast_1d(x).flat,
        np.atleast_1d(y).flat,
        np.atleast_1d(z).flat,
        np.ones_like(np.atleast_1d(z).flat),
    ].T
    x_as_array, y_as_array, z_as_array, _ = np.dot(affine, coords)

    if return_number:
        return x_as_array.item(), y_as_array.item(), z_as_array.item()
    if squeeze:
        return x_as_array.squeeze(), y_as_array.squeeze(), z_as_array.squeeze()
    return (
        np.reshape(x_as_array, shape),
        np.reshape(y_as_array, shape),
        np.reshape(z_as_array, shape),
    )


def get_bounds(shape, affine) -> list[tuple[np.float64, np.float64]]:
    """Return the world-space bounds occupied by an array given an affine.

    The coordinates returned correspond to the **center** of the corner voxels.

    Parameters
    ----------
    shape : :obj:`tuple`
        shape of the array. Must have 3 integer values.

    affine : numpy.ndarray
        affine giving the linear transformation
        between :term:`voxel` coordinates
        and world-space coordinates.

    Returns
    -------
    coord : :obj:`list` of tuples
        Element ``coord[i]`` is a 2-tuple giving minimal and maximal
        coordinates along i-th axis.
    """
    adim, bdim, cdim = shape
    adim -= 1
    bdim -= 1
    cdim -= 1
    # form a collection of vectors for each 8 corners of the box
    box = np.array(
        [
            [0.0, 0, 0, 1],
            [adim, 0, 0, 1],
            [0, bdim, 0, 1],
            [0, 0, cdim, 1],
            [adim, bdim, 0, 1],
            [adim, 0, cdim, 1],
            [0, bdim, cdim, 1],
            [adim, bdim, cdim, 1],
        ]
    ).T
    box = np.dot(affine, box)[:3]
    return list(zip(box.min(axis=-1), box.max(axis=-1), strict=False))


def get_mask_bounds(img):
    """Return the world-space bounds occupied by a mask.

    Parameters
    ----------
    img : Niimg-like object
        See :ref:`extracting_data`.
        The image to inspect. Zero values are considered as
        background.

    Returns
    -------
    xmin, xmax, ymin, ymax, zmin, zmax : :obj:`float`
        The world-space bounds (field of view) occupied
        by the non-zero values in the image.

    Notes
    -----
    The image should have only one connect component.

    The affine should be diagonal or diagonal-permuted, use
    reorder_img to ensure that it is the case.
    """
    img = check_niimg_3d(img)
    mask = as_ndarray(_get_data(img), dtype=bool, copy=False)
    affine = img.affine
    (xmin, xmax), (ymin, ymax), (zmin, zmax) = get_bounds(mask.shape, affine)
    slices = find_objects(mask.astype(int))
    if len(slices) == 0:
        warnings.warn("empty mask", stacklevel=find_stack_level())
    else:
        x_slice, y_slice, z_slice = slices[0]
        x_width, y_width, z_width = mask.shape
        xmin, xmax = (
            xmin + x_slice.start * (xmax - xmin) / x_width,
            xmin + x_slice.stop * (xmax - xmin) / x_width,
        )
        ymin, ymax = (
            ymin + y_slice.start * (ymax - ymin) / y_width,
            ymin + y_slice.stop * (ymax - ymin) / y_width,
        )
        zmin, zmax = (
            zmin + z_slice.start * (zmax - zmin) / z_width,
            zmin + z_slice.stop * (zmax - zmin) / z_width,
        )

    return xmin, xmax, ymin, ymax, zmin, zmax


class BoundingBoxError(ValueError):
    """Raise error when resampling transformation is incompatible with data.

    This can happen, for example, if the field of view of a target affine
    matrix does not contain any of the original data.
    """


###############################################################################
# Resampling


def _resample_one_img(
    data, A, b, target_shape, interpolation_order, out, copy=True, fill_value=0
):
    """Do not use: internal function for resample_img."""
    if data.dtype.kind in ("i", "u"):
        # Integers are always finite
        has_not_finite = False
    else:
        has_not_finite, non_finite_mask = has_non_finite(data)
    if has_not_finite:
        warnings.warn(
            "NaNs or infinite values are present in the data "
            "passed to resample. This is a bad thing as they "
            "make resampling ill-defined and much slower.",
            RuntimeWarning,
            stacklevel=find_stack_level(),
        )
        if copy:
            # We need to do a copy to avoid modifying the input
            # array
            data = data.copy()
        # data[not_finite] = 0
        from nilearn.masking import extrapolate_out_mask

        data = extrapolate_out_mask(
            data, np.logical_not(non_finite_mask), iterations=2
        )[0]

    # If data is binary and interpolation is continuous or linear,
    # warn the user as this might be unintentional
    if interpolation_order != 0 and is_binary_data(
        data, accept_non_finite=False
    ):
        warnings.warn(
            "Resampling binary images with continuous or "
            "linear interpolation. This might lead to "
            "unexpected results. You might consider using "
            "nearest interpolation instead.",
            stacklevel=find_stack_level(),
        )

    # Suppresses warnings in https://github.com/nilearn/nilearn/issues/1363
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=".*has changed in SciPy 0.18.*"
        )
        # The resampling itself
        affine_transform(
            data,
            A,
            offset=b,
            output_shape=target_shape,
            output=out,
            cval=fill_value,
            order=interpolation_order,
        )

    if has_not_finite:
        # Suppresses warnings in https://github.com/nilearn/nilearn/issues/1363
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message=".*has changed in SciPy 0.18.*"
            )
            # We need to resample the mask of not_finite values
            not_finite = affine_transform(
                non_finite_mask,
                A,
                offset=b,
                output_shape=target_shape,
                order=0,
            )
        out[not_finite] = np.nan
    return out


@fill_doc
def resample_img(
    img: NiimgLike,
    target_affine: TargetAffine = None,
    target_shape: TargetShape = None,
    interpolation: Literal["continuous", "linear", "nearest"] = "continuous",
    copy: bool = True,
    order: Literal["F", "C"] = "F",
    clip: bool = True,
    fill_value: float = 0.0,
    force_resample: bool = True,
    copy_header: CopyHeader = True,
) -> Nifti1Image:
    """Resample a Niimg-like object.

    Parameters
    ----------
    img : Niimg-like object
        See :ref:`extracting_data`.
        Image(s) to resample.

    %(target_affine)s
        See notes.

    %(target_shape)s
        See notes.

    interpolation : {'continuous', 'linear', 'nearest'}, default='continuous'
        Can be 'continuous', 'linear', or 'nearest'.
        Indicates the resample method.

    copy : :obj:`bool`, default=True
        If True, guarantees that output array has no memory in common with
        input array.
        In all cases, input images are never modified by this function.

    order : "F" or "C", default='F'
        Data ordering in output array. This function is slightly faster with
        Fortran ordering.

    clip : :obj:`bool`, default=True
        If True, all resampled image values above max(img) and
        under min(img) are clipped to min(img) and max(img). Note that
        0 is added as an image value for clipping, and it is the padding
        value when extrapolating out of field of view.
        If False no clip is performed.

    fill_value : :obj:`float`, default=0.0
        Use a fill value for points outside of input volume.

    force_resample : :obj:`bool`, default=True
        False is intended for testing,
        this prevents the use of a padding optimization.

        .. nilearn_versionchanged:: 0.13.0

            Default changed to True.

    %(copy_header)s

        .. nilearn_versionadded:: 0.11.0

    Returns
    -------
    resampled : nibabel.Nifti1Image
        Input image, resampled to have respectively
        target_shape and target_affine as shape and affine.

    See Also
    --------
    nilearn.image.resample_to_img

    Notes
    -----
    **BoundingBoxError**
    If a 4x4 transformation matrix (target_affine) is given and all of the
    transformed data points have a negative voxel index along one of the
    axis, then none of the data will be visible in the transformed image
    and a BoundingBoxError will be raised.

    If a 4x4 transformation matrix (target_affine) is given and no target
    shape is provided, the resulting image will have voxel coordinate
    (0, 0, 0) in the affine offset (4th column of target affine) and will
    extend far enough to contain all the visible data and a margin of one
    voxel.

    **3x3 transformation matrices**
    If a 3x3 transformation matrix is given as target_affine, it will be
    assumed to represent the three coordinate axes of the target space. In
    this case the affine offset (4th column of a 4x4 transformation matrix)
    as well as the target_shape will be inferred by resample_img, such that
    the resulting field of view is the closest possible (with a margin of
    1 voxel) bounding box around the transformed data.

    In certain cases one may want to obtain a transformed image with the
    closest bounding box around the data, which at the same time respects
    a voxel grid defined by a 4x4 affine transformation matrix. In this
    case, one resamples the image using this function given the target
    affine and no target shape. One then uses crop_img on the result.

    **NaNs and infinite values**
    This function handles gracefully NaNs and infinite values in the input
    data, however they make the execution of the function much slower.

    **Handling non-native endian in given Nifti images**
    This function automatically changes the byte-ordering information
    in the image dtype to new byte order. From non-native to native, which
    implies that if the given image has non-native endianness then the output
    data in Nifti image will have native dtype. This is only the case when
    if the given target_affine (transformation matrix) is diagonal and
    homogeneous.

    Examples
    --------
    >>> # Resample an image with 1 mm voxels onto a 2 mm voxel grid
    >>> # by passing only a target affine.
    >>> import numpy as np
    >>> import nibabel as nib
    >>> from nilearn import image
    >>> data = np.zeros((4, 4, 4))
    >>> img = nib.Nifti1Image(data, affine=np.eye(4))  # 1 mm voxels
    >>> resampled = image.resample_img(
    ...     img,
    ...     target_affine=np.eye(4) * 2,  # 2 mm voxels
    ... )
    >>> resampled.affine[:3, :3]
    array([[2., 0., 0.],
            [0., 2., 0.],
            [0., 0., 2.]])
    >>> resampled.shape
    (3, 3, 3)
    >>>
    >>> # To control the output dimensions exactly,
    >>> # pass ``target_shape`` alongside the affine.
    >>> resampled = image.resample_img(
    ...     img, target_affine=np.eye(4) * 2, target_shape=(2, 2, 2)
    ... )
    >>> resampled.shape
    (2, 2, 2)
    """
    check_params(locals())

    _check_resample_img_inputs(target_shape, target_affine, interpolation)

    img = stringify_path(img)
    # If we have a string (filename), we won't need to copy, as
    # there will be no side effect
    if isinstance(img, str):
        copy = False

    img = check_niimg(img)

    # noop case: nothing was requested.
    if target_affine is None and target_shape is None:
        return copy_img(img) if copy else img
    # _check_resample_img_inputs already rejected
    # target_shape being given without target_affine,
    # so target_affine is guaranteed non-None here.
    target_affine = np.asarray(target_affine)

    _warn_if_no_sform(img)

    # noop case: image is already in the requested space.
    if _resampling_not_needed(img, target_affine, target_shape):
        return copy_img(img) if copy else img

    # We now know that some resampling must be done.
    # The value of "copy" is of no importance:
    # output is always a separate array.
    data = _get_data(img)

    affine = img.affine
    target_affine, target_shape = _get_target_affine_and_shape(
        target_affine, target_shape, affine, data.shape[:3]
    )

    if np.all(target_affine == affine):
        # Small trick to be more numerically stable
        transform_affine = np.eye(4)
    else:
        transform_affine = np.dot(linalg.inv(affine), target_affine)
    A, b = to_matrix_vector(transform_affine)

    data_shape = list(data.shape)
    # Make sure that we have a list here
    if isinstance(target_shape, np.ndarray):
        target_shape = target_shape.tolist()
    target_shape = tuple(target_shape)

    resampled_data_dtype = _get_resampled_data_dtype(data, interpolation, A)

    # Code is generic enough to work for both 3D and 4D images
    other_shape = data_shape[3:]
    resampled_data = np.zeros(
        list(target_shape) + other_shape,
        order=order,
        dtype=resampled_data_dtype,
    )

    # if (A == I OR some combination of permutation(I) and sign-flipped(I)) AND
    # all(b == integers):
    if (
        np.all(np.eye(3) == A)
        and all(bt == np.round(bt) for bt in b)
        and not force_resample
    ):
        _resample_by_padding(img, b, resampled_data)
    else:
        _resample_by_interpolation(
            data,
            A,
            b,
            target_shape,
            interpolation,
            resampled_data,
            copy=copy,
            fill_value=fill_value,
        )

    if clip:
        # force resampled data to have a range contained in the original data
        # preventing ringing artifact
        # We need to add zero as a value considered for clipping, as it
        # appears in padding images.
        vmin = min(np.nanmin(data), 0)
        vmax = max(np.nanmax(data), 0)
        resampled_data.clip(vmin, vmax, out=resampled_data)

    return new_img_like(
        img, resampled_data, target_affine, copy_header=copy_header
    )


def _resampling_not_needed(
    img: Nifti1Image, target_affine: np.ndarray, target_shape: TargetShape
) -> bool:
    """Check if resampling needed based on input image and requested FOV."""
    shape = img.shape
    affine = img.affine

    if (
        target_affine.shape == np.shape(affine)
        and np.allclose(target_affine, affine)
        and np.array_equal(np.asarray(target_shape), shape)
    ):
        return True

    return bool(
        np.all(np.array(target_shape) == shape[:3])
        and np.allclose(target_affine, affine)
    )


def _warn_if_no_sform(img: Nifti1Image) -> None:
    """Warn if a NIfTI image has no sform in its header."""
    # If later on we want to impute sform using qform add this condition
    # see : https://github.com/nilearn/nilearn/issues/3168#issuecomment-1159447771  # noqa: E501
    if hasattr(img, "get_sform"):  # NIfTI images only
        _, sform_code = img.get_sform(coded=True)
        if not sform_code:
            warnings.warn(
                "The provided image has no sform in its header. "
                "Please check the provided file. "
                "Results may not be as expected.",
                stacklevel=find_stack_level(),
            )


def _get_target_affine_and_shape(
    target_affine: np.ndarray,
    target_shape: TargetShape,
    affine: np.ndarray,
    data_shape: tuple[int, ...],
) -> tuple[np.ndarray, TargetShape]:
    """Return the 4x4 target affine and the target shape.

    A (3, 3) target affine gets the offset of the bounding box
    of the transformed data.
    A missing target shape is set to contain that bounding box.
    """
    # Get a bounding box for the transformed data
    # Embed target_affine in 4x4 shape if necessary
    if target_affine.shape == (3, 3):
        missing_offset = True
        target_affine_tmp = np.eye(4)
        target_affine_tmp[:3, :3] = target_affine
        target_affine = target_affine_tmp
    else:
        missing_offset = False
        target_affine = target_affine.copy()

    transform_affine = np.linalg.inv(target_affine).dot(affine)
    (xmin, xmax), (ymin, ymax), (zmin, zmax) = get_bounds(
        data_shape, transform_affine
    )

    # if target_affine is (3, 3), then calculate
    # offset from bounding box and update bounding box
    # to be in the voxel coordinates of the calculated 4x4 affine
    if missing_offset:
        offset = target_affine[:3, :3].dot([xmin, ymin, zmin])
        target_affine[:3, 3] = offset
        (xmin, xmax), (ymin, ymax), (zmin, zmax) = (
            (np.float64(0), xmax - xmin),
            (np.float64(0), ymax - ymin),
            (np.float64(0), zmax - zmin),
        )

    # if target_shape is not given (always the case with 3x3
    # transformation matrix and sometimes the case with 4x4
    # transformation matrix), then set it to contain the bounding
    # box by a margin of 1 voxel
    if target_shape is None:
        target_shape = (
            int(np.ceil(xmax)) + 1,
            int(np.ceil(ymax)) + 1,
            int(np.ceil(zmax)) + 1,
        )

    # Check whether transformed data is actually within the FOV
    # of the target affine
    if xmax < 0 or ymax < 0 or zmax < 0:
        raise BoundingBoxError(
            "The field of view given "
            "by the target affine does "
            "not contain any of the data"
        )

    return target_affine, target_shape


def _resample_by_padding(
    img: Nifti1Image, b: np.ndarray, resampled_data: np.ndarray
) -> None:
    """Fill resampled_data by shifting img by the integer offset b.

    Used when the transform is the identity plus an integer translation:
    no interpolation is needed.
    """
    # TODO: also check for sign flips
    # TODO: also check for permutations of I

    # ... special case: can be solved with padding alone
    # crop source image and keep N voxels offset before/after volume
    cropped_img, offsets = crop_img(img, pad=False, return_offset=True)

    # TODO: flip axes that are flipped
    # TODO: un-shuffle permuted dimensions

    # offset the original un-cropped image indices by the relative
    # translation, b.
    indices = [
        (int(off.start - dim_b), int(off.stop - dim_b))
        for off, dim_b in zip(offsets[:3], b[:3], strict=False)
    ]

    # If image are not fully overlapping, place only portion of image.
    slices = tuple(
        slice(np.max((0, index[0])), np.min((dimsize, index[1])))
        for dimsize, index in zip(resampled_data.shape, indices, strict=False)
    )

    # ensure the source image being placed isn't larger than the dest
    subset_indices = tuple(slice(0, s.stop - s.start) for s in slices)
    resampled_data[slices] = _get_data(cropped_img)[subset_indices]


def _resample_by_interpolation(
    data: np.ndarray,
    A: np.ndarray,
    b: np.ndarray,
    target_shape: tuple[int, ...],
    interpolation: Literal["continuous", "linear", "nearest"],
    resampled_data: np.ndarray,
    copy: bool = True,
    fill_value: float = 0.0,
) -> None:
    """Fill resampled_data by interpolating each 3D volume of data."""
    interpolation_order = {"continuous": 3, "linear": 1, "nearest": 0}[
        interpolation
    ]

    # If A is diagonal, ndimage.affine_transform is clever enough to use a
    # better algorithm.
    if np.all(np.diag(np.diag(A)) == A):
        A = np.diag(A)
    all_img = (slice(None),) * 3

    # Iterate over a set of 3D volumes, as the interpolation problem is
    # separable in the extra dimensions. This reduces the
    # computational cost
    for ind in np.ndindex(*data.shape[3:]):
        _resample_one_img(
            data[all_img + ind],
            A,
            b,
            target_shape,
            interpolation_order,
            out=resampled_data[all_img + ind],
            copy=copy,
            fill_value=fill_value,
        )


def _check_resample_img_inputs(
    target_shape: TargetShape,
    target_affine: TargetAffine,
    interpolation: Literal["continuous", "linear", "nearest"],
):
    """Do as many checks as possible before loading data,
    to avoid potentially costly calls before raising an exception.
    """
    if target_shape is not None:
        if len(target_shape) != 3:
            raise ValueError(
                "The shape specified should be the shape of "
                "the 3D grid, and thus of length 3. "
                f"{target_shape} was specified."
            )

        if target_affine is None:
            raise ValueError(
                "If target_shape is specified, target_affine should"
                " be specified too."
            )
        elif np.shape(target_affine) == (3, 3):
            raise ValueError(
                "Given target shape without anchor vector: "
                "'target_affine' shape should be (4, 4) and not (3, 3)"
            )

    allowed_interpolations = ("continuous", "linear", "nearest")
    check_parameter_in_allowed(
        interpolation, allowed_interpolations, "interpolation"
    )


def _get_resampled_data_dtype(data, interpolation, A):
    """Get the datat type of the resampled data.

    Make sure to cast unsupported data types to the closest support ones.
    """
    resampled_data_dtype = data.dtype
    if interpolation == "continuous" and data.dtype.kind == "i":
        # cast unsupported data types to closest support dtype
        aux = data.dtype.name.replace("int", "float")
        aux = aux.replace("ufloat", "float").replace("floatc", "float")
        if aux in ["float8", "float16"]:
            aux = "float32"
        warnings.warn(
            f"Casting data from {data.dtype.name} to {aux}",
            stacklevel=find_stack_level(),
        )
        resampled_data_dtype = np.dtype(aux)

    # Since the release of 0.17, resampling nifti images have some issues
    # when affine is passed as 1D array
    # and if data is of non-native  endianness.
    # See issue https://github.com/nilearn/nilearn/issues/1445.
    # If affine is passed as 1D, scipy uses _nd_image.zoom_shift rather
    # than _geometric_transform (2D) where _geometric_transform is able
    # to swap byte order in scipy later than 0.15 for nonnative endianness.

    # We convert to 'native' order to not have any issues either with
    # 'little' or 'big' endian data dtypes (non-native endians).
    if (
        len(A.shape) == 1 and not resampled_data_dtype.isnative
    ):  # pragma: no cover
        resampled_data_dtype = resampled_data_dtype.newbyteorder("N")

    return resampled_data_dtype


@fill_doc
def resample_to_img(
    source_img: NiimgLike,
    target_img: NiimgLike,
    interpolation: Literal["continuous", "linear", "nearest"] = "continuous",
    copy: bool = True,
    order: Literal["F", "C"] = "F",
    clip: bool = False,
    fill_value: float = 0.0,
    force_resample: bool = True,
    copy_header: CopyHeader = True,
) -> Nifti1Image:
    """Resample a Niimg-like source image on a target Niimg-like image.

    No registration is performed: the image should already be aligned.

    .. nilearn_versionadded:: 0.2.4

    Parameters
    ----------
    source_img : Niimg-like object
        See :ref:`extracting_data`.
        Image(s) to resample.

    target_img : Niimg-like object
        See :ref:`extracting_data`.
        Reference image taken for resampling.

    interpolation : {'continuous', 'linear', 'nearest'}, default='continuous'
        Can be 'continuous', 'linear', or 'nearest'.
        Indicates the resample method.

    copy : :obj:`bool`, default=True
        If True, guarantees that output array has no memory in common with
        input array.
        In all cases, input images are never modified by this function.

    order : "F" or "C", default="F"
        Data ordering in output array. This function is slightly faster with
        Fortran ordering.

    clip : :obj:`bool`, default=False
        If False, no clip is performed.
        If True, all resampled image values above max(img)
        and under min(img) are cllipped to min(img) and max(img).

    fill_value : :obj:`float`, default=0
        Use a fill value for points outside of input volume.

    force_resample : :obj:`bool`, default=True
        False is intended for testing,
        this prevents the use of a padding optimization.

    %(copy_header)s

        .. nilearn_versionadded:: 0.11.0

    Returns
    -------
    resampled : nibabel.Nifti1Image
        Input image, resampled to have respectively
        target image shape and affine as shape and affine.

    See Also
    --------
    nilearn.image.resample_img

    Examples
    --------
    >>> # Resample a source image to match the shape
    >>> # and affine of a target image
    >>>
    >>> import numpy as np
    >>> import nibabel as nib
    >>> from nilearn.image import resample_to_img
    >>>
    >>> source_data = np.zeros((4, 4, 4))
    >>> source_img = nib.Nifti1Image(source_data, affine=np.eye(4))
    >>>
    >>> target_data = np.zeros((2, 2, 2))
    >>> target_img = nib.Nifti1Image(
    ...     target_data,
    ...     affine=np.eye(4) * 2,  # 2 mm voxels
    ... )
    >>>
    >>> resampled = resample_to_img(source_img, target_img)
    >>>
    >>> resampled.shape
    (2, 2, 2)
    >>> resampled.affine[:3, :3]
    array([[2., 0., 0.],
          [0., 2., 0.],
          [0., 0., 2.]])
    >>>
    >>> # The resampled image inherits the shape
    >>> # and affine of the target image.
    >>> np.array_equal(resampled.affine, target_img.affine)
    True
    >>> resampled.shape == target_img.shape
    True
    """
    check_params(locals())

    target = check_niimg(target_img)
    target_shape = target.shape

    # When target shape is greater than 3, we reduce to 3, to be compatible
    # with underlying call to resample_img
    if len(target_shape) > 3:
        target_shape = target.shape[:3]

    return resample_img(
        source_img,
        target_affine=target.affine,
        target_shape=target_shape,
        interpolation=interpolation,
        copy=copy,
        order=order,
        clip=clip,
        fill_value=fill_value,
        force_resample=force_resample,
        copy_header=copy_header,
    )


@fill_doc
def reorder_img(
    img: NiimgLike,
    resample: Literal["continuous", "linear", "nearest"] | None = None,
    copy_header: CopyHeader = True,
) -> Nifti1Image:
    """Return an image with the affine diagonal (by permuting axes).

    The orientation of the new image will be RAS (Right, Anterior, Superior).
    If it is impossible to get xyz ordering by permuting the axes, a
    'ValueError' is raised.

    Parameters
    ----------
    img : Niimg-like object
        See :ref:`extracting_data`.
        Image to reorder.

    resample : None or :obj:`str` in {'continuous', 'linear', 'nearest'}, \
        default=None
        If resample is None, no resampling is performed,
        the axes are only permuted.
        Otherwise resampling is performed and 'resample' will
        be passed as the 'interpolation' argument into
        resample_img.

    %(copy_header)s

        .. nilearn_versionadded:: 0.11.0

    Returns
    -------
    nibabel.Nifti1Image
        Reordered image with the affine diagonal.

    Examples
    --------
    >>> import numpy as np
    >>> from nibabel import Nifti1Image
    >>> from nilearn.image import reorder_img
    >>> affine = np.array([[0., 1., 0., 0.],
    ...                    [1., 0., 0., 0.],
    ...                    [0., 0., 1., 0.],
    ...                    [0., 0., 0., 1.]])
    >>> data = np.ones((2, 2, 2))
    >>> img = Nifti1Image(data, affine)
    >>> reordered = reorder_img(img)
    >>> reordered.affine
    array([[1., 0., 0., 0.],
        [0., 1., 0., 0.],
        [0., 0., 1., 0.],
        [0., 0., 0., 1.]])
    """
    from nilearn.image import new_img_like

    check_params(locals())
    img = check_niimg(img)
    # The copy is needed in order not to modify the input img affine
    # see https://github.com/nilearn/nilearn/issues/325 for a concrete bug
    affine = img.affine.copy()
    A, b = to_matrix_vector(affine)

    if not np.all((np.abs(A) > 0.001).sum(axis=0) == 1):
        if resample is None:
            raise ValueError(
                "Cannot reorder the axes: the image affine contains rotations"
            )

        # Identify the voxel size using a QR decomposition of the affine
        Q, R = np.linalg.qr(affine[:3, :3])
        target_affine = np.diag(np.abs(np.diag(R))[np.abs(Q).argmax(axis=1)])
        return resample_img(
            img, target_affine=target_affine, interpolation=resample
        )

    axis_numbers = np.argmax(np.abs(A), axis=0)
    data = _get_data(img)
    while not np.all(np.sort(axis_numbers) == axis_numbers):
        first_inversion = np.argmax(np.diff(axis_numbers) < 0)
        axis1 = first_inversion + 1
        axis2 = first_inversion
        data = np.swapaxes(data, axis1, axis2)
        order = np.array((0, 1, 2, 3))
        order[axis1] = axis2
        order[axis2] = axis1
        affine = affine.T[order].T
        A, b = to_matrix_vector(affine)
        axis_numbers = np.argmax(np.abs(A), axis=0)

    # Now make sure the affine is positive
    pixdim = np.diag(A).copy()
    if pixdim[0] < 0:
        b[0] = b[0] + pixdim[0] * (data.shape[0] - 1)
        pixdim[0] = -pixdim[0]
        slice1 = slice(None, None, -1)
    else:
        slice1 = slice(None, None, None)
    if pixdim[1] < 0:
        b[1] = b[1] + pixdim[1] * (data.shape[1] - 1)
        pixdim[1] = -pixdim[1]
        slice2 = slice(None, None, -1)
    else:
        slice2 = slice(None, None, None)
    if pixdim[2] < 0:
        b[2] = b[2] + pixdim[2] * (data.shape[2] - 1)
        pixdim[2] = -pixdim[2]
        slice3 = slice(None, None, -1)
    else:
        slice3 = slice(None, None, None)
    data = data[slice1, slice2, slice3]
    affine = from_matrix_vector(np.diag(pixdim), b)

    return new_img_like(img, data, affine, copy_header=copy_header)
