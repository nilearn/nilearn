"""Loading CIFTI-2 files into surface images."""

import warnings

import numpy as np
from nibabel import load
from nibabel.cifti2 import BrainModelAxis, Cifti2Image, LabelAxis

from nilearn._utils.helpers import stringify_path
from nilearn._utils.logger import find_stack_level

# CIFTI brain structures that hold data sampled on a cortical surface,
# mapped to the corresponding hemisphere key of a SurfaceImage.
_CIFTI_CORTEX_STRUCTURES = {
    "CIFTI_STRUCTURE_CORTEX_LEFT": "left",
    "CIFTI_STRUCTURE_CORTEX_RIGHT": "right",
}


def _load_cifti_img(cifti_img) -> Cifti2Image:
    """Load a CIFTI-2 image from a file or return it as is.

    Parameters
    ----------
    cifti_img : :obj:`str`, :obj:`pathlib.Path`, or \\
        :obj:`nibabel.cifti2.Cifti2Image`
        CIFTI-2 file (``.dtseries.nii`` or ``.dscalar.nii``)
        or an in-memory CIFTI-2 image.

    Returns
    -------
    :obj:`nibabel.cifti2.Cifti2Image`
    """
    cifti_img = stringify_path(cifti_img)
    if isinstance(cifti_img, str):
        cifti_img = load(cifti_img)
    if not isinstance(cifti_img, Cifti2Image):
        raise TypeError(
            "Expected a CIFTI-2 image "
            "(.dtseries.nii or .dscalar.nii) "
            "or a nibabel Cifti2Image. "
            f"Got {cifti_img.__class__.__name__}."
        )
    return cifti_img


def _validate_cifti(cifti_img) -> BrainModelAxis:
    """Check that a CIFTI-2 image can be loaded into a SurfaceImage.

    Parameters
    ----------
    cifti_img : :obj:`nibabel.cifti2.Cifti2Image`
        CIFTI-2 image to check.

    Returns
    -------
    :obj:`nibabel.cifti2.BrainModelAxis`
        The brain-model axis of the image (its second axis).

    Raises
    ------
    ValueError
        If the file holds categorical labels (``.dlabel.nii``),
        or if data for a cortical structure are stored as volume
        (voxels) instead of surface vertices:
        such data cannot be represented in a SurfaceImage.
    TypeError
        If the second axis of the file is not a brain-model axis.
    """
    data_axis = cifti_img.header.get_axis(0)
    if isinstance(data_axis, LabelAxis):
        raise ValueError(
            "Label CIFTI files (.dlabel.nii) are not supported: "
            "their data are categorical labels, not numeric surface data."
        )
    brain_model_axis = cifti_img.header.get_axis(1)
    if not isinstance(brain_model_axis, BrainModelAxis):
        raise TypeError(
            "Expected the second axis of the CIFTI file "
            "to be a brain-model axis. "
            f"Got {brain_model_axis.__class__.__name__}."
        )
    for structure, _, sub_axis in brain_model_axis.iter_structures():
        if structure in _CIFTI_CORTEX_STRUCTURES and np.all(
            sub_axis.vertex < 0
        ):
            raise ValueError(
                f"Data for '{structure}' are stored as volume (voxels), "
                "not as surface vertices: "
                "they cannot be loaded into a SurfaceImage."
            )
    return brain_model_axis


def _cifti_img_to_polydata(cifti_img, fill_value=0) -> dict[str, np.ndarray]:
    """Extract left and right cortex data from a CIFTI-2 image.

    Parameters
    ----------
    cifti_img : :obj:`nibabel.cifti2.Cifti2Image`
        CIFTI-2 image with a brain-model axis.
        Both dense time series (``.dtseries.nii``)
        and dense scalars (``.dscalar.nii``) are supported.

    fill_value : :obj:`float`, default=0
        Value used for vertices that are not sampled
        in the CIFTI file (for example the medial wall).

    Returns
    -------
    :obj:`dict` of :obj:`numpy.ndarray`
        Data for each hemisphere found in the file,
        with shape ``(n_vertices, n_timepoints)``.
        Vertices that are not sampled in the CIFTI file
        (for example the medial wall)
        are filled with ``fill_value``.
        Data sampled on subcortical voxels is dropped:
        it cannot be represented in a
        :class:`~nilearn.surface.SurfaceImage`.
        A warning is raised saying how many
        grayordinates were dropped.
    """
    brain_model_axis = _validate_cifti(cifti_img)

    data = np.asarray(cifti_img.get_fdata())
    parts = {}
    dropped = {}
    for structure, data_slice, sub_axis in brain_model_axis.iter_structures():
        hemi = _CIFTI_CORTEX_STRUCTURES.get(structure)
        if hemi is None:
            # Volume structures (subcortical voxels, cerebellum, ...)
            # cannot be represented in a SurfaceImage:
            # drop them, but say so instead of losing data silently.
            # The slice for the last structure is open-ended.
            stop = (
                data_slice.stop
                if data_slice.stop is not None
                else data.shape[1]
            )
            dropped[structure] = (
                dropped.get(structure, 0) + stop - data_slice.start
            )
            continue
        n_vertices = brain_model_axis.nvertices.get(structure)
        if n_vertices is None:
            n_vertices = int(sub_axis.vertex.max()) + 1
        part = np.full(
            (n_vertices, data.shape[0]), fill_value, dtype=data.dtype
        )
        part[sub_axis.vertex, :] = data[:, data_slice].T
        parts[hemi] = part

    if dropped:
        n_dropped = sum(dropped.values())
        structures = ", ".join(
            f"{name} ({count})" for name, count in dropped.items()
        )
        warnings.warn(
            f"The CIFTI file contains {n_dropped} subcortical "
            "grayordinates that cannot be represented in a "
            "SurfaceImage and were dropped: "
            f"{structures}.",
            UserWarning,
            stacklevel=find_stack_level(),
        )

    if not parts:
        raise ValueError(
            "No cortical structure found in the CIFTI file: "
            "expected at least one of "
            "'CIFTI_STRUCTURE_CORTEX_LEFT' or "
            "'CIFTI_STRUCTURE_CORTEX_RIGHT'."
        )
    return parts
