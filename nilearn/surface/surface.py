"""Functions for surface manipulation."""

import abc
import gzip
import pathlib
import warnings
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import overload

import numpy as np
import pandas as pd
import sklearn.cluster
import sklearn.preprocessing
from nibabel import freesurfer as fs
from nibabel import gifti, load, nifti1
from nibabel.cifti2 import BrainModelAxis, Cifti2Image, LabelAxis
from nibabel.spatialimages import SpatialImage
from scipy import interpolate
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components
from sklearn.exceptions import EfficiencyWarning

from nilearn._utils.helpers import stringify_path
from nilearn._utils.logger import find_stack_level
from nilearn._utils.niimg import ensure_finite_data, has_non_finite
from nilearn._utils.param_validation import (
    check_is_of_allowed_type,
    check_parameter_in_allowed,
)
from nilearn._utils.path_finding import resolve_globbing


class SurfaceMesh(abc.ABC):
    """A surface :term:`mesh` having vertex, \
    coordinates and faces (triangles).

    .. nilearn_versionadded:: 0.11.0

    Attributes
    ----------
    n_vertices : int
        number of vertices
    """

    n_vertices: int

    # TODO those are properties are for compatibility with plot_surf_img.
    # But they should probably become functions as they can take some time to
    # return or even fail
    #
    # Declared as read-only here: FileMesh only supports reading its
    # coordinates and faces from disk, so subclasses must not be required
    # to support assignment. InMemoryMesh adds a setter on top of this,
    # which is a compatible widening of the contract.
    @property
    @abc.abstractmethod
    def coordinates(self) -> np.ndarray:
        """Get x, y, z, values for each mesh vertex."""

    @property
    @abc.abstractmethod
    def faces(self) -> np.ndarray:
        """Get array of adjacent vertices."""

    def __repr__(self) -> str:
        return (
            f"<{self.__class__.__name__} with "
            f"{self.n_vertices} vertices and "
            f"{len(self.faces)} faces.>"
        )

    def to_gifti(self, gifti_file) -> None:
        """Write surface mesh to a Gifti file on disk.

        Parameters
        ----------
        gifti_file : :obj:`str` or :obj:`pathlib.Path`
            Filename to save the mesh to.
        """
        mesh_to_gifti(self.coordinates, self.faces, gifti_file)


class InMemoryMesh(SurfaceMesh):
    """A surface mesh stored as in-memory numpy arrays.

    .. nilearn_versionadded:: 0.11.0

    Parameters
    ----------
    coordinates : :obj:`numpy.ndarray`

    faces : :obj:`numpy.ndarray`

    Attributes
    ----------
    n_vertices : int
        number of vertices
    """

    n_vertices: int

    def __init__(self, coordinates, faces) -> None:
        if not isinstance(coordinates, np.ndarray) or not isinstance(
            faces, np.ndarray
        ):
            raise TypeError(
                "Mesh coordinates and faces must be numpy arrays.\n"
                f"Got {type(coordinates)=} and {type(faces)=}."
            )
        self._coordinates = coordinates
        self._faces = faces
        self.n_vertices = coordinates.shape[0]
        _validate_mesh(self)

    @property
    def coordinates(self) -> np.ndarray:
        """Get x, y, z, values for each mesh vertex."""
        return self._coordinates

    @coordinates.setter
    def coordinates(self, value: np.ndarray) -> None:
        self._coordinates = value

    @property
    def faces(self) -> np.ndarray:
        """Get array of adjacent vertices."""
        return self._faces

    @faces.setter
    def faces(self, value: np.ndarray) -> None:
        self._faces = value

    def __getitem__(self, index) -> np.ndarray:
        if index == 0:
            return self.coordinates
        elif index == 1:
            return self.faces
        else:
            raise IndexError(
                "Index out of range. Use 0 for coordinates and 1 for faces."
            )

    @property
    def _area(self):
        """Compute area of mesh.

        Get the vertex coordinates for each face
        Compute vectors for two edges of the triangle
        Compute the cross product of the two edge vectors
        Area of triangle = 0.5 * norm of cross product
        """
        (idx0, idx1, idx2) = self.faces.T
        (v0, v1, v2) = (
            self.coordinates[idx0],
            self.coordinates[idx1],
            self.coordinates[idx2],
        )
        edge1 = v1 - v0
        edge2 = v2 - v0
        cross_prod = np.cross(edge1, edge2)
        area = 0.5 * np.sqrt(np.sum(cross_prod**2, axis=1))
        return np.sum(area)

    def __iter__(self) -> Iterator[np.ndarray]:
        return iter([self.coordinates, self.faces])


class FileMesh(SurfaceMesh):
    """A surface mesh stored in a Gifti or Freesurfer file.

    .. nilearn_versionadded:: 0.11.0

    Parameters
    ----------
    file_path : :obj:`str` or :obj:`pathlib.Path`
            Filename to read mesh from.
    """

    n_vertices: int

    file_path: pathlib.Path

    def __init__(self, file_path) -> None:
        self.file_path = pathlib.Path(file_path)
        self.n_vertices = load_surf_mesh(self.file_path).coordinates.shape[0]

    @property
    def coordinates(self) -> np.ndarray:
        """Get x, y, z, values for each mesh vertex.

        Returns
        -------
        :obj:`numpy.ndarray`
        """
        mesh = load_surf_mesh(self.file_path)
        _validate_mesh(mesh)
        return mesh.coordinates

    @property
    def faces(self) -> np.ndarray:
        """Get array of adjacent vertices.

        Returns
        -------
        :obj:`numpy.ndarray`
        """
        mesh = load_surf_mesh(self.file_path)
        _validate_mesh(mesh)
        return mesh.faces

    def loaded(self) -> InMemoryMesh:
        """Load surface mesh into memory.

        Returns
        -------
        :obj:`nilearn.surface.InMemoryMesh`
        """
        loaded = load_surf_mesh(self.file_path)
        return InMemoryMesh(loaded.coordinates, loaded.faces)


class PolyMesh:
    """A collection of meshes.

    It is a shallow wrapper around the ``parts`` dictionary, which cannot be
    empty and whose keys must be a subset of {"left", "right"}.

    .. nilearn_versionadded:: 0.11.0

    Parameters
    ----------
    left : :obj:`str` or :obj:`pathlib.Path` \
                or :obj:`nilearn.surface.SurfaceMesh` or None, default=None
            SurfaceMesh for the left hemisphere.

    right : :obj:`str` or :obj:`pathlib.Path` \
                or :obj:`nilearn.surface.SurfaceMesh` or None, default=None
            SurfaceMesh for the right hemisphere.

    Attributes
    ----------
    n_vertices : int
        number of vertices
    """

    n_vertices: int

    def __init__(self, left=None, right=None) -> None:
        if left is None and right is None:
            raise ValueError(
                "Cannot create an empty PolyMesh. "
                "Either left or right (or both) must be provided."
            )

        self.parts = {}
        if left is not None:
            if not isinstance(left, SurfaceMesh):
                left = FileMesh(left).loaded()
            self.parts["left"] = left
        if right is not None:
            if not isinstance(right, SurfaceMesh):
                right = FileMesh(right).loaded()
            self.parts["right"] = right

        self.n_vertices = sum(p.n_vertices for p in self.parts.values())

    def to_filename(self, filename) -> None:
        """Save mesh to gifti.

        Parameters
        ----------
        filename : :obj:`str` or :obj:`pathlib.Path`
                   If the filename contains `hemi-L`
                   then only the left part of the mesh will be saved.
                   If the filename contains `hemi-R`
                   then only the right part of the mesh will be saved.
                   If the filename contains neither of those,
                   then `_hemi-L` and `_hemi-R`
                   will be appended to the filename and both will be saved.
        """
        filename = _sanitize_filename(filename)

        if "hemi-L" not in filename.stem and "hemi-R" not in filename.stem:
            for hemi in ["L", "R"]:
                self.to_filename(
                    filename.with_stem(f"{filename.stem}_hemi-{hemi}")
                )
            return None

        mesh = self.parts["left"]
        if "hemi-R" in filename.stem:
            mesh = self.parts["right"]

        mesh.to_gifti(filename)


class PolyData:
    """A collection of data arrays.

    It is a shallow wrapper around the ``parts`` dictionary, which cannot be
    empty and whose keys must be a subset of {"left", "right"}.

    .. nilearn_versionadded:: 0.11.0

    Parameters
    ----------
    left : 1/2D :obj:`numpy.ndarray` or :obj:`str` or :obj:`pathlib.Path` \
           or None, default = None

    right : 1/2D :obj:`numpy.ndarray` or :obj:`str` or :obj:`pathlib.Path` \
            or None, default = None

    dtype : DTypeLike object, default=None
        dtype to enforce on the data.
        If ``None`` the original dtype is used.

        .. nilearn_versionadded:: 0.12.1

    Attributes
    ----------
    parts : :obj:`dict` of 2D :obj:`numpy.ndarray` (n_vertices, n_timepoints)

    shape : :obj:`tuple` of :obj:`int`
            The first dimension corresponds to the vertices:
            the typical shape of the
            data for a hemisphere is ``(n_vertices, n_time_points)``.

    Examples
    --------
    >>> import numpy as np
    >>> from nilearn.surface import PolyData
    >>> n_time_points = 10
    >>> n_left_vertices = 5
    >>> n_right_vertices = 7
    >>> left = np.ones((n_left_vertices, n_time_points))
    >>> right = np.ones((n_right_vertices, n_time_points))
    >>> PolyData(left=left, right=right)
    <PolyData (12, 10)>
    >>> PolyData(right=right)
    <PolyData (7, 10)>

    >>> PolyData()
    Traceback (most recent call last):
        ...
    ValueError: Cannot create an empty PolyData. ...
    """

    def __init__(self, left=None, right=None, dtype=None) -> None:
        if left is None and right is None:
            raise ValueError(
                "Cannot create an empty PolyData. "
                "Either left or right (or both) must be provided."
            )

        parts = {}
        for hemi, param in zip(["left", "right"], [left, right], strict=False):
            if param is not None:
                if not isinstance(param, np.ndarray):
                    param = load_surf_data(param)
                if param.dtype == object:
                    warnings.warn(
                        "Object dtype is not supported for surface data. "
                        f"Part '{hemi}' will be cast to np.float32.",
                        UserWarning,
                        stacklevel=find_stack_level(),
                    )
                    param = param.astype(np.float32)
                parts[hemi] = param
        self.parts = parts
        self._set_dtype(dtype)

        self._check_parts()

    def _check_parts(self) -> None:
        """Ensure all parts have same shape and type.

        This allows to get the shape of any part
        and make sure they are the same for all.
        """
        parts = self.parts

        if len(parts) == 1:
            return

        if len(parts["left"].shape) != len(parts["right"].shape) or (
            len(parts["left"].shape) > 1
            and len(parts["right"].shape) > 1
            and parts["left"].shape[-1] != parts["right"].shape[-1]
        ):
            raise ValueError(
                f"Data arrays for keys 'left' and 'right' "
                "have incompatible shapes: "
                f"{parts['left'].shape} and {parts['right'].shape}"
            )

        if parts["left"].dtype != parts["right"].dtype:
            raise TypeError(
                "All parts should have same dtype. "
                f"Got {parts['left'].dtype=} and {parts['right'].dtype=}. "
                "You can fix this by passing a 'dtype' at instantiation."
            )

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the data."""
        self._check_parts()
        if len(self.parts) == 1:
            return next(iter(self.parts.values())).shape

        tmp = next(iter(self.parts.values()))

        sum_vertices = sum(p.shape[0] for p in self.parts.values())
        return (
            (sum_vertices, tmp.shape[1])
            if len(tmp.shape) == 2
            else (sum_vertices,)
        )

    @property
    def _n_samples(self) -> int:
        """Return number of sample / timepoints of the Polydata."""
        self._check_parts()
        shape = next(iter(self.parts.values())).shape
        if len(shape) == 1:
            return 1
        else:
            return shape[1]

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} {self.shape}>"

    def _get_min_max(self):
        """Get min and max across parts.

        Returns
        -------
        vmin : :obj:`float`

        vmax : :obj:`float`
        """
        vmin = min(x.min() for x in self.parts.values())
        vmax = max(x.max() for x in self.parts.values())
        return vmin, vmax

    def _check_n_samples(self, n_samples: int, var_name="img") -> None:
        """Check that the PolyData does not have more than n_samples."""
        if self._n_samples > n_samples:
            raise ValueError(
                f"Data for each part of {var_name} should be {n_samples}D. "
                f"Found: {self._n_samples}."
            )

    def _check_ndims(self, dim: int, var_name="img") -> None:
        """Check if the data is of a given dimension.

        Raise error if not.

        Parameters
        ----------
        dim : int
            Dimensions the data should have.

        var_name : :obj:`str`, default="img"
            Name of the variable to include in the error message.

        Returns
        -------
        raise ValueError if the data of the SurfaceImage is not of the given
        dimension.
        """
        if any(x.ndim != dim for x in self.parts.values()):
            msg = [f"{v.ndim}D for {k}" for k, v in self.parts.items()]
            raise ValueError(
                f"Data for each part of {var_name} should be {dim}D. "
                f"Found: {', '.join(msg)}."
            )

    def to_filename(self, filename) -> None:
        """Save data to gifti.

        Parameters
        ----------
        filename : :obj:`str` or :obj:`pathlib.Path`
                   If the filename contains `hemi-L`
                   then only the left part of the mesh will be saved.
                   If the filename contains `hemi-R`
                   then only the right part of the mesh will be saved.
                   If the filename contains neither of those,
                   then `_hemi-L` and `_hemi-R`
                   will be appended to the filename and both will be saved.
        """
        filename = _sanitize_filename(filename)

        if "hemi-L" not in filename.stem and "hemi-R" not in filename.stem:
            for hemi in ["L", "R"]:
                self.to_filename(
                    filename.with_stem(f"{filename.stem}_hemi-{hemi}")
                )
            return None

        data = self.parts["left"]
        if "hemi-R" in filename.stem:
            data = self.parts["right"]

        data_to_gifti(data, filename)

    @property
    def _dtype(self):
        """Return dtype of the first part.

        Assume all parts have same dtype.
        """
        return next(iter(self.parts.values())).dtype

    def _set_dtype(self, dtype) -> None:
        """Set dtype for all parts."""
        if dtype is not None:
            if np.dtype(dtype) == np.dtype(object):
                warnings.warn(
                    "Object dtype is not supported for surface data. "
                    "Data will be cast to np.float32 instead.",
                    UserWarning,
                    stacklevel=find_stack_level(),
                )
                dtype = np.float32
            for h, v in self.parts.items():
                self.parts[h] = v.astype(dtype)


class SurfaceImage:
    """Surface image containing meshes & data for both hemispheres.

    .. nilearn_versionadded:: 0.11.0

    Parameters
    ----------
    mesh : :obj:`nilearn.surface.PolyMesh`, \
           or :obj:`dict` of  \
           :obj:`nilearn.surface.SurfaceMesh`, \
           :obj:`str`, \
           :obj:`pathlib.Path`
           Meshes for the both hemispheres.

    data : :obj:`nilearn.surface.PolyData`, \
           or :obj:`dict` of  \
           :obj:`numpy.ndarray`, \
           :obj:`str`, \
           :obj:`pathlib.Path`
           Data for the both hemispheres.

    dtype : DTypeLike object, default=None
        dtype to enforce on the data.
        If ``None`` the original dtype is used.

        .. nilearn_versionadded:: 0.12.1

    Attributes
    ----------
    shape : (int, int)
        shape of the surface data array
    """

    def __init__(self, mesh, data, dtype=None) -> None:
        """Create a SurfaceImage instance."""
        self.mesh = mesh if isinstance(mesh, PolyMesh) else PolyMesh(**mesh)

        if not isinstance(data, (PolyData, dict)):
            raise TypeError(
                "'data' must be one of [PolyData, dict].\n"
                f"Got {data.__class__.__name__}"
            )

        if isinstance(data, PolyData):
            self.data = data
            self.data._set_dtype(dtype)
        else:
            self.data = PolyData(**data, dtype=dtype)

        _check_data_and_mesh_compat(self.mesh, self.data)

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the data."""
        return self.data.shape

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} {self.shape}>"

    @classmethod
    def from_volume(
        cls, mesh, volume_img, inner_mesh=None, **vol_to_surf_kwargs
    ) -> "SurfaceImage":
        """Create surface image from volume image.

        Parameters
        ----------
        mesh : :obj:`nilearn.surface.PolyMesh` \
             or :obj:`dict` of  \
             :obj:`nilearn.surface.SurfaceMesh`, \
             :obj:`str`, \
             :obj:`pathlib.Path`
             Surface mesh.

        volume_img : Niimg-like object
            3D or 4D volume image to project to the surface mesh.

        inner_mesh : :obj:`nilearn.surface.PolyMesh` \
             or :obj:`dict` of  \
             :obj:`nilearn.surface.SurfaceMesh`, \
             :obj:`str`, \
             :obj:`pathlib.Path`, default=None
            Inner mesh to pass to :func:`nilearn.surface.vol_to_surf`.

        vol_to_surf_kwargs : :obj:`dict` [ :obj:`str` , Any]
            Dictionary of extra key-words arguments to pass
            to :func:`nilearn.surface.vol_to_surf`.

        Examples
        --------
        >>> from nilearn.surface import SurfaceImage
        >>> from nilearn.datasets import load_fsaverage
        >>> from nilearn.datasets import load_sample_motor_activation_image
        >>>
        >>> fsavg = load_fsaverage()
        >>> vol_img = load_sample_motor_activation_image()
        >>> img = SurfaceImage.from_volume(fsavg["white_matter"], vol_img)
        >>> img
        <SurfaceImage (20484,)>
        >>> img = SurfaceImage.from_volume(
        ...     fsavg["white_matter"], vol_img, inner_mesh=fsavg["pial"]
        ... )
        >>> img
        <SurfaceImage (20484,)>
        """
        mesh = mesh if isinstance(mesh, PolyMesh) else PolyMesh(**mesh)
        if inner_mesh is not None:
            inner_mesh = (
                inner_mesh
                if isinstance(inner_mesh, PolyMesh)
                else PolyMesh(**inner_mesh)
            )
            left_kwargs = {"inner_mesh": inner_mesh.parts["left"]}
            right_kwargs = {"inner_mesh": inner_mesh.parts["right"]}
        else:
            left_kwargs, right_kwargs = {}, {}

        texture_left = vol_to_surf(
            volume_img, mesh.parts["left"], **vol_to_surf_kwargs, **left_kwargs
        )

        texture_right = vol_to_surf(
            volume_img,
            mesh.parts["right"],
            **vol_to_surf_kwargs,
            **right_kwargs,
        )

        data = PolyData(left=texture_left, right=texture_right)

        return cls(mesh=mesh, data=data)

    @classmethod
    def from_cifti(
        cls, mesh, cifti_img, dtype=None, fill_value=0
    ) -> "SurfaceImage":
        """Create surface image from a CIFTI-2 file.

        .. nilearn_versionadded:: 0.15.0

        Parameters
        ----------
        mesh : :obj:`nilearn.surface.PolyMesh` \
             or :obj:`dict` of  \
             :obj:`nilearn.surface.SurfaceMesh`, \
             :obj:`str`, \
             :obj:`pathlib.Path`
             Surface mesh.
             Its number of vertices per hemisphere
             must match the CIFTI file
             (for example 32492 vertices per hemisphere
             for fsLR 32k CIFTI files).

        cifti_img : :obj:`str`, :obj:`pathlib.Path`, or \
            :obj:`nibabel.cifti2.Cifti2Image`
            CIFTI-2 file to load the data from.
            Both dense time series (``.dtseries.nii``)
            and dense scalars (``.dscalar.nii``) are supported.
            Only the cortical data
            (``CIFTI_STRUCTURE_CORTEX_LEFT`` and
            ``CIFTI_STRUCTURE_CORTEX_RIGHT``)
            is kept: data sampled on subcortical voxels
            cannot be represented in a
            :class:`~nilearn.surface.SurfaceImage`
            and is dropped, with a warning saying
            how many grayordinates were dropped.
            Vertices that are not sampled in the CIFTI file
            (for example the medial wall)
            are filled with ``fill_value``.

        dtype : DTypeLike object, default=None
            dtype to enforce on the data.
            If ``None`` the original dtype is used.

        fill_value : :obj:`float`, default=0
            Value used for vertices that are not sampled
            in the CIFTI file (for example the medial wall).
            The default of 0 keeps the result usable
            with the GLM and plotting, but a zero is treated
            as measured data by downstream analysis:
            it pulls means toward zero and is fitted
            as if it were observed.
            Pass ``numpy.nan`` to mark unsampled vertices
            as missing instead.

        Returns
        -------
        :obj:`~nilearn.surface.SurfaceImage`

        Examples
        --------
        >>> import numpy as np
        >>> from nibabel.cifti2 import (
        ...     BrainModelAxis,
        ...     Cifti2Image,
        ...     SeriesAxis,
        ... )
        >>> from nilearn.surface import InMemoryMesh, SurfaceImage
        >>> coords = np.asarray(
        ...     [[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
        ... )
        >>> faces = np.asarray(
        ...     [[1, 0, 2], [0, 1, 3], [0, 3, 2], [1, 2, 3]]
        ... )
        >>> mesh = {
        ...     "left": InMemoryMesh(coords, faces),
        ...     "right": InMemoryMesh(coords, faces),
        ... }
        >>> axis = BrainModelAxis(
        ...     ["CIFTI_STRUCTURE_CORTEX_LEFT"] * 3
        ...     + ["CIFTI_STRUCTURE_CORTEX_RIGHT"] * 3,
        ...     vertex=[0, 1, 2, 0, 1, 2],
        ...     nvertices={
        ...         "CIFTI_STRUCTURE_CORTEX_LEFT": 4,
        ...         "CIFTI_STRUCTURE_CORTEX_RIGHT": 4,
        ...     },
        ... )
        >>> cifti_img = Cifti2Image(
        ...     np.arange(12, dtype=np.float32).reshape(2, 6),
        ...     header=(SeriesAxis(0, 2.0, 2), axis),
        ... )
        >>> img = SurfaceImage.from_cifti(mesh, cifti_img)
        >>> img
        <SurfaceImage (8, 2)>
        """
        mesh = mesh if isinstance(mesh, PolyMesh) else PolyMesh(**mesh)
        cifti_img = _load_cifti_img(cifti_img)
        data = _cifti_img_to_polydata(cifti_img, fill_value=fill_value)
        return cls(mesh=mesh, data=data, dtype=dtype)


def _uniform_ball_cloud(n_points=20, dim=3, n_monte_carlo=50000):
    """Get points uniformly spaced in the unit ball."""
    rng = np.random.RandomState(0)
    mc_cube = rng.uniform(-1, 1, size=(n_monte_carlo, dim))
    mc_ball = mc_cube[(mc_cube**2).sum(axis=1) <= 1.0]
    centroids, *_ = sklearn.cluster.k_means(
        mc_ball, n_clusters=n_points, random_state=0
    )
    return centroids


def _load_uniform_ball_cloud(n_points=20):
    stored_points = (
        Path(__file__, "..", "data", f"ball_cloud_{n_points}_samples.csv")
    ).resolve()
    if stored_points.is_file():
        points = np.loadtxt(stored_points)
        return points
    warnings.warn(
        "Cached sample positions are provided for "
        "n_samples = 10, 20, 40, 80, 160. Since the number of samples does "
        "have a big impact on the result, we strongly recommend using one "
        'of these values when using kind="ball" for much better performance.',
        EfficiencyWarning,
        stacklevel=find_stack_level(),
    )
    return _uniform_ball_cloud(n_points=n_points)


def _face_outer_normals(mesh):
    """Get the normal to each triangle in a mesh.

    They are the outer normals if the mesh respects the convention that the
    direction given by the direct order of a triangle's vertices (right-hand
    rule) points outwards.
    """
    mesh = load_surf_mesh(mesh)
    vertices = mesh.coordinates
    faces = mesh.faces
    face_vertices = vertices[faces]
    # The right-hand rule gives the direction of the outer normal
    normals = np.cross(
        face_vertices[:, 1, :] - face_vertices[:, 0, :],
        face_vertices[:, 2, :] - face_vertices[:, 0, :],
    )
    normals = sklearn.preprocessing.normalize(normals)
    return normals


def _surrounding_faces(mesh) -> csr_array:
    """Get matrix indicating which faces the nodes belong to.

    i, j is set if node i is a vertex of triangle j.
    """
    mesh = load_surf_mesh(mesh)
    vertices = mesh.coordinates
    faces = mesh.faces
    n_faces = faces.shape[0]
    return csr_array(
        (
            np.ones(3 * n_faces),
            (faces.ravel(), np.tile(np.arange(n_faces), (3, 1)).T.ravel()),
        ),
        (vertices.shape[0], n_faces),
    )


def _vertex_outer_normals(mesh):
    """Get the normal at each vertex in a triangular mesh.

    They are the outer normals if the mesh respects the convention that the
    direction given by the direct order of a triangle's vertices (right-hand
    rule) points outwards.
    """
    vertex_faces = _surrounding_faces(mesh)
    face_normals = _face_outer_normals(mesh)
    normals = vertex_faces.dot(face_normals)
    return sklearn.preprocessing.normalize(normals)


def _sample_locations_between_surfaces(
    mesh, inner_mesh, affine, n_points=10, depth=None
):
    #  Avoid circular import
    from nilearn.image.resampling import coord_transform

    outer_vertices = load_surf_mesh(mesh).coordinates
    inner_vertices = load_surf_mesh(inner_mesh).coordinates

    if depth is None:
        steps = np.linspace(0, 1, n_points)[:, None, None]
    else:
        steps = np.asarray(depth)[:, None, None]

    sample_locations = outer_vertices + steps * (
        inner_vertices - outer_vertices
    )
    sample_locations = np.rollaxis(sample_locations, 1)

    sample_locations_voxel_space = np.asarray(
        coord_transform(
            *np.vstack(sample_locations).T, affine=np.linalg.inv(affine)
        )
    ).T.reshape(sample_locations.shape)
    return sample_locations_voxel_space


def _ball_sample_locations(
    mesh, affine, ball_radius=3.0, n_points=20, depth=None
):
    """Compute locations to sample from to project volume data onto a mesh.

    For each mesh vertex, the locations of `n_points` points evenly spread in a
    ball around the vertex are returned.

    Parameters
    ----------
    mesh : pair of :obj:`numpy.ndarray`s.
        `mesh[0]` contains the 3d coordinates of the vertices
        (shape n_vertices, 3)
        `mesh[1]` contains, for each triangle,
        the indices into `mesh[0]` of its vertices (shape n_triangles, 3)

    affine : :obj:`numpy.ndarray` of shape (4, 4)
        Affine transformation from image voxels to the vertices' coordinate
        space.

    ball_radius : :obj:`float`, default=3.0
        Size in mm of the neighbourhood around each vertex in which to draw
        samples.

    n_points : :obj:`int`, default=20
        Number of samples to draw for each vertex.

    depth : `None`
        Raises a `ValueError` if not ``None`` because incompatible with this
        sampling strategy.

    Returns
    -------
    sample_location_voxel_space : :obj:`numpy.ndarray`, \
        shape (n_vertices, n_points, 3)
        The locations, in voxel space, from which to draw samples.
        First dimension iterates over mesh vertices, second dimension iterates
        over the sample points associated to a vertex, third dimension is x, y,
        z in voxel space.
    """
    #  Avoid circular import
    from nilearn.image.resampling import coord_transform

    if depth is not None:
        raise ValueError(
            "The 'ball' sampling strategy does not support "
            "the 'depth' parameter.\n"
            "To avoid this error with this strategy, set 'depth' to None."
        )
    vertices = load_surf_mesh(mesh).coordinates
    offsets_world_space = (
        _load_uniform_ball_cloud(n_points=n_points) * ball_radius
    )
    mesh_voxel_space = np.asarray(
        coord_transform(*vertices.T, affine=np.linalg.inv(affine))
    ).T
    linear_map = np.eye(affine.shape[0])
    linear_map[:-1, :-1] = affine[:-1, :-1]
    offsets_voxel_space = np.asarray(
        coord_transform(
            *offsets_world_space.T, affine=np.linalg.inv(linear_map)
        )
    ).T
    sample_locations_voxel_space = (
        mesh_voxel_space[:, np.newaxis, :] + offsets_voxel_space[np.newaxis, :]
    )
    return sample_locations_voxel_space


def _line_sample_locations(
    mesh, affine, segment_half_width=3.0, n_points=10, depth=None
):
    """Compute locations to sample from to project volume data onto a mesh.

    For each mesh vertex, the locations of `n_points` points evenly spread in a
    segment of the normal to the vertex are returned. The line segment has
    length 2 * `segment_half_width` and is centered at the vertex.

    Parameters
    ----------
    mesh : pair of :obj:`numpy.ndarray`
        `mesh[0]` contains the 3d coordinates of the vertices
        (shape n_vertices, 3)
        `mesh[1]` contains, for each triangle,
        the indices into `mesh[0]` of its vertices (shape n_triangles, 3)

    affine : :obj:`numpy.ndarray` of shape (4, 4)
        Affine transformation from image voxels to the vertices' coordinate
        space.

    segment_half_width : :obj:`float`, default=3.0
        Size in mm of the neighbourhood around each vertex in which to draw
        samples.

    n_points : :obj:`int`, default=10
        Number of samples to draw for each vertex.

    depth : sequence of :obj:`float` or None, default=None
        Cortical depth, expressed as a fraction of segment_half_width.
        Overrides n_points.

    Returns
    -------
    sample_location_voxel_space : :obj:`numpy.ndarray`, \
            shape (n_vertices, n_points, 3)
        The locations, in voxel space, from which to draw samples.
        First dimension iterates over mesh vertices, second dimension iterates
        over the sample points associated to a vertex, third dimension is x, y,
        z in voxel space.
    """
    #  Avoid circular import
    from nilearn.image.resampling import coord_transform

    vertices = load_surf_mesh(mesh).coordinates
    normals = _vertex_outer_normals(mesh)
    if depth is None:
        offsets = np.linspace(
            segment_half_width, -segment_half_width, n_points
        )
    else:
        offsets = -segment_half_width * np.asarray(depth)
    sample_locations = (
        vertices[np.newaxis, :, :]
        + normals * offsets[:, np.newaxis, np.newaxis]
    )
    sample_locations = np.rollaxis(sample_locations, 1)
    sample_locations_voxel_space = np.asarray(
        coord_transform(
            *np.vstack(sample_locations).T, affine=np.linalg.inv(affine)
        )
    ).T.reshape(sample_locations.shape)
    return sample_locations_voxel_space


def _choose_kind(kind, inner_mesh):
    if kind == "depth" and inner_mesh is None:
        raise TypeError(
            "'inner_mesh' must be provided to use "
            "the 'depth' sampling strategy"
        )
    if kind == "auto":
        kind = "line" if inner_mesh is None else "depth"
    return kind


def _sample_locations(
    mesh,
    affine,
    radius,
    kind="auto",
    n_points=None,
    inner_mesh=None,
    depth=None,
):
    """Get either ball or line sample locations."""
    kind = _choose_kind(kind, inner_mesh)
    kwargs = {} if n_points is None else {"n_points": n_points}
    projectors = {
        "line": (_line_sample_locations, {"segment_half_width": radius}),
        "ball": (_ball_sample_locations, {"ball_radius": radius}),
        "depth": (
            _sample_locations_between_surfaces,
            {"inner_mesh": inner_mesh},
        ),
    }
    check_parameter_in_allowed(kind, tuple(projectors.keys()), "kind")
    projector, extra_kwargs = projectors[kind]
    # let the projector choose the default for n_points
    # (for example a ball probably needs more than a line)
    sample_locations = projector(
        mesh=mesh, affine=affine, depth=depth, **kwargs, **extra_kwargs
    )
    return sample_locations


def _masked_indices(sample_locations, img_shape, mask=None):
    """Get the indices of sample points which should be ignored.

    Parameters
    ----------
    sample_locations : :obj:`numpy.ndarray`, shape(n_sample_locations, 3)
        The coordinates of candidate interpolation points.

    img_shape : :obj:`tuple`
        The dimensions of the image to be sampled.

    mask : :obj:`numpy.ndarray` of shape img_shape or ``None``, default=None
        Part of the image to be masked. If ``None``, don't apply any mask.

    Returns
    -------
    array of shape (n_sample_locations,)
        True if this particular location should be ignored (outside of image or
        masked).
    """
    kept = (sample_locations >= 0).all(axis=1)
    for dim, size in enumerate(img_shape):
        kept = np.logical_and(kept, sample_locations[:, dim] < size)
    if mask is not None:
        indices = np.asarray(np.floor(sample_locations[kept]), dtype=int)
        kept[kept] = mask[indices[:, 0], indices[:, 1], indices[:, 2]] != 0
    return ~kept


def _projection_matrix(
    mesh,
    affine,
    img_shape,
    kind="auto",
    radius=3.0,
    n_points=None,
    mask=None,
    inner_mesh=None,
    depth=None,
) -> csr_array:
    """Get a sparse matrix that projects volume data onto a mesh.

    Parameters
    ----------
    mesh : :obj:`str` or :obj:`numpy.ndarray`
        Either a file containing surface mesh geometry (valid formats
        are .gii or Freesurfer specific files such as .orig, .pial,
        .sphere, .white, .inflated) or a list of two Numpy arrays,
        the first containing the x-y-z coordinates of the mesh
        vertices, the second containing the indices (into coords)
        of the mesh faces.

    affine : :obj:`numpy.ndarray` of shape (4, 4)
        Affine transformation from image voxels to the vertices' coordinate
        space.

    img_shape : 3-tuple of :obj:`int`
        The shape of the image to be projected.

    kind : {'auto', 'depth', 'line', 'ball'}, default='auto'
        The strategy used to sample image intensities around each vertex.
        Ignored if `inner_mesh` is not None.

        - 'auto':
            'depth' if `inner_mesh` is not ``None``, otherwise 'line.
        - 'depth':
            Sampled at the specified cortical depths between corresponding
            nodes of `mesh` and `inner_mesh`.
        - 'line':
            Samples are placed along the normal to the mesh.
        - 'ball':
            Samples are regularly spaced inside a ball centered at the mesh
            vertex.

    radius : :obj:`float`, default=3.0
        The size (in mm) of the neighbourhood from which samples are drawn
        around each node. Ignored if `inner_mesh` is not ``None``.

    n_points : :obj:`int` or None, default=20
        How many samples are drawn around each vertex and averaged.
        If ``None``,
        use a reasonable default for the chosen sampling strategy
        (20 for 'ball' or 10 for lines ie using `line` or an `inner_mesh`).
        For performance reasons, if using kind="ball", choose `n_points` in
        [10, 20, 40, 80, 160], because cached positions are
        available.

    mask : :obj:`numpy.ndarray` of shape img_shape or ``None``, default=None
        Part of the image to be masked. If ``None``, don't apply any mask.

    inner_mesh : :obj:`str` or :obj:`numpy.ndarray`, default=None
        Either a file containing surface mesh or a pair of ndarrays
        (coordinates, triangles). If provided this is an inner surface that is
        nested inside the one represented by `mesh` -- e.g. `mesh` is a pial
        surface and `inner_mesh` a white matter surface. In this case nodes in
        both meshes must correspond: node i in `mesh` is just across the gray
        matter thickness from node i in `inner_mesh`. Image values for index i
        are then sampled along the line joining these two points (if `kind` is
        'auto' or 'depth').

    depth : sequence of :obj:`float` or ``None``, default=None
        Cortical depth, expressed as a fraction of segment_half_width.
        overrides n_points. Should be None if kind is 'ball'

    Returns
    -------
    proj : :obj:`scipy.sparse.csr_array`
       Shape (n_voxels, n_mesh_vertices).
       The dot product of this matrix with
       an image (represented as a column vector) gives the projection onto mesh
       vertices.

    See Also
    --------
    nilearn.surface.vol_to_surf
        Compute the projection for one or several images.
    """
    # A user might want to call this function directly so check mask size.
    if mask is not None and tuple(mask.shape) != img_shape:
        raise ValueError("mask should have shape img_shape")
    mesh = load_surf_mesh(mesh)
    sample_locations = _sample_locations(
        mesh,
        affine,
        kind=kind,
        radius=radius,
        n_points=n_points,
        inner_mesh=inner_mesh,
        depth=depth,
    )
    sample_locations_array: np.ndarray = np.asarray(
        np.round(sample_locations), dtype=int
    )
    n_vertices, n_points, _ = sample_locations_array.shape
    masked = _masked_indices(
        sample_locations_array.reshape(-1, 3), img_shape, mask=mask
    )
    sample_indices = np.ravel_multi_index(
        np.rollaxis(sample_locations_array, -1), img_shape, mode="clip"
    ).ravel()
    row_indices, _ = np.mgrid[:n_vertices, :n_points]
    row_indices = row_indices.ravel()
    row_indices = row_indices[~masked]
    sample_indices = sample_indices[~masked]
    weights = np.ones(len(row_indices))
    proj = csr_array(
        (weights, (row_indices, sample_indices.ravel())),
        shape=(n_vertices, np.prod(img_shape)),
    )
    proj = sklearn.preprocessing.normalize(proj, axis=1, norm="l1")
    return proj


def _mask_sample_locations(sample_locations, img_shape, mesh_n_vertices, mask):
    """Mask sample locations without changing to indices."""
    sample_locations = np.asarray(np.round(sample_locations), dtype=int)
    masks = _masked_indices(np.vstack(sample_locations), img_shape, mask=mask)
    masks = np.split(masks, mesh_n_vertices)
    # mask sample locations and make a list of masked indices because
    # masked locations are not necessarily of the same length
    masked_sample_locations = [
        sample_locations[idx][~mask] for idx, mask in enumerate(masks)
    ]
    return masked_sample_locations


def _nearest_most_frequent(
    images,
    mesh,
    affine,
    kind="auto",
    radius=3.0,
    n_points=None,
    mask=None,
    inner_mesh=None,
    depth=None,
):
    """Use the most frequent value of 'n_samples' nearest voxels instead of
    taking the mean value (as in the _nearest_voxel_sampling function).

    This is useful when the image is a deterministic atlas.
    """
    data = np.asarray(images)
    sample_locations = _sample_locations(
        mesh,
        affine,
        kind=kind,
        radius=radius,
        n_points=n_points,
        inner_mesh=inner_mesh,
        depth=depth,
    )
    sample_locations = _mask_sample_locations(
        sample_locations, images[0].shape, mesh.n_vertices, mask
    )
    texture = np.zeros((mesh.n_vertices, images.shape[0]))
    for img in range(images.shape[0]):
        for loc, sample_location in enumerate(sample_locations):
            possible_values = [
                data[img][coords[0], coords[1], coords[2]]
                for coords in sample_location
            ]
            unique, counts = np.unique(possible_values, return_counts=True)
            texture[loc, img] = unique[np.argmax(counts)]
    return texture.T


def _nearest_voxel_sampling(
    images,
    mesh,
    affine,
    kind="auto",
    radius=3.0,
    n_points=None,
    mask=None,
    inner_mesh=None,
    depth=None,
):
    """In each image, measure the intensity at each node of the mesh.

    Image intensity at each sample point is that of the nearest voxel.
    A 2-d array is returned, where each row corresponds to an image and each
    column to a mesh vertex.
    See documentation of vol_to_surf for details.
    """
    data = np.asarray(images).reshape(len(images), -1).T
    proj = _projection_matrix(
        mesh,
        affine,
        images[0].shape,
        kind=kind,
        radius=radius,
        n_points=n_points,
        mask=mask,
        inner_mesh=inner_mesh,
        depth=depth,
    )
    texture = proj.dot(data)
    # if all samples around a mesh vertex are outside the image,
    # there is no reasonable value to assign to this vertex.
    # in this case we return NaN for this vertex.
    texture[np.asarray(proj.sum(axis=1) == 0).ravel()] = np.nan
    return texture.T


def _interpolation_sampling(
    images,
    mesh,
    affine,
    kind="auto",
    radius=3,
    n_points=None,
    mask=None,
    inner_mesh=None,
    depth=None,
):
    """In each image, measure the intensity at each node of the mesh.

    Image intensity at each sample point is computed with trilinear
    interpolation.
    A 2-d array is returned, where each row corresponds to an image and each
    column to a mesh vertex.
    See documentation of vol_to_surf for details.
    """
    sample_locations = _sample_locations(
        mesh,
        affine,
        kind=kind,
        radius=radius,
        n_points=n_points,
        inner_mesh=inner_mesh,
        depth=depth,
    )
    n_vertices, n_points, _ = sample_locations.shape
    grid = [np.arange(size) for size in images[0].shape]
    interp_locations = np.vstack(sample_locations)
    masked = _masked_indices(interp_locations, images[0].shape, mask=mask)
    # loop over images rather than building a big array to use less memory
    all_samples = []
    for img in images:
        interpolator = interpolate.RegularGridInterpolator(
            grid, img, bounds_error=False, method="linear", fill_value=None
        )
        samples = interpolator(interp_locations)
        # if all samples around a mesh vertex are outside the image,
        # there is no reasonable value to assign to this vertex.
        # in this case we return NaN for this vertex.
        samples[masked] = np.nan
        all_samples.append(samples)
    all_samples = np.asarray(all_samples)
    all_samples = all_samples.reshape((len(images), n_vertices, n_points))
    with warnings.catch_warnings():
        # vertices with only NaN samples are expected to get NaN
        warnings.filterwarnings(
            "ignore", message="Mean of empty slice", category=RuntimeWarning
        )
        texture = np.nanmean(all_samples, axis=2)
    return texture


def vol_to_surf(
    img,
    surf_mesh,
    radius=3.0,
    interpolation="linear",
    kind="auto",
    n_samples=None,
    mask_img=None,
    inner_mesh=None,
    depth=None,
) -> np.ndarray:
    """Extract surface data from a Nifti image.

    .. nilearn_versionadded:: 0.4.0

    Parameters
    ----------
    img : Niimg-like object, 3d or 4d.
        See :ref:`extracting_data`.

    surf_mesh : :obj:`str`, :obj:`pathlib.Path`, :obj:`numpy.ndarray`, or \
                :obj:`~nilearn.surface.InMemoryMesh`
        Either a file containing surface :term:`mesh` geometry
        (valid formats are .gii or Freesurfer specific files
        such as .orig, .pial, .sphere, .white, .inflated)
        or a :obj:`~nilearn.surface.InMemoryMesh` object with "coordinates"
        and "faces" attributes.

    radius : :obj:`float`, default=3.0
        The size (in mm) of the neighbourhood from which samples are drawn
        around each node. Ignored if `inner_mesh` is provided.

    interpolation : {'linear', 'nearest_most_frequent'}, \
                    default='linear'
        How the image intensity is measured at a sample point.

        - 'linear':
            Use a trilinear interpolation of neighboring voxels.

        - 'nearest_most_frequent':
            Use the most frequent value in the neighborhood (out of the
            `n_samples` samples) instead of the mean value. This is useful
            when the image is a
            :term:`deterministic atlas<Deterministic atlas>`.

            .. nilearn_versionadded:: 0.12.0

        For one image, the speed difference is small, 'linear' takes about x1.5
        more time. For many images, 'nearest' scales much better, up to x20
        faster.

    kind : {'auto', 'depth', 'line', 'ball'}, default='auto'
        The strategy used to sample image intensities around each vertex.

        - 'auto':
            Chooses 'depth' if `inner_mesh` is provided and 'line' otherwise.
        - 'depth':
            `inner_mesh` must be a :term:`mesh`
            whose nodes correspond to those in `surf_mesh`.
            For example, `inner_mesh` could be a white matter
            surface mesh and `surf_mesh` a pial surface :term:`mesh`.
            Samples are placed between each pair of corresponding nodes
            at the specified cortical depths
            (regularly spaced by default, see `depth` parameter).
        - 'line':
            Samples are placed along the normal to the mesh, at the positions
            specified by `depth`, or by default regularly spaced over the
            interval [- `radius`, + `radius`].
        - 'ball':
            Samples are regularly spaced inside a ball centered at the mesh
            vertex.

    n_samples : :obj:`int` or ``None``, default=None
        How many samples are drawn around each :term:`vertex` and averaged.
        If ``None``, use a reasonable default for the chosen sampling strategy
        (20 for 'ball' or 10 for 'line').
        For performance reasons, if using `kind` ="ball", choose `n_samples` in
        [10, 20, 40, 80, 160] (defaults to 20 if None is passed),
        because cached positions are available.

    mask_img : Niimg-like object or ``None``, default=None
        Samples falling out of this mask or out of the image are ignored.
        If ``None``, don't apply any mask.

    inner_mesh : :obj:`str` or :obj:`numpy.ndarray` or None, default=None
        Either a file containing a surface :term:`mesh` or a pair of ndarrays
        (coordinates, triangles). If provided this is an inner surface that is
        nested inside the one represented by `surf_mesh` -- e.g. `surf_mesh` is
        a pial surface and `inner_mesh` a white matter surface. In this case
        nodes in both :term:`meshes<mesh>` must correspond:
        node i in `surf_mesh` is just across the gray matter thickness
        from node i in `inner_mesh`.
        Image values for index i are then sampled along the line
        joining these two points (if `kind` is 'auto' or 'depth').

    depth : sequence of :obj:`float` or ``None``, default=None
        The cortical depth of samples. If provided, n_samples is ignored.
        When `inner_mesh` is provided, each element of `depth` is a fraction of
        the distance from `mesh` to `inner_mesh`: 0 is exactly on the outer
        surface, .5 is halfway, 1. is exactly on the inner surface. `depth`
        entries can be negative or greater than 1.
        When `inner_mesh` is not provided and `kind` is "line", each element of
        `depth` is a fraction of `radius` along the inwards normal at each mesh
        node. For example if `radius==1` and `depth==[-.5, 0.]`, for each node
        values will be sampled .5 mm outside of the surface and exactly at the
        node position.
        This parameter is not supported for the "ball" strategy so passing
        `depth` when `kind=="ball"` results in a `ValueError`.

    Returns
    -------
    texture : :obj:`numpy.ndarray`, 1d or 2d.
        If 3D image is provided, a 1d vector is returned, containing one value
        for each :term:`mesh` node.
        If 4D image is provided, a 2d array is returned, where each row
        corresponds to a :term:`mesh` node.

    Notes
    -----
    This function computes a value for each vertex of the :term:`mesh`.
    In order to do so,
    it selects a few points in the volume surrounding that vertex,
    interpolates the image intensities at these sampling positions,
    and averages the results.

    Three strategies are available to select these positions.

    - with 'depth', data is sampled at various cortical depths between
        corresponding nodes of `surface_mesh` and `inner_mesh` (which can be,
        for example, a pial surface and a white matter surface). This is the
        recommended strategy when both the pial and white matter surfaces are
        available, which is the case for the fsaverage :term:`meshes<mesh>`.
    - 'ball' uses points regularly spaced in a ball centered
        at the :term:`mesh` vertex.
        The radius of the ball is controlled by the parameter `radius`.
    - 'line' starts by drawing the normal to the :term:`mesh`
        passing through this vertex.
        It then selects a segment of this normal,
        centered at the vertex, of length 2 * `radius`.
        Image intensities are measured at points regularly spaced
        on this normal segment, or at positions determined by `depth`.
    - ('auto' chooses 'depth' if `inner_mesh` is provided and 'line'
        otherwise)

    You can control how many samples are drawn by setting `n_samples`, or their
    position by setting `depth`.

    Once the sampling positions are chosen, those that fall outside of the 3d
    image (or outside of the mask if you provided one) are discarded. If all
    sample positions are discarded (which can happen, for example, if the
    vertex itself is outside of the support of the image), the projection at
    this vertex will be ``numpy.nan``.

    The 3d image then needs to be interpolated at each of the remaining points.
    Two options are available: 'nearest' selects the value of the nearest
    voxel, and 'linear' performs trilinear interpolation of neighboring
    voxels. 'linear' may give better results - for example, the projected
    values are more stable when resampling the 3d image or applying affine
    transformations to it. For one image, the speed difference is small,
    'linear' takes about x1.5 more time. For many images, 'nearest' scales much
    better, up to x20 faster.

    Once the 3d image has been interpolated at each sample point, the
    interpolated values are averaged to produce the value associated to this
    particular :term:`mesh` vertex.

    .. important::

        When using the 'nearest_most_frequent' interpolation, each vertex will
        be assigned the most frequent value in the neighborhood (out of the
        `n_samples` samples) instead of the mean value. This option works
        better if `img` is a :term:`deterministic atlas<Deterministic atlas>`.

    Examples
    --------
    When both the pial and white matter surface are available, the recommended
    approach is to provide the `inner_mesh` to rely on the 'depth' sampling
    strategy::

     >>> from nilearn import datasets, surface
     >>> fsaverage = datasets.fetch_surf_fsaverage("fsaverage5")
     >>> img = datasets.load_mni152_template(2)
     >>> surf_data = surface.vol_to_surf(
     ...     img,
     ...     surf_mesh=fsaverage["pial_left"],
     ...     inner_mesh=fsaverage["white_left"],
     ... )
    """
    # avoid circular import
    from nilearn.image import check_niimg, load_img
    from nilearn.image.image import get_data as get_vol_data
    from nilearn.image.resampling import resample_to_img

    sampling_schemes = {
        "linear": _interpolation_sampling,
        "nearest_most_frequent": _nearest_most_frequent,
    }
    check_parameter_in_allowed(
        interpolation, tuple(sampling_schemes.keys()), "interpolation"
    )

    img = load_img(img)

    if mask_img is not None:
        mask_img = check_niimg(mask_img)
        mask = get_vol_data(
            resample_to_img(mask_img, img, interpolation="nearest", copy=False)
        )
    else:
        mask = None

    original_dimension = len(img.shape)

    img = check_niimg(img, atleast_4d=True)

    frames = np.rollaxis(get_vol_data(img), -1)

    mesh = load_surf_mesh(surf_mesh)

    if inner_mesh is not None:
        inner_mesh = load_surf_mesh(inner_mesh)

    sampling = sampling_schemes[interpolation]

    texture = sampling(
        frames,
        mesh,
        img.affine,
        radius=radius,
        kind=kind,
        n_points=n_samples,
        mask=mask,
        inner_mesh=inner_mesh,
        depth=depth,
    )

    if original_dimension == 3:
        texture = texture[0]
    return texture.T


def _load_surf_files_gifti_gzip(surf_file):
    """Load surface data Gifti files which are gzipped.

    This function is used by load_surf_mesh and load_surf_data for
    extracting gzipped files.
    """
    with gzip.open(surf_file) as f:
        as_bytes = f.read()
    parser = gifti.GiftiImage.parser()
    parser.parse(as_bytes)
    return parser.img


def _gifti_img_to_data(gifti_img):
    """Load surface image e.g. sulcal depth or statistical map \
        in nibabel.gifti.GiftiImage to data.

    Used by load_surf_data function in common to surface sulcal data
    acceptable to .gii or .gii.gz
    """
    if not gifti_img.darrays:
        raise ValueError("Gifti must contain at least one data array")

    if len(gifti_img.darrays) == 1:
        return np.asarray([gifti_img.darrays[0].data]).T.squeeze()

    try:
        return np.asarray([arr.data for arr in gifti_img.darrays]).T.squeeze()
    except ValueError:
        # Ragged arrays (darrays with different shapes): fall back to object.
        return np.asarray(
            [arr.data for arr in gifti_img.darrays], dtype=object
        ).T.squeeze()


FREESURFER_MESH_EXTENSIONS = ("orig", "pial", "sphere", "white", "inflated")

FREESURFER_DATA_EXTENSIONS = (
    "area",
    "curv",
    "sulc",
    "thickness",
    "label",
    "annot",
)

DATA_EXTENSIONS = ("gii", "gii.gz", "mgz", "nii", "nii.gz")


def _stringify(word_list):
    sep = "', '."
    return f"'.{sep.join(word_list)[:-3]}'"


# function to figure out datatype and load data
def load_surf_data(surf_data) -> np.ndarray:
    """Load data to be represented on a surface mesh.

    Parameters
    ----------
    surf_data : :obj:`str`, :obj:`pathlib.Path`, or :obj:`numpy.ndarray`
        Either a file containing surface data (valid format are .gii,
        .gii.gz, .mgz, .nii, .nii.gz, or Freesurfer specific files such as
        .thickness, .curv, .sulc, .annot, .label), lists of 1D data files are
        returned as 2D arrays, or a Numpy array containing surface data.

    Returns
    -------
    data : :obj:`numpy.ndarray`
        An array containing surface data.
    """
    # avoid circular import
    from nilearn.image.image import get_data as get_vol_data

    # if the input is a filename, load it
    surf_data = stringify_path(surf_data)

    if not isinstance(surf_data, (str, np.ndarray)):
        raise ValueError(
            "The input type is not recognized. "
            "Valid inputs are a Numpy array or one of the "
            "following file formats: "
            f"{_stringify(DATA_EXTENSIONS)}, "
            "Freesurfer specific files such as "
            f"{_stringify(FREESURFER_DATA_EXTENSIONS)}."
        )

    if isinstance(surf_data, str):
        # resolve globbing
        file_list = resolve_globbing(surf_data)
        # resolve_globbing handles empty lists

        data = np.empty(1)
        data_part = np.empty(1)
        for i, surf_data in enumerate(file_list):
            surf_data = str(surf_data)

            check_extensions(
                surf_data, DATA_EXTENSIONS, FREESURFER_DATA_EXTENSIONS
            )

            if surf_data.endswith(("nii", "nii.gz", "mgz")):
                loaded_img = load(surf_data)
                if not isinstance(loaded_img, SpatialImage):
                    raise TypeError(
                        "Data given cannot be loaded because it is"
                        " not compatible with nibabel format:\n"
                        f"{surf_data!r}"
                    )
                data_part = np.squeeze(get_vol_data(loaded_img))
            elif surf_data.endswith(("area", "curv", "sulc", "thickness")):
                data_part = fs.io.read_morph_data(surf_data)
            elif surf_data.endswith("annot"):
                data_part = fs.io.read_annot(surf_data)[0]
            elif surf_data.endswith("label"):
                data_part = fs.io.read_label(surf_data)
            elif surf_data.endswith("gii"):
                data_part = _gifti_img_to_data(load(surf_data))
            elif surf_data.endswith("gii.gz"):
                gii = _load_surf_files_gifti_gzip(surf_data)
                data_part = _gifti_img_to_data(gii)

            if len(data_part.shape) == 1:
                data_part = data_part[:, np.newaxis]
            if i == 0:
                data = data_part
            else:
                try:
                    data = np.concatenate((data, data_part), axis=1)
                except ValueError as e:
                    raise ValueError(
                        "When more than one file is input, "
                        "all files must contain data "
                        "with the same shape in axis=0."
                    ) from e

    # if the input is a numpy array
    elif isinstance(surf_data, np.ndarray):
        data = surf_data

    return np.squeeze(data)


def _load_cifti_img(cifti_img) -> Cifti2Image:
    """Load a CIFTI-2 image from a file or return it as is.

    Parameters
    ----------
    cifti_img : :obj:`str`, :obj:`pathlib.Path`, or \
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


# CIFTI brain structures that hold data sampled on a cortical surface,
# mapped to the corresponding hemisphere key of a SurfaceImage.
_CIFTI_CORTEX_STRUCTURES = {
    "CIFTI_STRUCTURE_CORTEX_LEFT": "left",
    "CIFTI_STRUCTURE_CORTEX_RIGHT": "right",
}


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


def check_extensions(
    surf_data, data_extensions, freesurfer_data_extensions
) -> None:
    """Check the extension of the input file.

    Should either be one one of the supported data formats
    or one of freesurfer data formats.

    Raises
    ------
    ValueError
        When the input is a string or a path with an extension
        that does not match one of the supported ones.
    """
    if isinstance(surf_data, Path):
        surf_data = str(surf_data)
    if isinstance(surf_data, str) and (
        not any(
            surf_data.endswith(x)
            for x in data_extensions + freesurfer_data_extensions
        )
    ):
        raise ValueError(
            "The input type is not recognized. "
            f"{surf_data!r} was given "
            "while valid inputs are a Numpy array "
            "or one of the following file formats: "
            f"{_stringify(data_extensions)}, "
            "Freesurfer specific files such as "
            f"{_stringify(freesurfer_data_extensions)}."
        )


def _gifti_img_to_mesh(gifti_img):
    """Load surface image in nibabel.gifti.GiftiImage to data.

    Used by load_surf_mesh function in common to surface mesh
    acceptable to .gii or .gii.gz
    """
    error_message = (
        "The surf_mesh input is not recognized. "
        "Valid Freesurfer surface mesh inputs are: "
        f"{_stringify(FREESURFER_MESH_EXTENSIONS)}."
        "You provided input which have "
        "no {0} or of empty value={1}"
    )
    try:
        coords = gifti_img.get_arrays_from_intent(
            nifti1.intent_codes["NIFTI_INTENT_POINTSET"]
        )[0].data
    except IndexError as e:
        raise ValueError(
            error_message.format(
                "NIFTI_INTENT_POINTSET",
                gifti_img.get_arrays_from_intent(
                    nifti1.intent_codes["NIFTI_INTENT_POINTSET"]
                ),
            )
        ) from e
    try:
        faces = gifti_img.get_arrays_from_intent(
            nifti1.intent_codes["NIFTI_INTENT_TRIANGLE"]
        )[0].data
    except IndexError as e:
        raise ValueError(
            error_message.format(
                "NIFTI_INTENT_TRIANGLE",
                gifti_img.get_arrays_from_intent(
                    nifti1.intent_codes["NIFTI_INTENT_TRIANGLE"]
                ),
            )
        ) from e
    return coords, faces


def combine_hemispheres_meshes(mesh: PolyMesh) -> InMemoryMesh:
    """Combine the left and right hemisphere meshes such that both are
    represented in the same mesh.

    Parameters
    ----------
    mesh : :obj:`~nilearn.surface.PolyMesh`
        The mesh object containing the left and right hemisphere meshes.

    Returns
    -------
    combined_mesh : :obj:`~nilearn.surface.InMemoryMesh`
        The combined mesh object containing both left and right hemisphere
        meshes.
    """
    # calculate how much the right hemisphere should be offset
    left_max_x = mesh.parts["left"].coordinates[:, 0].max()
    right_min_x = mesh.parts["right"].coordinates[:, 0].min()
    offset = (
        left_max_x - right_min_x + 1
    )  # add a small buffer to avoid touching

    combined_coords = np.concatenate(
        (
            mesh.parts["left"].coordinates,
            mesh.parts["right"].coordinates + np.asarray([offset, 0, 0]),
        )
    )
    combined_faces = np.concatenate(
        (
            mesh.parts["left"].faces,
            mesh.parts["right"].faces
            + mesh.parts["left"].coordinates.shape[0],
        )
    )
    return InMemoryMesh(combined_coords, combined_faces)


def check_mesh_is_fsaverage(mesh):
    """Check that :term:`mesh` data is either a :obj:`str`, or a :obj:`dict`
    with sufficient entries. Basically ensures that the mesh data is
    Freesurfer-like fsaverage data.
    """
    check_is_of_allowed_type(mesh, (str, Mapping), "mesh")
    if isinstance(mesh, str):
        # avoid circular imports
        from nilearn.datasets import fetch_surf_fsaverage

        return fetch_surf_fsaverage(mesh)

    missing = {
        "pial_left",
        "pial_right",
        "sulc_left",
        "sulc_right",
        "infl_left",
        "infl_right",
    }.difference(mesh.keys())
    if missing:
        raise ValueError(
            f"{missing} {'are' if len(missing) > 1 else 'is'} "
            "missing from the provided mesh dictionary"
        )
    return mesh


def check_mesh_and_data(mesh, data):
    """Load surface :term:`mesh` and data, \
       check that they have compatible shapes.

    Parameters
    ----------
    mesh : :obj:`str` or :obj:`numpy.ndarray` or \
           :obj:`~nilearn.surface.InMemoryMesh`
        Either a file containing surface :term:`mesh` geometry (valid formats
        are .gii .gii.gz or Freesurfer specific files such as .orig, .pial,
        .sphere, .white, .inflated) or two Numpy arrays organized in a list,
        tuple or a namedtuple with the fields "coordinates" and "faces", or a
        :obj:`~nilearn.surface.InMemoryMesh` object with "coordinates" and
        "faces" attributes.
    data : :obj:`str` or :obj:`numpy.ndarray`
        Either a file containing surface data (valid format are .gii,
        .gii.gz, .mgz, .nii, .nii.gz, or Freesurfer specific files such as
        .thickness, .area, .curv, .sulc, .annot, .label),
        lists of 1D data files are returned as 2D arrays,
        or a Numpy array containing surface data.

    Returns
    -------
    mesh : :obj:`~nilearn.surface.InMemoryMesh`
        Checked :term:`mesh`.
    data : :obj:`numpy.ndarray`
        Checked data.
    """
    mesh = load_surf_mesh(mesh)

    _validate_mesh(mesh)

    data = load_surf_data(data)
    # Check that mesh coordinates has a number of nodes
    # equal to the size of the data.
    if len(data) != len(mesh.coordinates):
        raise ValueError(
            "Mismatch between number of nodes "
            f"in mesh ({len(mesh.coordinates)}) and "
            f"size of surface data ({len(data)})"
        )

    return mesh, data


def _validate_mesh(mesh) -> None:
    """Check mesh coordinates and faces.

    Mesh coordinates and faces must be numpy arrays.

    Coordinates must be finite values.

    Check that the indices of faces are consistent
    with the mesh coordinates.
    That is, we shouldn't have an index
    - larger or equal to the length of the coordinates array
    - negative
    """
    has_not_finite, _ = has_non_finite(mesh.coordinates)
    if has_not_finite:
        raise ValueError(
            "Mesh coordinates must be finite. "
            "Current coordinates contains NaN or Inf values."
        )

    msg = (
        "Mismatch between the indices of faces and the number of nodes.\n"
        "Indices into the points and must be in the "
        f"range 0 <= i < {len(mesh.coordinates)} but found value "
    )
    if mesh.faces.max() >= len(mesh.coordinates):
        raise ValueError(f"{msg}{mesh.faces.max()}")
    if mesh.faces.min() < 0:
        raise ValueError(f"{msg}{mesh.faces.min()}")


# function to figure out datatype and load data
def load_surf_mesh(surf_mesh) -> InMemoryMesh:
    """Load a surface :term:`mesh` geometry.

    Parameters
    ----------
    surf_mesh : :obj:`str`, :obj:`pathlib.Path`, or \
        :obj:`numpy.ndarray` or :obj:`~nilearn.surface.InMemoryMesh`
        Either a file containing surface :term:`mesh` geometry
        (valid formats are .gii .gii.gz or Freesurfer specific files
        such as .orig, .pial, .sphere, .white, .inflated)
        or two Numpy arrays organized in a list,
        tuple or a namedtuple with the fields "coordinates" and "faces",
        or an :obj:`~nilearn.surface.InMemoryMesh` object with "coordinates"
        and "faces" attributes.

    Returns
    -------
    mesh : :obj:`~nilearn.surface.InMemoryMesh`
        With the attributes "coordinates" and "faces", each containing a
        :obj:`numpy.ndarray`.
    """
    # if input is a filename, try to load it
    surf_mesh = stringify_path(surf_mesh)
    if isinstance(surf_mesh, str):
        # resolve globbing
        file_list = resolve_globbing(surf_mesh)
        if len(file_list) > 1:
            # empty list is handled inside resolve_globbing function
            raise ValueError(
                f"More than one file matching path: {surf_mesh}\n"
                "load_surf_mesh can only load one file at a time."
            )
        surf_mesh = str(file_list[0])

        if any(surf_mesh.endswith(x) for x in FREESURFER_MESH_EXTENSIONS):
            coords, faces, header = fs.io.read_geometry(
                surf_mesh, read_metadata=True
            )
            # See https://github.com/nilearn/nilearn/pull/3235
            if "cras" in header:
                coords += header["cras"]
            mesh = InMemoryMesh(coordinates=coords, faces=faces)
        elif surf_mesh.endswith("gii"):
            coords, faces = _gifti_img_to_mesh(load(surf_mesh))
            mesh = InMemoryMesh(coordinates=coords, faces=faces)
        elif surf_mesh.endswith("gii.gz"):
            gifti_img = _load_surf_files_gifti_gzip(surf_mesh)
            coords, faces = _gifti_img_to_mesh(gifti_img)
            mesh = InMemoryMesh(coordinates=coords, faces=faces)
        else:
            raise ValueError(
                "The input type is not recognized. "
                f"{surf_mesh!r} was given "
                "while valid inputs are one of the following "
                "file formats: .gii, .gii.gz, "
                "Freesurfer specific files such as "
                f"{_stringify(FREESURFER_MESH_EXTENSIONS)}, "
                "two Numpy arrays organized in a list, tuple "
                "or a namedtuple with the "
                'fields "coordinates" and "faces".'
            )
    elif isinstance(surf_mesh, (list, tuple)):
        try:
            coords, faces = surf_mesh
            mesh = InMemoryMesh(coordinates=coords, faces=faces)
        except Exception as e:
            raise ValueError(
                "\nIf a list or tuple is given as input, "
                "it must have two elements,\n"
                "the first is a Numpy array containing the x-y-z coordinates "
                "of the mesh vertices,\n"
                "the second is a Numpy array "
                "containing the indices (into coords) of the mesh faces.\n"
                f"The input was a {surf_mesh.__class__.__name__} with "
                f"{len(surf_mesh)} elements: {[type(x) for x in surf_mesh]}."
            ) from e
    elif hasattr(surf_mesh, "faces") and hasattr(surf_mesh, "coordinates"):
        coords, faces = surf_mesh.coordinates, surf_mesh.faces
        mesh = InMemoryMesh(coordinates=coords, faces=faces)

    else:
        raise ValueError(
            "The input type is not recognized. "
            "Valid inputs are one of the following file "
            "formats: .gii, .gii.gz, "
            "Freesurfer specific files such as "
            f"{_stringify(FREESURFER_MESH_EXTENSIONS)} "
            "or two Numpy arrays organized in a list, tuple or "
            'a namedtuple with the fields "coordinates" and "faces"'
        )

    return mesh


@overload
def at_least_2d(input: SurfaceImage) -> SurfaceImage: ...


@overload
def at_least_2d(input: PolyData) -> PolyData: ...


def at_least_2d(input: SurfaceImage | PolyData) -> SurfaceImage | PolyData:
    """Force surface image or polydata to be 2d.

    The input is not modified: a new object is returned if needed.
    """
    if len(input.shape) == 2:
        return input

    if isinstance(input, SurfaceImage):
        return SurfaceImage(mesh=input.mesh, data=at_least_2d(input.data))

    if len(input.shape) == 1:
        return PolyData(
            **{k: v.reshape((v.shape[0], 1)) for k, v in input.parts.items()}
        )

    return input


def _check_data_and_mesh_compat(mesh, data) -> None:
    """Check that mesh and data have the same keys and that shapes match.

    mesh : :obj:`nilearn.surface.PolyMesh`

    data : :obj:`nilearn.surface.PolyData`
    """
    data_keys, mesh_keys = set(data.parts.keys()), set(mesh.parts.keys())
    if data_keys != mesh_keys:
        diff = data_keys.symmetric_difference(mesh_keys)
        raise ValueError(
            f"Data and mesh do not have the same keys. Offending keys: {diff}"
        )
    for key in mesh_keys:
        if data.parts[key].shape[0] != mesh.parts[key].n_vertices:
            raise ValueError(
                f"Data shape does not match number of vertices for '{key}':\n"
                f"- data shape: {data.parts[key].shape}\n"
                f"- n vertices: {mesh.parts[key].n_vertices}"
            )


def mesh_to_gifti(coordinates, faces, gifti_file=None) -> gifti.GiftiImage:
    """Write surface mesh to gifti file on disk.

    Parameters
    ----------
    coordinates : :obj:`numpy.ndarray`
        a Numpy array containing the x-y-z coordinates of the mesh vertices

    faces : :obj:`numpy.ndarray`
        a Numpy array containing the indices (into coords) of the mesh faces.

    gifti_file : :obj:`str` or :obj:`pathlib.Path` or None, default=None
        name for the output gifti file.
    """
    gifti_img = gifti.GiftiImage()
    coords_array = gifti.GiftiDataArray(
        coordinates, intent="NIFTI_INTENT_POINTSET", datatype="float32"
    )
    faces_array = gifti.GiftiDataArray(
        faces, intent="NIFTI_INTENT_TRIANGLE", datatype="int32"
    )
    gifti_img.add_gifti_data_array(coords_array)
    gifti_img.add_gifti_data_array(faces_array)

    if gifti_file is not None:
        gifti_img.to_filename(Path(gifti_file))

    return gifti_img


def data_to_gifti(data, gifti_file=None) -> gifti.GiftiImage:
    """Save data from Polydata to a gifti file.

    Parameters
    ----------
    data : :obj:`numpy.ndarray`
        The data will be cast to np.uint8, np.int32) or np.float32
        as only the following are 'supported' for now:
        - NIFTI_TYPE_UINT8
        - NIFTI_TYPE_INT32
        - NIFTI_TYPE_FLOAT32
        See https://github.com/nipy/nibabel/blob/master/nibabel/gifti/gifti.py

    gifti_file : :obj:`str` or :obj:`pathlib.Path` or None, default=None
        name for the output gifti file.
    """
    if data.dtype in [np.uint16, np.uint32, np.uint64, bool]:
        data = data.astype(np.uint8)
    elif data.dtype in [np.int8, np.int16, np.int64]:
        data = data.astype(np.int32)
    elif data.dtype == np.float64:
        data = data.astype(np.float32)

    if data.dtype == np.uint8:
        datatype = "NIFTI_TYPE_UINT8"
    elif data.dtype == np.int32:
        datatype = "NIFTI_TYPE_INT32"
    elif data.dtype == np.float32:
        datatype = "NIFTI_TYPE_FLOAT32"
    else:
        datatype = None
    darray = gifti.GiftiDataArray(data=data, datatype=datatype)

    gii = gifti.GiftiImage(darrays=[darray])

    if gifti_file is not None:
        gii.to_filename(Path(gifti_file))

    return gii


def _sanitize_filename(filename):
    """Check filenames to write gifti.

    - add suffix .gii if missing
    - make sure that there is only one hemi entity in the filename

    Parameters
    ----------
    filename : :obj:`str` or :obj:`pathlib.Path`
        filename to check

    Returns
    -------
    :obj:`pathlib.Path`
    """
    filename = Path(filename)

    if not filename.suffix:
        filename = filename.with_suffix(".gii")
    if filename.suffix != ".gii":
        raise ValueError(
            "SurfaceMesh / Data should be saved as gifti files "
            "with the extension '.gii'.\n"
            f"Got '{filename.suffix}'."
        )

    if "hemi-L" in filename.stem and "hemi-R" in filename.stem:
        raise ValueError(
            "'filename' cannot contain both "
            "'hemi-L' and 'hemi-R'.\n"
            f"Got: {filename}"
        )
    return filename


def check_surf_img(img: SurfaceImage | Iterable[SurfaceImage]) -> None:
    """Validate SurfaceImage.

    Equivalent to check_niimg for volumes.
    """
    if isinstance(img, SurfaceImage):
        if get_data(img).size == 0:
            raise ValueError("The image is empty.")
        return None

    if hasattr(img, "__iter__"):
        for x in img:
            check_surf_img(x)


def get_data(img, ensure_finite: bool = False) -> np.ndarray:
    """Concatenate the data of a SurfaceImage across hemispheres and return
    as a numpy array.

    Parameters
    ----------
    img : :obj:`~surface.SurfaceImage` or :obj:`~surface.PolyData`
        SurfaceImage whose data to concatenate and extract.

    ensure_finite : :obj:`bool`, default=False
        If True, non-finite values such as (NaNs and infs) found in the
        image will be replaced by zeros.

    Returns
    -------
    :obj:`~numpy.ndarray`
        Concatenated data across hemispheres.
    """
    if isinstance(img, SurfaceImage):
        poly_data = img.data
    elif isinstance(img, PolyData):
        poly_data = img
    else:
        raise TypeError(
            f"Expected PolyData or SurfaceImage. Got {img.__class__.__name__}."
        )

    concatenated_data = np.concatenate(list(poly_data.parts.values()), axis=0)

    if ensure_finite:
        return ensure_finite_data(concatenated_data)
    return concatenated_data


def compute_adjacency_matrix(
    mesh: InMemoryMesh, values="ones", dtype=None
) -> csr_array:
    """Compute the adjacency matrix for a surface.

    The adjacency matrix is a matrix
    with one row and one column for each vertex
    such that the value of a cell `(u,v)` in the matrix is 1
    if nodes `u` and `v` are adjacent and 0 otherwise.

    Parameters
    ----------
    mesh : InMemoryMesh

    values : {'invlen', 'ones'}, default="ones"
        If `values` is `'ones'` (the default), then the returned matrix
        contains uniform values in the cells representing edges.
        If the value is `'invlen'`, then the the inverse of the distances
        are returned.

    dtype : numpy dtype-like or None, default=None
        The dtype that should be used for the returned sparse matrix.

    Returns
    -------
    matrix : scipy.sparse.csr_array
        A sparse matrix representing the edge relationships in `surface`.
    """
    n = mesh.coordinates.shape[0]

    # Extract all 3 undirected edges per face:
    #   (i, j), (i, k), (j, k).
    edges = np.vstack(
        [
            mesh.faces[:, [0, 1]],
            mesh.faces[:, [0, 2]],
            mesh.faces[:, [1, 2]],
        ]
    )
    edges = edges.astype(np.int64)

    # To uniquely represent an undirected edge (u, v),
    # ensure that u < v.
    # We do this by splitting edges into
    # "bigcol" (first index > second index)
    # and "lilcol" (otherwise),
    # and encoding each pair into a single integer u + v * n.
    # Then we keep unique pairs.
    bigcol = edges[:, 0] > edges[:, 1]
    lilcol = ~bigcol
    edges = np.concatenate(
        [
            edges[bigcol, 0] + edges[bigcol, 1] * n,
            edges[lilcol, 1] + edges[lilcol, 0] * n,
        ]
    )
    edges = np.unique(edges)

    # Decode back to pairs of vertices (u, v).
    (u, v) = (edges // n, edges % n)

    # Calculate distances between pairs.
    # We use this as a weighting to make sure that
    # smoothing takes into account the distance between each vertex neighbor
    if values == "invlen":
        coords = mesh.coordinates
        edge_lens = np.sqrt(np.sum((coords[u, :] - coords[v, :]) ** 2, axis=1))
        if dtype is None:
            dtype = edge_lens.dtype
        else:
            edge_lens = edge_lens.astype(dtype)
        edge_lens = 1 / edge_lens
    elif dtype is None:
        edge_lens = np.ones_like(edges)
    else:
        edge_lens = np.ones(edges.shape, dtype=dtype)

    # Build a symmetric adjacency matrix.
    # For each undirected edge (u, v), we add entries (u, v) and (v, u).
    # And return as a sparse CSR matrix of shape (n_vertices, n_vertices).
    ee = np.concatenate([edge_lens, edge_lens])
    uv = np.concatenate([u, v])
    vu = np.concatenate([v, u])
    return csr_array((ee, (uv, vu)), shape=(n, n))


def find_surface_clusters(
    mesh, mask, offset: int = 1
) -> tuple[pd.DataFrame, np.ndarray]:
    """Find clusters of truthy vertices on a surface mesh.

    Parameters
    ----------
    mesh : InMemoryMesh
        Surface mesh providing coordinates and faces.

    mask : (n_vertices,) array_like of bool
        Boolean mask, True where vertex is part of a cluster.

    offset : int, default=1
        Base value to use to index the different clusters.

    Returns
    -------
    clusters : pandas.DataFrame
        A look up table
        that should be BIDS friendly
        (resemble the look up table used for discrete segmentation).

        One row per cluster with:
          - 'name': cluster name
          - 'index': cluster ID (1..n_clusters)
          - 'size': number of vertices in the cluster

    labels : np.ndarray of shape (n_vertices,)
        Integer labels per vertex.
        0 means background (mask is False).
        Positive integers index the cluster ID (1..n_clusters).
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.shape[0] != mesh.n_vertices:
        raise ValueError(
            f"Mask length {mask.shape[0]} does not match "
            f"mesh.n_vertices {mesh.n_vertices}"
        )

    adj = compute_adjacency_matrix(mesh)
    sub_adj = adj[mask][:, mask]

    _, labels_sub = connected_components(sub_adj, directed=False)

    # full label array (0 = background)
    labels = np.zeros(mesh.n_vertices, dtype=int)
    labels[mask] = labels_sub + offset

    unique, counts = np.unique(labels[labels > 0], return_counts=True)
    clusters = pd.DataFrame(
        {"name": [str(x) for x in unique], "index": unique, "size": counts}
    )

    return clusters, labels
