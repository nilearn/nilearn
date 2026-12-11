# Tests for functions in surf_plotting.py

import warnings
from pathlib import Path

import numpy as np
import pytest
from nibabel import Nifti1Image, freesurfer, gifti, load, nifti1
from nibabel.cifti2 import (
    BrainModelAxis,
    Cifti2Image,
    LabelAxis,
    ScalarAxis,
    SeriesAxis,
)
from numpy.testing import assert_array_almost_equal, assert_array_equal
from scipy.spatial import Delaunay
from scipy.stats import pearsonr
from sklearn.exceptions import EfficiencyWarning

from nilearn import datasets, image
from nilearn._utils import data_gen
from nilearn.conftest import _img_3d_rand, _img_4d_rand_eye, _surf_img_1d
from nilearn.image import resampling
from nilearn.surface.surface import (
    FileMesh,
    InMemoryMesh,
    PolyData,
    PolyMesh,
    SurfaceImage,
    _choose_kind,
    _gifti_img_to_data,
    _gifti_img_to_mesh,
    _interpolation_sampling,
    _load_surf_files_gifti_gzip,
    _load_uniform_ball_cloud,
    _masked_indices,
    _nearest_voxel_sampling,
    _projection_matrix,
    _sample_locations,
    _sample_locations_between_surfaces,
    _uniform_ball_cloud,
    _vertex_outer_normals,
    at_least_2d,
    check_mesh_and_data,
    check_mesh_is_fsaverage,
    check_surf_img,
    compute_adjacency_matrix,
    data_to_gifti,
    find_surface_clusters,
    get_data,
    load_surf_data,
    load_surf_mesh,
    mesh_to_gifti,
    vol_to_surf,
)

datadir = Path(__file__).resolve().parent / "data"


def flat_mesh(x_s: int, y_s: int, z=0) -> InMemoryMesh:
    """Create a flat horizontal mesh."""
    x, y = np.mgrid[:x_s, :y_s]
    x, y = x.ravel(), y.ravel()
    z = np.ones(len(x)) * z
    vertices = np.asarray([x, y, z]).T
    triangulation = Delaunay(vertices[:, :2]).simplices
    return InMemoryMesh(coordinates=vertices, faces=triangulation)


def z_const_img(x_s, y_s, z_s):
    """Create an image that is constant in z direction."""
    hslice = np.arange(x_s * y_s).reshape((x_s, y_s))
    return np.ones((x_s, y_s, z_s)) * hslice[:, :, np.newaxis]


def test_check_mesh():
    mesh = check_mesh_is_fsaverage("fsaverage5")
    assert mesh is check_mesh_is_fsaverage(mesh)
    with pytest.raises(ValueError):
        check_mesh_is_fsaverage("fsaverage2")
    mesh.pop("pial_left")
    with pytest.raises(ValueError):
        check_mesh_is_fsaverage(mesh)
    with pytest.raises(TypeError):
        check_mesh_is_fsaverage(load_surf_mesh(mesh["pial_right"]))


def test_check_mesh_and_data(rng, in_memory_mesh):
    data = in_memory_mesh.coordinates[:, 0]

    m, d = check_mesh_and_data(in_memory_mesh, data)
    assert (m[0] == in_memory_mesh.coordinates).all()
    assert (m[1] == in_memory_mesh.faces).all()
    assert (d == data).all()

    # Generate faces such that max index is larger than
    # the length of coordinates array.
    wrong_faces = rng.integers(in_memory_mesh.n_vertices + 1, size=(30, 3))

    # Check that check_mesh_and_data raises an error
    # with the resulting wrong mesh
    with pytest.raises(
        ValueError,
        match=r"Mismatch between .* indices of faces .* number of nodes.",
    ):
        InMemoryMesh(in_memory_mesh.coordinates, wrong_faces)

    # Alter the data and check that an error is raised
    data = in_memory_mesh.coordinates[::2, 0]
    with pytest.raises(
        ValueError, match="Mismatch between number of nodes in mesh"
    ):
        check_mesh_and_data(in_memory_mesh, data)


def test_load_surf_data_numpy_gt_1pt23():
    """Test loading fsaverage surface.

    Threw an error with numpy >=1.24.x
    but only a deprecaton warning with numpy <1.24.x.

    Regression test for
    https://github.com/nilearn/nilearn/issues/3638
    """
    fsaverage = datasets.fetch_surf_fsaverage()
    load_surf_data(fsaverage["pial_left"])


def test_gifti_img_to_data_preserves_numeric_dtype():
    """Multi-darray GIFTI with uniform dtype must not return object array.

    Regression test for
    https://github.com/nilearn/nilearn/issues/5525#issuecomment-4646130161

    _gifti_img_to_data previously forced dtype=object for
    any multi-darray GIFTI, causing downstream failures (e.g. np.isfinite)
    when the dtype was preserved through the masker pipeline.
    """
    n_vertices = 20
    n_timepoints = 5
    darrays = [
        gifti.GiftiDataArray(
            data=np.ones(n_vertices, dtype=np.float32),
            datatype="NIFTI_TYPE_FLOAT32",
        )
        for _ in range(n_timepoints)
    ]
    gii = gifti.GiftiImage(darrays=darrays)

    data = _gifti_img_to_data(gii)

    assert data.dtype != object, (
        "Expected a numeric dtype, got object. "
        "Downstream np.isfinite calls will fail on object arrays."
    )
    assert data.dtype == np.float32
    assert data.shape == (n_vertices, n_timepoints)


def test_polydata_casts_object_dtype_with_warning():
    """PolyData must warn and cast to float32 when given object-dtype data.

    Regression test for
    https://github.com/nilearn/nilearn/issues/5525#issuecomment-4646130161

    Object dtype propagated silently through the masker
    pipeline (fit_transform to inverse_transform) and caused np.isfinite to
    fail inside threshold_img.
    """
    data = np.ones((10, 3), dtype=object)

    with pytest.warns(UserWarning, match="Object dtype is not supported"):
        pd = PolyData(left=data)
    assert pd.parts["left"].dtype == np.float32

    with pytest.warns(UserWarning, match="Object dtype is not supported"):
        pd = PolyData(left=np.ones((10, 3), dtype=np.float32), dtype=object)
    assert pd.parts["left"].dtype == np.float32


def test_surface_image_casts_object_dtype_with_warning(surf_mesh):
    """SurfaceImage warns and casts to float32 when data has object dtype."""
    data = {
        hemi: np.ones((part.n_vertices, 3), dtype=object)
        for hemi, part in surf_mesh.parts.items()
    }

    with pytest.warns(UserWarning, match="Object dtype is not supported"):
        img = SurfaceImage(mesh=surf_mesh, data=data)
    for part in img.data.parts.values():
        assert part.dtype == np.float32


@pytest.mark.parametrize("dtype", [1, 1.5, "foo"])
def test_dtype_error(surf_mesh, dtype):
    """Check dtype errors.

    Note the errors are raised by numpy.
    """
    with pytest.raises(TypeError, match=r"understood|data type"):
        PolyData(left=np.ones((10, 3)), dtype=dtype)

    data = {
        hemi: np.ones((part.n_vertices, 3))
        for hemi, part in surf_mesh.parts.items()
    }
    with pytest.raises(TypeError, match=r"understood|data type"):
        SurfaceImage(mesh=surf_mesh, data=data, dtype=dtype)


def test_load_surf_data_array():
    # test loading and squeezing data from numpy array
    data_flat = np.zeros((20,))
    data_squeeze = np.zeros((20, 1, 3))
    assert_array_equal(load_surf_data(data_flat), np.zeros((20,)))
    assert_array_equal(load_surf_data(data_squeeze), np.zeros((20, 3)))


def test_load_surf_data_from_gifti_file(tmp_path):
    filename_gii = tmp_path / "tmp.gii"
    darray = gifti.GiftiDataArray(
        data=np.zeros((20,)), datatype="NIFTI_TYPE_FLOAT32"
    )
    gii = gifti.GiftiImage(darrays=[darray])
    gii.to_filename(filename_gii)
    assert_array_equal(load_surf_data(filename_gii), np.zeros((20,)))


def test_load_surf_data_from_empty_gifti_file(tmp_path):
    filename_gii_empty = tmp_path / "tmp.gii"
    gii_empty = gifti.GiftiImage()
    gii_empty.to_filename(filename_gii_empty)
    with pytest.raises(
        ValueError, match="must contain at least one data array"
    ):
        load_surf_data(filename_gii_empty)


def test_load_surf_data_from_nifti_file(tmp_path):
    filename_nii = tmp_path / "tmp.nii"
    filename_niigz = tmp_path / "tmp.nii.gz"
    nii = Nifti1Image(np.zeros((20,)), affine=None)
    nii.to_filename(filename_nii)
    nii.to_filename(filename_niigz)
    assert_array_equal(load_surf_data(filename_nii), np.zeros((20,)))
    assert_array_equal(load_surf_data(filename_niigz), np.zeros((20,)))


def test_load_surf_data_gii_gz():
    # Test the loader `load_surf_data` with gzipped fsaverage5 files

    # surface data
    fsaverage = datasets.fetch_surf_fsaverage().sulc_left
    gii = _load_surf_files_gifti_gzip(fsaverage)
    assert isinstance(gii, gifti.GiftiImage)

    data = load_surf_data(fsaverage)
    assert isinstance(data, np.ndarray)

    # surface mesh
    fsaverage = datasets.fetch_surf_fsaverage().pial_left
    gii = _load_surf_files_gifti_gzip(fsaverage)
    assert isinstance(gii, gifti.GiftiImage)


def test_load_surf_data_file_freesurfer(tmp_path):
    # test loading of fake data from sulc and thickness files
    # using load_surf_data.
    # We test load_surf_data by creating fake data with function
    # 'write_morph_data' that works only if nibabel
    # version is recent with nibabel >= 2.1.0
    filename_area = tmp_path / "tmp.area"
    data = np.zeros((20,))
    freesurfer.io.write_morph_data(filename_area, data)
    assert_array_equal(load_surf_data(filename_area), np.zeros((20,)))

    filename_curv = tmp_path / "tmp.curv"
    freesurfer.io.write_morph_data(filename_curv, data)
    assert_array_equal(load_surf_data(filename_curv), np.zeros((20,)))

    filename_sulc = tmp_path / "tmp.sulc"
    freesurfer.io.write_morph_data(filename_sulc, data)
    assert_array_equal(load_surf_data(filename_sulc), np.zeros((20,)))

    filename_thick = tmp_path / "tmp.thickness"
    freesurfer.io.write_morph_data(filename_thick, data)
    assert_array_equal(load_surf_data(filename_thick), np.zeros((20,)))

    # test loading of data from real label and annot files
    label_start = np.array([5900, 5899, 5901, 5902, 2638])
    label_end = np.array([8756, 6241, 8757, 1896, 6243])
    label = load_surf_data(datadir / "test.label")
    assert_array_equal(label[:5], label_start)
    assert_array_equal(label[-5:], label_end)
    assert label.shape == (10,)
    del label, label_start, label_end

    annot_start = np.array([24, 29, 28, 27, 24, 31, 11, 25, 0, 12])
    annot_end = np.array([16, 16, 16, 16, 16, 16, 16, 16, 16, 16])
    annot = load_surf_data(datadir / "test.annot")
    assert_array_equal(annot[:10], annot_start)
    assert_array_equal(annot[-10:], annot_end)
    assert annot.shape == (10242,)
    del annot, annot_start, annot_end


@pytest.mark.parametrize("suffix", [".vtk", ".obj", ".mnc", ".txt"])
def test_load_surf_data_file_error(tmp_path, suffix):
    # test if files with unexpected suffixes raise errors
    data = np.zeros((20,))
    filename_wrong = tmp_path / f"tmp{suffix}"
    np.savetxt(filename_wrong, data)
    with pytest.raises(ValueError, match="input type is not recognized"):
        load_surf_data(filename_wrong)


def test_load_surf_mesh_list(in_memory_mesh):
    # test if correct list is returned
    assert hasattr(load_surf_mesh(in_memory_mesh), "coordinates")
    assert hasattr(load_surf_mesh(in_memory_mesh), "faces")
    assert_array_equal(
        load_surf_mesh(in_memory_mesh).coordinates, in_memory_mesh.coordinates
    )
    assert_array_equal(
        load_surf_mesh(in_memory_mesh).faces, in_memory_mesh.faces
    )

    # test if incorrect list, array or dict raises error
    with pytest.raises(ValueError, match="it must have two elements"):
        load_surf_mesh([])
    with pytest.raises(ValueError, match="it must have two elements"):
        load_surf_mesh([in_memory_mesh.coordinates])
    with pytest.raises(ValueError, match="it must have two elements"):
        load_surf_mesh(
            [
                in_memory_mesh.coordinates,
                in_memory_mesh.coordinates,
                in_memory_mesh.faces,
            ]
        )
    with pytest.raises(ValueError, match="input type is not recognized"):
        load_surf_mesh(in_memory_mesh.coordinates)
    with pytest.raises(ValueError, match="input type is not recognized"):
        load_surf_mesh({})


def test_gifti_img_to_mesh(in_memory_mesh):
    coord_array = gifti.GiftiDataArray(
        data=in_memory_mesh.coordinates, datatype="NIFTI_TYPE_FLOAT32"
    )
    coord_array.intent = nifti1.intent_codes["NIFTI_INTENT_POINTSET"]

    face_array = gifti.GiftiDataArray(
        data=in_memory_mesh.faces, datatype="NIFTI_TYPE_FLOAT32"
    )
    face_array.intent = nifti1.intent_codes["NIFTI_INTENT_TRIANGLE"]

    gii = gifti.GiftiImage(darrays=[coord_array, face_array])
    coords, faces = _gifti_img_to_mesh(gii)
    assert_array_equal(coords, in_memory_mesh.coordinates)
    assert_array_equal(faces, in_memory_mesh.faces)


def test_load_surf_mesh_file_gii_gz():
    # Test the loader `load_surf_mesh` with gzipped fsaverage5 files
    fsaverage = datasets.fetch_surf_fsaverage().pial_left
    mesh = load_surf_mesh(fsaverage)
    coords = mesh.coordinates
    faces = mesh.faces
    assert isinstance(coords, np.ndarray)
    assert isinstance(faces, np.ndarray)


def test_load_surf_mesh_file_gii(tmp_path, in_memory_mesh):
    # Test the loader `load_surf_mesh`
    # test if correct gii is loaded into correct list
    coord_array = gifti.GiftiDataArray(
        data=in_memory_mesh.coordinates,
        intent=nifti1.intent_codes["NIFTI_INTENT_POINTSET"],
        datatype="NIFTI_TYPE_FLOAT32",
    )
    face_array = gifti.GiftiDataArray(
        data=in_memory_mesh.faces,
        intent=nifti1.intent_codes["NIFTI_INTENT_TRIANGLE"],
        datatype="NIFTI_TYPE_FLOAT32",
    )

    gii = gifti.GiftiImage(darrays=[coord_array, face_array])
    filename_gii_mesh = tmp_path / "tmp.gii"
    gii.to_filename(filename_gii_mesh)

    assert_array_almost_equal(
        load_surf_mesh(filename_gii_mesh).coordinates,
        in_memory_mesh.coordinates,
    )
    assert_array_almost_equal(
        load_surf_mesh(filename_gii_mesh).faces, in_memory_mesh.faces
    )


def test_load_surf_mesh_file_gii_error(tmp_path, in_memory_mesh):
    # test if incorrect gii raises error
    coord_array = gifti.GiftiDataArray(
        data=in_memory_mesh.coordinates,
        intent=nifti1.intent_codes["NIFTI_INTENT_POINTSET"],
        datatype="NIFTI_TYPE_FLOAT32",
    )
    face_array = gifti.GiftiDataArray(
        data=in_memory_mesh.faces,
        intent=nifti1.intent_codes["NIFTI_INTENT_TRIANGLE"],
        datatype="NIFTI_TYPE_FLOAT32",
    )

    filename_gii_mesh_no_point = tmp_path / "tmp.gii"
    gii = gifti.GiftiImage(darrays=[face_array, face_array])
    gii.to_filename(filename_gii_mesh_no_point)

    with pytest.raises(ValueError, match="NIFTI_INTENT_POINTSET"):
        load_surf_mesh(filename_gii_mesh_no_point)

    filename_gii_mesh_no_face = tmp_path / "tmp.gii"
    gii = gifti.GiftiImage(darrays=[coord_array, coord_array])
    gii.to_filename(filename_gii_mesh_no_face)

    with pytest.raises(ValueError, match="NIFTI_INTENT_TRIANGLE"):
        load_surf_mesh(filename_gii_mesh_no_face)


def _write_freesurfer_geometry(filename, mesh):
    """Write a freesurfer mesh with volume info.

    Avoids nibabel warnings about missing volume information
    when the mesh is loaded back.
    """
    volume_info = {
        "head": np.array([2, 0, 20], dtype=np.int32),
        "valid": "1  # volume info valid",
        "filename": "vol.nii",
        "volume": np.array([256, 256, 256]),
        "voxelsize": np.array([1.0, 1.0, 1.0]),
        "xras": np.array([-1.0, 0.0, 0.0]),
        "yras": np.array([0.0, 0.0, -1.0]),
        "zras": np.array([0.0, 1.0, 0.0]),
        "cras": np.array([0.0, 0.0, 0.0]),
    }
    freesurfer.write_geometry(
        filename, mesh.coordinates, mesh.faces, volume_info=volume_info
    )


@pytest.mark.parametrize(
    "suffix", [".pial", ".inflated", ".white", ".orig", "sphere"]
)
def test_load_surf_mesh_file_freesurfer(suffix, tmp_path, in_memory_mesh):
    """Load freesurfer mesh files with different suffixes."""
    filename_fs_mesh = tmp_path / f"tmp{suffix}"
    _write_freesurfer_geometry(filename_fs_mesh, in_memory_mesh)

    assert hasattr(load_surf_mesh(filename_fs_mesh), "coordinates")
    assert hasattr(load_surf_mesh(filename_fs_mesh), "faces")
    assert_array_almost_equal(
        load_surf_mesh(filename_fs_mesh).coordinates,
        in_memory_mesh.coordinates,
    )
    assert_array_almost_equal(
        load_surf_mesh(filename_fs_mesh).faces, in_memory_mesh.faces
    )


@pytest.mark.parametrize("suffix", [".vtk", ".obj", ".mnc", ".txt"])
def test_load_surf_mesh_file_error(suffix, tmp_path, in_memory_mesh):
    # test if files with unexpected suffixes raise errors
    filename_wrong = tmp_path / f"tmp{suffix}"
    freesurfer.write_geometry(
        filename_wrong, in_memory_mesh.coordinates, in_memory_mesh.faces
    )

    with pytest.raises(ValueError, match="input type is not recognized"):
        load_surf_mesh(filename_wrong)


def test_load_surf_mesh_file_glob(tmp_path, in_memory_mesh):
    """Load mesh files from glob patterns."""
    fname1 = tmp_path / "tmp1.pial"
    _write_freesurfer_geometry(fname1, in_memory_mesh)

    fname2 = tmp_path / "tmp2.pial"
    _write_freesurfer_geometry(fname2, in_memory_mesh)

    with pytest.raises(ValueError, match="More than one file matching path"):
        load_surf_mesh(tmp_path / "*.pial")
    with pytest.raises(ValueError, match="No files matching path"):
        load_surf_mesh(tmp_path / "*.unlikelysuffix")
    assert hasattr(load_surf_mesh(fname1), "coordinates")
    assert hasattr(load_surf_mesh(fname1), "faces")
    assert_array_almost_equal(
        load_surf_mesh(fname1).coordinates, in_memory_mesh.coordinates
    )
    assert_array_almost_equal(
        load_surf_mesh(fname1).faces, in_memory_mesh.faces
    )


def test_load_surf_data_file_glob(tmp_path):
    data2D = np.ones((20, 3))
    fnames = []
    for f in range(3):
        filename = tmp_path / f"glob_{f}_tmp.gii"
        fnames.append(filename)
        data2D[:, f] *= f
        darray = gifti.GiftiDataArray(
            data=data2D[:, f], datatype="NIFTI_TYPE_FLOAT32"
        )
        gii = gifti.GiftiImage(darrays=[darray])
        gii.to_filename(fnames[f])

    assert_array_equal(
        load_surf_data(tmp_path / "glob*.gii"),
        data2D,
    )

    # make one more gii file that has more than one dimension
    filename = tmp_path / "glob_3_tmp.gii"
    fnames.append(filename)
    darray1 = gifti.GiftiDataArray(
        data=np.ones((20,)), datatype="NIFTI_TYPE_FLOAT32"
    )
    gii = gifti.GiftiImage(darrays=[darray1, darray1, darray1])
    gii.to_filename(fnames[-1])

    data2D = np.concatenate((data2D, np.ones((20, 3))), axis=1)
    assert_array_equal(
        load_surf_data(tmp_path / "glob*.gii"),
        data2D,
    )

    # make one more gii file that has a different shape in axis=0
    filename = tmp_path / "glob_4_tmp.gii"
    fnames.append(filename)
    darray = gifti.GiftiDataArray(
        data=np.ones((15, 1)), datatype="NIFTI_TYPE_FLOAT32"
    )
    gii = gifti.GiftiImage(darrays=[darray])
    gii.to_filename(fnames[-1])

    with pytest.raises(
        ValueError, match="files must contain data with the same shape"
    ):
        load_surf_data(tmp_path / "*.gii")


@pytest.mark.parametrize("xy", [(10, 7), (5, 5), (3, 2)])
def test_flat_mesh(xy):
    mesh = flat_mesh(xy[0], xy[1])
    points = mesh.coordinates
    triangles = mesh.faces
    a, b, c = points[triangles[0]]
    n = np.cross(b - a, c - a)
    assert np.allclose(n, [0.0, 0.0, 1.0])


def test_vertex_outer_normals():
    # compute normals for a flat horizontal mesh, they should all be (0, 0, 1)
    mesh = flat_mesh(5, 7)
    computed_normals = _vertex_outer_normals(mesh)
    true_normals = np.zeros((len(mesh.coordinates), 3))
    true_normals[:, 2] = 1
    assert_array_almost_equal(computed_normals, true_normals)


def test_mesh_area():
    mesh = flat_mesh(5, 7)
    assert mesh._area == 24


@pytest.mark.parametrize("n_points", [10, 20, 40, 80, 160])
def test_load_uniform_ball_cloud_no_warning(n_points):
    """Test that loading precomputed point clouds does not raise warnings.

    Only for number of points: 10, 20, 40, 80, 160
    """
    # Note: computed and shipped point clouds may differ since KMeans results
    # change after
    # https://github.com/scikit-learn/scikit-learn/pull/9288
    # but the exact position of the points does not matter as long as they are
    # well spread inside the unit ball
    with warnings.catch_warnings(record=True) as w:
        points = _load_uniform_ball_cloud(n_points=n_points)
        assert_array_equal(points.shape, (n_points, 3))
        assert len(w) == 0


@pytest.mark.parametrize("n_points", [3, 7])
def test_load_uniform_ball_cloud(n_points):
    """Test requesting n points with no cached results match computation."""
    with pytest.warns(EfficiencyWarning):
        loaded = _load_uniform_ball_cloud(n_points)

    computed = _uniform_ball_cloud(n_points)
    assert_array_almost_equal(computed, loaded)
    assert (np.std(computed, axis=0) > 0.1).all()
    assert (np.linalg.norm(computed, axis=1) <= 1).all()


def test_sample_locations():
    # check positions of samples on toy example, with an affine != identity
    # flat horizontal mesh
    mesh = flat_mesh(5, 7)
    affine = np.diagflat([10, 20, 30, 1])
    inv_affine = np.linalg.inv(affine)
    # transform vertices to world space
    vertices = np.asarray(
        resampling.coord_transform(*mesh.coordinates.T, affine=affine)
    ).T
    # compute by hand the true offsets in voxel space
    # (transformed by affine^-1)
    ball_offsets = _load_uniform_ball_cloud(10)
    ball_offsets = np.asarray(
        resampling.coord_transform(*ball_offsets.T, affine=inv_affine)
    ).T
    line_offsets = np.zeros((10, 3))
    line_offsets[:, 2] = np.linspace(1, -1, 10)
    line_offsets = np.asarray(
        resampling.coord_transform(*line_offsets.T, affine=inv_affine)
    ).T
    # check we get the same locations
    for kind, offsets in [("line", line_offsets), ("ball", ball_offsets)]:
        locations = _sample_locations(
            [vertices, mesh.faces], affine, 1.0, kind=kind, n_points=10
        )
        true_locations = np.asarray(
            [vertex + offsets for vertex in mesh.coordinates]
        )
        assert_array_equal(locations.shape, true_locations.shape)
        assert_array_almost_equal(true_locations, locations)
    with pytest.raises(ValueError):
        _sample_locations(mesh, affine, 1.0, kind="bad_kind")


@pytest.mark.parametrize("depth", [(0.0,), (-1.0,), (1.0,), (-1.0, 0.0, 0.5)])
@pytest.mark.parametrize("n_points", [None, 10])
def test_sample_locations_depth(depth, n_points, affine_eye):
    mesh = flat_mesh(5, 7)
    radius = 8.0
    locations = _sample_locations(
        mesh, affine_eye, radius, n_points=n_points, depth=depth
    )
    offsets = np.asarray([[0.0, 0.0, -z * radius] for z in depth])
    expected = np.asarray([vertex + offsets for vertex in mesh.coordinates])
    assert np.allclose(locations, expected)


@pytest.mark.parametrize(
    "depth,n_points",
    [
        (None, 1),
        (None, 7),
        ([0.0], 8),
        ([-1.0], 8),
        ([1.0], 8),
        ([-1.0, 0.0, 0.5], 8),
    ],
)
def test_sample_locations_between_surfaces(depth, n_points, affine_eye):
    inner = flat_mesh(5, 7)
    outer = InMemoryMesh(
        coordinates=inner.coordinates + np.asarray([0.0, 0.0, 1.0]),
        faces=inner.faces,
    )
    locations = _sample_locations_between_surfaces(
        outer, inner, affine_eye, n_points=n_points, depth=depth
    )

    if depth is None:
        expected = np.asarray(
            [
                np.linspace(b, a, n_points)
                for (a, b) in zip(
                    inner.coordinates.ravel(),
                    outer.coordinates.ravel(),
                    strict=False,
                )
            ]
        )
        expected = np.rollaxis(
            expected.reshape((*outer.coordinates.shape, n_points)), 2, 1
        )

    else:
        offsets = [[0.0, 0.0, -z] for z in depth]
        expected = np.asarray(
            [vertex + offsets for vertex in outer.coordinates]
        )

    assert np.allclose(locations, expected)


def test_vol_to_surf_errors():
    """Test errors thrown by vol_to_surf."""
    img, *_ = data_gen.generate_mni_space_img()
    mesh = load_surf_mesh(datasets.fetch_surf_fsaverage()["pial_left"])

    with pytest.raises(ValueError, match=r".*does not support.*"):
        vol_to_surf(img, mesh, kind="ball", depth=[0.5])

    with pytest.raises(ValueError, match=r".*interpolation.*"):
        vol_to_surf(img, mesh, interpolation="bad")


@pytest.mark.parametrize("kind", ["line", "ball"])
@pytest.mark.parametrize("n_scans", [1, 20])
@pytest.mark.parametrize("use_mask", [True, False])
def test_vol_to_surf(kind, n_scans, use_mask):
    img, mask_img = data_gen.generate_mni_space_img(n_scans)
    if not use_mask:
        mask_img = None
    if n_scans == 1:
        img = image.new_img_like(img, image.get_data(img).squeeze())

    fsaverage = datasets.fetch_surf_fsaverage()

    mesh = load_surf_mesh(fsaverage["pial_left"])
    inner_mesh = load_surf_mesh(fsaverage["white_left"])
    center_mesh = (
        np.mean([mesh.coordinates, inner_mesh.coordinates], axis=0),
        mesh.faces,
    )

    proj = vol_to_surf(
        img, mesh, kind="depth", inner_mesh=inner_mesh, mask_img=mask_img
    )
    other_proj = vol_to_surf(img, center_mesh, kind=kind, mask_img=mask_img)

    correlation = pearsonr(proj.ravel(), other_proj.ravel())[0]

    assert correlation > 0.99


def test_vol_to_surf_nearest_most_frequent(img_labels):
    """Test nearest most frequent interpolation method in vol_to_surf when
    converting deterministic atlases with integer labels.
    """
    img_labels_data = img_labels.get_fdata()
    uniques_vol = np.unique(img_labels_data)

    mesh = flat_mesh(5, 7)
    mesh_labels = vol_to_surf(
        img_labels, mesh, interpolation="nearest_most_frequent"
    )

    uniques_surf = np.unique(mesh_labels)
    assert set(uniques_surf) <= set(uniques_vol)


def test_masked_indices():
    mask = np.ones((4, 3, 8))
    mask[:, :, ::2] = 0
    locations = np.mgrid[:5, :3, :8].ravel().reshape((3, -1))
    masked = _masked_indices(locations.T, mask.shape, mask)
    # These elements are masked by the mask
    assert (masked[::2] == 1).all()
    # The last element of locations is one row beyond first image dimension
    assert (masked[-24:] == 1).all()
    # 4 * 3 * 8 / 2 elements should remain unmasked
    assert (1 - masked).sum() == 48


def test_projection_matrix(affine_eye):
    mesh = flat_mesh(5, 7, 4)
    img = z_const_img(5, 7, 13)
    proj = _projection_matrix(
        mesh, affine_eye, img.shape, radius=2.0, n_points=10
    )
    # proj matrix has shape (n_vertices, img_size)
    assert proj.shape == (5 * 7, 5 * 7 * 13)
    # proj.dot(img) should give the values of img at the vertices' locations
    values = proj.dot(img.ravel()).reshape((5, 7))
    assert_array_almost_equal(values, img[:, :, 0])
    mesh = flat_mesh(5, 7)
    proj = _projection_matrix(
        mesh, affine_eye, (5, 7, 1), radius=0.1, n_points=10
    )
    assert_array_almost_equal(proj.toarray(), np.eye(proj.shape[0]))
    mask = np.ones(img.shape, dtype=int)
    mask[0] = 0
    proj = _projection_matrix(
        mesh, affine_eye, img.shape, radius=2.0, n_points=10, mask=mask
    )
    proj = proj.toarray()
    # first row of the mesh is masked
    assert_array_almost_equal(proj.sum(axis=1)[:7], np.zeros(7))
    assert_array_almost_equal(proj.sum(axis=1)[7:], np.ones(proj.shape[0] - 7))
    # mask and img should have the same shape
    with pytest.raises(ValueError):
        _projection_matrix(
            mesh, affine_eye, img.shape, mask=np.ones((3, 3, 2))
        )


def test_sampling_affine(affine_eye, rng):
    # check sampled (projected) values on a toy image
    img = np.ones((4, 4, 4))
    img[1, :, :] = 2

    coords = np.asarray([[1, 1, 2], [10, 10, 20], [30, 30, 30]])
    mesh = [coords, rng.integers(coords.shape[0], size=(30, 3))]

    affine = 10 * affine_eye
    affine[-1, -1] = 1
    texture = _nearest_voxel_sampling(
        [img], mesh, affine=affine, radius=1, kind="ball"
    )
    assert_array_almost_equal(texture[0], [1.0, 2.0, 1.0], decimal=15)
    texture = _interpolation_sampling(
        [img], mesh, affine=affine, radius=0, kind="ball"
    )
    assert_array_almost_equal(texture[0], [1.1, 2.0, 1.0], decimal=15)


@pytest.mark.parametrize("kind", ["auto", "line", "ball"])
@pytest.mark.parametrize("use_inner_mesh", [True, False])
@pytest.mark.parametrize("projection", ["linear", "nearest"])
def test_sampling(kind, use_inner_mesh, projection, affine_eye):
    mesh = flat_mesh(5, 7, 4)
    img = z_const_img(5, 7, 13)
    mask = np.ones(img.shape, dtype=int)
    mask[0] = 0
    projector = {
        "nearest": _nearest_voxel_sampling,
        "linear": _interpolation_sampling,
    }[projection]
    inner_mesh = mesh if use_inner_mesh else None
    projection = projector(
        [img], mesh, affine_eye, kind=kind, radius=0.0, inner_mesh=inner_mesh
    )
    assert_array_almost_equal(projection.ravel(), img[:, :, 0].ravel())
    projection = projector(
        [img],
        mesh,
        affine_eye,
        kind=kind,
        radius=0.0,
        mask=mask,
        inner_mesh=inner_mesh,
    )
    assert_array_almost_equal(projection.ravel()[7:], img[1:, :, 0].ravel())
    assert np.isnan(projection.ravel()[:7]).all()


@pytest.mark.parametrize("projection", ["linear", "nearest"])
def test_sampling_between_surfaces(projection, affine_eye):
    projector = {
        "nearest": _nearest_voxel_sampling,
        "linear": _interpolation_sampling,
    }[projection]
    mesh = flat_mesh(13, 7, 3.0)
    inner_mesh = flat_mesh(13, 7, 1)
    img = z_const_img(5, 7, 13).T
    projection = projector(
        [img],
        mesh,
        affine_eye,
        kind="auto",
        n_points=100,
        inner_mesh=inner_mesh,
    )
    assert_array_almost_equal(
        projection.ravel(), img[:, :, 1:4].mean(axis=-1).ravel()
    )


def test_choose_kind():
    kind = _choose_kind("abc", None)
    assert kind == "abc"
    kind = _choose_kind("abc", "mesh")
    assert kind == "abc"
    kind = _choose_kind("auto", None)
    assert kind == "line"
    kind = _choose_kind("auto", "mesh")
    assert kind == "depth"
    with pytest.raises(TypeError, match=r".*sampling strategy"):
        kind = _choose_kind("depth", None)


def test_validate_mesh(rng):
    """Ensure that invalid meshes cannot be instantiated."""
    # valid mesh is fine
    coords = rng.random((20, 3))
    faces = rng.integers(coords.shape[0], size=(30, 3))
    InMemoryMesh(coordinates=coords, faces=faces)

    # Face is None
    coords = rng.random((20, 3))
    coords[0] = np.array([np.nan, np.nan, np.nan])
    faces = None

    with pytest.raises(TypeError, match=r"must be numpy arrays."):
        InMemoryMesh(coordinates=coords, faces=faces)

    # coordinates is None
    faces = rng.integers(20, size=(30, 3))
    coords = None

    with pytest.raises(TypeError, match=r"must be numpy arrays."):
        InMemoryMesh(coordinates=coords, faces=faces)

    # coordinates with non finite values
    coords = rng.random((20, 3))
    coords[0] = np.array([np.nan, np.nan, np.nan])
    faces = rng.integers(coords.shape[0], size=(30, 3))

    with pytest.raises(ValueError, match=r"Mesh coordinates must be finite."):
        InMemoryMesh(coordinates=coords, faces=faces)

    # faces with indices that do not correspond to any coordinate
    coords = rng.random((20, 3))

    # values too high
    faces = rng.integers(low=30, high=50, size=(30, 3))

    with pytest.raises(
        ValueError,
        match=r".*between the indices of faces and the number of nodes.",
    ):
        InMemoryMesh(coordinates=coords, faces=faces)

    # negative values
    faces = rng.integers(low=-50, high=-30, size=(30, 3))

    with pytest.raises(
        ValueError,
        match=r".*between the indices of faces and the number of nodes.",
    ):
        InMemoryMesh(coordinates=coords, faces=faces)


@pytest.mark.parametrize(
    "dtype",
    [
        np.uint16,
        np.uint32,
        np.uint64,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.float32,
        np.float64,
    ],
)
def test_data_to_gifti(rng, tmp_path, dtype):
    """Check saving several data type to gifti.

    - check that strings and Path work
    - make sure files can be loaded with nibabel
    """
    data = rng.random((5, 6)).astype(dtype)
    data_to_gifti(data=data, gifti_file=tmp_path / "data.gii")
    data_to_gifti(data=data, gifti_file=str(tmp_path / "data.gii"))
    load(tmp_path / "data.gii")


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_data_to_gifti_unsupported_dtype(rng, tmp_path, dtype):
    """Check saving unsupported data type raises an error."""
    data = rng.random((5, 6)).astype(dtype)
    with pytest.raises(ValueError, match="supports uint8, int32 and float32"):
        data_to_gifti(data=data, gifti_file=tmp_path / "data.gii")


@pytest.mark.parametrize("shape", [(5,), (5, 1), (5, 2)])
def test_polydata_shape(shape):
    data = PolyData(left=np.ones(shape), right=np.ones(shape))

    assert len(data.shape) == len(shape)
    assert data.shape[0] == shape[0] * 2

    data = PolyData(left=np.ones(shape))

    assert len(data.shape) == len(shape)
    assert data.shape[0] == shape[0]


def test_polydata_1d_check_parts():
    """Smoke test for check parts.

    - passing a 1D array at instantiation is fine:
      they are convertd to 2D
    - _check_parts can be used make sure parts are fine
      if assigned after instantiation.
    """
    data = PolyData(left=np.ones((7,)), right=np.ones((5,)))

    data.parts["left"] = np.ones((1,))

    data._check_parts()


def test_mesh_to_gifti(single_mesh, tmp_path):
    """Check saving mesh to gifti.

    - check that strings and Path work
    - make sure files can be loaded with nibabel
    """
    coordinates, faces = single_mesh
    mesh_to_gifti(
        coordinates=coordinates, faces=faces, gifti_file=tmp_path / "mesh.gii"
    )
    mesh_to_gifti(
        coordinates=coordinates,
        faces=faces,
        gifti_file=str(tmp_path / "mesh.gii"),
    )
    load(tmp_path / "mesh.gii")


def test_compare_file_and_inmemory_mesh(surf_mesh, tmp_path):
    left = surf_mesh.parts["left"]
    gifti_file = tmp_path / "left.gii"
    left.to_gifti(gifti_file)

    left_read = FileMesh(gifti_file)
    left_read.__repr__()  # for coverage
    assert left.n_vertices == left_read.n_vertices
    assert np.array_equal(left.coordinates, left_read.coordinates)
    assert np.array_equal(left.faces, left_read.faces)

    left_loaded = left_read.loaded()
    assert isinstance(left_loaded, InMemoryMesh)
    assert left.n_vertices == left_loaded.n_vertices
    assert np.array_equal(left.coordinates, left_loaded.coordinates)
    assert np.array_equal(left.faces, left_loaded.faces)


@pytest.mark.parametrize("shape", [1, 3])
def test_surface_image_shape(surf_img_2d, shape):
    assert surf_img_2d(shape).shape == (9, shape)


def test_data_shape_not_matching_mesh(surf_img_1d, flip_surf_img_parts):
    with pytest.raises(ValueError, match=r"shape.*vertices"):
        SurfaceImage(surf_img_1d.mesh, flip_surf_img_parts(surf_img_1d.data))


def test_data_shape_inconsistent(surf_img_2d):
    bad_data = {
        "left": surf_img_2d(7).data.parts["left"],
        "right": surf_img_2d(7).data.parts["right"][0][:4],
    }
    with pytest.raises(ValueError, match="incompatible shapes"):
        SurfaceImage(surf_img_2d(7).mesh, bad_data)


def test_data_keys_not_matching_mesh(surf_img_1d):
    with pytest.raises(ValueError, match="same keys"):
        SurfaceImage(
            {"left": surf_img_1d.mesh.parts["left"]},
            surf_img_1d.data,
        )


@pytest.mark.parametrize("use_path", [True, False])
@pytest.mark.parametrize(
    "output_filename, expected_files, unexpected_files",
    [
        ("foo.gii", ["foo_hemi-L.gii", "foo_hemi-L.gii"], ["foo.gii"]),
        ("foo_hemi-L_T1w.gii", ["foo_hemi-L_T1w.gii"], ["foo_hemi-R_T1w.gii"]),
        ("foo_hemi-R_T1w.gii", ["foo_hemi-R_T1w.gii"], ["foo_hemi-L_T1w.gii"]),
    ],
)
def test_load_save_mesh(
    tmp_path, output_filename, expected_files, unexpected_files, use_path
):
    """Load fsaverage5 from filename or Path and save.

    Check that
    - the appropriate hemisphere information is added to the filename
    - only one hemisphere is saved if hemi- is in the filename
    - the roundtrip does not change the data
    """
    mesh_right = datasets.fetch_surf_fsaverage().pial_right
    mesh_left = datasets.fetch_surf_fsaverage().pial_left
    data_right = datasets.fetch_surf_fsaverage().sulc_right
    data_left = datasets.fetch_surf_fsaverage().sulc_left

    if use_path:
        img = SurfaceImage(
            mesh={"left": Path(mesh_left), "right": Path(mesh_right)},
            data={"left": Path(data_left), "right": Path(data_right)},
        )
    else:
        img = SurfaceImage(
            mesh={"left": mesh_left, "right": mesh_right},
            data={"left": data_left, "right": data_right},
        )

    if use_path:
        img.mesh.to_filename(tmp_path / output_filename)
    else:
        img.mesh.to_filename(str(tmp_path / output_filename))

    for file in unexpected_files:
        assert not (tmp_path / file).exists()

    for file in expected_files:
        assert (tmp_path / file).exists()

        mesh = load_surf_mesh(tmp_path / file)
        if "hemi-L" in file:
            expected_mesh = load_surf_mesh(mesh_left)
        elif "hemi-R" in file:
            expected_mesh = load_surf_mesh(mesh_right)
        assert np.array_equal(mesh.faces, expected_mesh.faces)
        assert np.array_equal(mesh.coordinates, expected_mesh.coordinates)


def test_save_mesh_default_suffix(tmp_path, surf_img_1d):
    """Check default .gii extension is added."""
    surf_img_1d.mesh.to_filename(
        tmp_path / "give_me_a_default_suffix_hemi-L_mesh"
    )
    assert (tmp_path / "give_me_a_default_suffix_hemi-L_mesh.gii").exists()


def test_save_mesh_error(tmp_path, surf_img_1d):
    with pytest.raises(ValueError, match="cannot contain both"):
        surf_img_1d.mesh.to_filename(
            tmp_path / "hemi-L_hemi-R_cannot_have_both.gii"
        )


def test_save_mesh_error_wrong_suffix(tmp_path, surf_img_1d):
    with pytest.raises(ValueError, match=r"with the extension '.gii'"):
        surf_img_1d.mesh.to_filename(
            tmp_path / "hemi-L_hemi-R_cannot_have_both.foo"
        )


@pytest.mark.parametrize("use_path", [True, False])
@pytest.mark.parametrize(
    "output_filename, expected_files, unexpected_files",
    [
        ("foo.gii", ["foo_hemi-L.gii", "foo_hemi-L.gii"], ["foo.gii"]),
        ("foo_hemi-L_T1w.gii", ["foo_hemi-L_T1w.gii"], ["foo_hemi-R_T1w.gii"]),
        ("foo_hemi-R_T1w.gii", ["foo_hemi-R_T1w.gii"], ["foo_hemi-L_T1w.gii"]),
    ],
)
def test_load_save_data(
    tmp_path, output_filename, expected_files, unexpected_files, use_path
):
    """Load and save gifti leaves them unchanged."""
    mesh_right = datasets.fetch_surf_fsaverage().pial_right
    mesh_left = datasets.fetch_surf_fsaverage().pial_left
    data_right = datasets.fetch_surf_fsaverage().sulc_right
    data_left = datasets.fetch_surf_fsaverage().sulc_left

    if use_path:
        img = SurfaceImage(
            mesh={"left": Path(mesh_left), "right": Path(mesh_right)},
            data={"left": Path(data_left), "right": Path(data_right)},
        )
    else:
        img = SurfaceImage(
            mesh={"left": mesh_left, "right": mesh_right},
            data={"left": data_left, "right": data_right},
        )

    if use_path:
        img.data.to_filename(tmp_path / output_filename)
    else:
        img.data.to_filename(str(tmp_path / output_filename))

    for file in unexpected_files:
        assert not (tmp_path / file).exists()

    for file in expected_files:
        assert (tmp_path / file).exists()

        data = load_surf_data(tmp_path / file)
        if "hemi-L" in file:
            expected_data = load_surf_data(data_left)
        elif "hemi-R" in file:
            expected_data = load_surf_data(data_right)
        assert np.array_equal(data, expected_data)


def test_load_save_data_1d(rng, tmp_path, surf_mesh):
    """Load and save 1D gifti leaves them unchanged."""
    data = {}
    for hemi in ["left", "right"]:
        size = (surf_mesh.parts[hemi].n_vertices,)
        data[hemi] = rng.random(size=size).astype(np.uint8)
        darray = gifti.GiftiDataArray(
            data=data[hemi], datatype="NIFTI_TYPE_UINT8"
        )
        gii = gifti.GiftiImage(darrays=[darray])
        gii.to_filename(tmp_path / f"original_{hemi}.gii")

    img = SurfaceImage(
        mesh=surf_mesh,
        data={
            "left": tmp_path / "original_left.gii",
            "right": tmp_path / "original_right.gii",
        },
    )

    img.data.to_filename(tmp_path / "nilearn.gii")

    for hemi in ["left", "right"]:
        original_surf_img = load(tmp_path / f"original_{hemi}.gii")
        nilearn_surf_img = load(
            tmp_path / f"nilearn_hemi-{hemi[0].upper()}.gii"
        )
        assert_array_equal(
            original_surf_img.agg_data(), nilearn_surf_img.agg_data()
        )


@pytest.mark.parametrize(
    "dtype",
    [
        np.uint16,
        np.uint32,
        np.uint64,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.float32,
        np.float64,
        bool,
    ],
)
def test_save_dtype(tmp_path, dtype):
    """Check saving several data type."""
    img = _surf_img_1d()
    img.data.parts["right"] = img.data.parts["right"].astype(dtype)
    img.data.to_filename(tmp_path / "data.gii")


def test_load_from_volume_3d_nifti(surf_mesh, tmp_path):
    """Instantiate surface image with 3D Niftiimage object or file for data."""
    # saving modifies the image: do not use the img_3d_rand_eye fixture
    # as it would be shared across threads
    img_3d_rand_eye = _img_3d_rand()

    SurfaceImage.from_volume(mesh=surf_mesh, volume_img=img_3d_rand_eye)

    img_3d_rand_eye.to_filename(tmp_path / "tmp.nii.gz")

    SurfaceImage.from_volume(
        mesh=surf_mesh,
        volume_img=tmp_path / "tmp.nii.gz",
    )


def test_load_from_volume_4d_nifti(surf_mesh, tmp_path):
    """Instantiate surface image with 4D Niftiimage object or file for data."""
    # saving modifies the image: do not use the img_4d_rand_eye fixture
    # as it would be shared across threads
    img_4d_rand_eye = _img_4d_rand_eye()

    img = SurfaceImage.from_volume(mesh=surf_mesh, volume_img=img_4d_rand_eye)
    # check that we have the correct number of time points
    assert img.shape[1] == img_4d_rand_eye.shape[3]

    img_4d_rand_eye.to_filename(tmp_path / "tmp.nii.gz")

    SurfaceImage.from_volume(
        mesh=surf_mesh,
        volume_img=tmp_path / "tmp.nii.gz",
    )


def _make_cifti_img(
    n_maps=3, kind="dtseries", with_volume=False, left_only=False
):
    """Build a small CIFTI-2 image matching the surf_mesh fixture.

    The left part of the surf_mesh fixture has 4 vertices
    and the right part 5 vertices.
    Vertex 2 of the left mesh and vertices 1 and 3 of the right mesh
    are not sampled: they stand for the medial wall.
    """
    left_vertices = [0, 1, 3]
    right_vertices = [0, 2, 4]
    names = ["CIFTI_STRUCTURE_CORTEX_LEFT"] * len(left_vertices)
    vertices = list(left_vertices)
    if not left_only:
        names += ["CIFTI_STRUCTURE_CORTEX_RIGHT"] * len(right_vertices)
        vertices += list(right_vertices)
    voxels = None
    affine = None
    volume_shape = None
    if with_volume:
        names += ["CIFTI_STRUCTURE_THALAMUS_LEFT"] * 2
        vertices += [-1, -1]
        voxels = np.asarray(
            [[-1, -1, -1]] * (len(vertices) - 2) + [[0, 0, 0], [0, 0, 1]]
        )
        affine = np.eye(4)
        volume_shape = (1, 1, 2)
    axis = BrainModelAxis(
        names,
        vertex=np.asarray(vertices),
        voxel=voxels,
        affine=affine,
        volume_shape=volume_shape,
        nvertices={
            "CIFTI_STRUCTURE_CORTEX_LEFT": 4,
            "CIFTI_STRUCTURE_CORTEX_RIGHT": 5,
        },
    )
    n_grayordinates = len(names)
    data = np.arange(n_maps * n_grayordinates, dtype=np.float32).reshape(
        n_maps, n_grayordinates
    )
    if kind == "dtseries":
        data_axis = SeriesAxis(0, 2.0, n_maps)
    elif kind == "dscalar":
        data_axis = ScalarAxis([f"map_{i}" for i in range(n_maps)])
    elif kind == "dlabel":
        data_axis = LabelAxis(
            ["parcel_0", "parcel_1"],
            {0: ("none", (0, 0, 0, 0)), 1: ("parcel", (1, 0, 0, 1))},
        )
        data = np.zeros((2, n_grayordinates), dtype=np.int32)
    else:
        raise ValueError(f"Unknown kind: {kind}")
    return Cifti2Image(data, header=(data_axis, axis))


def test_from_cifti_dtseries(surf_mesh, tmp_path):
    """Load a dtseries CIFTI file into a SurfaceImage."""
    cifti_file = tmp_path / "test.dtseries.nii"
    _make_cifti_img(n_maps=3).to_filename(cifti_file)

    img = SurfaceImage.from_cifti(mesh=surf_mesh, cifti_img=cifti_file)

    assert img.shape == (9, 3)
    # data are placed at the sampled vertices ...
    assert_array_equal(img.data.parts["left"][0], [0, 6, 12])
    assert_array_equal(img.data.parts["left"][1], [1, 7, 13])
    assert_array_equal(img.data.parts["left"][3], [2, 8, 14])
    assert_array_equal(img.data.parts["right"][0], [3, 9, 15])
    assert_array_equal(img.data.parts["right"][2], [4, 10, 16])
    assert_array_equal(img.data.parts["right"][4], [5, 11, 17])
    # ... and the medial wall is filled with zeros
    assert_array_equal(img.data.parts["left"][2], [0, 0, 0])
    assert_array_equal(img.data.parts["right"][1], [0, 0, 0])
    assert_array_equal(img.data.parts["right"][3], [0, 0, 0])


def test_from_cifti_dscalar(surf_mesh, tmp_path):
    """Load a dscalar CIFTI file into a SurfaceImage."""
    cifti_file = tmp_path / "test.dscalar.nii"
    _make_cifti_img(n_maps=2, kind="dscalar").to_filename(cifti_file)

    img = SurfaceImage.from_cifti(mesh=surf_mesh, cifti_img=str(cifti_file))

    assert img.shape == (9, 2)
    assert_array_equal(img.data.parts["left"][0], [0, 6])
    assert_array_equal(img.data.parts["right"][4], [5, 11])


def test_from_cifti_accepts_cifti_image(surf_mesh):
    """Pass an in-memory Cifti2Image instead of a file path."""
    img = SurfaceImage.from_cifti(mesh=surf_mesh, cifti_img=_make_cifti_img())
    assert img.shape == (9, 3)


def test_from_cifti_ignores_volume_structures(surf_mesh):
    """Subcortical voxels in the file are dropped with a warning."""
    with pytest.warns(UserWarning, match="2 subcortical grayordinates"):
        img = SurfaceImage.from_cifti(
            mesh=surf_mesh, cifti_img=_make_cifti_img(with_volume=True)
        )
    assert img.shape == (9, 3)
    # the 2 volume grayordinates sit after the 6 cortical ones,
    # so the cortical values shift accordingly
    assert_array_equal(img.data.parts["left"][0], [0, 8, 16])
    assert_array_equal(img.data.parts["right"][4], [5, 13, 21])


def test_from_cifti_fill_value(surf_mesh):
    """Unsampled vertices take fill_value instead of zero."""
    img = SurfaceImage.from_cifti(
        mesh=surf_mesh, cifti_img=_make_cifti_img(), fill_value=np.nan
    )
    assert np.isnan(img.data.parts["left"][2]).all()
    assert np.isnan(img.data.parts["right"][1]).all()
    assert np.isnan(img.data.parts["right"][3]).all()
    # sampled vertices are untouched
    assert_array_equal(img.data.parts["left"][0], [0, 6, 12])
    assert_array_equal(img.data.parts["right"][4], [5, 11, 17])

    img = SurfaceImage.from_cifti(
        mesh=surf_mesh, cifti_img=_make_cifti_img(), fill_value=-1
    )
    assert_array_equal(img.data.parts["left"][2], [-1, -1, -1])
    assert_array_equal(img.data.parts["right"][1], [-1, -1, -1])


def test_from_cifti_single_hemisphere(surf_mesh):
    """A CIFTI file with a single cortex works with a matching mesh."""
    mesh = PolyMesh(left=surf_mesh.parts["left"])
    img = SurfaceImage.from_cifti(
        mesh=mesh, cifti_img=_make_cifti_img(left_only=True)
    )
    assert img.shape == (4, 3)


def test_from_cifti_dtype(surf_mesh):
    """The dtype parameter is enforced on the data."""
    img = SurfaceImage.from_cifti(
        mesh=surf_mesh, cifti_img=_make_cifti_img(), dtype=np.float32
    )
    assert img.data.parts["left"].dtype == np.float32
    assert img.data.parts["right"].dtype == np.float32


def test_from_cifti_error_not_cifti(surf_mesh, tmp_path):
    """A non-CIFTI file raises a TypeError."""
    nifti_file = tmp_path / "test.nii.gz"
    Nifti1Image(np.zeros((2, 2, 2)), np.eye(4)).to_filename(nifti_file)
    with pytest.raises(TypeError, match="CIFTI"):
        SurfaceImage.from_cifti(mesh=surf_mesh, cifti_img=nifti_file)


def test_from_cifti_error_dlabel(surf_mesh):
    """A dlabel file raises a ValueError."""
    with pytest.raises(ValueError, match="dlabel"):
        SurfaceImage.from_cifti(
            mesh=surf_mesh, cifti_img=_make_cifti_img(kind="dlabel")
        )


def test_from_cifti_error_no_cortex(surf_mesh):
    """A CIFTI file without cortical structures raises a ValueError."""
    axis = BrainModelAxis(
        ["CIFTI_STRUCTURE_THALAMUS_LEFT"] * 2,
        vertex=[-1, -1],
        voxel=[[0, 0, 0], [0, 0, 1]],
        affine=np.eye(4),
        volume_shape=(1, 1, 2),
    )
    cifti_img = Cifti2Image(
        np.zeros((2, 2), dtype=np.float32),
        header=(SeriesAxis(0, 2.0, 2), axis),
    )
    with pytest.raises(ValueError, match="No cortical structure"):
        SurfaceImage.from_cifti(mesh=surf_mesh, cifti_img=cifti_img)


def test_from_cifti_error_volumetric_cortex(surf_mesh):
    """Cortical data stored as volume raises a ValueError.

    A CIFTI file can store data for a cortical structure as voxels
    instead of surface vertices; such data cannot be loaded into a
    SurfaceImage, so loading must fail with a clear error instead
    of crashing or silently misplacing the data.
    """
    axis = BrainModelAxis(
        ["CIFTI_STRUCTURE_CORTEX_LEFT"] * 2,
        voxel=[[0, 0, 0], [0, 0, 1]],
        affine=np.eye(4),
        volume_shape=(1, 1, 2),
    )
    cifti_img = Cifti2Image(
        np.zeros((2, 2), dtype=np.float32),
        header=(SeriesAxis(0, 2.0, 2), axis),
    )
    with pytest.raises(ValueError, match="stored as volume"):
        SurfaceImage.from_cifti(mesh=surf_mesh, cifti_img=cifti_img)


def test_from_cifti_error_mesh_mismatch():
    """A mesh with the wrong number of vertices raises a ValueError."""
    coords = np.asarray([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]])
    faces = np.asarray([[0, 1, 2]])
    mesh = PolyMesh(
        left=InMemoryMesh(coords, faces), right=InMemoryMesh(coords, faces)
    )
    with pytest.raises(ValueError, match="does not match number of vertices"):
        SurfaceImage.from_cifti(mesh=mesh, cifti_img=_make_cifti_img())


def test_surface_image_error():
    """Instantiate surface image with Niftiimage object or file for data."""
    mesh_right = datasets.fetch_surf_fsaverage().pial_right
    mesh_left = datasets.fetch_surf_fsaverage().pial_left

    with pytest.raises(TypeError, match=r"[PolyData, dict]"):
        SurfaceImage(mesh={"left": mesh_left, "right": mesh_right}, data=3)


def test_polydata_error():
    with pytest.raises(ValueError, match="Either left or right"):
        PolyData(left=None, right=None)


def test_polymesh_error():
    with pytest.raises(ValueError, match="Either left or right"):
        PolyMesh(left=None, right=None)


def test_inmemorymesh_index_error(in_memory_mesh):
    with pytest.raises(
        IndexError, match="Use 0 for coordinates and 1 for faces"
    ):
        in_memory_mesh[2]


def test_get_min_max(surf_img_2d):
    """Make sure we get the min and max across hemispheres."""
    img = surf_img_2d()
    img.data.parts["left"][:, 0] = np.zeros(shape=(4))
    img.data.parts["left"][0][0] = 10
    img.data.parts["right"][:, 0] = np.zeros(shape=(5))
    img.data.parts["right"][0][0] = -3.5

    vmin, vmax = img.data._get_min_max()

    assert vmin == -3.5
    assert vmax == 10


def test_get_data(surf_img_1d):
    """Check that getting data from image or polydata gives same result."""
    data_from_image = get_data(surf_img_1d)
    data_from_polydata = get_data(surf_img_1d.data)
    assert_array_equal(data_from_image, data_from_polydata)


@pytest.mark.parametrize("ensure_finite", [True, False])
def test_get_data_ensure_finite(ensure_finite):
    """Check get data can deal with non finite values."""
    img = _surf_img_1d()
    img.data.parts["left"][1] = np.nan
    img.data.parts["left"][2] = np.inf

    if ensure_finite is True:
        with pytest.warns(RuntimeWarning, match="Non-finite values detected."):
            data_from_image = get_data(img, ensure_finite=ensure_finite)
        assert np.all(np.isfinite(data_from_image))
    else:
        data_from_image = get_data(img, ensure_finite=ensure_finite)
        assert np.logical_not(np.all(np.isfinite(data_from_image)))


def test_check_surf_img(surf_img_1d, surf_img_2d):
    """Check that surface image are properly validated."""
    check_surf_img(surf_img_1d)
    check_surf_img(surf_img_2d())

    data = {
        part: np.empty(0).reshape((surf_img_1d.data.parts[part].shape[0], 0))
        for part in surf_img_1d.data.parts
    }
    imgs = SurfaceImage(surf_img_1d.mesh, data)
    with pytest.raises(ValueError, match="empty"):
        check_surf_img(imgs)


def test_check_surf_img_dtype(surf_img_1d):
    """Check dtype of SurfaceImage can be set at init.

    Check private attribute _dtype of PolyData is set.
    """
    data = {
        "left": np.ones(surf_img_1d.data.parts["left"].shape, dtype="float32"),
        "right": np.ones(surf_img_1d.data.parts["right"].shape, dtype="int32"),
    }
    new_img = SurfaceImage(surf_img_1d.mesh, data, dtype=np.int32)

    assert new_img.data._dtype == np.int32

    for k in surf_img_1d.data.parts:
        assert new_img.data.parts[k].dtype != surf_img_1d.data.parts[k].dtype
        assert new_img.data.parts[k].dtype == np.int32


def test_check_surf_img_dtype_error(surf_img_1d):
    """Check that both hemispheres must have same dtype."""
    data = {
        "left": np.ones(surf_img_1d.data.parts["left"].shape, dtype="float32"),
        "right": np.ones(surf_img_1d.data.parts["right"].shape, dtype="int32"),
    }

    with pytest.raises(TypeError, match=r"All parts should have same dtype."):
        SurfaceImage(surf_img_1d.mesh, data)


# TODO check that clusters with same number of faces do not get same label


def test_compute_adjacency_matrix(surf_mesh):
    """Check basic content of an adjacency matrix.

    - should be a square matrix determined by number of edges in mesh
    - number of actually connected faces will actually depend on the
      size of the mesh so it's very much hard coded for the mesh used here.
    """
    adjacency_matrix = compute_adjacency_matrix(surf_mesh.parts["left"])
    assert adjacency_matrix.shape == (4, 4)
    assert np.sum(np.sum(adjacency_matrix)) == 12

    adjacency_matrix = compute_adjacency_matrix(surf_mesh.parts["right"])
    assert adjacency_matrix.shape == (5, 5)
    assert np.sum(np.sum(adjacency_matrix)) == 18


@pytest.mark.parametrize(
    "mask, expected_n_clusters",
    [
        ([False, False, False, False], 0),
        ([True, False, False, False], 1),
        ([True, True, True, True], 1),
    ],
)
def test_find_surface_clusters_4_faces(mask, expected_n_clusters, surf_mesh):
    clusters, _ = find_surface_clusters(surf_mesh.parts["left"], mask)
    assert len(clusters) == expected_n_clusters


@pytest.mark.parametrize(
    "mask, expected_n_clusters",
    [
        ([False, False, False, False, False], 0),
        ([True, False, False, False, False], 1),
        ([False, True, False, True, False], 1),
        ([True, True, True, True, True], 1),
    ],
)
def test_find_surface_clusters_5_faces(mask, expected_n_clusters, surf_mesh):
    clusters, _ = find_surface_clusters(surf_mesh.parts["right"], mask)
    assert len(clusters) == expected_n_clusters


def test_at_least_2d_does_not_modify_input(surf_img_1d):
    """Check at_least_2d returns 2D data and leaves its input unchanged."""
    n_vertices = surf_img_1d.shape[0]
    parts_shapes = {k: v.shape for k, v in surf_img_1d.data.parts.items()}
    assert len(surf_img_1d.shape) == 1

    img_2d = at_least_2d(surf_img_1d)

    assert img_2d.shape == (n_vertices, 1)
    assert surf_img_1d.shape == (n_vertices,)
    assert {
        k: v.shape for k, v in surf_img_1d.data.parts.items()
    } == parts_shapes

    data_2d = at_least_2d(surf_img_1d.data)

    assert data_2d.shape == (n_vertices, 1)
    assert surf_img_1d.data.shape == (n_vertices,)
