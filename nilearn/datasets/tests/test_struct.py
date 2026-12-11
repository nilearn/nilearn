"""Test the datasets module."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from nibabel import Nifti1Image
from sklearn.utils import Bunch

from nilearn.datasets._utils import zenodo_url
from nilearn.datasets.struct import (
    FSAVERAGE5_PATH,
    _apply_mesh_mapping,
    _get_mesh_mapping,
    fetch_icbm152_2009,
    fetch_icbm152_brain_gm_mask,
    fetch_oasis_vbm,
    fetch_surf_fsaverage,
    load_fsaverage,
    load_fsaverage_data,
    load_mni152_brain_mask,
    load_mni152_gm_mask,
    load_mni152_gm_template,
    load_mni152_template,
    load_mni152_wm_mask,
    load_mni152_wm_template,
)
from nilearn.datasets.tests._testing import (
    check_fetcher_verbosity,
    check_type_fetcher,
    dict_to_archive,
)
from nilearn.surface import PolyMesh, SurfaceImage


def test_fetch_icbm152_2009(tmp_path, request_mocker, capsys):
    """Test that fetch_icbm152_2009 returns the expected file paths."""
    dataset = fetch_icbm152_2009(data_dir=str(tmp_path), verbose=0)

    check_type_fetcher(dataset)
    assert isinstance(dataset.csf, str)
    assert isinstance(dataset.eye_mask, str)
    assert isinstance(dataset.face_mask, str)
    assert isinstance(dataset.gm, str)
    assert isinstance(dataset.mask, str)
    assert isinstance(dataset.pd, str)
    assert isinstance(dataset.t1, str)
    assert isinstance(dataset.t2, str)
    assert isinstance(dataset.t2_relax, str)
    assert isinstance(dataset.wm, str)
    assert request_mocker.url_count == 1

    check_fetcher_verbosity(fetch_icbm152_2009, capsys, data_dir=tmp_path)


def _make_oasis_data(dartel=True):
    n_subjects = 458
    prefix = "mwrc" if dartel else "mwc"
    ids = pd.DataFrame(
        {"ID": [f"OAS1_{i:04}_MR1" for i in range(1, n_subjects)]}
    ).to_csv(index=False, sep="\t")
    data = {"oasis_cross-sectional.csv": ids, "data_usage_agreement.txt": ""}
    path_pattern = str(
        Path(
            "OAS1_{subj:04}_MR1",
            "{prefix}{kind}OAS1_{subj:04}_MR1_mpr_anon_fslswapdim_bet.nii.gz",
        )
    )
    for i in range(1, n_subjects):
        for kind in [1, 2]:
            data[path_pattern.format(subj=i, kind=kind, prefix=prefix)] = ""
    return dict_to_archive(data)


@pytest.mark.single_process
def test_fetch_oasis_vbm(tmp_path, request_mocker, capsys):
    """Test fetching OASIS VBM dataset with dartel version."""
    request_mocker.url_mapping["*archive_dartel.tgz*"] = _make_oasis_data()

    dataset = fetch_oasis_vbm(data_dir=str(tmp_path), verbose=0)

    check_type_fetcher(dataset)
    assert len(dataset.gray_matter_maps) == 403
    assert len(dataset.white_matter_maps) == 403
    assert isinstance(dataset.gray_matter_maps[0], str)
    assert isinstance(dataset.white_matter_maps[0], str)
    assert isinstance(dataset.ext_vars, pd.DataFrame)
    assert isinstance(dataset.data_usage_agreement, str)
    assert request_mocker.url_count == 1

    selected_dataset = fetch_oasis_vbm(
        n_subjects=(2, 4), data_dir=str(tmp_path), verbose=0
    )
    assert selected_dataset.gray_matter_maps == [
        dataset.gray_matter_maps[1],
        dataset.gray_matter_maps[3],
    ]
    assert selected_dataset.white_matter_maps == [
        dataset.white_matter_maps[1],
        dataset.white_matter_maps[3],
    ]
    assert len(selected_dataset.ext_vars) == 2

    check_fetcher_verbosity(fetch_oasis_vbm, capsys, data_dir=tmp_path)


@pytest.mark.single_process
def test_fetch_oasis_vbm_dartel_false(tmp_path, request_mocker, capsys):
    """Test fetching OASIS VBM dataset without dartel version."""
    request_mocker.url_mapping["*archive.tgz*"] = _make_oasis_data(False)

    dataset = fetch_oasis_vbm(
        data_dir=str(tmp_path), dartel_version=False, verbose=0
    )

    check_type_fetcher(dataset)
    assert len(dataset.gray_matter_maps) == 415
    assert len(dataset.white_matter_maps) == 415
    assert isinstance(dataset.gray_matter_maps[0], str)
    assert isinstance(dataset.white_matter_maps[0], str)
    assert isinstance(dataset.ext_vars, pd.DataFrame)
    assert isinstance(dataset.data_usage_agreement, str)
    assert request_mocker.url_count == 1

    check_fetcher_verbosity(
        fetch_oasis_vbm, capsys, data_dir=tmp_path, dartel_version=False
    )


@pytest.mark.parametrize(
    "func",
    [
        load_mni152_brain_mask,
        load_mni152_gm_mask,
        load_mni152_gm_template,
        load_mni152_template,
        load_mni152_wm_mask,
        load_mni152_wm_template,
    ],
)
@pytest.mark.parametrize("resolution", [None, 2])
def test_load_mni152(func, resolution):
    """Test that MNI152 loaders return an image with the expected shape."""
    img = func(resolution=resolution)

    assert isinstance(img, Nifti1Image)

    check_type_fetcher(img)

    if resolution is None:
        expected_shape = (197, 233, 189)
        expected_zooms = (1.0, 1.0, 1.0)
    elif resolution == 2:
        expected_shape = (99, 117, 95)
        expected_zooms = (2.0, 2.0, 2.0)

    assert img.shape == expected_shape
    assert img.header.get_zooms() == expected_zooms


def test_fetch_icbm152_brain_gm_mask(tmp_path):
    """Test that fetch_icbm152_brain_gm_mask returns a grey matter mask."""
    dataset = fetch_icbm152_2009(data_dir=str(tmp_path), verbose=0)
    load_mni152_template(resolution=2).to_filename(dataset.gm)
    grey_matter_img = fetch_icbm152_brain_gm_mask(
        data_dir=str(tmp_path), verbose=0
    )

    check_type_fetcher(grey_matter_img)
    assert isinstance(grey_matter_img, Nifti1Image)


@pytest.mark.parametrize(
    "mesh, fs_url",
    [
        ("fsaverage3", zenodo_url(23242166, "fsaverage3.tar.gz")),
        ("fsaverage4", zenodo_url(23696293, "fsaverage4.tar.gz")),
        ("fsaverage5", None),
        ("fsaverage6", zenodo_url(24533968, "fsaverage6.tar.gz")),
        ("fsaverage7", zenodo_url(24534012, "fsaverage7.tar.gz")),
        ("fsaverage", zenodo_url(24534012, "fsaverage7.tar.gz")),
    ],
)
def test_fetch_surf_fsaverage(mesh, tmp_path, request_mocker, fs_url):
    """Test nilearn.datasets.fetch_surf_fsaverage for all meshes.

    The mocked archives contain actual gifti files (from fsaverage5),
    as fsaverage3 and fsaverage4 meshes are loaded to check
    the order of their vertices.
    """
    # Define attribute list that nilearn meshs should contain
    # (each attribute should eventually map to a _.gii.gz file
    # named after the attribute)
    mesh_attributes = {
        f"{part}_{side}"
        for part in [
            "area",
            "curv",
            "flat",
            "infl",
            "pial",
            "sphere",
            "sulc",
            "thick",
            "white",
        ]
        for side in ["left", "right"]
    }

    # Mock with actual url
    if fs_url is not None:
        request_mocker.url_mapping[fs_url] = dict_to_archive(
            {
                f"{name}.gii.gz": FSAVERAGE5_PATH / f"{name}.gii.gz"
                for name in mesh_attributes
            }
        )

    dataset = fetch_surf_fsaverage(mesh, data_dir=str(tmp_path))

    check_type_fetcher(dataset)

    assert mesh_attributes.issubset(set(dataset.keys()))


def test_fetch_load_fsaverage():
    """Check that PolyMesh are returned."""
    result = load_fsaverage()
    check_type_fetcher(result)
    assert isinstance(result, Bunch)
    assert isinstance(result.pial, PolyMesh)
    nb_vertices_fsaverage5 = 10242
    assert result["pial"].parts["left"].n_vertices == nb_vertices_fsaverage5
    assert result.pial.parts["left"].n_vertices == nb_vertices_fsaverage5


def test_load_fsaverage_data_smoke():
    """Test that load_fsaverage_data returns a SurfaceImage."""
    assert isinstance(load_fsaverage_data(), SurfaceImage)


def test_load_fsaverage_data_errors():
    """Give incorrect value argument."""
    with pytest.raises(ValueError, match="'mesh_type' must be one of"):
        load_fsaverage_data(mesh_type="foo")
    with pytest.raises(ValueError, match="'data_type' must be one of"):
        load_fsaverage_data(data_type="foo")


def test_get_mesh_mapping():
    """Test nilearn.datasets.struct._get_mesh_mapping."""
    arr = np.array(
        [
            [-38.7, -19.3, 67.2],
            [-9.7, -9.2, 46.6],
            [-24.0, 43.1, 23.9],
            [-59.9, 0.0, 9.0],
            [-50.6, -49.4, 47.8],
            [-16.7, -69.1, 61.3],
            [-20.2, -62.7, 6.2],
            [-2.5, 9.4, -4.6],
            [-29.0, 23.4, -6.7],
            [-54.5, -22.9, -6.7],
            [-36.6, -87.1, -1.8],
        ]
    )

    arr2 = np.array(
        [
            [-38.7, -19.3, 67.2],
            [-16.7, -69.1, 61.3],
            [-9.7, -9.2, 46.6],
            [-24.0, 43.1, 23.9],
            [-59.9, 0.0, 9.0],
            [-50.6, -49.4, 47.8],
            [-36.6, -87.1, -1.8],
            [-20.2, -62.7, 6.2],
            [-2.5, 9.4, -4.6],
            [-29.0, 23.4, -6.7],
            [-54.5, -22.9, -6.7],
            [-35.2, -25.0, -25.6],
            [-55.2, -7.4, 38.7],
            [-38.6, 23.4, 24.3],
            [-30.0, 11.1, 56.6],
            [-49.8, -28.2, 53.7],
        ]
    )

    mapping = _get_mesh_mapping(arr, arr2)

    assert np.array_equal(
        mapping, np.array([0, 5, 1, 2, 3, 4, 10, 6, 7, 8, 9])
    )


def test_apply_mesh_mapping():
    """Test nilearn.datasets.struct._apply_mesh_mapping."""
    mapping = [0, 5, 1, 2, 3, 4, 10, 6, 7, 8, 9]

    arr = np.array(
        [
            [-38.7, -19.3, 67.2],
            [-9.7, -9.2, 46.6],
            [-24.0, 43.1, 23.9],
            [-59.9, 0.0, 9.0],
            [-50.6, -49.4, 47.8],
            [-16.7, -69.1, 61.3],
            [-20.2, -62.7, 6.2],
            [-2.5, 9.4, -4.6],
            [-29.0, 23.4, -6.7],
            [-54.5, -22.9, -6.7],
            [-36.6, -87.1, -1.8],
        ]
    )

    reordered, _ = _apply_mesh_mapping(mapping, arr, None)

    assert np.array_equal(
        reordered,
        np.array(
            [
                [-38.7, -19.3, 67.2],
                [-16.7, -69.1, 61.3],
                [-9.7, -9.2, 46.6],
                [-24.0, 43.1, 23.9],
                [-59.9, 0.0, 9.0],
                [-50.6, -49.4, 47.8],
                [-36.6, -87.1, -1.8],
                [-20.2, -62.7, 6.2],
                [-2.5, 9.4, -4.6],
                [-29.0, 23.4, -6.7],
                [-54.5, -22.9, -6.7],
            ]
        ),
    )
