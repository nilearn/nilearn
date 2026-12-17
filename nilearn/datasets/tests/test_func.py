"""Test the datasets module."""

import json
import re
import shutil
import tempfile
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests
from nibabel import Nifti1Image
from sklearn.utils import Bunch

from nilearn._utils.data_gen import create_fake_bids_dataset
from nilearn.datasets import fetch_development_fmri, func
from nilearn.datasets._utils import (
    PACKAGE_DIRECTORY,
    _validate_subjects,
    get_dataset_dir,
)
from nilearn.datasets.tests._testing import (
    check_fetcher_verbosity,
    check_type_fetcher,
    dict_to_archive,
    list_to_archive,
)
from nilearn.datasets.tests.conftest import Response
from nilearn.image import load_img


def test_is_valid_path():
    assert func._is_valid_path(path="foo", index=["foo"], verbose=1)
    assert not func._is_valid_path(path="bar", index=["foo"], verbose=1)


@pytest.mark.parametrize(
    "fn",
    [
        func.fetch_localizer_first_level,
        func.fetch_miyawaki2008,
    ],
)
def test_func_fetcher_generic(fn, capsys):
    """Run some generic checks on fetchers.

    - Return a Bunch with characteristics checked by check_type_fetcher.
    - Default verbosity == 1
    - Verbose 0 is quiet
    """
    data = fn()
    assert isinstance(data, Bunch)
    check_type_fetcher(data)

    check_fetcher_verbosity(fn, capsys)

    data = fn(verbose=1)


def _load_localizer_index():
    data_dir = Path(__file__).parent / "data"
    with (data_dir / "localizer_index.json").open() as of:
        localizer_template = json.load(of)
    localizer_index = {}
    for idx in range(1, 95):
        sid = f"S{idx:02}"
        localizer_index.update(
            {key.format(sid): uuid.uuid4().hex for key in localizer_template}
        )
    localizer_index["/localizer/phenotype/behavioural.tsv"] = uuid.uuid4().hex
    localizer_index["/localizer/participants.tsv"] = uuid.uuid4().hex
    tsv_files = {
        "/localizer/phenotype/behavioural.tsv": pd.read_csv(
            data_dir / "localizer_behavioural.tsv", sep="\t"
        )
    }
    tsv_files["/localizer/participants.tsv"] = pd.read_csv(
        data_dir / "localizer_participants.tsv", sep="\t"
    )
    return localizer_index, tsv_files


@pytest.fixture()
def localizer_mocker(request_mocker) -> None:
    """Mock the index for localizer dataset."""
    index, tsv_files = _load_localizer_index()
    request_mocker.url_mapping["https://osf.io/hwbm2/download"] = json.dumps(
        index
    )
    for k, v in tsv_files.items():
        request_mocker.url_mapping[f"*{index[k][1:]}?"] = v.to_csv(
            index=False, sep="\t"
        )


def _make_haxby_subject_data(match, response):  # noqa: ARG001
    sub_files = [
        "bold.nii.gz",
        "labels.txt",
        "mask4_vt.nii.gz",
        "mask8b_face_vt.nii.gz",
        "mask8b_house_vt.nii.gz",
        "mask8_face_vt.nii.gz",
        "mask8_house_vt.nii.gz",
        "anat.nii.gz",
    ]
    return list_to_archive(Path(match.group(1), f) for f in sub_files)


@pytest.mark.parametrize("n_subjects", [None, 7])
def test_fetch_haxby_more_than_6(tmp_path, request_mocker, n_subjects):
    """Test edge cases to extend coverage."""
    request_mocker.url_mapping[re.compile(r".*(subj\d).*\.tar\.gz")] = (
        _make_haxby_subject_data
    )
    func.fetch_haxby(data_dir=tmp_path, n_subjects=n_subjects)


def test_fetch_haxby(tmp_path, request_mocker, capsys):
    request_mocker.url_mapping[re.compile(r".*(subj\d).*\.tar\.gz")] = (
        _make_haxby_subject_data
    )
    for i in range(1, 6):
        haxby = func.fetch_haxby(data_dir=tmp_path, n_subjects=[i], verbose=0)
        # subject_data + (md5 + mask if first subj)

        assert isinstance(haxby, Bunch)
        check_type_fetcher(haxby)

        assert request_mocker.url_count == i + 2
        assert len(haxby.func) == 1
        assert len(haxby.anat) == 1
        assert len(haxby.session_target) == 1
        assert haxby.mask is not None
        assert len(haxby.mask_vt) == 1
        assert len(haxby.mask_face) == 1
        assert len(haxby.mask_house) == 1
        assert len(haxby.mask_face_little) == 1
        assert len(haxby.mask_house_little) == 1

    check_fetcher_verbosity(func.fetch_haxby, capsys, data_dir=tmp_path)


def test_fetch_haxby_subject_with_list(tmp_path, request_mocker):
    # subjects with list
    subjects = [1, 2, 6]
    request_mocker.url_mapping[re.compile(r".*(subj\d).*\.tar\.gz")] = (
        _make_haxby_subject_data
    )
    request_mocker.url_mapping[re.compile(r".*stimuli.*")] = list_to_archive(
        [Path("stimuli", "README")]
    )

    haxby = func.fetch_haxby(
        data_dir=tmp_path, n_subjects=subjects, fetch_stimuli=True, verbose=0
    )

    assert len(haxby.func) == len(subjects)
    assert len(haxby.mask_house_little) == len(subjects)
    assert len(haxby.anat) == len(subjects)
    assert haxby.anat[2] is None
    assert isinstance(haxby.mask, str)
    assert len(haxby.mask_face) == len(subjects)
    assert len(haxby.session_target) == len(subjects)
    assert len(haxby.mask_vt) == len(subjects)
    assert len(haxby.mask_face_little) == len(subjects)
    assert "stimuli" in haxby


def test_fetch_haxby_subject_with_tuple(tmp_path, request_mocker):
    request_mocker.url_mapping[re.compile(r".*(subj\d).*\.tar\.gz")] = (
        _make_haxby_subject_data
    )

    haxby = func.fetch_haxby(data_dir=tmp_path, n_subjects=(1, 2), verbose=0)

    assert len(haxby.func) == 2


@pytest.mark.parametrize("subjects", [None, (1, 2)])
def test_fetch_haxby_deprecated_subjects(tmp_path, request_mocker, subjects):
    request_mocker.url_mapping[re.compile(r".*(subj\d).*\.tar\.gz")] = (
        _make_haxby_subject_data
    )

    with pytest.warns(FutureWarning, match='parameter "subjects"'):
        haxby = func.fetch_haxby(
            data_dir=tmp_path, subjects=subjects, verbose=0
        )

    expected_subjects = 6 if subjects is None else len(subjects)
    assert len(haxby.func) == expected_subjects


def test_fetch_haxby_error(tmp_path):
    with pytest.raises(TypeError, match="'subject id' must be of type"):
        func.fetch_haxby(data_dir=tmp_path, n_subjects=["a"])

    with pytest.raises(ValueError, match="'subject id' must be one of"):
        func.fetch_haxby(data_dir=tmp_path, n_subjects=[8])


def _adhd_example_subject(match, request):  # noqa: ARG001
    contents = [
        Path("data", match.group(1), match.expand(r"\1_regressors.csv")),
        Path(
            "data",
            match.group(1),
            match.expand(r"\1_rest_tshift_RPI_voreg_mni.nii.gz"),
        ),
    ]
    return list_to_archive(contents)


def _adhd_metadata():
    sub1 = [3902469, 7774305, 3699991]
    sub2 = [
        2014113,
        4275075,
        1019436,
        3154996,
        3884955,
        27034,
        4134561,
        27018,
        6115230,
        27037,
        8409791,
        27011,
    ]
    sub3 = [
        3007585,
        8697774,
        9750701,
        10064,
        21019,
        10042,
        10128,
        2497695,
        4164316,
        1552181,
        4046678,
        23012,
    ]
    sub4 = [
        1679142,
        1206380,
        23008,
        4016887,
        1418396,
        2950754,
        3994098,
        3520880,
        1517058,
        9744150,
        1562298,
        3205761,
        3624598,
    ]
    subs = pd.DataFrame({"Subject": sub1 + sub2 + sub3 + sub4})
    tmp = "ADHD200_40subs_motion_parameters_and_phenotypics.csv"
    return dict_to_archive({tmp: subs.to_csv(index=False)})


@pytest.mark.parametrize("subjects", [None, 9999])
def test_fetch_adhd_edge_cases(tmp_path, request_mocker, subjects):
    request_mocker.url_mapping["*metadata.tgz"] = _adhd_metadata()
    request_mocker.url_mapping[re.compile(r".*adhd40_([0-9]+)\.tgz")] = (
        _adhd_example_subject
    )
    func.fetch_adhd(
        data_dir=tmp_path, n_subjects=subjects, verbose=0, url=None
    )


@pytest.mark.parametrize("n_subjects", [12, 40])
def test_fetch_adhd(tmp_path, request_mocker, capsys, n_subjects):
    request_mocker.url_mapping["*metadata.tgz"] = _adhd_metadata()
    request_mocker.url_mapping[re.compile(r".*adhd40_([0-9]+)\.tgz")] = (
        _adhd_example_subject
    )
    adhd = func.fetch_adhd(data_dir=tmp_path, n_subjects=n_subjects, verbose=0)

    assert isinstance(adhd, Bunch)
    check_type_fetcher(adhd)
    assert len(adhd.func) == n_subjects
    assert len(adhd.confounds) == n_subjects
    assert len(adhd.phenotypic) == n_subjects
    assert request_mocker.url_count == n_subjects + 1  # Subjects + phenotypic

    check_fetcher_verbosity(
        func.fetch_adhd, capsys, n_subjects=1, data_dir=tmp_path
    )


@pytest.mark.parametrize("n_subjects", [[1, 3], (1, 3)])
def test_fetch_adhd_subject_selection(tmp_path, request_mocker, n_subjects):
    request_mocker.url_mapping["*metadata.tgz"] = _adhd_metadata()
    request_mocker.url_mapping[re.compile(r".*adhd40_([0-9]+)\.tgz")] = (
        _adhd_example_subject
    )

    adhd = func.fetch_adhd(data_dir=tmp_path, n_subjects=n_subjects, verbose=0)

    expected_ids = [func.adhd_ids()[index] for index in (0, 2)]
    assert [Path(path).parent.name for path in adhd.func] == expected_ids
    assert len(adhd.phenotypic) == 2


def test_miyawaki2008(tmp_path, request_mocker, capsys):
    dataset = func.fetch_miyawaki2008(data_dir=tmp_path, verbose=0)

    assert len(dataset.func) == 32
    assert len(dataset.label) == 32
    assert isinstance(dataset.mask, str)
    assert len(dataset.mask_roi) == 38
    assert isinstance(dataset.background, str)
    assert request_mocker.url_count == 1

    check_fetcher_verbosity(func.fetch_miyawaki2008, capsys, data_dir=tmp_path)


def test_fetch_localizer_contrasts_errors(
    tmp_path,
    localizer_mocker,  # noqa: ARG001
):
    with pytest.raises(TypeError, match="should be a list of strings"):
        func.fetch_localizer_contrasts(
            "checkerboard",
            n_subjects=2,
            data_dir=tmp_path,
        )
    with pytest.raises(
        ValueError, match="following contrasts are not available"
    ):
        func.fetch_localizer_contrasts(
            ["foo"],
            n_subjects=2,
            data_dir=tmp_path,
        )


@pytest.mark.parametrize("subjects", [None, 9999])
def test_fetch_localizer_contrasts_edge_cases(
    tmp_path,
    localizer_mocker,  # noqa: ARG001
    subjects,
):
    func.fetch_localizer_contrasts(
        ["checkerboard"], n_subjects=subjects, data_dir=tmp_path
    )


def test_fetch_localizer_contrasts(tmp_path, localizer_mocker, capsys):  # noqa: ARG001
    dataset = func.fetch_localizer_contrasts(
        ["checkerboard"], n_subjects=2, data_dir=tmp_path
    )

    check_type_fetcher(dataset)
    assert not hasattr(dataset, "anats")
    assert not hasattr(dataset, "tmaps")
    assert not hasattr(dataset, "masks")
    assert isinstance(dataset.cmaps[0], str)
    assert isinstance(dataset.ext_vars, pd.DataFrame)
    assert len(dataset.cmaps) == 2
    assert len(dataset["ext_vars"]) == 2

    check_fetcher_verbosity(
        func.fetch_localizer_contrasts,
        capsys,
        contrasts=["checkerboard"],
        n_subjects=1,
        data_dir=tmp_path,
    )


def test_fetch_localizer_contrasts_multiple_contrasts(
    tmp_path,
    localizer_mocker,  # noqa: ARG001
):
    dataset = func.fetch_localizer_contrasts(
        ["checkerboard", "horizontal checkerboard"],
        n_subjects=2,
        data_dir=tmp_path,
    )

    assert isinstance(dataset.ext_vars, pd.DataFrame)
    assert isinstance(dataset.cmaps[0], str)
    assert len(dataset.cmaps) == 2 * 2  # two contrasts are fetched
    assert len(dataset["ext_vars"]) == 2


def test_fetch_localizer_contrasts_get_all(tmp_path, localizer_mocker):  # noqa: ARG001
    # all get_*=True
    dataset = func.fetch_localizer_contrasts(
        ["checkerboard"],
        n_subjects=1,
        data_dir=tmp_path,
        get_anats=True,
        get_masks=True,
        get_tmaps=True,
    )

    assert isinstance(dataset.ext_vars, pd.DataFrame)
    assert isinstance(dataset.anats[0], str)
    assert isinstance(dataset.cmaps[0], str)
    assert isinstance(dataset.masks[0], str)
    assert isinstance(dataset.tmaps[0], str)
    assert len(dataset["ext_vars"]) == 1
    assert len(dataset.anats) == 1
    assert len(dataset.cmaps) == 1
    assert len(dataset.masks) == 1
    assert len(dataset.tmaps) == 1


@pytest.mark.parametrize("n_subjects", [[2, 3, 5], (2, 3, 5)])
def test_fetch_localizer_contrasts_list_subjects(
    tmp_path,
    localizer_mocker,  # noqa: ARG001
    n_subjects,
):
    # grab a given list of subjects
    dataset2 = func.fetch_localizer_contrasts(
        ["checkerboard"], n_subjects=n_subjects, data_dir=tmp_path
    )

    assert len(dataset2["ext_vars"]) == 3
    assert len(dataset2.cmaps) == 3
    assert list(dataset2["ext_vars"]["participant_id"].values) == [
        "S02",
        "S03",
        "S05",
    ]


@pytest.mark.parametrize("subjects", [[], (), [0], [95]])
def test_fetch_localizer_contrasts_invalid_subjects(subjects):
    with pytest.raises(ValueError):
        func.fetch_localizer_contrasts(["checkerboard"], n_subjects=subjects)


def test_fetch_localizer_calculation_task(tmp_path, localizer_mocker):  # noqa: ARG001
    # TODO (nilearn >= 0.17.0) remove the test with the function
    with pytest.warns(
        FutureWarning, match="will be removed in Nilearn 0.17.0"
    ):
        dataset = func.fetch_localizer_calculation_task(
            n_subjects=2, data_dir=tmp_path, verbose=1
        )

    assert isinstance(dataset, Bunch)
    check_type_fetcher(dataset)
    assert isinstance(dataset.ext_vars, pd.DataFrame)
    assert isinstance(dataset.cmaps[0], str)
    assert len(dataset["ext_vars"]) == 2
    assert len(dataset.cmaps) == 2


def test_fetch_localizer_button_task(tmp_path, localizer_mocker, capsys):  # noqa : ARG001
    # TODO (nilearn >= 0.17.0) remove the test with the function
    # Disabled: cannot be tested without actually fetching covariates CSV file
    # Only one subject
    with pytest.warns(
        FutureWarning, match="will be removed in Nilearn 0.17.0"
    ):
        dataset = func.fetch_localizer_button_task(
            data_dir=tmp_path, verbose=1
        )

    assert isinstance(dataset, Bunch)

    assert isinstance(dataset.tmaps, list)
    assert isinstance(dataset.anats, list)

    assert len(dataset.tmaps) == 1
    assert len(dataset.anats) == 1

    assert isinstance(dataset.tmap, str)
    assert isinstance(dataset.anat, str)

    with pytest.warns(
        FutureWarning, match="will be removed in Nilearn 0.17.0"
    ):
        check_fetcher_verbosity(
            func.fetch_localizer_button_task, capsys, data_dir=tmp_path
        )


@pytest.mark.parametrize("quality_checked", [False, True])
def test_fetch_abide_pcp(tmp_path, request_mocker, quality_checked, capsys):
    n_subjects = 800
    ids = list(range(n_subjects))
    filenames = ["no_filename"] * n_subjects
    filenames[::2] = ["filename"] * (n_subjects // 2)
    qc_rater_1 = ["OK"] * n_subjects
    qc_rater_1[::4] = ["fail"] * (n_subjects // 4)
    pheno = pd.DataFrame(
        {
            "subject_id": ids,
            "FILE_ID": filenames,
            "qc_rater_1": qc_rater_1,
            "qc_anat_rater_2": qc_rater_1,
            "qc_func_rater_2": qc_rater_1,
            "qc_anat_rater_3": qc_rater_1,
            "qc_func_rater_3": qc_rater_1,
        },
        columns=[
            "subject_id",
            "FILE_ID",
            "qc_rater_1",
            "qc_anat_rater_2",
            "qc_func_rater_2",
            "qc_anat_rater_3",
            "qc_func_rater_3",
        ],
    )
    request_mocker.url_mapping["*rocessed1.csv"] = pheno.to_csv(index=False)

    # All subjects
    dataset = func.fetch_abide_pcp(
        data_dir=tmp_path, quality_checked=quality_checked, verbose=0
    )
    div = 4 if quality_checked else 2

    assert isinstance(dataset, Bunch)

    check_type_fetcher(dataset)

    assert len(dataset.func_preproc) == n_subjects / div

    # Smoke test using only a string, rather than a list of strings
    dataset = func.fetch_abide_pcp(
        data_dir=tmp_path,
        quality_checked=quality_checked,
        verbose=0,
        derivatives="func_preproc",
    )

    selected_dataset = func.fetch_abide_pcp(
        data_dir=tmp_path,
        n_subjects=(1, 3),
        quality_checked=quality_checked,
        verbose=0,
    )
    expected_indices = dataset.phenotypic.iloc[[0, 2]].index.tolist()
    assert selected_dataset.phenotypic.index.tolist() == expected_indices

    check_fetcher_verbosity(
        func.fetch_abide_pcp,
        capsys,
        data_dir=tmp_path,
        quality_checked=quality_checked,
        derivatives="func_preproc",
    )


def test_load_mixed_gambles(rng, affine_eye):
    n_trials = 48
    for n_subjects in [1, 5, 16]:
        zmaps = [
            Nifti1Image(rng.standard_normal((3, 4, 5, n_trials)), affine_eye)
            for _ in range(n_subjects)
        ]
        zmaps, gain, _ = func._load_mixed_gambles(zmaps)

        assert len(zmaps) == n_subjects * n_trials
        assert len(zmaps) == len(gain)


@pytest.mark.parametrize("n_subjects", [1, 5, 16])
def test_fetch_mixed_gambles(tmp_path, n_subjects, capsys):
    mgambles = func.fetch_mixed_gambles(
        n_subjects=n_subjects,
        data_dir=tmp_path,
        return_raw_data=True,
    )
    datasetdir = tmp_path / "jimura_poldrack_2012_zmaps"

    assert mgambles["zmaps"][0] == str(
        datasetdir / "zmaps" / "sub001_zmaps.nii.gz"
    )
    assert len(mgambles["zmaps"]) == n_subjects

    assert isinstance(mgambles, Bunch)
    check_type_fetcher(mgambles)

    check_fetcher_verbosity(
        func.fetch_mixed_gambles,
        capsys,
        n_subjects=n_subjects,
        return_raw_data=True,
        data_dir=tmp_path,
    )


@pytest.mark.parametrize("n_subjects", [[2, 4], (2, 4)])
def test_fetch_mixed_gambles_subject_selection(tmp_path, n_subjects):
    mgambles = func.fetch_mixed_gambles(
        n_subjects=n_subjects,
        data_dir=tmp_path,
        return_raw_data=True,
    )

    assert [Path(path).name for path in mgambles.zmaps] == [
        "sub002_zmaps.nii.gz",
        "sub004_zmaps.nii.gz",
    ]
    assert mgambles.subject_id["subject_id"].unique().tolist() == [1, 3]


def test_check_parameters_megatrawls_datasets():
    # testing whether the function raises the same error message
    # if invalid input parameters are provided
    message = "'{0}' must be one of"

    for invalid_input_dim in [1, 5, 30]:
        with pytest.raises(
            ValueError,
            match=message.format("dimensionality", invalid_input_dim),
        ):
            func.fetch_megatrawls_netmats(dimensionality=invalid_input_dim)

    for invalid_input_timeserie in ["asdf", "time", "st2"]:
        with pytest.raises(
            ValueError,
            match=message.format("timeseries", invalid_input_timeserie),
        ):
            func.fetch_megatrawls_netmats(timeseries=invalid_input_timeserie)

    for invalid_output_name in ["net1", "net2"]:
        with pytest.raises(
            ValueError, match=message.format("matrices", invalid_output_name)
        ):
            func.fetch_megatrawls_netmats(matrices=invalid_output_name)


def test_fetch_megatrawls_netmats(tmp_path, capsys):
    # smoke test to see that files are fetched and read properly
    # since we are loading data present in it
    for file, folder in zip(
        ["Znet2.txt", "Znet1.txt"],
        [
            "3T_Q1-Q6related468_MSMsulc_d100_ts3",
            "3T_Q1-Q6related468_MSMsulc_d300_ts2",
        ],
        strict=False,
    ):
        files_dir = tmp_path / "Megatrawls" / folder
        files_dir.mkdir(parents=True, exist_ok=True)
        with (files_dir / file).open("w") as net_file:
            net_file.write("  1  2\n  2  3")

    dataset = func.fetch_megatrawls_netmats(data_dir=tmp_path)

    assert isinstance(dataset, Bunch)

    check_type_fetcher(dataset)

    # expected number of returns in output name should be equal
    assert len(dataset) == 5
    # check if returned bunch should not be empty
    # dimensions
    assert dataset.dimensions != ""
    # timeseries
    assert dataset.timeseries != ""
    # matrices
    assert dataset.matrices != ""
    # correlation matrices
    assert isinstance(dataset.correlation_matrices, pd.DataFrame)

    # check if input provided for dimensions, timeseries, matrices to be same
    # to user settings
    dataset = func.fetch_megatrawls_netmats(
        data_dir=tmp_path,
        dimensionality=300,
        timeseries="multiple_spatial_regression",
        matrices="full_correlation",
    )
    check_type_fetcher(dataset)
    assert dataset.dimensions == 300
    assert dataset.timeseries == "multiple_spatial_regression"
    assert dataset.matrices == "full_correlation"

    check_fetcher_verbosity(
        func.fetch_megatrawls_netmats, capsys, data_dir=tmp_path
    )


def test_fetch_surf_nki_enhanced(tmp_path, request_mocker, capsys):
    ids = np.asarray(
        [
            "A00028185",
            "A00035827",
            "A00037511",
            "A00039431",
            "A00033747",
            "A00035840",
            "A00038998",
            "A00035072",
            "A00037112",
            "A00039391",
        ],
        dtype="U9",
    )
    age = np.ones(len(ids), dtype="<f8")
    hand = np.asarray(len(ids) * ["x"], dtype="U1")
    sex = np.asarray(len(ids) * ["x"], dtype="U1")
    pheno_data = pd.DataFrame(
        OrderedDict([("id", ids), ("age", age), ("hand", hand), ("sex", sex)])
    )
    request_mocker.url_mapping["*pheno_nki_nilearn.csv"] = pheno_data.to_csv(
        index=False
    )
    nki_data = func.fetch_surf_nki_enhanced(data_dir=tmp_path)

    assert isinstance(nki_data, Bunch)
    check_type_fetcher(nki_data)
    assert len(nki_data.func_left) == 10
    assert len(nki_data.func_right) == 10
    assert isinstance(nki_data.phenotypic, pd.DataFrame)
    assert nki_data.phenotypic.shape == (9, 4)

    selected_data = func.fetch_surf_nki_enhanced(
        n_subjects=(2, 3), data_dir=tmp_path
    )
    assert [Path(path).parent.name for path in selected_data.func_left] == [
        func.nki_ids()[1],
        func.nki_ids()[2],
    ]
    assert selected_data.phenotypic.shape == (2, 4)

    check_fetcher_verbosity(
        func.fetch_surf_nki_enhanced, capsys, data_dir=tmp_path
    )


def test_load_nki_error():
    """Give incorrect mesh_type argument."""
    with pytest.raises(ValueError, match="'mesh_type' must be one of"):
        func.load_nki(mesh_type="foo")


def _mock_participants_data(n_ids=5):
    """Maximum 8 ids are allowed to mock."""
    ids = [
        "sub-pixar052",
        "sub-pixar073",
        "sub-pixar074",
        "sub-pixar110",
        "sub-pixar042",
        "sub-pixar109",
        "sub-pixar068",
        "sub-pixar007",
    ][:n_ids]
    age = np.ones(len(ids))
    age_group = len(ids) * ["2yo"]
    child_adult = [["child", "adult"][i % 2] for i in range(n_ids)]
    gender = len(ids) * ["m"]
    handedness = len(ids) * ["r"]
    participants = pd.DataFrame(
        OrderedDict(
            [
                ("participant_id", ids),
                ("Age", age),
                ("AgeGroup", age_group),
                ("Child_Adult", child_adult),
                ("Gender", gender),
                ("Handedness", handedness),
            ]
        )
    )
    return participants


def _mock_development_confounds():
    keep_confounds = [
        "trans_x",
        "trans_y",
        "trans_z",
        "rot_x",
        "rot_y",
        "rot_z",
        "framewise_displacement",
        "a_comp_cor_00",
        "a_comp_cor_01",
        "a_comp_cor_02",
        "a_comp_cor_03",
        "a_comp_cor_04",
        "a_comp_cor_05",
        "csf",
        "white_matter",
    ]
    other_confounds = ["some_confound"] * 13
    confounds = keep_confounds + other_confounds
    return pd.DataFrame(np.ones((10, len(confounds))), columns=confounds)


def test_fetch_development_fmri_participants(tmp_path, request_mocker):
    mock_participants = _mock_participants_data()
    request_mocker.url_mapping["https://osf.io/yr3av/download"] = (
        mock_participants.to_csv(index=False, sep="\t")
    )
    participants = func._fetch_development_fmri_participants(
        data_path=tmp_path, url=None, verbose=1
    )

    assert isinstance(participants, pd.DataFrame)
    assert participants.shape == (5, 6)


def test_fetch_development_fmri_functional(tmp_path):
    mock_participants = _mock_participants_data(n_ids=8)
    funcs, confounds = func._fetch_development_fmri_functional(
        mock_participants, data_path=tmp_path, url=None, resume=True, verbose=1
    )

    assert len(funcs) == 8
    assert len(confounds) == 8


def test_fetch_development_fmri(tmp_path, request_mocker, capsys):
    """Test for fetch_development_fmri."""
    mock_participants = _mock_participants_data()
    request_mocker.url_mapping["*"] = _mock_development_confounds().to_csv(
        index=False, sep="\t"
    )
    request_mocker.url_mapping["https://osf.io/yr3av/download"] = (
        mock_participants.to_csv(index=False, sep="\t")
    )

    data = fetch_development_fmri(n_subjects=2, data_dir=tmp_path)

    assert isinstance(data, Bunch)
    check_type_fetcher(data)
    assert len(data.func) == 2
    assert len(data.confounds) == 2
    assert isinstance(data.phenotypic, pd.DataFrame)
    assert data.phenotypic.shape == (2, 6)

    selected_data = fetch_development_fmri(
        n_subjects=(1, 3), data_dir=tmp_path
    )
    assert selected_data.phenotypic["participant_id"].tolist() == [
        mock_participants.iloc[0]["participant_id"],
        mock_participants.iloc[2]["participant_id"],
    ]

    check_fetcher_verbosity(
        func.fetch_development_fmri, capsys, n_subjects=1, data_dir=tmp_path
    )


def test_fetch_development_fmri_n_confounds(request_mocker):
    """Check number of confounds returned by fetch_development_fmri."""
    mock_participants = _mock_participants_data()
    request_mocker.url_mapping["*"] = _mock_development_confounds().to_csv(
        index=False, sep="\t"
    )
    request_mocker.url_mapping["https://osf.io/yr3av/download"] = (
        mock_participants.to_csv(index=False, sep="\t")
    )

    data = fetch_development_fmri(n_subjects=2)

    # check reduced confounds
    confounds = np.genfromtxt(data.confounds[0], delimiter="\t")

    assert len(confounds[0]) == 15

    # check full confounds
    data = fetch_development_fmri(n_subjects=2, reduce_confounds=False)
    confounds = np.genfromtxt(data.confounds[0], delimiter="\t")

    assert len(confounds[0]) == 28


def test_fetch_development_fmri_phenotype(request_mocker):
    """Check phenotype returned by fetch_development_fmri."""
    mock_participants = _mock_participants_data()
    request_mocker.url_mapping["*"] = _mock_development_confounds().to_csv(
        index=False, sep="\t"
    )
    request_mocker.url_mapping["https://osf.io/yr3av/download"] = (
        mock_participants.to_csv(index=False, sep="\t")
    )

    # check first subject is an adult
    data = fetch_development_fmri(n_subjects=1)
    age_group = data.phenotypic["Child_Adult"].to_list()[0]

    assert age_group == "adult"

    # check one of each age group returned if n_subject == 2
    # and age_group == 'both
    data = fetch_development_fmri(n_subjects=2, age_group="both")
    age_group = data.phenotypic["Child_Adult"]

    assert all(age_group == ["adult", "child"])

    # check first subject is an child if requested with age_group
    data = fetch_development_fmri(n_subjects=1, age_group="child")
    age_group = data.phenotypic["Child_Adult"][0]

    assert age_group == "child"

    # check age_group
    data = fetch_development_fmri(n_subjects=2, age_group="child")

    assert all(x == "child" for x in data.phenotypic["Child_Adult"])


def test_fetch_development_fmri_invalid_n_subjects():
    max_subjects = 155
    n_subjects = _validate_subjects(n_subjects=None, max_subjects=max_subjects)

    assert n_subjects == tuple(range(max_subjects))
    with pytest.warns(UserWarning, match="Wrong value for n_subjects"):
        _validate_subjects(
            n_subjects=156,
            max_subjects=max_subjects,
            warning_message=(
                "Wrong value for n_subjects. "
                "The maximum value (for age_group=adult) "
                "will be used instead: n_subjects=155."
            ),
        )


def test_fetch_development_fmri_exception():
    with pytest.raises(ValueError, match="'age_group' must be one of"):
        func._filter_func_regressors_by_participants(
            participants="junk", age_group="junk for test"
        )


# datasets tests originally belonging to nistats follow

datadir = PACKAGE_DIRECTORY / "data"


def test_select_from_index():
    dataset_version = "ds000030_R1.0.4"
    data_prefix = (
        f"{dataset_version.split('_')[0]}/{dataset_version}/uncompressed"
    )
    # Prepare url files for subject and filter tests
    urls = [
        f"{data_prefix}/{f}"
        for f in [
            "stuff.html",
            "sub-xxx.html",
            "sub-yyy.html",
            "sub-xxx/ses-01_task-rest.txt",
            "sub-xxx/ses-01_task-other.txt",
            "sub-xxx/ses-02_task-rest.txt",
            "sub-xxx/ses-02_task-other.txt",
            "sub-yyy/ses-01.txt",
            "sub-yyy/ses-02.txt",
        ]
    ]

    # Only 1 subject and not subject specific files get downloaded
    new_urls = func.select_from_index(urls, n_subjects=1)

    assert len(new_urls) == 6
    assert data_prefix + "/sub-yyy.html" not in new_urls

    # 2 subjects and not subject specific files get downloaded
    new_urls = func.select_from_index(urls, n_subjects=2)

    assert len(new_urls) == 9
    assert data_prefix + "/sub-yyy.html" in new_urls

    # Select an exact subject by its one-based index.
    new_urls = func.select_from_index(urls, n_subjects=(2,))

    assert len(new_urls) == 4
    assert data_prefix + "/sub-xxx.html" not in new_urls
    assert data_prefix + "/sub-yyy.html" in new_urls

    # ALL subjects and not subject specific files get downloaded
    new_urls = func.select_from_index(urls, n_subjects=None)

    assert len(new_urls) == 9

    # test inclusive filters. Only files with task-rest
    new_urls = func.select_from_index(urls, inclusion_filters=["*task-rest*"])

    assert len(new_urls) == 2
    assert data_prefix + "/stuff.html" not in new_urls

    # test exclusive filters. only files without ses-01
    new_urls = func.select_from_index(urls, exclusion_filters=["*ses-01*"])

    assert len(new_urls) == 6
    assert data_prefix + "/stuff.html" in new_urls

    # test filter combination. only files with task-rest and without ses-01
    new_urls = func.select_from_index(
        urls, inclusion_filters=["*task-rest*"], exclusion_filters=["*ses-01*"]
    )

    assert len(new_urls) == 1
    assert data_prefix + "/sub-xxx/ses-02_task-rest.txt" in new_urls


def test_fetch_ds000030_urls():
    with tempfile.TemporaryDirectory() as tmpdir:
        subdir_names = ["ds000030", "ds000030_R1.0.4", "uncompressed"]
        tmp_list = []
        for subdir in subdir_names:
            tmp_list.append(subdir)
            subdirpath = Path(tmpdir, *tmp_list)
            subdirpath.mkdir()

        filepath = subdirpath / "urls.json"
        mock_json_content = ["junk1", "junk2"]
        with filepath.open("w") as f:
            json.dump(mock_json_content, f)

        # fetch_ds000030_urls should retrieve the appropriate URLs
        urls_path, urls = func.fetch_ds000030_urls(data_dir=tmpdir)

        assert urls_path == str(filepath)
        assert urls == mock_json_content


def test_fetch_openneuro_dataset(tmp_path):
    dataset_version = "ds000030_R1.0.4"
    data_prefix = (
        f"{dataset_version.split('_')[0]}/{dataset_version}/uncompressed"
    )
    data_dir = get_dataset_dir(data_prefix, data_dir=tmp_path)
    url_file = data_dir / "urls.json"

    # Prepare url files for subject and filter tests
    urls = [
        f"https://example.com/{data_prefix}/stuff.html",
        f"https://example.com/{data_prefix}/sub-xxx.html",
        f"https://example.com/{data_prefix}/sub-yyy.html",
        f"https://example.com/{data_prefix}/sub-xxx/ses-01_task-rest.txt",
        f"https://example.com/{data_prefix}/sub-xxx/ses-01_task-other.txt",
        f"https://example.com/{data_prefix}/sub-xxx/ses-02_task-rest.txt",
        f"https://example.com/{data_prefix}/sub-xxx/ses-02_task-other.txt",
        f"https://example.com/{data_prefix}/sub-yyy/ses-01.txt",
        f"https://example.com/{data_prefix}/sub-yyy/ses-02.txt",
    ]
    with url_file.open("w") as f:
        json.dump(urls, f)

    # Only 1 subject and not subject specific files get downloaded
    datadir, dl_files = func.fetch_openneuro_dataset(
        urls, tmp_path, dataset_version
    )

    # https://github.com/nilearn/nilearn/issues/6388
    assert datadir == str(data_dir)
    assert isinstance(dl_files, list)
    assert len(dl_files) == 9

    # Try downloading a different dataset without providing URLs
    # This should raise a warning and download ds000030.
    with pytest.warns(
        UserWarning,
        match='Downloading "ds000030_R1.0.4".',
    ):
        _, urls = func.fetch_openneuro_dataset(
            urls=None,
            data_dir=tmp_path,
            dataset_version="ds500_v2",
        )


@pytest.mark.parametrize(
    "dataset_version, url_root",
    [
        ("ds000114", "https://s3.amazonaws.com/openneuro.org"),
        (
            "ds000114-fmriprep",
            "https://openneuro-derivatives.s3.amazonaws.com/fmriprep",
        ),
    ],
)
def test_fetch_openneuro_dataset_no_version(
    tmp_path, dataset_version, url_root
):
    """Check URLs with the current OpenNeuro layout, without version."""
    file_path = "sub-01/ses-test/func/sub-01_ses-test_events.tsv"

    data_dir, files = func.fetch_openneuro_dataset(
        [f"{url_root}/{dataset_version}/{file_path}"],
        tmp_path,
        dataset_version,
    )

    assert data_dir == str(tmp_path / dataset_version)
    assert files == [str(tmp_path / dataset_version / file_path)]
    assert Path(files[0]).is_file()


def test_fetch_openneuro_dataset_no_version_errors(tmp_path):
    """Check that a raw dataset name does not match its derivatives."""
    urls = ["https://example.com/fmriprep/ds000114-fmriprep/sub-01/file.tsv"]
    with pytest.raises(ValueError, match="This indicates that the URLs"):
        func.fetch_openneuro_dataset(urls, tmp_path, "ds000114")


def test_fetch_openneuro_dataset_errors(tmp_path):
    dataset_version = "ds000030_R1.0.4"
    # URLs do not contain the data_prefix, which should raise a ValueError
    urls = [
        "https://example.com/stuff.html",
        "https://example.com/sub-yyy/ses-01.txt",
    ]
    with pytest.raises(ValueError, match="This indicates that the URLs"):
        func.fetch_openneuro_dataset(urls, tmp_path, dataset_version)


def test_fetch_localizer(tmp_path):
    dataset = func.fetch_localizer_first_level(data_dir=tmp_path)

    assert isinstance(dataset["events"], str)
    assert isinstance(dataset.epi_img, str)


@pytest.mark.single_process
def test_fetch_language_localizer_demo_dataset(tmp_path, capsys):
    data_dir = tmp_path
    expected_data_dir = tmp_path / "fMRI-language-localizer-demo-dataset"
    contents_dir = Path(__file__).parent / "data" / "archive_contents"
    contents_list_file = contents_dir / "language_localizer.txt"
    with contents_list_file.open() as f:
        expected_files = [
            str(expected_data_dir / file_path.strip())
            for file_path in f.readlines()[1:]
        ]

    bunch = func.fetch_language_localizer_demo_dataset(data_dir)

    assert isinstance(bunch, Bunch)
    check_type_fetcher(bunch)
    assert bunch.data_dir == str(expected_data_dir)
    assert bunch.func == sorted(expected_files)

    check_fetcher_verbosity(
        func.fetch_language_localizer_demo_dataset, capsys, data_dir=tmp_path
    )


def test_fetch_language_localizer_demo_dataset_backup(
    tmp_path, request_mocker
):
    """Use backup URL if the connection drops during the main download."""

    class InterruptedResponse(Response):
        def iter_content(self, chunk_size=8):  # noqa: ARG002
            yield b"partial"
            raise requests.ConnectionError("connection dropped")

    request_mocker.url_mapping["*zenodo.org*"] = InterruptedResponse(
        b"partial content", "https://zenodo.org"
    )
    request_mocker.url_mapping["*osf.io/nh987*"] = list_to_archive(
        ["dataset_description.json", Path("derivatives", "README")]
    )

    bunch = func.fetch_language_localizer_demo_dataset(tmp_path, verbose=0)

    # no partial file must be left
    dataset_dir = tmp_path / "fMRI-language-localizer-demo-dataset"
    assert bunch.func == [
        str(dataset_dir / "dataset_description.json"),
        str(dataset_dir / "derivatives" / "README"),
    ]


def test_fetch_language_localizer_demo_dataset_partial_download(tmp_path):
    """Download data if folder only contains an interrupted download."""
    dataset_dir = tmp_path / "fMRI-language-localizer-demo-dataset"
    partial_file = dataset_dir / "some_hash" / "content.part"
    partial_file.parent.mkdir(parents=True)
    partial_file.write_bytes(b"partial")

    bunch = func.fetch_language_localizer_demo_dataset(tmp_path, verbose=0)

    assert (dataset_dir / "derivatives").is_dir()
    assert str(partial_file) not in bunch.func


def test_download_spm_auditory_data(tmp_path, request_mocker):
    request_mocker.url_mapping[re.compile(r".*MoAEpilot.bids.zip")] = (
        list_to_archive([Path("spm_auditory", "MoAEpilot", "README.txt")])
    )
    func._download_spm_auditory_data(data_dir=tmp_path, verbose=0)

    assert (tmp_path / "spm_auditory" / "MoAEpilot" / "README.txt").exists()


def test_fetch_spm_auditory(tmp_path, capsys):
    create_fake_bids_dataset(
        base_dir=tmp_path,
        n_sub=1,
        n_ses=0,
        tasks=["auditory"],
        n_runs=[1],
        with_derivatives=False,
    )
    data_dir = tmp_path / "spm_auditory" / "MoAEpilot"
    shutil.move(tmp_path / "bids_dataset", data_dir)

    dataset = func.fetch_spm_auditory(data_dir=tmp_path)

    assert isinstance(dataset, Bunch)
    check_type_fetcher(dataset)
    assert isinstance(dataset.anat, str)
    assert isinstance(dataset.events, str)
    assert isinstance(dataset.func[0], str)

    check_fetcher_verbosity(func.fetch_spm_auditory, capsys, data_dir=tmp_path)


def _generate_spm_multimodal(subject_dir=None, n_sessions=2, n_vol=390):
    files = ["sMRI/smri.img"]
    for session in range(n_sessions):
        files.append(f"fMRI/trials_ses{int(session + 1)}.mat")
        files.extend(
            [
                f"fMRI/Session{int(session + 1)}/"
                f"fMETHODS-000{int(session + 5)}-{int(i)}-01.img"
                for i in range(n_vol)
            ]
        )

    if subject_dir is None:
        return list_to_archive(files, archive_format="zip")
    for file_ in files:
        file_ = subject_dir / file_
        file_.parent.mkdir(parents=True, exist_ok=True)
        file_.touch()
    return


@pytest.mark.single_process
def test_fetch_spm_multimodal(tmp_path, capsys):
    subject_dir = tmp_path / "spm_multimodal_fmri" / "sub001"
    _generate_spm_multimodal(subject_dir=subject_dir)

    dataset = func.fetch_spm_multimodal_fmri(data_dir=tmp_path, verbose=0)

    assert isinstance(dataset, Bunch)
    check_type_fetcher(dataset)
    assert isinstance(dataset.anat, str)
    assert isinstance(dataset.func1[0], str)
    assert len(dataset.func1) == 390
    assert isinstance(dataset.func2[0], str)
    assert len(dataset.func2) == 390
    assert dataset.slice_order == "descending"
    assert isinstance(dataset.trials_ses1, str)
    assert isinstance(dataset.trials_ses2, str)

    check_fetcher_verbosity(
        func.fetch_spm_multimodal_fmri, capsys, data_dir=tmp_path
    )


@pytest.mark.single_process
def test_fetch_spm_multimodal_missing_data(tmp_path, request_mocker):
    request_mocker.url_mapping[re.compile(r".*multimodal_.*mri.zip")] = (
        _generate_spm_multimodal()
    )

    subject_id = "sub001"
    subject_dir = tmp_path / "spm_multimodal_fmri" / subject_id

    dataset = func.fetch_spm_multimodal_fmri(data_dir=tmp_path)
    assert (subject_dir / "fMRI").exists()
    assert (subject_dir / "sMRI").exists()
    assert isinstance(dataset, Bunch)
    check_type_fetcher(dataset)
    assert isinstance(dataset.anat, str)
    assert isinstance(dataset.func1[0], str)
    assert len(dataset.func1) == 390
    assert isinstance(dataset.func2[0], str)
    assert len(dataset.func2) == 390
    assert dataset.slice_order == "descending"
    assert isinstance(dataset.trials_ses1, str)
    assert isinstance(dataset.trials_ses2, str)


def test_fiac(tmp_path, capsys):
    # Create dummy 'files'
    fiac_dir = (
        tmp_path / "fiac_nilearn.glm" / "nipy-data-0.2" / "data" / "fiac"
    )
    fiac0_dir = fiac_dir / "fiac0"
    fiac0_dir.mkdir(parents=True)
    for run in [1, 2]:
        # glob func data for run + 1
        (fiac0_dir / f"run{int(run)}.nii.gz").touch()

        X = np.ones((2, 2))
        conditions = [b"cdt_1", b"cdt_2"]
        np.savez(
            fiac0_dir / f"run{int(run)}_design.npz", X=X, conditions=conditions
        )

    (fiac0_dir / "mask.nii.gz").touch()

    dataset = func.fetch_fiac_first_level(data_dir=tmp_path)

    assert isinstance(dataset, Bunch)
    check_type_fetcher(dataset)
    assert isinstance(dataset.func1, str)
    assert isinstance(dataset.func2, str)
    assert isinstance(dataset.design_matrix1, pd.DataFrame)
    assert isinstance(dataset.design_matrix2, pd.DataFrame)
    assert isinstance(dataset.mask, str)

    check_fetcher_verbosity(
        func.fetch_fiac_first_level, capsys, data_dir=tmp_path
    )


def test_load_sample_motor_activation_image():
    path_img = func.load_sample_motor_activation_image()

    check_type_fetcher(path_img)
    assert Path(path_img).exists()
    assert load_img(path_img)
