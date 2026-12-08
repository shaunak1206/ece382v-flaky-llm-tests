import os
from unittest import mock

import pytest

from bruker2nifti import converter
from bruker2nifti.converter import Bruker2Nifti


@pytest.fixture
def study_dirs(tmp_path):
    pfi = tmp_path / "input_study"
    pfo = tmp_path / "output_root"
    pfi.mkdir()
    pfo.mkdir()
    return str(pfi), str(pfo)


@pytest.fixture
def mocks(monkeypatch):
    m = {
        "get_list_scans": mock.MagicMock(return_value=["1", "2"]),
        "get_subject_name": mock.MagicMock(return_value="John Doe"),
        "bruker_read_files": mock.MagicMock(
            return_value={"ACQ_sw_version": ["PV-6.0"]}
        ),
        "scan2struct": mock.MagicMock(return_value={"dummy": True}),
        "write_struct": mock.MagicMock(),
    }
    for name, obj in m.items():
        monkeypatch.setattr(converter, name, obj)
    return m


def make_converter(study_dirs, study_name="study1"):
    pfi, pfo = study_dirs
    return Bruker2Nifti(pfi, pfo, study_name=study_name)


def test_init_stores_paths_and_name(study_dirs, mocks):
    pfi, pfo = study_dirs
    bru = Bruker2Nifti(pfi, pfo, study_name="study1")
    assert bru.pfo_study_bruker_input == pfi
    assert bru.pfo_study_nifti_output == pfo
    assert bru.study_name == "study1"


def test_init_default_settings(study_dirs, mocks):
    bru = make_converter(study_dirs)
    assert bru.nifti_version == 1
    assert bru.qform_code == 1
    assert bru.sform_code == 2
    assert bru.save_human_readable is True
    assert bru.save_b0_if_dwi is True
    assert bru.correct_slope is True
    assert bru.correct_offset is True
    assert bru.sample_upside_down is False
    assert bru.frame_body_as_frame_head is False
    assert bru.get_acqp is False
    assert bru.get_method is False
    assert bru.get_reco is False
    assert bru.scans_list == ["1", "2"]
    assert bru.verbose == 1


def test_init_raises_when_input_folder_missing(tmp_path, mocks):
    pfo = tmp_path / "out"
    pfo.mkdir()
    with pytest.raises(IOError, match="Input folder does not exist"):
        Bruker2Nifti(str(tmp_path / "missing"), str(pfo), study_name="s")


def test_init_raises_when_output_folder_missing(tmp_path, mocks):
    pfi = tmp_path / "in"
    pfi.mkdir()
    with pytest.raises(IOError, match="Output folder does not exist"):
        Bruker2Nifti(str(pfi), str(tmp_path / "missing"), study_name="s")


def test_init_raises_when_no_scans_found(study_dirs, mocks):
    mocks["get_list_scans"].return_value = []
    pfi, pfo = study_dirs
    with pytest.raises(IOError, match="No scans found"):
        Bruker2Nifti(pfi, pfo, study_name="s")


def test_init_derives_study_name_from_subject_when_none(study_dirs, mocks):
    mocks["get_subject_name"].return_value = "Study-01 (A)"
    pfi, pfo = study_dirs
    bru = Bruker2Nifti(pfi, pfo)
    mocks["get_subject_name"].assert_called_once_with(pfi)
    assert bru.study_name == "Study01A"


def test_init_keeps_explicit_study_name(study_dirs, mocks):
    bru = make_converter(study_dirs, study_name="my_study")
    mocks["get_subject_name"].assert_not_called()
    assert bru.study_name == "my_study"


def test_init_builds_new_names_for_each_scan(study_dirs, mocks):
    bru = make_converter(study_dirs, study_name="study1")
    assert bru.list_new_name_each_scan == ["study1_1", "study1_2"]


def test_explore_study_keeps_matching_custom_names(study_dirs, mocks):
    bru = make_converter(study_dirs)
    bru.list_new_name_each_scan = ["alpha", "beta"]
    bru.explore_study()
    assert bru.list_new_name_each_scan == ["alpha", "beta"]


def test_explore_study_raises_on_mismatched_names_length(study_dirs, mocks):
    bru = make_converter(study_dirs)
    bru.scans_list = ["1", "2"]
    bru.list_new_name_each_scan = ["only_one"]
    with pytest.raises(IOError, match="does not have the same amount of scans"):
        bru.explore_study()


def test_show_study_structure_raises_when_input_missing(study_dirs, mocks):
    bru = make_converter(study_dirs)
    bru.pfo_study_bruker_input = os.path.join(study_dirs[0], "gone")
    with pytest.raises(IOError, match="Input folder does not exist"):
        bru.show_study_structure()


def test_show_study_structure_prints_scans_and_version(study_dirs, mocks, capsys):
    bru = make_converter(study_dirs)
    bru.show_study_structure()
    out = capsys.readouterr().out
    assert "List of scans: ['1', '2']" in out
    assert "Version: PV-6.0" in out


def test_show_study_structure_reads_acqp_of_first_scan(study_dirs, mocks):
    pfi, _ = study_dirs
    bru = make_converter(study_dirs)
    bru.show_study_structure()
    mocks["bruker_read_files"].assert_called_once_with(
        "acqp", os.path.join(pfi, "1")
    )


def test_convert_scan_raises_when_input_missing(study_dirs, mocks, tmp_path):
    bru = make_converter(study_dirs)
    with pytest.raises(IOError, match="Input folder does not exist"):
        bru.convert_scan(str(tmp_path / "nope"), str(tmp_path / "out"))
    mocks["scan2struct"].assert_not_called()


def test_convert_scan_creates_output_folder_by_default(study_dirs, mocks, tmp_path):
    bru = make_converter(study_dirs)
    pfi_scan = tmp_path / "scan"
    pfi_scan.mkdir()
    pfo_out = tmp_path / "new_out"
    bru.convert_scan(str(pfi_scan), str(pfo_out))
    assert pfo_out.is_dir()


def test_convert_scan_does_not_create_output_when_flag_false(
    study_dirs, mocks, tmp_path
):
    bru = make_converter(study_dirs)
    pfi_scan = tmp_path / "scan"
    pfi_scan.mkdir()
    pfo_out = tmp_path / "never_created"
    bru.convert_scan(
        str(pfi_scan), str(pfo_out), create_output_folder_if_not_exists=False
    )
    assert not pfo_out.exists()


def test_convert_scan_raises_if_output_exists_and_create_flag_true(
    study_dirs, mocks, tmp_path
):
    bru = make_converter(study_dirs)
    pfi_scan = tmp_path / "scan"
    pfi_scan.mkdir()
    pfo_out = tmp_path / "existing"
    pfo_out.mkdir()
    with pytest.raises(FileExistsError):
        bru.convert_scan(str(pfi_scan), str(pfo_out))


def test_convert_scan_passes_settings_to_scan2struct(study_dirs, mocks, tmp_path):
    bru = make_converter(study_dirs)
    bru.sample_upside_down = True
    bru.get_method = True
    bru.correct_offset = False
    pfi_scan = tmp_path / "scan"
    pfi_scan.mkdir()
    bru.convert_scan(
        str(pfi_scan), str(tmp_path / "out"), create_output_folder_if_not_exists=True
    )
    mocks["scan2struct"].assert_called_once_with(
        str(pfi_scan),
        correct_slope=True,
        correct_offset=False,
        sample_upside_down=True,
        nifti_version=1,
        qform_code=1,
        sform_code=2,
        get_acqp=False,
        get_method=True,
        get_reco=False,
        frame_body_as_frame_head=False,
    )


def test_convert_scan_writes_struct_with_file_name(study_dirs, mocks, tmp_path):
    bru = make_converter(study_dirs)
    bru.verbose = 2
    pfi_scan = tmp_path / "scan"
    pfi_scan.mkdir()
    pfo_out = str(tmp_path / "out")
    bru.convert_scan(
        str(pfi_scan), pfo_out, nifti_file_name="my_file"
    )
    mocks["write_struct"].assert_called_once_with(
        {"dummy": True},
        pfo_out,
        fin_scan="my_file",
        save_human_readable=True,
        save_b0_if_dwi=True,
        verbose=2,
    )


def test_convert_scan_skips_write_when_struct_is_none(study_dirs, mocks, tmp_path):
    mocks["scan2struct"].return_value = None
    bru = make_converter(study_dirs)
    pfi_scan = tmp_path / "scan"
    pfi_scan.mkdir()
    bru.convert_scan(str(pfi_scan), str(tmp_path / "out"))
    mocks["write_struct"].assert_not_called()


def test_convert_creates_study_folder_and_converts_each_scan(
    study_dirs, mocks
):
    pfi, pfo = study_dirs
    bru = make_converter(study_dirs, study_name="study1")
    bru.convert()
    study_out = os.path.join(pfo, "study1")
    assert os.path.isdir(study_out)
    assert os.path.isdir(os.path.join(study_out, "study1_1"))
    assert os.path.isdir(os.path.join(study_out, "study1_2"))
    assert mocks["scan2struct"].call_count == 2
    called_inputs = [c.args[0] for c in mocks["scan2struct"].call_args_list]
    assert called_inputs == [os.path.join(pfi, "1"), os.path.join(pfi, "2")]
    fin_names = [c.kwargs["fin_scan"] for c in mocks["write_struct"].call_args_list]
    assert fin_names == ["study1_1", "study1_2"]


def test_convert_raises_if_study_output_already_exists(study_dirs, mocks):
    _, pfo = study_dirs
    os.makedirs(os.path.join(pfo, "study1"))
    bru = make_converter(study_dirs, study_name="study1")
    with pytest.raises(FileExistsError):
        bru.convert()
    mocks["scan2struct"].assert_not_called()
