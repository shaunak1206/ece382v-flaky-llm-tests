import os
from unittest import mock

import pytest

import bruker2nifti.converter as conv
from bruker2nifti.converter import Bruker2Nifti


SCANS = ["1", "2"]
SUBJECT = "Subj A (test)"


@pytest.fixture
def dirs(tmp_path):
    inp = tmp_path / "bruker_in"
    out = tmp_path / "nifti_out"
    inp.mkdir()
    out.mkdir()
    return str(inp), str(out)


@pytest.fixture
def getters(monkeypatch):
    """Replace the Bruker file-reading helpers used by converter.py with mocks."""
    mocks = {
        "get_list_scans": mock.MagicMock(return_value=list(SCANS)),
        "get_subject_name": mock.MagicMock(return_value=SUBJECT),
        "bruker_read_files": mock.MagicMock(
            return_value={"ACQ_sw_version": ["PV-6.0.1"]}
        ),
        "scan2struct": mock.MagicMock(return_value=None),
        "write_struct": mock.MagicMock(),
    }
    for name, m in mocks.items():
        monkeypatch.setattr(conv, name, m)
    return mocks


def make_converter(dirs, study_name=None, **kwargs):
    inp, out = dirs
    return Bruker2Nifti(inp, out, study_name=study_name, **kwargs)


# ---------------------------------------------------------------- __init__

def test_init_stores_paths_and_default_settings(dirs, getters):
    bru = make_converter(dirs, study_name="study1")
    assert bru.pfo_study_bruker_input == dirs[0]
    assert bru.pfo_study_nifti_output == dirs[1]
    assert bru.study_name == "study1"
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
    assert bru.verbose == 1


def test_init_raises_when_input_folder_missing(tmp_path, getters):
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(IOError, match="Input folder does not exist"):
        Bruker2Nifti(str(tmp_path / "missing"), str(out))


def test_init_raises_when_output_folder_missing(tmp_path, getters):
    inp = tmp_path / "in"
    inp.mkdir()
    with pytest.raises(IOError, match="Output folder does not exist"):
        Bruker2Nifti(str(inp), str(tmp_path / "missing"))


# ------------------------------------------------------------ explore_study

def test_explore_study_fills_scans_list_from_getter(dirs, getters):
    bru = make_converter(dirs, study_name="s")
    assert bru.scans_list == SCANS
    getters["get_list_scans"].assert_called_once_with(dirs[0], print_structure=False)


def test_explore_study_raises_when_no_scans_found(dirs, getters):
    getters["get_list_scans"].return_value = []
    with pytest.raises(IOError, match="No scans found"):
        make_converter(dirs, study_name="s")


def test_explore_study_derives_study_name_from_subject(dirs, getters):
    bru = make_converter(dirs)
    # "Subj A (test)" -> spaces to underscores -> only alphanumerics kept
    assert bru.study_name == "SubjAtest"
    getters["get_subject_name"].assert_called_once_with(dirs[0])


def test_explore_study_derives_name_when_empty_string_given(dirs, getters):
    bru = make_converter(dirs, study_name="")
    assert bru.study_name == "SubjAtest"


def test_explore_study_keeps_explicit_study_name(dirs, getters):
    bru = make_converter(dirs, study_name="my_study")
    assert bru.study_name == "my_study"
    getters["get_subject_name"].assert_not_called()


def test_explore_study_builds_default_new_names(dirs, getters):
    bru = make_converter(dirs, study_name="study1")
    assert bru.list_new_name_each_scan == ["study1_1", "study1_2"]


def test_explore_study_uses_explicit_scans_list_without_scanning(dirs, getters):
    bru = Bruker2Nifti.__new__(Bruker2Nifti)
    bru.pfo_study_bruker_input, bru.pfo_study_nifti_output = dirs
    bru.study_name = "s"
    bru.scans_list = ["7", "8", "9"]
    bru.list_new_name_each_scan = ["a", "b", "c"]
    bru.explore_study()
    getters["get_list_scans"].assert_not_called()
    assert bru.list_new_name_each_scan == ["a", "b", "c"]


def test_explore_study_raises_on_mismatched_new_names(dirs, getters):
    bru = Bruker2Nifti.__new__(Bruker2Nifti)
    bru.pfo_study_bruker_input, bru.pfo_study_nifti_output = dirs
    bru.study_name = "s"
    bru.scans_list = ["1", "2", "3"]
    bru.list_new_name_each_scan = ["only_one"]
    with pytest.raises(IOError, match="does not have the same amount of scans"):
        bru.explore_study()


# -------------------------------------------------------- show_study_structure

def test_show_study_structure_raises_for_missing_input(tmp_path, dirs, getters):
    bru = make_converter(dirs, study_name="s")
    bru.pfo_study_bruker_input = str(tmp_path / "gone")
    with pytest.raises(IOError, match="Input folder does not exist"):
        bru.show_study_structure()


def test_show_study_structure_prints_scans_and_version(dirs, getters, capsys):
    bru = make_converter(dirs, study_name="s")
    bru.show_study_structure()
    out = capsys.readouterr().out
    assert "Study folder structure" in out
    assert "List of scans" in out
    assert "PV-6.0.1" in out
    getters["bruker_read_files"].assert_called_once_with(
        "acqp", os.path.join(dirs[0], "1")
    )


# ---------------------------------------------------------------- convert_scan

def test_convert_scan_raises_for_missing_input(tmp_path, dirs, getters):
    bru = make_converter(dirs, study_name="s")
    with pytest.raises(IOError, match="Input folder does not exist"):
        bru.convert_scan(str(tmp_path / "nope"), str(tmp_path / "out"))


def test_convert_scan_creates_output_folder_by_default(tmp_path, dirs, getters):
    bru = make_converter(dirs, study_name="s")
    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    target = tmp_path / "new" / "nested"
    bru.convert_scan(str(scan_dir), str(target))
    assert target.is_dir()


def test_convert_scan_does_not_create_output_when_flag_false(tmp_path, dirs, getters):
    bru = make_converter(dirs, study_name="s")
    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    target = tmp_path / "should_not_exist"
    bru.convert_scan(
        str(scan_dir), str(target), create_output_folder_if_not_exists=False
    )
    assert not target.exists()


def test_convert_scan_passes_settings_to_scan2struct(tmp_path, dirs, getters):
    bru = make_converter(dirs, study_name="s")
    bru.correct_slope = False
    bru.sample_upside_down = True
    bru.get_acqp = True
    bru.frame_body_as_frame_head = True
    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    bru.convert_scan(str(scan_dir), str(tmp_path / "o"))
    args, kwargs = getters["scan2struct"].call_args
    assert args == (str(scan_dir),)
    assert kwargs["correct_slope"] is False
    assert kwargs["correct_offset"] is True
    assert kwargs["sample_upside_down"] is True
    assert kwargs["nifti_version"] == 1
    assert kwargs["qform_code"] == 1
    assert kwargs["sform_code"] == 2
    assert kwargs["get_acqp"] is True
    assert kwargs["get_method"] is False
    assert kwargs["get_reco"] is False
    assert kwargs["frame_body_as_frame_head"] is True


def test_convert_scan_writes_struct_when_scan2struct_returns_data(tmp_path, dirs, getters):
    struct = {"header": {}, "img": None}
    getters["scan2struct"].return_value = struct
    bru = make_converter(dirs, study_name="s")
    bru.verbose = 2
    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    out = tmp_path / "out"
    bru.convert_scan(str(scan_dir), str(out), nifti_file_name="final_name")
    getters["write_struct"].assert_called_once_with(
        struct,
        str(out),
        fin_scan="final_name",
        save_human_readable=True,
        save_b0_if_dwi=True,
        verbose=2,
    )


def test_convert_scan_skips_write_when_scan2struct_returns_none(tmp_path, dirs, getters):
    getters["scan2struct"].return_value = None
    bru = make_converter(dirs, study_name="s")
    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    bru.convert_scan(str(scan_dir), str(tmp_path / "out"))
    getters["write_struct"].assert_not_called()


# ---------------------------------------------------------------- convert

def test_convert_creates_study_folder_and_converts_each_scan(dirs, getters):
    bru = make_converter(dirs, study_name="study1")
    bru.convert_scan = mock.MagicMock()
    bru.convert()

    study_out = os.path.join(dirs[1], "study1")
    assert os.path.isdir(study_out)
    assert bru.convert_scan.call_count == 2
    bru.convert_scan.assert_any_call(
        os.path.join(dirs[0], "1"),
        os.path.join(study_out, "study1_1"),
        create_output_folder_if_not_exists=True,
        nifti_file_name="study1_1",
    )
    bru.convert_scan.assert_any_call(
        os.path.join(dirs[0], "2"),
        os.path.join(study_out, "study1_2"),
        create_output_folder_if_not_exists=True,
        nifti_file_name="study1_2",
    )


def test_convert_uses_custom_new_names(dirs, getters):
    bru = Bruker2Nifti.__new__(Bruker2Nifti)
    bru.pfo_study_bruker_input, bru.pfo_study_nifti_output = dirs
    bru.study_name = "st"
    bru.scans_list = ["5"]
    bru.list_new_name_each_scan = ["custom"]
    bru.convert_scan = mock.MagicMock()
    bru.convert()
    bru.convert_scan.assert_called_once_with(
        os.path.join(dirs[0], "5"),
        os.path.join(dirs[1], "st", "custom"),
        create_output_folder_if_not_exists=True,
        nifti_file_name="custom",
    )


def test_convert_raises_if_study_folder_already_exists(dirs, getters):
    bru = make_converter(dirs, study_name="study1")
    os.makedirs(os.path.join(dirs[1], "study1"))
    with pytest.raises(OSError):
        bru.convert()
