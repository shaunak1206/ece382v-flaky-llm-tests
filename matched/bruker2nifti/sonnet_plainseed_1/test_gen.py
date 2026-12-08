import os
from unittest import mock

import pytest

from bruker2nifti.converter import Bruker2Nifti

MOD = "bruker2nifti.converter"


@pytest.fixture
def dirs(tmp_path):
    inp = tmp_path / "bruker_in"
    out = tmp_path / "nifti_out"
    inp.mkdir()
    out.mkdir()
    return str(inp), str(out)


def make(dirs, scans=("1", "2"), subject="Subj", **kwargs):
    inp, out = dirs
    with mock.patch(MOD + ".get_list_scans", return_value=list(scans)), mock.patch(
        MOD + ".get_subject_name", return_value=subject
    ):
        return Bruker2Nifti(inp, out, **kwargs)


def test_init_missing_input_folder_raises(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(IOError):
        Bruker2Nifti(str(tmp_path / "missing"), str(out))


def test_init_missing_output_folder_raises(tmp_path):
    inp = tmp_path / "in"
    inp.mkdir()
    with pytest.raises(IOError):
        Bruker2Nifti(str(inp), str(tmp_path / "missing"))


def test_default_settings(dirs):
    b = make(dirs)
    assert b.nifti_version == 1
    assert b.qform_code == 1
    assert b.sform_code == 2
    assert b.save_human_readable is True
    assert b.save_b0_if_dwi is True
    assert b.correct_slope is True
    assert b.correct_offset is True
    assert b.sample_upside_down is False
    assert b.frame_body_as_frame_head is False
    assert b.get_acqp is False
    assert b.get_method is False
    assert b.get_reco is False
    assert b.verbose == 1


def test_explore_fills_scans_and_default_names(dirs):
    inp, out = dirs
    with mock.patch(MOD + ".get_list_scans", return_value=["3", "4"]) as gls, mock.patch(
        MOD + ".get_subject_name", return_value="Mouse"
    ):
        b = Bruker2Nifti(inp, out)
    gls.assert_called_once_with(inp, print_structure=False)
    assert b.scans_list == ["3", "4"]
    assert b.study_name == "Mouse"
    assert b.list_new_name_each_scan == ["Mouse_3", "Mouse_4"]


def test_study_name_is_sanitised(dirs):
    b = make(dirs, subject="My Study-1!")
    assert b.study_name == "MyStudy1"
    assert b.list_new_name_each_scan == ["MyStudy1_1", "MyStudy1_2"]


def test_given_study_name_is_kept(dirs):
    inp, out = dirs
    with mock.patch(MOD + ".get_list_scans", return_value=["1"]), mock.patch(
        MOD + ".get_subject_name"
    ) as gsn:
        b = Bruker2Nifti(inp, out, study_name="custom")
    gsn.assert_not_called()
    assert b.study_name == "custom"
    assert b.list_new_name_each_scan == ["custom_1"]


def test_no_scans_found_raises(dirs):
    inp, out = dirs
    with mock.patch(MOD + ".get_list_scans", return_value=[]), mock.patch(
        MOD + ".get_subject_name", return_value="x"
    ):
        with pytest.raises(IOError):
            Bruker2Nifti(inp, out)


def test_explore_name_list_length_mismatch_raises(dirs):
    b = make(dirs)
    b.list_new_name_each_scan = ["only_one"]
    with pytest.raises(IOError):
        b.explore_study()


def test_explore_matching_custom_names_kept(dirs):
    b = make(dirs)
    b.list_new_name_each_scan = ["a", "b"]
    b.explore_study()
    assert b.list_new_name_each_scan == ["a", "b"]
    assert b.scans_list == ["1", "2"]


def test_show_study_structure_missing_input_raises(dirs):
    b = make(dirs)
    b.pfo_study_bruker_input = os.path.join(dirs[0], "nonexistent")
    with pytest.raises(IOError):
        b.show_study_structure()


def test_show_study_structure_prints_info(dirs, capsys):
    b = make(dirs)
    with mock.patch(MOD + ".get_list_scans", return_value=["1", "2"]), mock.patch(
        MOD + ".bruker_read_files", return_value={"ACQ_sw_version": ["PV 6.0"]}
    ) as brf:
        b.show_study_structure()
    captured = capsys.readouterr().out
    assert "List of scans" in captured
    assert "PV 6.0" in captured
    assert brf.call_args[0][0] == "acqp"
    assert brf.call_args[0][1] == os.path.join(dirs[0], "1")


def test_convert_scan_missing_input_raises(dirs, tmp_path):
    b = make(dirs)
    with pytest.raises(IOError):
        b.convert_scan(str(tmp_path / "nope"), str(tmp_path / "o"))


def test_convert_scan_creates_output_and_calls_core(dirs, tmp_path):
    b = make(dirs)
    b.correct_slope = False
    b.get_method = True
    b.verbose = 2
    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    out_dir = tmp_path / "converted" 
    fake_struct = {"a": 1}
    with mock.patch(MOD + ".scan2struct", return_value=fake_struct) as s2s, mock.patch(
        MOD + ".write_struct"
    ) as ws:
        b.convert_scan(str(scan_dir), str(out_dir), nifti_file_name="name")
    assert out_dir.is_dir()
    args, kwargs = s2s.call_args
    assert args[0] == str(scan_dir)
    assert kwargs["correct_slope"] is False
    assert kwargs["get_method"] is True
    assert kwargs["get_acqp"] is False
    assert kwargs["nifti_version"] == 1
    assert kwargs["qform_code"] == 1
    assert kwargs["sform_code"] == 2
    wargs, wkwargs = ws.call_args
    assert wargs[0] is fake_struct
    assert wargs[1] == str(out_dir)
    assert wkwargs["fin_scan"] == "name"
    assert wkwargs["verbose"] == 2
    assert wkwargs["save_human_readable"] is True
    assert wkwargs["save_b0_if_dwi"] is True


def test_convert_scan_none_struct_skips_write(dirs, tmp_path):
    b = make(dirs)
    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    with mock.patch(MOD + ".scan2struct", return_value=None), mock.patch(
        MOD + ".write_struct"
    ) as ws:
        b.convert_scan(str(scan_dir), str(tmp_path / "out_scan"))
    ws.assert_not_called()


def test_convert_scan_without_creating_output_folder(dirs, tmp_path):
    b = make(dirs)
    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    out_dir = tmp_path / "not_created"
    with mock.patch(MOD + ".scan2struct", return_value=None):
        b.convert_scan(
            str(scan_dir), str(out_dir), create_output_folder_if_not_exists=False
        )
    assert not out_dir.exists()


def test_convert_scan_existing_output_folder_raises(dirs, tmp_path):
    b = make(dirs)
    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    out_dir = tmp_path / "exists"
    out_dir.mkdir()
    with mock.patch(MOD + ".scan2struct", return_value=None):
        with pytest.raises(OSError):
            b.convert_scan(str(scan_dir), str(out_dir))


def test_convert_creates_study_folder_and_converts_each_scan(dirs):
    inp, out = dirs
    b = make(dirs, scans=("1", "2"), study_name="study")
    with mock.patch.object(Bruker2Nifti, "convert_scan") as cs:
        b.convert()
    study_out = os.path.join(out, "study")
    assert os.path.isdir(study_out)
    assert cs.call_count == 2
    first = cs.call_args_list[0]
    assert first[0][0] == os.path.join(inp, "1")
    assert first[0][1] == os.path.join(study_out, "study_1")
    assert first[1]["nifti_file_name"] == "study_1"
    assert first[1]["create_output_folder_if_not_exists"] is True
    second = cs.call_args_list[1]
    assert second[0][0] == os.path.join(inp, "2")
    assert second[1]["nifti_file_name"] == "study_2"


def test_convert_uses_custom_scan_names(dirs):
    b = make(dirs, scans=("1", "2"), study_name="study")
    b.list_new_name_each_scan = ["x", "y"]
    with mock.patch.object(Bruker2Nifti, "convert_scan") as cs:
        b.convert()
    names = [c[1]["nifti_file_name"] for c in cs.call_args_list]
    assert names == ["x", "y"]


def test_convert_existing_study_folder_raises(dirs):
    b = make(dirs, study_name="study")
    os.makedirs(os.path.join(dirs[1], "study"))
    with mock.patch.object(Bruker2Nifti, "convert_scan") as cs:
        with pytest.raises(OSError):
            b.convert()
    cs.assert_not_called()
