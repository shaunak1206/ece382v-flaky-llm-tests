import os
from unittest import mock

import pytest

from bruker2nifti.converter import Bruker2Nifti

MOD = "bruker2nifti.converter"


@pytest.fixture
def dirs(tmp_path):
    inp = tmp_path / "input"
    out = tmp_path / "output"
    inp.mkdir()
    out.mkdir()
    return str(inp), str(out)


def make_converter(dirs, scans=("1", "2"), subject="Subject One", **kwargs):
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
    b = make_converter(dirs)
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


def test_scans_list_filled_from_study(dirs):
    b = make_converter(dirs, scans=["3", "4", "5"])
    assert b.scans_list == ["3", "4", "5"]


def test_no_scans_found_raises(dirs):
    inp, out = dirs
    with mock.patch(MOD + ".get_list_scans", return_value=[]), mock.patch(
        MOD + ".get_subject_name", return_value="x"
    ):
        with pytest.raises(IOError):
            Bruker2Nifti(inp, out)


def test_study_name_derived_and_sanitised(dirs):
    b = make_converter(dirs, subject="My Study-1")
    assert b.study_name == "MyStudy1"


def test_study_name_given_is_kept(dirs):
    b = make_converter(dirs, study_name="custom")
    assert b.study_name == "custom"


def test_empty_study_name_is_derived(dirs):
    b = make_converter(dirs, subject="Rat 7", study_name="")
    assert b.study_name == "Rat7"


def test_default_new_names_per_scan(dirs):
    b = make_converter(dirs, scans=["1", "2"], study_name="stu")
    assert b.list_new_name_each_scan == ["stu_1", "stu_2"]


def test_custom_names_with_matching_length_accepted(dirs):
    b = make_converter(dirs, scans=["1", "2"], study_name="stu")
    b.scans_list = ["1", "2"]
    b.list_new_name_each_scan = ["a", "b"]
    b.explore_study()
    assert b.list_new_name_each_scan == ["a", "b"]


def test_custom_names_with_mismatching_length_raises(dirs):
    b = make_converter(dirs, scans=["1", "2"], study_name="stu")
    b.scans_list = ["1", "2"]
    b.list_new_name_each_scan = ["only_one"]
    with pytest.raises(IOError):
        b.explore_study()


def test_show_study_structure_missing_folder_raises(dirs):
    b = make_converter(dirs)
    b.pfo_study_bruker_input = os.path.join(dirs[0], "gone")
    with pytest.raises(IOError):
        b.show_study_structure()


def test_show_study_structure_prints_info(dirs, capsys):
    b = make_converter(dirs)
    with mock.patch(MOD + ".get_list_scans", return_value=["1", "2"]), mock.patch(
        MOD + ".bruker_read_files", return_value={"ACQ_sw_version": ["PV 6.0"]}
    ) as read:
        b.show_study_structure()
    out = capsys.readouterr().out
    assert "List of scans" in out
    assert "PV 6.0" in out
    assert read.call_args[0][0] == "acqp"
    assert read.call_args[0][1] == os.path.join(dirs[0], "1")


def test_convert_scan_missing_input_raises(dirs, tmp_path):
    b = make_converter(dirs)
    with pytest.raises(IOError):
        b.convert_scan(str(tmp_path / "nope"), str(tmp_path / "o"))


def test_convert_scan_calls_core_functions_with_settings(dirs, tmp_path):
    b = make_converter(dirs)
    b.correct_slope = False
    b.get_method = True
    b.verbose = 2
    b.save_human_readable = False
    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    out_dir = str(tmp_path / "converted")
    struct = {"a": 1}
    with mock.patch(MOD + ".scan2struct", return_value=struct) as s2s, mock.patch(
        MOD + ".write_struct"
    ) as ws:
        b.convert_scan(str(scan_dir), out_dir, nifti_file_name="name")
    assert os.path.isdir(out_dir)
    args, kwargs = s2s.call_args
    assert args[0] == str(scan_dir)
    assert kwargs["correct_slope"] is False
    assert kwargs["get_method"] is True
    assert kwargs["nifti_version"] == 1
    assert kwargs["qform_code"] == 1
    assert kwargs["sform_code"] == 2
    wargs, wkwargs = ws.call_args
    assert wargs[0] is struct
    assert wargs[1] == out_dir
    assert wkwargs["fin_scan"] == "name"
    assert wkwargs["save_human_readable"] is False
    assert wkwargs["verbose"] == 2


def test_convert_scan_none_struct_skips_write(dirs, tmp_path):
    b = make_converter(dirs)
    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    with mock.patch(MOD + ".scan2struct", return_value=None), mock.patch(
        MOD + ".write_struct"
    ) as ws:
        b.convert_scan(str(scan_dir), str(tmp_path / "o"))
    ws.assert_not_called()


def test_convert_scan_existing_output_with_create_raises(dirs, tmp_path):
    b = make_converter(dirs)
    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    out_dir = tmp_path / "existing"
    out_dir.mkdir()
    with mock.patch(MOD + ".scan2struct", return_value=None):
        with pytest.raises(OSError):
            b.convert_scan(str(scan_dir), str(out_dir))


def test_convert_scan_without_creating_output_folder(dirs, tmp_path):
    b = make_converter(dirs)
    scan_dir = tmp_path / "scan"
    scan_dir.mkdir()
    out_dir = tmp_path / "notcreated"
    with mock.patch(MOD + ".scan2struct", return_value=None):
        b.convert_scan(
            str(scan_dir), str(out_dir), create_output_folder_if_not_exists=False
        )
    assert not out_dir.exists()


def test_convert_converts_every_scan(dirs):
    inp, out = dirs
    b = make_converter(dirs, scans=["1", "2"], study_name="stu")
    with mock.patch.object(Bruker2Nifti, "convert_scan") as cs:
        b.convert()
    assert os.path.isdir(os.path.join(out, "stu"))
    assert cs.call_count == 2
    first = cs.call_args_list[0]
    assert first[0][0] == os.path.join(inp, "1")
    assert first[0][1] == os.path.join(out, "stu", "stu_1")
    assert first[1]["nifti_file_name"] == "stu_1"
    second = cs.call_args_list[1]
    assert second[0][0] == os.path.join(inp, "2")
    assert second[1]["nifti_file_name"] == "stu_2"


def test_convert_creates_scan_folders_end_to_end(dirs):
    inp, out = dirs
    for s in ("1", "2"):
        os.makedirs(os.path.join(inp, s))
    b = make_converter(dirs, scans=["1", "2"], study_name="stu")
    with mock.patch(MOD + ".scan2struct", return_value={"x": 1}), mock.patch(
        MOD + ".write_struct"
    ) as ws:
        b.convert()
    assert os.path.isdir(os.path.join(out, "stu", "stu_1"))
    assert os.path.isdir(os.path.join(out, "stu", "stu_2"))
    assert ws.call_count == 2


def test_convert_existing_study_folder_raises(dirs):
    _, out = dirs
    os.makedirs(os.path.join(out, "stu"))
    b = make_converter(dirs, study_name="stu")
    with pytest.raises(OSError):
        b.convert()
