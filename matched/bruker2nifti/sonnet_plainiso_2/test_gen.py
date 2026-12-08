import os
from unittest import mock

import pytest

from bruker2nifti.converter import Bruker2Nifti

MOD = "bruker2nifti.converter."


@pytest.fixture
def dirs(tmp_path):
    inp = tmp_path / "input"
    out = tmp_path / "output"
    inp.mkdir()
    out.mkdir()
    return str(inp), str(out)


@pytest.fixture
def conv(dirs):
    with mock.patch(MOD + "get_list_scans", return_value=["1", "2"]), mock.patch(
        MOD + "get_subject_name", return_value="Mouse 01-a"
    ):
        return Bruker2Nifti(dirs[0], dirs[1])


def test_init_missing_input_folder_raises(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(IOError):
        Bruker2Nifti(str(tmp_path / "nope"), str(out))


def test_init_missing_output_folder_raises(tmp_path):
    inp = tmp_path / "in"
    inp.mkdir()
    with pytest.raises(IOError):
        Bruker2Nifti(str(inp), str(tmp_path / "nope"))


def test_default_settings(conv, dirs):
    assert conv.pfo_study_bruker_input == dirs[0]
    assert conv.pfo_study_nifti_output == dirs[1]
    assert conv.nifti_version == 1
    assert conv.qform_code == 1
    assert conv.sform_code == 2
    assert conv.save_human_readable is True
    assert conv.save_b0_if_dwi is True
    assert conv.correct_slope is True
    assert conv.correct_offset is True
    assert conv.sample_upside_down is False
    assert conv.frame_body_as_frame_head is False
    assert conv.get_acqp is False
    assert conv.get_method is False
    assert conv.get_reco is False
    assert conv.verbose == 1


def test_scans_list_filled_from_getter(conv):
    assert conv.scans_list == ["1", "2"]


def test_no_scans_found_raises(dirs):
    with mock.patch(MOD + "get_list_scans", return_value=[]), mock.patch(
        MOD + "get_subject_name", return_value="abc"
    ):
        with pytest.raises(IOError):
            Bruker2Nifti(dirs[0], dirs[1])


def test_study_name_parsed_and_sanitised(conv):
    assert conv.study_name == "Mouse01a"


def test_given_study_name_is_kept(dirs):
    with mock.patch(MOD + "get_list_scans", return_value=["1"]), mock.patch(
        MOD + "get_subject_name", return_value="other"
    ) as gsn:
        b = Bruker2Nifti(dirs[0], dirs[1], study_name="mystudy")
    assert b.study_name == "mystudy"
    gsn.assert_not_called()


def test_empty_study_name_uses_parsed_name(dirs):
    with mock.patch(MOD + "get_list_scans", return_value=["1"]), mock.patch(
        MOD + "get_subject_name", return_value="sub ject"
    ):
        b = Bruker2Nifti(dirs[0], dirs[1], study_name="")
    assert b.study_name == "subject"


def test_default_new_names_for_scans(conv):
    assert conv.list_new_name_each_scan == ["Mouse01a_1", "Mouse01a_2"]


def test_explore_study_mismatched_names_raises(conv):
    conv.list_new_name_each_scan = ["only_one"]
    with pytest.raises(IOError):
        conv.explore_study()


def test_explore_study_matching_custom_names_kept(conv):
    conv.list_new_name_each_scan = ["a", "b"]
    conv.explore_study()
    assert conv.list_new_name_each_scan == ["a", "b"]


def test_show_study_structure_missing_folder_raises(conv, tmp_path):
    conv.pfo_study_bruker_input = str(tmp_path / "gone")
    with pytest.raises(IOError):
        conv.show_study_structure()


def test_show_study_structure_prints_info(conv, capsys):
    with mock.patch(MOD + "get_list_scans", return_value=["5", "6"]), mock.patch(
        MOD + "bruker_read_files", return_value={"ACQ_sw_version": ["PV 6.0"]}
    ) as brf:
        conv.show_study_structure()
    out = capsys.readouterr().out
    assert "List of scans" in out
    assert "PV 6.0" in out
    assert brf.call_args[0][0] == "acqp"
    assert brf.call_args[0][1] == os.path.join(conv.pfo_study_bruker_input, "5")


def test_convert_scan_missing_input_raises(conv, tmp_path):
    with pytest.raises(IOError):
        conv.convert_scan(str(tmp_path / "missing"), str(tmp_path / "o"))


def test_convert_scan_creates_output_and_calls_core(conv, tmp_path):
    scan_in = tmp_path / "scan"
    scan_in.mkdir()
    scan_out = str(tmp_path / "new_out")
    conv.get_method = True
    conv.verbose = 2
    with mock.patch(MOD + "scan2struct", return_value={"x": 1}) as s2s, mock.patch(
        MOD + "write_struct"
    ) as ws:
        conv.convert_scan(str(scan_in), scan_out, nifti_file_name="name")
    assert os.path.isdir(scan_out)
    args, kwargs = s2s.call_args
    assert args[0] == str(scan_in)
    assert kwargs["get_method"] is True
    assert kwargs["get_acqp"] is False
    assert kwargs["correct_slope"] is True
    assert kwargs["nifti_version"] == 1
    assert kwargs["qform_code"] == 1
    assert kwargs["sform_code"] == 2
    wargs, wkwargs = ws.call_args
    assert wargs[0] == {"x": 1}
    assert wargs[1] == scan_out
    assert wkwargs["fin_scan"] == "name"
    assert wkwargs["verbose"] == 2
    assert wkwargs["save_human_readable"] is True
    assert wkwargs["save_b0_if_dwi"] is True


def test_convert_scan_none_struct_skips_write(conv, tmp_path):
    scan_in = tmp_path / "scan"
    scan_in.mkdir()
    with mock.patch(MOD + "scan2struct", return_value=None), mock.patch(
        MOD + "write_struct"
    ) as ws:
        conv.convert_scan(str(scan_in), str(tmp_path / "o"))
    ws.assert_not_called()


def test_convert_scan_no_create_does_not_make_folder(conv, tmp_path):
    scan_in = tmp_path / "scan"
    scan_in.mkdir()
    scan_out = str(tmp_path / "o")
    with mock.patch(MOD + "scan2struct", return_value=None):
        conv.convert_scan(
            str(scan_in), scan_out, create_output_folder_if_not_exists=False
        )
    assert not os.path.exists(scan_out)


def test_convert_scan_existing_output_folder_raises(conv, tmp_path):
    scan_in = tmp_path / "scan"
    scan_in.mkdir()
    existing = tmp_path / "exists"
    existing.mkdir()
    with mock.patch(MOD + "scan2struct", return_value=None):
        with pytest.raises(OSError):
            conv.convert_scan(str(scan_in), str(existing))


def test_convert_calls_convert_scan_for_each_scan(conv):
    with mock.patch.object(Bruker2Nifti, "convert_scan") as cs:
        conv.convert()
    study_out = os.path.join(conv.pfo_study_nifti_output, conv.study_name)
    assert os.path.isdir(study_out)
    assert cs.call_count == 2
    first = cs.call_args_list[0]
    assert first[0][0] == os.path.join(conv.pfo_study_bruker_input, "1")
    assert first[0][1] == os.path.join(study_out, "Mouse01a_1")
    assert first[1]["nifti_file_name"] == "Mouse01a_1"
    assert first[1]["create_output_folder_if_not_exists"] is True
    second = cs.call_args_list[1]
    assert second[0][0] == os.path.join(conv.pfo_study_bruker_input, "2")
    assert second[1]["nifti_file_name"] == "Mouse01a_2"


def test_convert_existing_study_folder_raises(conv):
    os.makedirs(os.path.join(conv.pfo_study_nifti_output, conv.study_name))
    with mock.patch.object(Bruker2Nifti, "convert_scan") as cs:
        with pytest.raises(OSError):
            conv.convert()
    cs.assert_not_called()
