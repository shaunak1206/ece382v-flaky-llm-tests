"""Unit tests for bruker2nifti.converter.Bruker2Nifti.

All Bruker I/O helpers (get_list_scans, get_subject_name, bruker_read_files,
scan2struct, write_struct) are replaced with mocks so these tests exercise only
the facade logic: path checks, settings handling, name generation and the
conversion loop.
"""
import os
from unittest import mock

import pytest

from bruker2nifti import converter
from bruker2nifti.converter import Bruker2Nifti


@pytest.fixture
def dirs(tmp_path):
    """Create an existing Bruker input folder and an existing output folder."""
    inp = tmp_path / "bruker_in"
    inp.mkdir()
    out = tmp_path / "nifti_out"
    out.mkdir()
    return str(inp), str(out)


@pytest.fixture
def patched(monkeypatch):
    """Replace the module-level Bruker helpers used by converter.py with mocks."""
    mocks = {
        "get_list_scans": mock.Mock(return_value=["1", "2"]),
        "get_subject_name": mock.Mock(return_value="Subject One"),
        "scan2struct": mock.Mock(return_value={"fake": "struct"}),
        "write_struct": mock.Mock(),
        "bruker_read_files": mock.Mock(
            return_value={"ACQ_sw_version": ["PV-6.0.1"]}
        ),
    }
    for name, m in mocks.items():
        monkeypatch.setattr(converter, name, m)
    return mocks


def test_init_sets_default_settings(dirs, patched):
    inp, out = dirs
    bru = Bruker2Nifti(inp, out)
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


def test_init_stores_paths_and_explores_study(dirs, patched):
    inp, out = dirs
    bru = Bruker2Nifti(inp, out)
    assert bru.pfo_study_bruker_input == inp
    assert bru.pfo_study_nifti_output == out
    assert bru.scans_list == ["1", "2"]
    patched["get_list_scans"].assert_called_once_with(inp, print_structure=False)


def test_init_missing_input_folder_raises(tmp_path, dirs, patched):
    _, out = dirs
    with pytest.raises(IOError, match="Input folder does not exist"):
        Bruker2Nifti(str(tmp_path / "missing"), out)


def test_init_missing_output_folder_raises(tmp_path, dirs, patched):
    inp, _ = dirs
    with pytest.raises(IOError, match="Output folder does not exist"):
        Bruker2Nifti(inp, str(tmp_path / "missing"))


def test_explore_study_raises_when_no_scans_found(dirs, patched):
    inp, out = dirs
    patched["get_list_scans"].return_value = []
    with pytest.raises(IOError, match="No scans found"):
        Bruker2Nifti(inp, out)


def test_explore_study_skips_scan_getter_when_scans_list_given(dirs, patched):
    inp, out = dirs
    bru = Bruker2Nifti(inp, out)
    patched["get_list_scans"].reset_mock()
    bru.scans_list = ["3"]
    bru.list_new_name_each_scan = None
    bru.explore_study()
    patched["get_list_scans"].assert_not_called()
    assert bru.list_new_name_each_scan == ["SubjectOne_3"]


def test_study_name_is_derived_from_subject_and_sanitised(dirs, patched):
    inp, out = dirs
    patched["get_subject_name"].return_value = "Sub ject-1!"
    bru = Bruker2Nifti(inp, out)
    # spaces -> "_", then only alphanumerics are kept
    assert bru.study_name == "Subject1"
    patched["get_subject_name"].assert_called_once_with(inp)


def test_explicit_study_name_is_kept(dirs, patched):
    inp, out = dirs
    bru = Bruker2Nifti(inp, out, study_name="my_study")
    assert bru.study_name == "my_study"
    patched["get_subject_name"].assert_not_called()


def test_default_new_names_are_prefixed_with_study_name(dirs, patched):
    inp, out = dirs
    bru = Bruker2Nifti(inp, out, study_name="study1")
    assert bru.list_new_name_each_scan == ["study1_1", "study1_2"]


def test_custom_names_length_mismatch_raises(dirs, patched):
    inp, out = dirs
    bru = Bruker2Nifti(inp, out, study_name="s")
    bru.list_new_name_each_scan = ["only_one"]
    with pytest.raises(IOError, match="does not have the same amount of scans"):
        bru.explore_study()


def test_custom_names_matching_length_are_kept(dirs, patched):
    inp, out = dirs
    bru = Bruker2Nifti(inp, out, study_name="s")
    bru.list_new_name_each_scan = ["a", "b"]
    bru.explore_study()
    assert bru.list_new_name_each_scan == ["a", "b"]


def test_show_study_structure_missing_input_raises(tmp_path, dirs, patched):
    inp, out = dirs
    bru = Bruker2Nifti(inp, out)
    bru.pfo_study_bruker_input = str(tmp_path / "gone")
    with pytest.raises(IOError, match="Input folder does not exist"):
        bru.show_study_structure()


def test_show_study_structure_prints_scans_and_version(dirs, patched, capsys):
    inp, out = dirs
    bru = Bruker2Nifti(inp, out)
    bru.show_study_structure()
    captured = capsys.readouterr().out
    assert "List of scans" in captured
    assert "Version: PV-6.0.1" in captured
    patched["bruker_read_files"].assert_called_once_with(
        "acqp", os.path.join(inp, "1")
    )


def test_convert_scan_missing_input_raises(tmp_path, dirs, patched):
    inp, out = dirs
    bru = Bruker2Nifti(inp, out)
    with pytest.raises(IOError, match="Input folder does not exist"):
        bru.convert_scan(str(tmp_path / "no_scan"), str(tmp_path / "dst"))


def test_convert_scan_creates_output_and_writes_struct(dirs, patched):
    inp, out = dirs
    scan_dir = os.path.join(inp, "1")
    os.makedirs(scan_dir)
    dst = os.path.join(out, "converted")

    bru = Bruker2Nifti(inp, out)
    bru.convert_scan(scan_dir, dst, nifti_file_name="my_scan")

    assert os.path.isdir(dst)
    patched["scan2struct"].assert_called_once()
    patched["write_struct"].assert_called_once()
    args, kwargs = patched["write_struct"].call_args
    assert args == ({"fake": "struct"}, dst)
    assert kwargs["fin_scan"] == "my_scan"
    assert kwargs["save_human_readable"] is True
    assert kwargs["save_b0_if_dwi"] is True
    assert kwargs["verbose"] == 1


def test_convert_scan_skips_write_when_struct_is_none(dirs, patched):
    inp, out = dirs
    scan_dir = os.path.join(inp, "1")
    os.makedirs(scan_dir)
    patched["scan2struct"].return_value = None

    bru = Bruker2Nifti(inp, out)
    bru.convert_scan(scan_dir, os.path.join(out, "conv"))

    patched["write_struct"].assert_not_called()


def test_convert_scan_does_not_create_output_when_disabled(dirs, patched):
    inp, out = dirs
    scan_dir = os.path.join(inp, "1")
    os.makedirs(scan_dir)
    patched["scan2struct"].return_value = None
    dst = os.path.join(out, "should_not_exist")

    bru = Bruker2Nifti(inp, out)
    bru.convert_scan(scan_dir, dst, create_output_folder_if_not_exists=False)

    assert not os.path.exists(dst)


def test_convert_scan_passes_settings_to_scan2struct(dirs, patched):
    inp, out = dirs
    scan_dir = os.path.join(inp, "1")
    os.makedirs(scan_dir)

    bru = Bruker2Nifti(inp, out)
    bru.correct_slope = False
    bru.correct_offset = False
    bru.sample_upside_down = True
    bru.nifti_version = 2
    bru.qform_code = 3
    bru.sform_code = 4
    bru.get_acqp = True
    bru.get_method = True
    bru.get_reco = True
    bru.frame_body_as_frame_head = True
    bru.convert_scan(scan_dir, os.path.join(out, "c"))

    args, kwargs = patched["scan2struct"].call_args
    assert args == (scan_dir,)
    assert kwargs == {
        "correct_slope": False,
        "correct_offset": False,
        "sample_upside_down": True,
        "nifti_version": 2,
        "qform_code": 3,
        "sform_code": 4,
        "get_acqp": True,
        "get_method": True,
        "get_reco": True,
        "frame_body_as_frame_head": True,
    }


def test_convert_creates_study_folder_and_converts_each_scan(dirs, patched, monkeypatch):
    inp, out = dirs
    bru = Bruker2Nifti(inp, out, study_name="study1")
    fake_convert_scan = mock.Mock()
    monkeypatch.setattr(bru, "convert_scan", fake_convert_scan)

    bru.convert()

    assert os.path.isdir(os.path.join(out, "study1"))
    assert fake_convert_scan.call_count == 2

    first_args, first_kwargs = fake_convert_scan.call_args_list[0]
    assert first_args == (
        os.path.join(inp, "1"),
        os.path.join(out, "study1", "study1_1"),
    )
    assert first_kwargs == {
        "create_output_folder_if_not_exists": True,
        "nifti_file_name": "study1_1",
    }

    second_args, second_kwargs = fake_convert_scan.call_args_list[1]
    assert second_args == (
        os.path.join(inp, "2"),
        os.path.join(out, "study1", "study1_2"),
    )
    assert second_kwargs["nifti_file_name"] == "study1_2"


def test_convert_raises_when_study_folder_already_exists(dirs, patched):
    inp, out = dirs
    os.makedirs(os.path.join(out, "study1"))
    bru = Bruker2Nifti(inp, out, study_name="study1")
    with pytest.raises(FileExistsError):
        bru.convert()
