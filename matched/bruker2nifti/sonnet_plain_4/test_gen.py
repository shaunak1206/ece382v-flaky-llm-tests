import os

import pytest

from bruker2nifti import converter
from bruker2nifti.converter import Bruker2Nifti


@pytest.fixture
def dirs(tmp_path):
    inp = tmp_path / "input"
    out = tmp_path / "output"
    inp.mkdir()
    out.mkdir()
    return str(inp), str(out)


@pytest.fixture
def patched(monkeypatch):
    """Patch the collaborators used by the converter module."""
    calls = {"scan2struct": [], "write_struct": []}

    monkeypatch.setattr(
        converter, "get_list_scans", lambda *a, **k: ["1", "2"]
    )
    monkeypatch.setattr(
        converter, "get_subject_name", lambda *a, **k: "Mouse 01_x-y"
    )

    def fake_scan2struct(pfo, **kwargs):
        calls["scan2struct"].append((pfo, kwargs))
        return {"fake": "struct"}

    def fake_write_struct(struct, pfo, **kwargs):
        calls["write_struct"].append((struct, pfo, kwargs))

    monkeypatch.setattr(converter, "scan2struct", fake_scan2struct)
    monkeypatch.setattr(converter, "write_struct", fake_write_struct)
    return calls


def test_missing_input_folder_raises(tmp_path, patched):
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(IOError):
        Bruker2Nifti(str(tmp_path / "nope"), str(out))


def test_missing_output_folder_raises(dirs, tmp_path, patched):
    inp, _ = dirs
    with pytest.raises(IOError):
        Bruker2Nifti(inp, str(tmp_path / "nope"))


def test_default_settings(dirs, patched):
    inp, out = dirs
    b = Bruker2Nifti(inp, out)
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
    assert b.pfo_study_bruker_input == inp
    assert b.pfo_study_nifti_output == out


def test_scans_list_filled_automatically(dirs, patched):
    inp, out = dirs
    b = Bruker2Nifti(inp, out)
    assert b.scans_list == ["1", "2"]


def test_empty_scans_list_raises(dirs, monkeypatch):
    inp, out = dirs
    monkeypatch.setattr(converter, "get_list_scans", lambda *a, **k: [])
    monkeypatch.setattr(converter, "get_subject_name", lambda *a, **k: "abc")
    with pytest.raises(IOError):
        Bruker2Nifti(inp, out)


def test_study_name_sanitised_from_subject_name(dirs, patched):
    inp, out = dirs
    b = Bruker2Nifti(inp, out)
    assert b.study_name == "Mouse01xy"


def test_given_study_name_is_kept(dirs, monkeypatch, patched):
    inp, out = dirs

    def boom(*a, **k):
        raise AssertionError("get_subject_name should not be called")

    monkeypatch.setattr(converter, "get_subject_name", boom)
    b = Bruker2Nifti(inp, out, study_name="my_study")
    assert b.study_name == "my_study"


def test_default_new_names_for_scans(dirs, patched):
    inp, out = dirs
    b = Bruker2Nifti(inp, out, study_name="st")
    assert b.list_new_name_each_scan == ["st_1", "st_2"]


def test_mismatched_new_names_raise(dirs, patched):
    inp, out = dirs
    b = Bruker2Nifti(inp, out, study_name="st")
    b.list_new_name_each_scan = ["only_one"]
    with pytest.raises(IOError):
        b.explore_study()


def test_matching_custom_names_are_kept(dirs, patched):
    inp, out = dirs
    b = Bruker2Nifti(inp, out, study_name="st")
    b.list_new_name_each_scan = ["a", "b"]
    b.explore_study()
    assert b.list_new_name_each_scan == ["a", "b"]


def test_show_study_structure_prints_info(dirs, monkeypatch, patched, capsys):
    inp, out = dirs
    seen = {}

    def fake_read(name, pfo):
        seen["args"] = (name, pfo)
        return {"ACQ_sw_version": ["PV 6.0.1"]}

    monkeypatch.setattr(converter, "bruker_read_files", fake_read)
    b = Bruker2Nifti(inp, out, study_name="st")
    b.show_study_structure()
    captured = capsys.readouterr().out
    assert "PV 6.0.1" in captured
    assert "List of scans" in captured
    assert seen["args"] == ("acqp", os.path.join(inp, "1"))


def test_show_study_structure_missing_input_raises(dirs, patched):
    inp, out = dirs
    b = Bruker2Nifti(inp, out, study_name="st")
    b.pfo_study_bruker_input = os.path.join(inp, "gone")
    with pytest.raises(IOError):
        b.show_study_structure()


def test_convert_scan_missing_input_raises(dirs, patched):
    inp, out = dirs
    b = Bruker2Nifti(inp, out, study_name="st")
    with pytest.raises(IOError):
        b.convert_scan(os.path.join(inp, "missing"), os.path.join(out, "o"))


def test_convert_scan_creates_output_and_passes_settings(dirs, patched):
    inp, out = dirs
    b = Bruker2Nifti(inp, out, study_name="st")
    b.correct_slope = False
    b.get_method = True
    b.verbose = 2
    b.save_b0_if_dwi = False
    scan_in = os.path.join(inp, "1")
    os.makedirs(scan_in)
    scan_out = os.path.join(out, "converted")

    b.convert_scan(scan_in, scan_out, nifti_file_name="nm")

    assert os.path.isdir(scan_out)
    assert len(patched["scan2struct"]) == 1
    pfo, kw = patched["scan2struct"][0]
    assert pfo == scan_in
    assert kw["correct_slope"] is False
    assert kw["get_method"] is True
    assert kw["get_acqp"] is False
    assert kw["nifti_version"] == 1
    assert kw["qform_code"] == 1
    assert kw["sform_code"] == 2

    assert len(patched["write_struct"]) == 1
    struct, pfo_w, kw_w = patched["write_struct"][0]
    assert struct == {"fake": "struct"}
    assert pfo_w == scan_out
    assert kw_w["fin_scan"] == "nm"
    assert kw_w["verbose"] == 2
    assert kw_w["save_b0_if_dwi"] is False
    assert kw_w["save_human_readable"] is True


def test_convert_scan_none_struct_skips_write(dirs, monkeypatch, patched):
    inp, out = dirs
    monkeypatch.setattr(converter, "scan2struct", lambda *a, **k: None)
    b = Bruker2Nifti(inp, out, study_name="st")
    scan_in = os.path.join(inp, "1")
    os.makedirs(scan_in)
    b.convert_scan(scan_in, os.path.join(out, "o"))
    assert patched["write_struct"] == []


def test_convert_scan_without_creating_output_folder(dirs, patched):
    inp, out = dirs
    b = Bruker2Nifti(inp, out, study_name="st")
    scan_in = os.path.join(inp, "1")
    os.makedirs(scan_in)
    scan_out = os.path.join(out, "not_created")
    b.convert_scan(scan_in, scan_out, create_output_folder_if_not_exists=False)
    assert not os.path.exists(scan_out)
    assert len(patched["write_struct"]) == 1


def test_convert_scan_existing_output_folder_raises(dirs, patched):
    inp, out = dirs
    b = Bruker2Nifti(inp, out, study_name="st")
    scan_in = os.path.join(inp, "1")
    os.makedirs(scan_in)
    with pytest.raises(OSError):
        b.convert_scan(scan_in, out)


def test_convert_converts_every_scan(dirs, patched):
    inp, out = dirs
    for s in ("1", "2"):
        os.makedirs(os.path.join(inp, s))
    b = Bruker2Nifti(inp, out, study_name="st")
    b.list_new_name_each_scan = ["first", "second"]
    b.convert()

    study_dir = os.path.join(out, "st")
    assert os.path.isdir(study_dir)
    assert os.path.isdir(os.path.join(study_dir, "first"))
    assert os.path.isdir(os.path.join(study_dir, "second"))

    assert [c[0] for c in patched["scan2struct"]] == [
        os.path.join(inp, "1"),
        os.path.join(inp, "2"),
    ]
    assert [c[2]["fin_scan"] for c in patched["write_struct"]] == ["first", "second"]


def test_convert_existing_study_folder_raises(dirs, patched):
    inp, out = dirs
    os.makedirs(os.path.join(out, "st"))
    b = Bruker2Nifti(inp, out, study_name="st")
    with pytest.raises(OSError):
        b.convert()
