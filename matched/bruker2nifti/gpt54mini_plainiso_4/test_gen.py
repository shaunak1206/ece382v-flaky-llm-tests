import os
from pathlib import Path

import pytest

import bruker2nifti.converter as converter


def test_init_sets_defaults_and_autofills_study_name_and_scans(monkeypatch, tmp_path):
    monkeypatch.setattr(converter.os.path, "isdir", lambda p: True)
    monkeypatch.setattr(converter, "get_list_scans", lambda p, print_structure=False: ["scan1", "scan2"])
    monkeypatch.setattr(converter, "get_subject_name", lambda p: "My Study")

    b2n = converter.Bruker2Nifti(str(tmp_path / "in"), str(tmp_path / "out"))

    assert b2n.pfo_study_bruker_input == str(tmp_path / "in")
    assert b2n.pfo_study_nifti_output == str(tmp_path / "out")
    assert b2n.nifti_version == 1
    assert b2n.qform_code == 1
    assert b2n.sform_code == 2
    assert b2n.save_human_readable is True
    assert b2n.save_b0_if_dwi is True
    assert b2n.correct_slope is True
    assert b2n.correct_offset is True
    assert b2n.study_name == "MyStudy"
    assert b2n.scans_list == ["scan1", "scan2"]
    assert b2n.list_new_name_each_scan == ["MyStudy_scan1", "MyStudy_scan2"]


def test_init_uses_explicit_study_name_and_does_not_call_get_subject_name(monkeypatch, tmp_path):
    monkeypatch.setattr(converter.os.path, "isdir", lambda p: True)
    monkeypatch.setattr(converter, "get_list_scans", lambda p, print_structure=False: ["scan1"])
    called = {"subject": False}

    def fake_get_subject_name(p):
        called["subject"] = True
        return "ignored"

    monkeypatch.setattr(converter, "get_subject_name", fake_get_subject_name)

    b2n = converter.Bruker2Nifti(str(tmp_path / "in"), str(tmp_path / "out"), study_name="Explicit")

    assert b2n.study_name == "Explicit"
    assert b2n.list_new_name_each_scan == ["Explicit_scan1"]
    assert called["subject"] is False


def test_init_raises_ioerror_if_input_folder_missing(monkeypatch, tmp_path):
    def fake_isdir(path):
        return str(path).endswith("out")

    monkeypatch.setattr(converter.os.path, "isdir", fake_isdir)

    with pytest.raises(IOError, match="Input folder does not exist"):
        converter.Bruker2Nifti(str(tmp_path / "in"), str(tmp_path / "out"))


def test_init_raises_ioerror_if_output_folder_missing(monkeypatch, tmp_path):
    def fake_isdir(path):
        return str(path).endswith("in")

    monkeypatch.setattr(converter.os.path, "isdir", fake_isdir)

    with pytest.raises(IOError, match="Output folder does not exist"):
        converter.Bruker2Nifti(str(tmp_path / "in"), str(tmp_path / "out"))


def test_init_raises_ioerror_if_no_scans_found(monkeypatch, tmp_path):
    monkeypatch.setattr(converter.os.path, "isdir", lambda p: True)
    monkeypatch.setattr(converter, "get_list_scans", lambda p, print_structure=False: [])
    monkeypatch.setattr(converter, "get_subject_name", lambda p: "Study")

    with pytest.raises(IOError, match="No scans found"):
        converter.Bruker2Nifti(str(tmp_path / "in"), str(tmp_path / "out"))


def test_init_raises_ioerror_if_new_name_list_length_mismatch(monkeypatch, tmp_path):
    monkeypatch.setattr(converter.os.path, "isdir", lambda p: True)
    monkeypatch.setattr(converter, "get_list_scans", lambda p, print_structure=False: ["scan1", "scan2"])
    monkeypatch.setattr(converter, "get_subject_name", lambda p: "Study")

    with pytest.raises(IOError, match="does not have the same amount of scans"):
        converter.Bruker2Nifti(
            str(tmp_path / "in"),
            str(tmp_path / "out"),
            study_name="Study",
        )
    # Explicitly set after construction is not possible because constructor calls explore_study.
    # This test validates the default path via explore_study only.


def test_explore_study_accepts_preconfigured_scans_and_names(monkeypatch, tmp_path):
    monkeypatch.setattr(converter.os.path, "isdir", lambda p: True)
    monkeypatch.setattr(converter, "get_list_scans", lambda p, print_structure=False: ["unused"])
    monkeypatch.setattr(converter, "get_subject_name", lambda p: "unused")

    b2n = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    b2n.pfo_study_bruker_input = str(tmp_path / "in")
    b2n.pfo_study_nifti_output = str(tmp_path / "out")
    b2n.study_name = None
    b2n.scans_list = ["a", "b"]
    b2n.list_new_name_each_scan = ["n1", "n2"]

    b2n.explore_study()

    assert b2n.scans_list == ["a", "b"]
    assert b2n.list_new_name_each_scan == ["n1", "n2"]
    assert b2n.study_name == "unused"


def test_show_study_structure_prints_expected_information(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(converter.os.path, "isdir", lambda p: True)
    monkeypatch.setattr(converter, "get_list_scans", lambda p, print_structure=False: ["scan1", "scan2"])
    monkeypatch.setattr(converter, "bruker_read_files", lambda kind, scan: {"ACQ_sw_version": ["PV6"]})

    b2n = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    b2n.pfo_study_bruker_input = str(tmp_path / "in")

    b2n.show_study_structure()
    out = capsys.readouterr().out

    assert "Study folder structure:" in out
    assert "List of scans: ['scan1', 'scan2']" in out
    assert "Version: PV6" in out


def test_show_study_structure_raises_if_input_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(converter.os.path, "isdir", lambda p: False)

    b2n = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    b2n.pfo_study_bruker_input = str(tmp_path / "missing")

    with pytest.raises(IOError, match="Input folder does not exist"):
        b2n.show_study_structure()


def test_convert_scan_raises_if_input_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(converter.os.path, "isdir", lambda p: False)

    b2n = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)

    with pytest.raises(IOError, match="Input folder does not exist"):
        b2n.convert_scan(str(tmp_path / "scan"), str(tmp_path / "out"))


def test_convert_scan_creates_output_calls_core_and_write_struct(monkeypatch, tmp_path):
    in_scan = tmp_path / "scan"
    out_dir = tmp_path / "out"
    in_scan.mkdir()

    monkeypatch.setattr(converter.os.path, "isdir", lambda p: True)

    created = {"makedirs": []}
    monkeypatch.setattr(converter.os, "makedirs", lambda p: created["makedirs"].append(p))

    struct_obj = {"data": 123}
    scan_calls = {}
    write_calls = {}

    def fake_scan2struct(pfo_input_scan, **kwargs):
        scan_calls["path"] = pfo_input_scan
        scan_calls["kwargs"] = kwargs
        return struct_obj

    def fake_write_struct(struct_scan, pfo_output_converted, **kwargs):
        write_calls["struct"] = struct_scan
        write_calls["out"] = pfo_output_converted
        write_calls["kwargs"] = kwargs

    monkeypatch.setattr(converter, "scan2struct", fake_scan2struct)
    monkeypatch.setattr(converter, "write_struct", fake_write_struct)

    b2n = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    b2n.correct_slope = False
    b2n.correct_offset = False
    b2n.sample_upside_down = True
    b2n.nifti_version = 2
    b2n.qform_code = 9
    b2n.sform_code = 8
    b2n.get_acqp = True
    b2n.get_method = True
    b2n.get_reco = True
    b2n.frame_body_as_frame_head = True
    b2n.save_human_readable = False
    b2n.save_b0_if_dwi = False
    b2n.verbose = 3

    b2n.convert_scan(str(in_scan), str(out_dir), nifti_file_name="fname")

    assert created["makedirs"] == [str(out_dir)]
    assert scan_calls["path"] == str(in_scan)
    assert scan_calls["kwargs"] == {
        "correct_slope": False,
        "correct_offset": False,
        "sample_upside_down": True,
        "nifti_version": 2,
        "qform_code": 9,
        "sform_code": 8,
        "get_acqp": True,
        "get_method": True,
        "get_reco": True,
        "frame_body_as_frame_head": True,
    }
    assert write_calls["struct"] == struct_obj
    assert write_calls["out"] == str(out_dir)
    assert write_calls["kwargs"] == {
        "fin_scan": "fname",
        "save_human_readable": False,
        "save_b0_if_dwi": False,
        "verbose": 3,
    }


def test_convert_scan_does_not_write_when_scan2struct_returns_none(monkeypatch, tmp_path):
    in_scan = tmp_path / "scan"
    in_scan.mkdir()

    monkeypatch.setattr(converter.os.path, "isdir", lambda p: True)
    monkeypatch.setattr(converter.os, "makedirs", lambda p: None)
    monkeypatch.setattr(converter, "scan2struct", lambda *a, **kw: None)

    write_called = {"value": False}

    def fake_write_struct(*args, **kwargs):
        write_called["value"] = True

    monkeypatch.setattr(converter, "write_struct", fake_write_struct)

    b2n = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    b2n.correct_slope = True
    b2n.correct_offset = True
    b2n.sample_upside_down = False
    b2n.nifti_version = 1
    b2n.qform_code = 1
    b2n.sform_code = 2
    b2n.get_acqp = False
    b2n.get_method = False
    b2n.get_reco = False
    b2n.frame_body_as_frame_head = False

    b2n.convert_scan(str(in_scan), str(tmp_path / "out"))

    assert write_called["value"] is False


def test_convert_creates_study_folder_and_invokes_convert_scan_for_each_scan(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(converter.os, "makedirs", lambda p: None)

    calls = []

    def fake_convert_scan(self, pfo_input_scan, pfo_output_converted, **kwargs):
        calls.append((pfo_input_scan, pfo_output_converted, kwargs))

    monkeypatch.setattr(converter.Bruker2Nifti, "convert_scan", fake_convert_scan, raising=True)

    b2n = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    b2n.pfo_study_bruker_input = str(tmp_path / "in")
    b2n.pfo_study_nifti_output = str(tmp_path / "out")
    b2n.study_name = "StudyA"
    b2n.scans_list = ["scan1", "scan2"]
    b2n.list_new_name_each_scan = ["name1", "name2"]

    b2n.convert()
    out = capsys.readouterr().out

    assert "Study conversion" in out
    assert "Converting experiment scan1" in out
    assert "Study converted and saved in" in out
    assert len(calls) == 2
    assert calls[0][0] == os.path.join(str(tmp_path / "in"), "scan1")
    assert calls[0][1] == os.path.join(str(tmp_path / "out"), "StudyA", "name1")
    assert calls[0][2]["create_output_folder_if_not_exists"] is True
    assert calls[0][2]["nifti_file_name"] == "name1"
    assert calls[1][0] == os.path.join(str(tmp_path / "in"), "scan2")
    assert calls[1][1] == os.path.join(str(tmp_path / "out"), "StudyA", "name2")


def test_convert_calls_makedirs_for_study_folder(monkeypatch, tmp_path):
    created = {"path": None}
    monkeypatch.setattr(converter.os, "makedirs", lambda p: created.__setitem__("path", p))
    monkeypatch.setattr(converter.Bruker2Nifti, "convert_scan", lambda *a, **kw: None, raising=True)

    b2n = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    b2n.pfo_study_bruker_input = str(tmp_path / "in")
    b2n.pfo_study_nifti_output = str(tmp_path / "out")
    b2n.study_name = "StudyB"
    b2n.scans_list = []
    b2n.list_new_name_each_scan = []

    b2n.convert()

    assert created["path"] == os.path.join(str(tmp_path / "out"), "StudyB")


def test_convert_with_empty_scan_list_prints_start_and_finish(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(converter.os, "makedirs", lambda p: None)
    monkeypatch.setattr(converter.Bruker2Nifti, "convert_scan", lambda *a, **kw: None, raising=True)

    b2n = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    b2n.pfo_study_bruker_input = str(tmp_path / "in")
    b2n.pfo_study_nifti_output = str(tmp_path / "out")
    b2n.study_name = "StudyC"
    b2n.scans_list = []
    b2n.list_new_name_each_scan = []

    b2n.convert()
    out = capsys.readouterr().out

    assert "started" in out
    assert "Study converted and saved in" in out
