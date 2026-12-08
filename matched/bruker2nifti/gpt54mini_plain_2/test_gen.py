import os

import pytest

import bruker2nifti.converter as converter


def _make_study_dir(tmp_path, scan_names=("scan1", "scan2")):
    input_dir = tmp_path / "bruker_in"
    output_dir = tmp_path / "nifti_out"
    input_dir.mkdir()
    output_dir.mkdir()
    for scan in scan_names:
        (input_dir / scan).mkdir()
    return input_dir, output_dir


def test_init_defaults_and_autofill(monkeypatch, tmp_path):
    input_dir, output_dir = _make_study_dir(tmp_path, ("s1", "s2"))

    monkeypatch.setattr(converter, "get_list_scans", lambda p, print_structure=False: ["s1", "s2"])
    monkeypatch.setattr(converter, "get_subject_name", lambda p: "My Subject 01")

    bru = converter.Bruker2Nifti(str(input_dir), str(output_dir))

    assert bru.pfo_study_bruker_input == str(input_dir)
    assert bru.pfo_study_nifti_output == str(output_dir)
    assert bru.nifti_version == 1
    assert bru.qform_code == 1
    assert bru.sform_code == 2
    assert bru.save_human_readable is True
    assert bru.save_b0_if_dwi is True
    assert bru.scans_list == ["s1", "s2"]
    assert bru.study_name == "MySubject01"
    assert bru.list_new_name_each_scan == ["MySubject01_s1", "MySubject01_s2"]


def test_init_uses_provided_study_name_and_custom_names(monkeypatch, tmp_path):
    input_dir, output_dir = _make_study_dir(tmp_path, ("a", "b"))

    monkeypatch.setattr(converter, "get_list_scans", lambda p, print_structure=False: ["a", "b"])

    bru = converter.Bruker2Nifti(
        str(input_dir),
        str(output_dir),
        study_name="CustomStudy",
    )
    bru.list_new_name_each_scan = ["first", "second"]
    bru.explore_study()

    assert bru.study_name == "CustomStudy"
    assert bru.list_new_name_each_scan == ["first", "second"]


def test_explore_study_raises_if_input_folder_missing(tmp_path):
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    with pytest.raises(IOError, match="Input folder does not exist"):
        converter.Bruker2Nifti(str(tmp_path / "missing"), str(output_dir))


def test_explore_study_raises_if_output_folder_missing(tmp_path):
    input_dir = tmp_path / "in"
    input_dir.mkdir()

    with pytest.raises(IOError, match="Output folder does not exist"):
        converter.Bruker2Nifti(str(input_dir), str(tmp_path / "missing_out"))


def test_explore_study_raises_if_no_scans_found(monkeypatch, tmp_path):
    input_dir, output_dir = _make_study_dir(tmp_path, ())
    monkeypatch.setattr(converter, "get_list_scans", lambda p, print_structure=False: [])

    with pytest.raises(IOError, match="No scans found"):
        converter.Bruker2Nifti(str(input_dir), str(output_dir))


def test_explore_study_raises_if_custom_names_length_mismatch(monkeypatch, tmp_path):
    input_dir, output_dir = _make_study_dir(tmp_path, ("s1", "s2"))
    monkeypatch.setattr(converter, "get_list_scans", lambda p, print_structure=False: ["s1", "s2"])

    bru = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    bru.pfo_study_bruker_input = str(input_dir)
    bru.pfo_study_nifti_output = str(output_dir)
    bru.study_name = "Study"
    bru.scans_list = ["s1", "s2"]
    bru.list_new_name_each_scan = ["only_one"]

    with pytest.raises(IOError, match="does not have the same amount of scans"):
        bru.explore_study()


def test_show_study_structure_prints_and_reads_acqp(monkeypatch, tmp_path, capsys):
    input_dir, output_dir = _make_study_dir(tmp_path, ("scanA",))
    monkeypatch.setattr(converter, "get_list_scans", lambda p: ["scanA"])
    monkeypatch.setattr(converter, "bruker_read_files", lambda name, scan_dir: {"ACQ_sw_version": ["PV6.0"]})

    bru = converter.Bruker2Nifti(str(input_dir), str(output_dir))
    bru.show_study_structure()

    out = capsys.readouterr().out
    assert "Study folder structure" in out
    assert "List of scans: ['scanA']" in out
    assert "Version: PV6.0" in out


def test_show_study_structure_raises_if_input_missing(tmp_path):
    output_dir = tmp_path / "out"
    output_dir.mkdir()

    bru = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    bru.pfo_study_bruker_input = str(tmp_path / "missing")
    bru.pfo_study_nifti_output = str(output_dir)

    with pytest.raises(IOError, match="Input folder does not exist"):
        bru.show_study_structure()


def test_convert_scan_raises_if_input_scan_missing(tmp_path):
    input_scan = tmp_path / "missing_scan"
    output_dir = tmp_path / "out"

    bru = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    bru.correct_slope = True
    bru.correct_offset = True
    bru.sample_upside_down = False
    bru.nifti_version = 1
    bru.qform_code = 1
    bru.sform_code = 2
    bru.get_acqp = False
    bru.get_method = False
    bru.get_reco = False
    bru.frame_body_as_frame_head = False
    bru.save_human_readable = True
    bru.save_b0_if_dwi = True
    bru.verbose = 1

    with pytest.raises(IOError, match="Input folder does not exist"):
        bru.convert_scan(str(input_scan), str(output_dir))


def test_convert_scan_creates_output_and_writes_struct(monkeypatch, tmp_path):
    input_scan = tmp_path / "scan"
    input_scan.mkdir()
    output_dir = tmp_path / "out"

    called = {}

    def fake_scan2struct(pfo_input_scan, **kwargs):
        called["scan2struct"] = (pfo_input_scan, kwargs)
        return {"x": 1}

    def fake_write_struct(struct_scan, pfo_output_converted, **kwargs):
        called["write_struct"] = (struct_scan, pfo_output_converted, kwargs)

    monkeypatch.setattr(converter, "scan2struct", fake_scan2struct)
    monkeypatch.setattr(converter, "write_struct", fake_write_struct)

    bru = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    bru.correct_slope = False
    bru.correct_offset = True
    bru.sample_upside_down = True
    bru.nifti_version = 2
    bru.qform_code = 4
    bru.sform_code = 5
    bru.get_acqp = True
    bru.get_method = True
    bru.get_reco = True
    bru.frame_body_as_frame_head = True
    bru.save_human_readable = False
    bru.save_b0_if_dwi = False
    bru.verbose = 3

    bru.convert_scan(str(input_scan), str(output_dir), nifti_file_name="file.nii")

    assert output_dir.is_dir()
    assert called["scan2struct"][0] == str(input_scan)
    assert called["scan2struct"][1]["nifti_version"] == 2
    assert called["write_struct"][0] == {"x": 1}
    assert called["write_struct"][1] == str(output_dir)
    assert called["write_struct"][2]["fin_scan"] == "file.nii"
    assert called["write_struct"][2]["verbose"] == 3


def test_convert_scan_does_not_write_when_scan2struct_returns_none(monkeypatch, tmp_path):
    input_scan = tmp_path / "scan"
    input_scan.mkdir()
    output_dir = tmp_path / "out"

    monkeypatch.setattr(converter, "scan2struct", lambda *args, **kwargs: None)

    def fail_write(*args, **kwargs):
        raise AssertionError("write_struct should not be called")

    monkeypatch.setattr(converter, "write_struct", fail_write)

    bru = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    bru.correct_slope = True
    bru.correct_offset = True
    bru.sample_upside_down = False
    bru.nifti_version = 1
    bru.qform_code = 1
    bru.sform_code = 2
    bru.get_acqp = False
    bru.get_method = False
    bru.get_reco = False
    bru.frame_body_as_frame_head = False
    bru.save_human_readable = True
    bru.save_b0_if_dwi = True
    bru.verbose = 1

    bru.convert_scan(str(input_scan), str(output_dir))
    assert output_dir.is_dir()


def test_convert_creates_study_output_and_calls_convert_scan(monkeypatch, tmp_path):
    input_dir, output_dir = _make_study_dir(tmp_path, ("scan1", "scan2"))

    bru = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    bru.pfo_study_bruker_input = str(input_dir)
    bru.pfo_study_nifti_output = str(output_dir)
    bru.study_name = "StudyA"
    bru.scans_list = ["scan1", "scan2"]
    bru.list_new_name_each_scan = ["new1", "new2"]

    calls = []

    def fake_convert_scan(self, pfo_input_scan, pfo_output_converted, **kwargs):
        calls.append((pfo_input_scan, pfo_output_converted, kwargs))

    monkeypatch.setattr(converter.Bruker2Nifti, "convert_scan", fake_convert_scan, raising=True)

    bru.convert()

    pfo_study = output_dir / "StudyA"
    assert pfo_study.is_dir()
    assert len(calls) == 2
    assert calls[0][0] == os.path.join(str(input_dir), "scan1")
    assert calls[0][1] == os.path.join(str(pfo_study), "new1")
    assert calls[0][2]["nifti_file_name"] == "new1"
    assert calls[1][0] == os.path.join(str(input_dir), "scan2")
    assert calls[1][1] == os.path.join(str(pfo_study), "new2")


def test_convert_prints_progress(monkeypatch, tmp_path, capsys):
    input_dir, output_dir = _make_study_dir(tmp_path, ("scan1",))
    bru = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    bru.pfo_study_bruker_input = str(input_dir)
    bru.pfo_study_nifti_output = str(output_dir)
    bru.study_name = "StudyB"
    bru.scans_list = ["scan1"]
    bru.list_new_name_each_scan = ["renamed"]

    monkeypatch.setattr(converter.Bruker2Nifti, "convert_scan", lambda *a, **k: None, raising=True)

    bru.convert()
    out = capsys.readouterr().out
    assert "Study conversion" in out
    assert "Converting experiment scan1" in out
    assert "Study converted and saved in" in out
