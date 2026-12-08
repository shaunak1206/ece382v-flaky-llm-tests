import os
import pytest

import bruker2nifti.converter as converter


def make_study(tmp_path, scan_names=("scan1", "scan2")):
    inp = tmp_path / "bruker_in"
    out = tmp_path / "nifti_out"
    inp.mkdir()
    out.mkdir()
    for name in scan_names:
        (inp / name).mkdir()
    return inp, out


def test_init_sets_defaults_and_explores_study(monkeypatch, tmp_path):
    inp, out = make_study(tmp_path, ("scanA", "scanB"))
    monkeypatch.setattr(converter, "get_list_scans", lambda path, print_structure=False: ["scanA", "scanB"])
    monkeypatch.setattr(converter, "get_subject_name", lambda path: "My Subject")

    b2n = converter.Bruker2Nifti(str(inp), str(out))

    assert b2n.pfo_study_bruker_input == str(inp)
    assert b2n.pfo_study_nifti_output == str(out)
    assert b2n.study_name == "MySubject"
    assert b2n.scans_list == ["scanA", "scanB"]
    assert b2n.list_new_name_each_scan == ["MySubject_scanA", "MySubject_scanB"]


def test_init_uses_given_study_name(monkeypatch, tmp_path):
    inp, out = make_study(tmp_path, ("scanA",))
    monkeypatch.setattr(converter, "get_list_scans", lambda path, print_structure=False: ["scanA"])
    called = {"subject": 0}

    def fake_subject_name(path):
        called["subject"] += 1
        return "Ignored"

    monkeypatch.setattr(converter, "get_subject_name", fake_subject_name)

    b2n = converter.Bruker2Nifti(str(inp), str(out), study_name="custom")

    assert b2n.study_name == "custom"
    assert called["subject"] == 0
    assert b2n.list_new_name_each_scan == ["custom_scanA"]


def test_explore_study_raises_if_input_missing(tmp_path):
    inp = tmp_path / "missing_in"
    out = tmp_path / "out"
    out.mkdir()

    with pytest.raises(IOError, match="Input folder does not exist"):
        converter.Bruker2Nifti(str(inp), str(out))


def test_explore_study_raises_if_output_missing(tmp_path):
    inp = tmp_path / "in"
    out = tmp_path / "missing_out"
    inp.mkdir()

    with pytest.raises(IOError, match="Output folder does not exist"):
        converter.Bruker2Nifti(str(inp), str(out))


def test_explore_study_raises_if_no_scans(monkeypatch, tmp_path):
    inp, out = make_study(tmp_path, ())
    monkeypatch.setattr(converter, "get_list_scans", lambda path, print_structure=False: [])
    monkeypatch.setattr(converter, "get_subject_name", lambda path: "Subject")

    with pytest.raises(IOError, match="No scans found"):
        converter.Bruker2Nifti(str(inp), str(out))


def test_explore_study_raises_if_scan_name_list_length_mismatch(monkeypatch, tmp_path):
    inp, out = make_study(tmp_path, ("scan1", "scan2"))
    monkeypatch.setattr(converter, "get_list_scans", lambda path, print_structure=False: ["scan1", "scan2"])
    monkeypatch.setattr(converter, "get_subject_name", lambda path: "Subject")

    b2n = converter.Bruker2Nifti(str(inp), str(out))
    b2n.list_new_name_each_scan = ["only_one_name"]

    with pytest.raises(IOError, match="does not have the same amount of scans"):
        b2n.explore_study()


def test_explore_study_respects_preselected_scans_and_names(monkeypatch, tmp_path):
    inp, out = make_study(tmp_path, ("scan1", "scan2", "scan3"))
    monkeypatch.setattr(converter, "get_list_scans", lambda path, print_structure=False: ["scan1", "scan2", "scan3"])
    monkeypatch.setattr(converter, "get_subject_name", lambda path: "Subject")

    b2n = converter.Bruker2Nifti(str(inp), str(out))
    b2n.scans_list = ["scan2", "scan3"]
    b2n.list_new_name_each_scan = ["s2", "s3"]
    b2n.explore_study()

    assert b2n.scans_list == ["scan2", "scan3"]
    assert b2n.list_new_name_each_scan == ["s2", "s3"]


def test_convert_scan_raises_if_input_scan_missing(monkeypatch, tmp_path):
    inp, out = make_study(tmp_path, ("scan1",))
    monkeypatch.setattr(converter, "get_list_scans", lambda path, print_structure=False: ["scan1"])
    monkeypatch.setattr(converter, "get_subject_name", lambda path: "Subject")
    b2n = converter.Bruker2Nifti(str(inp), str(out))

    with pytest.raises(IOError, match="Input folder does not exist"):
        b2n.convert_scan(str(tmp_path / "missing_scan"), str(tmp_path / "output"))


def test_convert_scan_creates_output_and_calls_core_functions(monkeypatch, tmp_path):
    inp, out = make_study(tmp_path, ("scan1",))
    monkeypatch.setattr(converter, "get_list_scans", lambda path, print_structure=False: ["scan1"])
    monkeypatch.setattr(converter, "get_subject_name", lambda path: "Subject")
    b2n = converter.Bruker2Nifti(str(inp), str(out))

    calls = {}

    def fake_scan2struct(pfo_input_scan, **kwargs):
        calls["scan2struct_args"] = (pfo_input_scan, kwargs)
        return {"struct": 1}

    def fake_write_struct(struct_scan, pfo_output_converted, **kwargs):
        calls["write_struct_args"] = (struct_scan, pfo_output_converted, kwargs)

    monkeypatch.setattr(converter, "scan2struct", fake_scan2struct)
    monkeypatch.setattr(converter, "write_struct", fake_write_struct)

    out_dir = tmp_path / "converted"
    b2n.convert_scan(str(inp / "scan1"), str(out_dir), nifti_file_name="myfile")

    assert out_dir.is_dir()
    assert calls["scan2struct_args"][0] == str(inp / "scan1")
    assert calls["scan2struct_args"][1]["nifti_version"] == 1
    assert calls["write_struct_args"][0] == {"struct": 1}
    assert calls["write_struct_args"][1] == str(out_dir)
    assert calls["write_struct_args"][2]["fin_scan"] == "myfile"


def test_convert_scan_does_not_call_write_struct_when_scan2struct_returns_none(monkeypatch, tmp_path):
    inp, out = make_study(tmp_path, ("scan1",))
    monkeypatch.setattr(converter, "get_list_scans", lambda path, print_structure=False: ["scan1"])
    monkeypatch.setattr(converter, "get_subject_name", lambda path: "Subject")
    b2n = converter.Bruker2Nifti(str(inp), str(out))

    monkeypatch.setattr(converter, "scan2struct", lambda *args, **kwargs: None)

    called = {"write": 0}

    def fake_write_struct(*args, **kwargs):
        called["write"] += 1

    monkeypatch.setattr(converter, "write_struct", fake_write_struct)

    out_dir = tmp_path / "converted"
    b2n.convert_scan(str(inp / "scan1"), str(out_dir))

    assert out_dir.is_dir()
    assert called["write"] == 0


def test_convert_scan_passes_all_option_flags(monkeypatch, tmp_path):
    inp, out = make_study(tmp_path, ("scan1",))
    monkeypatch.setattr(converter, "get_list_scans", lambda path, print_structure=False: ["scan1"])
    monkeypatch.setattr(converter, "get_subject_name", lambda path: "Subject")
    b2n = converter.Bruker2Nifti(str(inp), str(out))
    b2n.correct_slope = False
    b2n.correct_offset = False
    b2n.sample_upside_down = True
    b2n.frame_body_as_frame_head = True
    b2n.get_acqp = True
    b2n.get_method = True
    b2n.get_reco = True
    b2n.nifti_version = 2
    b2n.qform_code = 11
    b2n.sform_code = 22

    captured = {}

    def fake_scan2struct(pfo_input_scan, **kwargs):
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(converter, "scan2struct", fake_scan2struct)
    monkeypatch.setattr(converter, "write_struct", lambda *args, **kwargs: None)

    b2n.convert_scan(str(inp / "scan1"), str(tmp_path / "converted"))

    assert captured["correct_slope"] is False
    assert captured["correct_offset"] is False
    assert captured["sample_upside_down"] is True
    assert captured["frame_body_as_frame_head"] is True
    assert captured["get_acqp"] is True
    assert captured["get_method"] is True
    assert captured["get_reco"] is True
    assert captured["nifti_version"] == 2
    assert captured["qform_code"] == 11
    assert captured["sform_code"] == 22


def test_show_study_structure_prints_version(monkeypatch, tmp_path, capsys):
    inp, out = make_study(tmp_path, ("scan1",))
    monkeypatch.setattr(converter, "get_list_scans", lambda path, print_structure=False: ["scan1"])
    monkeypatch.setattr(converter, "get_subject_name", lambda path: "Subject")
    b2n = converter.Bruker2Nifti(str(inp), str(out))

    monkeypatch.setattr(converter, "get_list_scans", lambda path: ["scan1"])
    monkeypatch.setattr(converter, "bruker_read_files", lambda kind, p: {"ACQ_sw_version": ["PV6"]})

    b2n.show_study_structure()
    captured = capsys.readouterr().out

    assert "Study folder structure:" in captured
    assert "List of scans: ['scan1']" in captured
    assert "Version: PV6" in captured


def test_show_study_structure_raises_if_input_missing(tmp_path):
    inp = tmp_path / "missing"
    out = tmp_path / "out"
    out.mkdir()

    with pytest.raises(IOError, match="Input folder does not exist"):
        converter.Bruker2Nifti(str(inp), str(out))


def test_convert_creates_study_folder_and_converts_each_scan(monkeypatch, tmp_path, capsys):
    inp, out = make_study(tmp_path, ("scan1", "scan2"))
    monkeypatch.setattr(converter, "get_list_scans", lambda path, print_structure=False: ["scan1", "scan2"])
    monkeypatch.setattr(converter, "get_subject_name", lambda path: "My Subject")

    b2n = converter.Bruker2Nifti(str(inp), str(out))

    calls = []

    def fake_convert_scan(pfo_input_scan, pfo_output_converted, **kwargs):
        calls.append((pfo_input_scan, pfo_output_converted, kwargs))

    monkeypatch.setattr(b2n, "convert_scan", fake_convert_scan)

    b2n.convert()
    captured = capsys.readouterr().out

    expected_study_dir = os.path.join(str(out), b2n.study_name)
    assert os.path.isdir(expected_study_dir)
    assert len(calls) == 2
    assert calls[0][0] == os.path.join(str(inp), "scan1")
    assert calls[0][1] == os.path.join(expected_study_dir, "MySubject_scan1")
    assert calls[0][2]["nifti_file_name"] == "MySubject_scan1"
    assert "Study conversion" in captured
    assert "Study converted and saved" in captured


def test_convert_passes_selected_scan_names(monkeypatch, tmp_path):
    inp, out = make_study(tmp_path, ("scanA", "scanB", "scanC"))
    monkeypatch.setattr(converter, "get_list_scans", lambda path, print_structure=False: ["scanA", "scanB", "scanC"])
    monkeypatch.setattr(converter, "get_subject_name", lambda path: "Subject")

    b2n = converter.Bruker2Nifti(str(inp), str(out))
    b2n.scans_list = ["scanB", "scanC"]
    b2n.list_new_name_each_scan = ["B_new", "C_new"]

    calls = []

    def fake_convert_scan(pfo_input_scan, pfo_output_converted, **kwargs):
        calls.append((pfo_input_scan, pfo_output_converted, kwargs))

    monkeypatch.setattr(b2n, "convert_scan", fake_convert_scan)

    b2n.convert()

    assert len(calls) == 2
    assert calls[0][0].endswith(os.path.join("bruker_in", "scanB"))
    assert calls[0][1].endswith(os.path.join(b2n.study_name, "B_new"))
    assert calls[1][1].endswith(os.path.join(b2n.study_name, "C_new"))
