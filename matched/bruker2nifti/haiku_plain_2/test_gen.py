import os

import pytest

import bruker2nifti.converter as converter_module
from bruker2nifti.converter import Bruker2Nifti


@pytest.fixture
def study_dirs(tmp_path):
    """Create an existing Bruker input folder and an existing NIfTI output folder."""
    pfo_in = tmp_path / "bruker_in"
    pfo_out = tmp_path / "nifti_out"
    pfo_in.mkdir()
    pfo_out.mkdir()
    return str(pfo_in), str(pfo_out)


@pytest.fixture
def fake_getters(monkeypatch):
    """Replace the Bruker folder-parsing helpers with deterministic fakes."""
    calls = {"list_scans": [], "subject_name": []}

    def fake_get_list_scans(pfo, print_structure=True):
        calls["list_scans"].append(pfo)
        return ["1", "2"]

    def fake_get_subject_name(pfo):
        calls["subject_name"].append(pfo)
        return "Subj A-1"

    monkeypatch.setattr(converter_module, "get_list_scans", fake_get_list_scans)
    monkeypatch.setattr(converter_module, "get_subject_name", fake_get_subject_name)
    return calls


@pytest.fixture
def converter(study_dirs, fake_getters):
    pfo_in, pfo_out = study_dirs
    return Bruker2Nifti(pfo_in, pfo_out)


def test_init_stores_paths_and_default_settings(study_dirs, fake_getters):
    pfo_in, pfo_out = study_dirs
    bru = Bruker2Nifti(pfo_in, pfo_out)

    assert bru.pfo_study_bruker_input == pfo_in
    assert bru.pfo_study_nifti_output == pfo_out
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


def test_init_missing_input_folder_raises(tmp_path, study_dirs, fake_getters):
    _, pfo_out = study_dirs
    with pytest.raises(IOError, match="Input folder does not exist"):
        Bruker2Nifti(str(tmp_path / "missing_in"), pfo_out)


def test_init_missing_output_folder_raises(tmp_path, study_dirs, fake_getters):
    pfo_in, _ = study_dirs
    with pytest.raises(IOError, match="Output folder does not exist"):
        Bruker2Nifti(pfo_in, str(tmp_path / "missing_out"))


def test_explore_study_fills_scans_list_from_getter(converter, study_dirs, fake_getters):
    pfo_in, _ = study_dirs
    assert converter.scans_list == ["1", "2"]
    assert fake_getters["list_scans"] == [pfo_in]


def test_explore_study_raises_when_no_scans_found(study_dirs, monkeypatch):
    pfo_in, pfo_out = study_dirs
    monkeypatch.setattr(converter_module, "get_list_scans", lambda pfo, print_structure=True: [])
    monkeypatch.setattr(converter_module, "get_subject_name", lambda pfo: "Subj")
    with pytest.raises(IOError, match="No scans found"):
        Bruker2Nifti(pfo_in, pfo_out)


def test_explore_study_keeps_user_scans_list_without_calling_getter(study_dirs, fake_getters):
    pfo_in, pfo_out = study_dirs
    bru = Bruker2Nifti.__new__(Bruker2Nifti)
    bru.pfo_study_bruker_input = pfo_in
    bru.pfo_study_nifti_output = pfo_out
    bru.study_name = "study"
    bru.scans_list = ["5"]
    bru.list_new_name_each_scan = ["custom"]
    bru.explore_study()

    assert bru.scans_list == ["5"]
    assert bru.list_new_name_each_scan == ["custom"]
    assert fake_getters["list_scans"] == []


def test_study_name_derived_from_subject_when_none(converter, fake_getters):
    # "Subj A-1" -> spaces to underscores -> "Subj_A-1" -> alphanumerics only
    assert converter.study_name == "SubjA1"
    assert len(fake_getters["subject_name"]) == 1


def test_study_name_given_is_kept(study_dirs, fake_getters):
    pfo_in, pfo_out = study_dirs
    bru = Bruker2Nifti(pfo_in, pfo_out, study_name="my_study")
    assert bru.study_name == "my_study"
    assert fake_getters["subject_name"] == []


def test_study_name_empty_string_is_derived(study_dirs, fake_getters):
    pfo_in, pfo_out = study_dirs
    bru = Bruker2Nifti(pfo_in, pfo_out, study_name="")
    assert bru.study_name == "SubjA1"


def test_default_new_names_combine_study_name_and_scan(converter):
    assert converter.list_new_name_each_scan == ["SubjA1_1", "SubjA1_2"]


def test_custom_new_names_are_kept(study_dirs, fake_getters):
    pfo_in, pfo_out = study_dirs
    bru = Bruker2Nifti.__new__(Bruker2Nifti)
    bru.pfo_study_bruker_input = pfo_in
    bru.pfo_study_nifti_output = pfo_out
    bru.study_name = "study"
    bru.scans_list = ["1", "2"]
    bru.list_new_name_each_scan = ["first", "second"]
    bru.explore_study()
    assert bru.list_new_name_each_scan == ["first", "second"]


def test_custom_new_names_length_mismatch_raises(study_dirs, fake_getters):
    pfo_in, pfo_out = study_dirs
    bru = Bruker2Nifti.__new__(Bruker2Nifti)
    bru.pfo_study_bruker_input = pfo_in
    bru.pfo_study_nifti_output = pfo_out
    bru.study_name = "study"
    bru.scans_list = ["1", "2"]
    bru.list_new_name_each_scan = ["only_one"]
    with pytest.raises(IOError, match="does not have the same amount of scans"):
        bru.explore_study()


def test_show_study_structure_missing_input_raises(converter, tmp_path):
    converter.pfo_study_bruker_input = str(tmp_path / "nowhere")
    with pytest.raises(IOError, match="Input folder does not exist"):
        converter.show_study_structure()


def test_show_study_structure_prints_scans_and_version(converter, study_dirs, monkeypatch, capsys):
    pfo_in, _ = study_dirs
    read_calls = []

    def fake_bruker_read_files(name, pfo):
        read_calls.append((name, pfo))
        return {"ACQ_sw_version": ["PV-6.0.1"]}

    monkeypatch.setattr(converter_module, "bruker_read_files", fake_bruker_read_files)
    converter.show_study_structure()

    out = capsys.readouterr().out
    assert "['1', '2']" in out
    assert "PV-6.0.1" in out
    assert read_calls == [("acqp", os.path.join(pfo_in, "1"))]


def test_convert_scan_missing_input_raises(converter, tmp_path):
    with pytest.raises(IOError, match="Input folder does not exist"):
        converter.convert_scan(str(tmp_path / "no_scan"), str(tmp_path / "out_scan"))


def test_convert_scan_creates_output_folder_by_default(converter, study_dirs, monkeypatch, tmp_path):
    pfo_in, _ = study_dirs
    monkeypatch.setattr(converter_module, "scan2struct", lambda *a, **k: None)
    monkeypatch.setattr(converter_module, "write_struct", lambda *a, **k: None)

    pfo_scan_out = str(tmp_path / "new_scan_out")
    converter.convert_scan(pfo_in, pfo_scan_out)
    assert os.path.isdir(pfo_scan_out)


def test_convert_scan_does_not_create_output_when_disabled(converter, study_dirs, monkeypatch, tmp_path):
    pfo_in, _ = study_dirs
    monkeypatch.setattr(converter_module, "scan2struct", lambda *a, **k: None)
    monkeypatch.setattr(converter_module, "write_struct", lambda *a, **k: None)

    pfo_scan_out = str(tmp_path / "not_created")
    converter.convert_scan(pfo_in, pfo_scan_out, create_output_folder_if_not_exists=False)
    assert not os.path.exists(pfo_scan_out)


def test_convert_scan_passes_settings_to_scan2struct(converter, study_dirs, monkeypatch, tmp_path):
    pfo_in, _ = study_dirs
    captured = {}

    def fake_scan2struct(pfo, **kwargs):
        captured["pfo"] = pfo
        captured.update(kwargs)
        return None

    monkeypatch.setattr(converter_module, "scan2struct", fake_scan2struct)
    monkeypatch.setattr(converter_module, "write_struct", lambda *a, **k: None)

    converter.sample_upside_down = True
    converter.get_reco = True
    converter.frame_body_as_frame_head = True
    converter.convert_scan(pfo_in, str(tmp_path / "scan_out"))

    assert captured["pfo"] == pfo_in
    assert captured["correct_slope"] is True
    assert captured["correct_offset"] is True
    assert captured["sample_upside_down"] is True
    assert captured["nifti_version"] == 1
    assert captured["qform_code"] == 1
    assert captured["sform_code"] == 2
    assert captured["get_acqp"] is False
    assert captured["get_method"] is False
    assert captured["get_reco"] is True
    assert captured["frame_body_as_frame_head"] is True


def test_convert_scan_writes_struct_when_scan2struct_returns_data(converter, study_dirs, monkeypatch, tmp_path):
    pfo_in, _ = study_dirs
    struct = {"data": [1, 2, 3]}
    written = {}

    monkeypatch.setattr(converter_module, "scan2struct", lambda pfo, **k: struct)

    def fake_write_struct(s, pfo_out, **kwargs):
        written["struct"] = s
        written["pfo_out"] = pfo_out
        written.update(kwargs)

    monkeypatch.setattr(converter_module, "write_struct", fake_write_struct)

    pfo_scan_out = str(tmp_path / "scan_out")
    converter.convert_scan(pfo_in, pfo_scan_out, nifti_file_name="my_file")

    assert written["struct"] is struct
    assert written["pfo_out"] == pfo_scan_out
    assert written["fin_scan"] == "my_file"
    assert written["save_human_readable"] is True
    assert written["save_b0_if_dwi"] is True
    assert written["verbose"] == 1


def test_convert_scan_skips_write_when_struct_is_none(converter, study_dirs, monkeypatch, tmp_path):
    pfo_in, _ = study_dirs
    write_calls = []

    monkeypatch.setattr(converter_module, "scan2struct", lambda pfo, **k: None)
    monkeypatch.setattr(converter_module, "write_struct", lambda *a, **k: write_calls.append(a))

    converter.convert_scan(pfo_in, str(tmp_path / "scan_out"))
    assert write_calls == []


def test_convert_iterates_scans_and_builds_expected_paths(converter, study_dirs, monkeypatch):
    pfo_in, pfo_out = study_dirs
    calls = []

    def recorder(self_unused, pfo_input_scan, pfo_output_converted,
                 nifti_file_name=None, create_output_folder_if_not_exists=True):
        calls.append((pfo_input_scan, pfo_output_converted, nifti_file_name,
                      create_output_folder_if_not_exists))

    monkeypatch.setattr(converter, "convert_scan", lambda *a, **k: recorder(None, *a, **k))
    converter.convert()

    study_out = os.path.join(pfo_out, "SubjA1")
    assert os.path.isdir(study_out)
    assert calls == [
        (os.path.join(pfo_in, "1"), os.path.join(study_out, "SubjA1_1"), "SubjA1_1", True),
        (os.path.join(pfo_in, "2"), os.path.join(study_out, "SubjA1_2"), "SubjA1_2", True),
    ]


def test_convert_raises_if_study_output_folder_already_exists(converter, study_dirs):
    _, pfo_out = study_dirs
    os.makedirs(os.path.join(pfo_out, "SubjA1"))
    with pytest.raises(OSError):
        converter.convert()
