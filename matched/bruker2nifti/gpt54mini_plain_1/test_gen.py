import os
from unittest.mock import Mock

import pytest

import bruker2nifti.converter as converter


def make_dirs(tmp_path, input_name="input", output_name="output"):
    p_in = tmp_path / input_name
    p_out = tmp_path / output_name
    p_in.mkdir()
    p_out.mkdir()
    return str(p_in), str(p_out)


def test_init_calls_explore_study(monkeypatch, tmp_path):
    p_in, p_out = make_dirs(tmp_path)
    called = {"n": 0}

    def fake_explore(self):
        called["n"] += 1

    monkeypatch.setattr(converter.Bruker2Nifti, "explore_study", fake_explore)
    obj = converter.Bruker2Nifti(p_in, p_out)

    assert called["n"] == 1
    assert obj.pfo_study_bruker_input == p_in
    assert obj.pfo_study_nifti_output == p_out
    assert obj.nifti_version == 1
    assert obj.qform_code == 1
    assert obj.sform_code == 2
    assert obj.save_human_readable is True
    assert obj.save_b0_if_dwi is True


def test_explore_study_raises_if_input_folder_missing(tmp_path):
    p_in = str(tmp_path / "missing_input")
    p_out = str(tmp_path / "output")
    os.makedirs(p_out)

    obj = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    obj.pfo_study_bruker_input = p_in
    obj.pfo_study_nifti_output = p_out
    obj.scans_list = None
    obj.list_new_name_each_scan = None
    obj.study_name = None

    with pytest.raises(IOError, match="Input folder does not exist"):
        obj.explore_study()


def test_explore_study_raises_if_output_folder_missing(tmp_path):
    p_in = str(tmp_path / "input")
    p_out = str(tmp_path / "missing_output")
    os.makedirs(p_in)

    obj = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    obj.pfo_study_bruker_input = p_in
    obj.pfo_study_nifti_output = p_out
    obj.scans_list = None
    obj.list_new_name_each_scan = None
    obj.study_name = None

    with pytest.raises(IOError, match="Output folder does not exist"):
        obj.explore_study()


def test_explore_study_uses_get_list_scans_and_sanitizes_study_name(monkeypatch, tmp_path):
    p_in, p_out = make_dirs(tmp_path)
    monkeypatch.setattr(converter, "get_list_scans", lambda path, print_structure=False: ["scan1", "scan 2"])
    monkeypatch.setattr(converter, "get_subject_name", lambda path: "My Subject-01")

    obj = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    obj.pfo_study_bruker_input = p_in
    obj.pfo_study_nifti_output = p_out
    obj.scans_list = None
    obj.list_new_name_each_scan = None
    obj.study_name = None

    obj.explore_study()

    assert obj.scans_list == ["scan1", "scan 2"]
    assert obj.study_name == "MySubject01"
    assert obj.list_new_name_each_scan == ["MySubject01_scan1", "MySubject01_scan 2"]


def test_explore_study_keeps_existing_study_name_and_names(monkeypatch, tmp_path):
    p_in, p_out = make_dirs(tmp_path)
    monkeypatch.setattr(converter, "get_list_scans", lambda path, print_structure=False: ["scanA"])

    obj = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    obj.pfo_study_bruker_input = p_in
    obj.pfo_study_nifti_output = p_out
    obj.scans_list = None
    obj.list_new_name_each_scan = None
    obj.study_name = "AlreadySet"

    obj.explore_study()

    assert obj.study_name == "AlreadySet"
    assert obj.list_new_name_each_scan == ["AlreadySet_scanA"]


def test_explore_study_raises_if_no_scans_found(monkeypatch, tmp_path):
    p_in, p_out = make_dirs(tmp_path)
    monkeypatch.setattr(converter, "get_list_scans", lambda path, print_structure=False: [])
    monkeypatch.setattr(converter, "get_subject_name", lambda path: "Subject")

    obj = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    obj.pfo_study_bruker_input = p_in
    obj.pfo_study_nifti_output = p_out
    obj.scans_list = None
    obj.list_new_name_each_scan = None
    obj.study_name = None

    with pytest.raises(IOError, match="No scans found"):
        obj.explore_study()


def test_explore_study_raises_if_custom_names_length_mismatch(monkeypatch, tmp_path):
    p_in, p_out = make_dirs(tmp_path)
    monkeypatch.setattr(converter, "get_list_scans", lambda path, print_structure=False: ["scan1", "scan2"])
    monkeypatch.setattr(converter, "get_subject_name", lambda path: "Subject")

    obj = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    obj.pfo_study_bruker_input = p_in
    obj.pfo_study_nifti_output = p_out
    obj.scans_list = None
    obj.list_new_name_each_scan = ["only_one_name"]
    obj.study_name = "Subject"

    with pytest.raises(IOError, match="does not have the same amount of scans"):
        obj.explore_study()


def test_show_study_structure_prints_version(monkeypatch, tmp_path, capsys):
    p_in, _ = make_dirs(tmp_path)
    monkeypatch.setattr(converter, "get_list_scans", lambda path: ["scan1"])
    monkeypatch.setattr(converter, "bruker_read_files", lambda kind, scan_path: {"ACQ_sw_version": ["PV6.0"]})

    obj = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    obj.pfo_study_bruker_input = p_in

    obj.show_study_structure()
    out = capsys.readouterr().out

    assert "Study folder structure:" in out
    assert "List of scans: ['scan1']" in out
    assert "Version: PV6.0" in out


def test_show_study_structure_raises_if_input_missing(tmp_path):
    p_in = str(tmp_path / "missing")
    obj = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    obj.pfo_study_bruker_input = p_in

    with pytest.raises(IOError, match="Input folder does not exist"):
        obj.show_study_structure()


def test_convert_scan_raises_if_input_scan_missing(tmp_path):
    p_in = str(tmp_path / "missing_scan")
    p_out = str(tmp_path / "out")

    obj = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)

    with pytest.raises(IOError, match="Input folder does not exist"):
        obj.convert_scan(p_in, p_out)


def test_convert_scan_calls_scan2struct_and_write_struct(monkeypatch, tmp_path):
    p_in = tmp_path / "scan"
    p_out = tmp_path / "converted"
    p_in.mkdir()

    scan2struct_mock = Mock(return_value={"some": "struct"})
    write_struct_mock = Mock()
    monkeypatch.setattr(converter, "scan2struct", scan2struct_mock)
    monkeypatch.setattr(converter, "write_struct", write_struct_mock)

    obj = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    obj.correct_slope = True
    obj.correct_offset = False
    obj.sample_upside_down = True
    obj.nifti_version = 2
    obj.qform_code = 11
    obj.sform_code = 22
    obj.get_acqp = True
    obj.get_method = False
    obj.get_reco = True
    obj.frame_body_as_frame_head = True
    obj.save_human_readable = False
    obj.save_b0_if_dwi = False
    obj.verbose = 3

    obj.convert_scan(str(p_in), str(p_out), nifti_file_name="name.nii")

    assert p_out.is_dir()
    scan2struct_mock.assert_called_once_with(
        str(p_in),
        correct_slope=True,
        correct_offset=False,
        sample_upside_down=True,
        nifti_version=2,
        qform_code=11,
        sform_code=22,
        get_acqp=True,
        get_method=False,
        get_reco=True,
        frame_body_as_frame_head=True,
    )
    write_struct_mock.assert_called_once_with(
        {"some": "struct"},
        str(p_out),
        fin_scan="name.nii",
        save_human_readable=False,
        save_b0_if_dwi=False,
        verbose=3,
    )


def test_convert_scan_does_not_write_when_scan2struct_returns_none(monkeypatch, tmp_path):
    p_in = tmp_path / "scan"
    p_out = tmp_path / "converted"
    p_in.mkdir()

    monkeypatch.setattr(converter, "scan2struct", lambda *args, **kwargs: None)
    write_struct_mock = Mock()
    monkeypatch.setattr(converter, "write_struct", write_struct_mock)

    obj = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    obj.correct_slope = True
    obj.correct_offset = True
    obj.sample_upside_down = False
    obj.nifti_version = 1
    obj.qform_code = 1
    obj.sform_code = 2
    obj.get_acqp = False
    obj.get_method = False
    obj.get_reco = False
    obj.frame_body_as_frame_head = False
    obj.save_human_readable = True
    obj.save_b0_if_dwi = True
    obj.verbose = 1

    obj.convert_scan(str(p_in), str(p_out))

    assert p_out.is_dir()
    write_struct_mock.assert_not_called()


def test_convert_creates_study_folder_and_converts_each_scan(monkeypatch, tmp_path, capsys):
    p_in, p_out = make_dirs(tmp_path)
    obj = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    obj.pfo_study_bruker_input = p_in
    obj.pfo_study_nifti_output = p_out
    obj.study_name = "MyStudy"
    obj.scans_list = ["scan1", "scan2"]
    obj.list_new_name_each_scan = ["A", "B"]
    obj.convert_scan = Mock()

    obj.convert()

    assert os.path.isdir(os.path.join(p_out, "MyStudy"))
    assert obj.convert_scan.call_count == 2
    obj.convert_scan.assert_any_call(
        os.path.join(p_in, "scan1"),
        os.path.join(p_out, "MyStudy", "A"),
        create_output_folder_if_not_exists=True,
        nifti_file_name="A",
    )
    obj.convert_scan.assert_any_call(
        os.path.join(p_in, "scan2"),
        os.path.join(p_out, "MyStudy", "B"),
        create_output_folder_if_not_exists=True,
        nifti_file_name="B",
    )
    out = capsys.readouterr().out
    assert "Study conversion" in out
    assert "started:" in out
    assert "Study converted and saved in" in out


def test_convert_raises_if_study_folder_already_exists(tmp_path):
    p_in, p_out = make_dirs(tmp_path)
    os.makedirs(os.path.join(p_out, "MyStudy"))

    obj = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    obj.pfo_study_bruker_input = p_in
    obj.pfo_study_nifti_output = p_out
    obj.study_name = "MyStudy"
    obj.scans_list = ["scan1"]
    obj.list_new_name_each_scan = ["name1"]
    obj.convert_scan = Mock()

    with pytest.raises(FileExistsError):
        obj.convert()


def test_convert_passes_scan_and_output_names_in_order(tmp_path, monkeypatch):
    p_in, p_out = make_dirs(tmp_path)
    obj = converter.Bruker2Nifti.__new__(converter.Bruker2Nifti)
    obj.pfo_study_bruker_input = p_in
    obj.pfo_study_nifti_output = p_out
    obj.study_name = "StudyX"
    obj.scans_list = ["s1", "s2", "s3"]
    obj.list_new_name_each_scan = ["n1", "n2", "n3"]
    calls = []

    def fake_convert_scan(p1, p2, **kwargs):
        calls.append((p1, p2, kwargs))

    obj.convert_scan = fake_convert_scan
    obj.convert()

    assert [c[0] for c in calls] == [os.path.join(p_in, "s1"), os.path.join(p_in, "s2"), os.path.join(p_in, "s3")]
    assert [c[1] for c in calls] == [
        os.path.join(p_out, "StudyX", "n1"),
        os.path.join(p_out, "StudyX", "n2"),
        os.path.join(p_out, "StudyX", "n3"),
    ]
    assert all(c[2]["nifti_file_name"] in {"n1", "n2", "n3"} for c in calls)
