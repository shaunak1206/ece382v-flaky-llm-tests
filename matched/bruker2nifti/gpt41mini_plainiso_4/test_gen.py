import os
import shutil
import pytest
from bruker2nifti.converter import Bruker2Nifti


# Helper functions to create dummy folder structure for tests
def create_dummy_bruker_study(tmp_path, scan_names=None):
    if scan_names is None:
        scan_names = ["scan1", "scan2"]
    for sn in scan_names:
        (tmp_path / sn).mkdir()
    return scan_names


def test_init_sets_attributes_and_explore_study_called(monkeypatch, tmp_path):
    # Patch get_list_scans and get_subject_name to control explore_study behavior
    monkeypatch.setattr("bruker2nifti._getters.get_list_scans", lambda path, print_structure=False: ["scanA", "scanB"])
    monkeypatch.setattr("bruker2nifti._getters.get_subject_name", lambda path: "subject 1")
    # Setup input/output dirs
    pfo_in = tmp_path / "in"
    pfo_in.mkdir()
    pfo_out = tmp_path / "out"
    pfo_out.mkdir()

    b2n = Bruker2Nifti(str(pfo_in), str(pfo_out))

    assert b2n.pfo_study_bruker_input == str(pfo_in)
    assert b2n.pfo_study_nifti_output == str(pfo_out)
    # From monkeypatch replacing get_list_scans and get_subject_name
    assert b2n.scans_list == ["scanA", "scanB"]
    # study_name derived from get_subject_name with spaces replaced and non-alphanumeric removed
    assert b2n.study_name == "subject1"
    assert isinstance(b2n.list_new_name_each_scan, list)
    assert len(b2n.list_new_name_each_scan) == len(b2n.scans_list)


def test_init_raises_error_if_input_folder_not_exist(tmp_path):
    pfo_out = tmp_path / "out"
    pfo_out.mkdir()
    with pytest.raises(IOError, match="Input folder does not exist"):
        Bruker2Nifti(str(tmp_path / "nonexistent_input"), str(pfo_out))


def test_init_raises_error_if_output_folder_not_exist(tmp_path):
    pfo_in = tmp_path / "in"
    pfo_in.mkdir()
    with pytest.raises(IOError, match="Output folder does not exist"):
        Bruker2Nifti(str(pfo_in), str(tmp_path / "nonexistent_output"))


def test_init_raises_error_if_scans_list_empty(monkeypatch, tmp_path):
    monkeypatch.setattr("bruker2nifti._getters.get_list_scans", lambda path, print_structure=False: [])
    pfo_in = tmp_path / "in"
    pfo_in.mkdir()
    pfo_out = tmp_path / "out"
    pfo_out.mkdir()
    with pytest.raises(IOError, match="No scans found"):
        Bruker2Nifti(str(pfo_in), str(pfo_out))


def test_init_raises_error_if_list_new_name_each_scan_length_mismatch(monkeypatch, tmp_path):
    monkeypatch.setattr("bruker2nifti._getters.get_list_scans", lambda path, print_structure=False: ["scan1", "scan2"])
    monkeypatch.setattr("bruker2nifti._getters.get_subject_name", lambda path: "subject")
    pfo_in = tmp_path / "in"
    pfo_in.mkdir()
    pfo_out = tmp_path / "out"
    pfo_out.mkdir()

    # Create Bruker2Nifti instance bypassing explore_study
    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
    b2n.pfo_study_bruker_input = str(pfo_in)
    b2n.pfo_study_nifti_output = str(pfo_out)
    b2n.study_name = None
    b2n.scans_list = ["scan1", "scan2"]
    b2n.list_new_name_each_scan = ["onlyone"]
    with pytest.raises(IOError, match="list_name_each_scan .* does not have the same amount of scans"):
        # Manually call explore_study to trigger the length check and exception
        Bruker2Nifti.explore_study(b2n)


def test_show_study_structure_prints(monkeypatch, capsys, tmp_path):
    scan_list = ["s1", "s2"]

    monkeypatch.setattr("bruker2nifti._getters.get_list_scans", lambda p: scan_list)
    monkeypatch.setattr(
        "bruker2nifti._utils.bruker_read_files",
        lambda filetype, pfi_first_scan: {"ACQ_sw_version": ["version123"]},
    )

    pfo_in = tmp_path / "in"
    pfo_in.mkdir()
    for s in scan_list:
        (pfo_in / s).mkdir()

    pfo_out = tmp_path / "out"
    pfo_out.mkdir()

    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
    b2n.pfo_study_bruker_input = str(pfo_in)
    b2n.show_study_structure()

    captured = capsys.readouterr()
    assert "Study folder structure:" in captured.out
    for sc in scan_list:
        assert sc in captured.out
    assert "version123" in captured.out


def test_show_study_structure_raises_error_if_input_not_exist(tmp_path):
    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
    b2n.pfo_study_bruker_input = str(tmp_path / "noexisting")
    with pytest.raises(IOError, match="Input folder does not exist"):
        b2n.show_study_structure()


def test_convert_scan_creates_output_folder_and_calls_core(monkeypatch, tmp_path):
    # Patch scan2struct to return dummy dict
    monkeypatch.setattr("bruker2nifti._cores.scan2struct", lambda *args, **kwargs: {"dummy": 123})
    dummy_write_called = {}

    def dummy_write_struct(struct_scan, pfo_out, fin_scan=None, save_human_readable=None, save_b0_if_dwi=None, verbose=None):
        dummy_write_called["called"] = True
        dummy_write_called["pfo_out"] = pfo_out
        dummy_write_called["fin_scan"] = fin_scan
        dummy_write_called["struct"] = struct_scan

    monkeypatch.setattr("bruker2nifti._cores.write_struct", dummy_write_struct)

    pfo_scan_in = tmp_path / "scan_in"
    pfo_scan_in.mkdir()
    pfo_out = tmp_path / "output"

    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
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
    b2n.save_human_readable = True
    b2n.save_b0_if_dwi = True
    b2n.verbose = 1

    # Output folder does not exist: should be created
    b2n.convert_scan(str(pfo_scan_in), str(pfo_out), nifti_file_name="nifti_file")

    assert os.path.isdir(pfo_out)
    assert dummy_write_called.get("called") is True
    assert dummy_write_called.get("fin_scan") == "nifti_file"
    assert dummy_write_called.get("pfo_out") == str(pfo_out)
    assert isinstance(dummy_write_called.get("struct"), dict)


def test_convert_scan_skips_write_when_scan2struct_returns_none(monkeypatch, tmp_path):
    monkeypatch.setattr("bruker2nifti._cores.scan2struct", lambda *args, **kwargs: None)
    dummy_write_called = {}

    def dummy_write_struct(*args, **kwargs):
        dummy_write_called["called"] = True

    monkeypatch.setattr("bruker2nifti._cores.write_struct", dummy_write_struct)

    pfo_scan_in = tmp_path / "scan_in"
    pfo_scan_in.mkdir()
    pfo_out = tmp_path / "output"

    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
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
    b2n.save_human_readable = True
    b2n.save_b0_if_dwi = True
    b2n.verbose = 1

    b2n.convert_scan(str(pfo_scan_in), str(pfo_out))

    # write_struct should not be called because scan2struct returned None
    assert not dummy_write_called.get("called", False)


def test_convert_scan_raises_error_if_input_folder_missing(tmp_path):
    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
    with pytest.raises(IOError, match="Input folder does not exist"):
        b2n.convert_scan(str(tmp_path / "nonexistent"), str(tmp_path / "out"))


def test_convert_creates_output_and_calls_convert_scan(monkeypatch, tmp_path):
    # Setup dummy scans list and new names
    scan_names = ["scan1", "scan2"]
    new_names = ["newscan1", "newscan2"]
    pfo_bruker = tmp_path / "bruker"
    pfo_bruker.mkdir()
    for sc in scan_names:
        (pfo_bruker / sc).mkdir()

    pfo_nifti_out = tmp_path / "nifti_out"
    pfo_nifti_out.mkdir()

    calls = []

    def dummy_convert_scan(self, pfo_input_scan, pfo_output_converted, nifti_file_name=None, create_output_folder_if_not_exists=True):
        calls.append((pfo_input_scan, pfo_output_converted, nifti_file_name, create_output_folder_if_not_exists))

    monkeypatch.setattr("bruker2nifti.converter.Bruker2Nifti.convert_scan", dummy_convert_scan)

    # Create instance with preset attributes (skip explore_study)
    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
    b2n.pfo_study_bruker_input = str(pfo_bruker)
    b2n.pfo_study_nifti_output = str(pfo_nifti_out)
    b2n.study_name = "thestudy"
    b2n.scans_list = scan_names
    b2n.list_new_name_each_scan = new_names

    # The convert method creates output folder: test that folder is created
    b2n.convert()

    expected_out_folder = pfo_nifti_out / b2n.study_name
    assert os.path.isdir(expected_out_folder)

    # convert_scan called once per scan
    assert len(calls) == len(scan_names)
    for i, (pfo_in, pfo_out, name, create_flag) in enumerate(calls):
        assert pfo_in == os.path.join(str(pfo_bruker), scan_names[i])
        assert pfo_out == os.path.join(str(expected_out_folder), new_names[i])
        assert name == new_names[i]
        assert create_flag is True


def test_convert_prints_progress(monkeypatch, capsys, tmp_path):
    scan_names = ["scan1"]
    new_names = ["ns1"]
    pfo_bruker = tmp_path / "bruker"
    pfo_bruker.mkdir()
    (pfo_bruker / "scan1").mkdir()
    pfo_nifti_out = tmp_path / "nifti_out"
    pfo_nifti_out.mkdir()

    def dummy_convert_scan(self, pfo_input_scan, pfo_output_converted, nifti_file_name=None, create_output_folder_if_not_exists=True):
        pass

    monkeypatch.setattr("bruker2nifti.converter.Bruker2Nifti.convert_scan", dummy_convert_scan)

    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
    b2n.pfo_study_bruker_input = str(pfo_bruker)
    b2n.pfo_study_nifti_output = str(pfo_nifti_out)
    b2n.study_name = "thestudy"
    b2n.scans_list = scan_names
    b2n.list_new_name_each_scan = new_names

    b2n.convert()

    captured = capsys.readouterr()
    assert "Study conversion" in captured.out
    assert scan_names[0] in captured.out
    assert "Converting experiment" in captured.out
    assert "Study converted and saved in" in captured.out


def test_explore_study_with_custom_study_name(monkeypatch, tmp_path):
    monkeypatch.setattr("bruker2nifti._getters.get_list_scans", lambda path, print_structure=False: ["scan1"])
    monkeypatch.setattr("bruker2nifti._getters.get_subject_name", lambda path: "toBeIgnored")

    pfo_in = tmp_path / "in"
    pfo_in.mkdir()
    pfo_out = tmp_path / "out"
    pfo_out.mkdir()

    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
    b2n.pfo_study_bruker_input = str(pfo_in)
    b2n.pfo_study_nifti_output = str(pfo_out)
    b2n.study_name = "custom_study"
    b2n.scans_list = None
    b2n.list_new_name_each_scan = None
    # Should not override study_name because it's set
    b2n.explore_study()
    assert b2n.study_name == "custom_study"
    assert b2n.scans_list == ["scan1"]
    assert b2n.list_new_name_each_scan == ["custom_study_scan1"]


def test_explore_study_with_empty_study_name(monkeypatch, tmp_path):
    monkeypatch.setattr("bruker2nifti._getters.get_list_scans", lambda path, print_structure=False: ["scanx"])
    monkeypatch.setattr("bruker2nifti._getters.get_subject_name", lambda path: "a b c")

    pfo_in = tmp_path / "in"
    pfo_in.mkdir()
    pfo_out = tmp_path / "out"
    pfo_out.mkdir()

    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
    b2n.pfo_study_bruker_input = str(pfo_in)
    b2n.pfo_study_nifti_output = str(pfo_out)
    b2n.study_name = ""
    b2n.scans_list = None
    b2n.list_new_name_each_scan = None

    b2n.explore_study()
    # spaces replaced by underscores and non-alphanumeric filtered: a_b_c -> abc
    assert b2n.study_name == "abc"
    assert b2n.scans_list == ["scanx"]


def test_explore_study_when_list_new_name_each_scan_provided(monkeypatch, tmp_path):
    monkeypatch.setattr("bruker2nifti._getters.get_list_scans", lambda path, print_structure=False: ["scan1", "scan2"])
    monkeypatch.setattr("bruker2nifti._getters.get_subject_name", lambda path: "subject")

    pfo_in = tmp_path / "in"
    pfo_in.mkdir()
    pfo_out = tmp_path / "out"
    pfo_out.mkdir()

    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
    b2n.pfo_study_bruker_input = str(pfo_in)
    b2n.pfo_study_nifti_output = str(pfo_out)
    b2n.study_name = None
    b2n.scans_list = None
    b2n.list_new_name_each_scan = ["subject_scan1", "subject_scan2"]

    # Should pass without error
    b2n.explore_study()
    assert b2n.list_new_name_each_scan == ["subject_scan1", "subject_scan2"]


def test_convert_scan_no_create_output_folder(monkeypatch, tmp_path):
    monkeypatch.setattr("bruker2nifti._cores.scan2struct", lambda *args, **kwargs: {"struct": True})

    called = {}

    def dummy_write_struct(*args, **kwargs):
        called["yes"] = True
        called["out"] = args[1]

    monkeypatch.setattr("bruker2nifti._cores.write_struct", dummy_write_struct)

    pfo_scan_in = tmp_path / "scan_in"
    pfo_scan_in.mkdir()
    pfo_out = tmp_path / "output"
    pfo_out.mkdir()

    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
    # Set minimal necessary attributes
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
    b2n.save_human_readable = True
    b2n.save_b0_if_dwi = True
    b2n.verbose = 1

    # Provide existing output folder, ask not to create
    b2n.convert_scan(str(pfo_scan_in), str(pfo_out), create_output_folder_if_not_exists=False)
    assert called.get("yes", False)
    assert called.get("out") == str(pfo_out)
