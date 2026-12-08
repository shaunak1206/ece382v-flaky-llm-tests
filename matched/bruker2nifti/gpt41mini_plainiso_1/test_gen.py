import os
import shutil
import builtins
import pytest
from bruker2nifti.converter import Bruker2Nifti

# Mocking dependencies in bruker2nifti._utils, _getters, _cores to avoid file system dependencies
import bruker2nifti._utils
import bruker2nifti._getters
import bruker2nifti._cores

def test_init_sets_attributes_and_calls_explore_study(monkeypatch, tmp_path):
    # Setup dummy input/output folders so explore_study won't raise
    in_path = tmp_path / "in"
    out_path = tmp_path / "out"
    in_path.mkdir()
    out_path.mkdir()

    # Patch get_list_scans to return predefined scans
    monkeypatch.setattr(
        bruker2nifti._getters, "get_list_scans", lambda p, print_structure=False: ["scan1", "scan2"]
    )
    # Patch get_subject_name to return a subject name
    monkeypatch.setattr(
        bruker2nifti._getters, "get_subject_name", lambda p: "Subject 1"
    )

    bru = Bruker2Nifti(str(in_path), str(out_path))
    assert bru.pfo_study_bruker_input == str(in_path)
    assert bru.pfo_study_nifti_output == str(out_path)
    # study_name should be parsed from get_subject_name, with space replaced and only alphanum kept
    assert bru.study_name == "Subject1"
    # scans_list is set and is a list
    assert isinstance(bru.scans_list, list)
    assert bru.scans_list == ["scan1", "scan2"]
    # list_new_name_each_scan should be set accordingly
    assert all(isinstance(n, str) for n in bru.list_new_name_each_scan)
    assert bru.list_new_name_each_scan == [bru.study_name + "_scan1", bru.study_name + "_scan2"]

def test_init_with_given_study_name_and_lists(monkeypatch, tmp_path):
    in_path = tmp_path / "in"
    out_path = tmp_path / "out"
    in_path.mkdir()
    out_path.mkdir()
    monkeypatch.setattr(bruker2nifti._getters, "get_list_scans", lambda p, print_structure=False: ["scanA"])
    monkeypatch.setattr(bruker2nifti._getters, "get_subject_name", lambda p: "unused")
    scans_list = ["scanA"]
    new_names = ["specialName"]
    bru = Bruker2Nifti(str(in_path), str(out_path), study_name="MyStudy")
    bru.scans_list = scans_list
    bru.list_new_name_each_scan = new_names
    # We force explore_study manually to test that no error raises if lists lengths match
    bru.explore_study()
    assert bru.study_name == "MyStudy"

def test_init_with_mismatched_list_new_name_each_scan_raises(tmp_path, monkeypatch):
    in_path = tmp_path / "in"
    out_path = tmp_path / "out"
    in_path.mkdir()
    out_path.mkdir()
    monkeypatch.setattr(bruker2nifti._getters, "get_list_scans", lambda p, print_structure=False: ["scan1", "scan2"])
    monkeypatch.setattr(bruker2nifti._getters, "get_subject_name", lambda p: "subj")
    bru = Bruker2Nifti(str(in_path), str(out_path))
    # Mismatch lengths: scans_list has 2, list_new_name_each_scan has 1
    bru.list_new_name_each_scan = ["only_one_name"]
    with pytest.raises(IOError):
        bru.explore_study()

def test_explore_study_raises_if_input_folder_not_exist(tmp_path):
    out_path = tmp_path / "out"
    out_path.mkdir()
    with pytest.raises(IOError):
        Bruker2Nifti("/path/does/not/exist", str(out_path))

def test_explore_study_raises_if_output_folder_not_exist(tmp_path):
    in_path = tmp_path / "in"
    in_path.mkdir()
    with pytest.raises(IOError):
        Bruker2Nifti(str(in_path), "/path/does/not/exist")

def test_explore_study_raises_if_no_scans(monkeypatch, tmp_path):
    in_path = tmp_path / "in"
    out_path = tmp_path / "out"
    in_path.mkdir()
    out_path.mkdir()
    monkeypatch.setattr(bruker2nifti._getters, "get_list_scans", lambda p, print_structure=False: [])
    with pytest.raises(IOError):
        Bruker2Nifti(str(in_path), str(out_path))

def test_show_study_structure_prints_correctly(monkeypatch, capsys, tmp_path):
    in_path = tmp_path / "in"
    in_path.mkdir()
    monkeypatch.setattr(bruker2nifti._getters, "get_list_scans", lambda p: ["scan1", "scan2"])
    monkeypatch.setattr(
        bruker2nifti._utils, "bruker_read_files", lambda filename, pfo: {"ACQ_sw_version": ["v1.2.3"]}
    )
    bru = Bruker2Nifti(str(in_path), str(in_path))
    bru.show_study_structure()
    captured = capsys.readouterr()
    assert "Study folder structure" in captured.out
    assert "List of scans" in captured.out
    assert "Version: v1.2.3" in captured.out

def test_show_study_structure_raises_if_input_folder_not_exist(tmp_path):
    bru = Bruker2Nifti("/not/exist", "/tmp")
    with pytest.raises(IOError):
        bru.show_study_structure()

def test_convert_scan_creates_output_folder_and_calls_core_functions(monkeypatch, tmp_path):
    in_path = tmp_path / "input_scan"
    out_path = tmp_path / "output_scan"
    in_path.mkdir()
    # Patch scan2struct and write_struct
    called = {}

    def fake_scan2struct(pfo, **kwargs):
        called["scan2struct"] = (pfo, kwargs)
        return {"some": "struct"}

    def fake_write_struct(struct, pfo_out, fin_scan, save_human_readable, save_b0_if_dwi, verbose):
        called["write_struct"] = {
            "struct": struct,
            "pfo_out": pfo_out,
            "fin_scan": fin_scan,
            "save_hr": save_human_readable,
            "save_b0": save_b0_if_dwi,
            "verbose": verbose,
        }

    monkeypatch.setattr(bruker2nifti._cores, "scan2struct", fake_scan2struct)
    monkeypatch.setattr(bruker2nifti._cores, "write_struct", fake_write_struct)

    bru = Bruker2Nifti(str(in_path), str(out_path))
    # prevent explore_study errors by patching scans_list and list_new_name_each_scan
    bru.scans_list = ["scan1"]
    bru.list_new_name_each_scan = ["scan1"]
    bru.study_name = "StudyName"

    # call convert_scan; folder does not exist yet for output_scan
    bru.convert_scan(str(in_path), str(out_path), nifti_file_name="filename.nii", create_output_folder_if_not_exists=True)

    # Output folder should be created
    assert os.path.isdir(str(out_path))

    # scan2struct called with correct path
    assert called["scan2struct"][0] == str(in_path)
    # Check nifti params passed by default
    assert called["scan2struct"][1]["correct_slope"] is True
    assert called["scan2struct"][1]["nifti_version"] == 1
    # write_struct called with correct struct and folder
    w = called["write_struct"]
    assert w["struct"] == {"some": "struct"}
    assert w["pfo_out"] == str(out_path)
    assert w["fin_scan"] == "filename.nii"
    assert w["save_hr"] is True
    assert w["save_b0"] is True
    assert w["verbose"] == 1

def test_convert_scan_raises_if_input_folder_not_exist(tmp_path):
    out_path = tmp_path / "output_scan"
    bru = Bruker2Nifti(".", ".")
    with pytest.raises(IOError):
        bru.convert_scan("/not/existing/input", str(out_path))

def test_convert_scan_no_create_folder(monkeypatch, tmp_path):
    # Create input scan folder
    in_path = tmp_path / "input_scan"
    in_path.mkdir()
    # Output folder does not exist but create_output_folder_if_not_exists False means no creation
    out_path = tmp_path / "output_scan"

    monkeypatch.setattr(bruker2nifti._cores, "scan2struct", lambda *a, **k: {"struct": True})
    monkeypatch.setattr(bruker2nifti._cores, "write_struct", lambda *a, **k: None)

    bru = Bruker2Nifti(str(in_path), str(out_path))
    bru.convert_scan(str(in_path), str(out_path), create_output_folder_if_not_exists=False)

    # Folder should not be created
    assert not os.path.exists(str(out_path))

def test_convert_flow(monkeypatch, tmp_path, capsys):
    # Setup input folders and scans
    in_path = tmp_path / "in_study"
    out_path = tmp_path / "out_study"
    in_path.mkdir()
    out_path.mkdir()

    scans = ["scanA", "scanB"]
    names = ["scanA_renamed", "scanB_renamed"]

    monkeypatch.setattr(bruker2nifti._getters, "get_list_scans", lambda p, print_structure=False: scans)
    monkeypatch.setattr(bruker2nifti._getters, "get_subject_name", lambda p: "My Subject")
    # Patch scan2struct to simple
    monkeypatch.setattr(bruker2nifti._cores, "scan2struct", lambda pfo, **kw: {"struct": pfo})
    # Patch write_struct no-op
    monkeypatch.setattr(bruker2nifti._cores, "write_struct", lambda *a, **k: None)
    bru = Bruker2Nifti(str(in_path), str(out_path))
    bru.scans_list = scans
    bru.list_new_name_each_scan = names
    bru.study_name = "MyStudy"
    # Create all input scan folders so convert_scan won't raise
    for scan in scans:
        (in_path / scan).mkdir()

    bru.convert()

    captured = capsys.readouterr()
    assert f"Study conversion \n{str(in_path)}\nstarted:\n" in captured.out
    for scan in scans:
        assert f"Converting experiment {scan}:" in captured.out
    assert f"Study converted and saved in \n{str(out_path)}" in captured.out
    # Check that output study folder created
    expected_folder = os.path.join(str(out_path), "MyStudy")
    assert os.path.isdir(expected_folder)

def test_convert_raises_if_output_dir_exists(tmp_path, monkeypatch):
    # Prepare input and output with output folder already existing triggers os.makedirs without exist_ok param (should raise)
    in_path = tmp_path / "input"
    out_path = tmp_path / "output"
    in_path.mkdir()
    out_path.mkdir()  # output study folder

    monkeypatch.setattr(bruker2nifti._getters, "get_list_scans", lambda p, print_structure=False: ["scan"])
    monkeypatch.setattr(bruker2nifti._getters, "get_subject_name", lambda p: "study")
    monkeypatch.setattr(bruker2nifti._cores, "scan2struct", lambda pfo, **kw: {"struct": pfo})
    monkeypatch.setattr(bruker2nifti._cores, "write_struct", lambda *a, **k: None)

    bru = Bruker2Nifti(str(in_path), str(out_path))
    bru.scans_list = ["scan"]
    bru.list_new_name_each_scan = ["scan"]
    bru.study_name = "study"
    # Create scan folder inside input
    (in_path / "scan").mkdir()
    # Create output study folder to simulate existing directory
    out_study_folder = os.path.join(str(out_path), "study")
    os.makedirs(out_study_folder)

    with pytest.raises(FileExistsError):
        bru.convert()

def test_convert_with_verbose_and_flags(monkeypatch, tmp_path, capsys):
    in_path = tmp_path / "input"
    out_path = tmp_path / "output"
    in_path.mkdir()
    out_path.mkdir()
    scans = ["sc1"]
    monkeypatch.setattr(bruker2nifti._getters, "get_list_scans", lambda p, print_structure=False: scans)
    monkeypatch.setattr(bruker2nifti._getters, "get_subject_name", lambda p: "Subj")
    monkeypatch.setattr(bruker2nifti._cores, "scan2struct", lambda pfo, **kwargs: {"struct": True})
    monkeypatch.setattr(bruker2nifti._cores, "write_struct", lambda *a, **k: None)

    bru = Bruker2Nifti(str(in_path), str(out_path))
    # Modify flags
    bru.verbose = 2
    bru.correct_slope = False
    bru.correct_offset = False
    bru.get_acqp = True
    bru.get_method = True
    bru.get_reco = True
    bru.scans_list = scans
    bru.list_new_name_each_scan = ["sc1_new"]
    bru.study_name = "Subj"

    # Create scan
    (in_path / "sc1").mkdir()

    bru.convert()
    captured = capsys.readouterr()
    assert "started" in captured.out
    assert "Converting experiment sc1:" in captured.out
    assert "Study converted and saved in" in captured.out

def test_explore_study_study_name_empty_string(monkeypatch, tmp_path):
    in_path = tmp_path / "in"
    out_path = tmp_path / "out"
    in_path.mkdir()
    out_path.mkdir()
    monkeypatch.setattr(bruker2nifti._getters, "get_list_scans", lambda p, print_structure=False: ["scan1"])
    monkeypatch.setattr(bruker2nifti._getters, "get_subject_name", lambda p: "My Subj")
    bru = Bruker2Nifti(str(in_path), str(out_path), study_name="")
    # Should replace study_name from get_subject_name
    assert bru.study_name == "MySubj"

def test_explore_study_when_lists_provided_but_lengths_match(monkeypatch, tmp_path):
    in_path = tmp_path / "in"
    out_path = tmp_path / "out"
    in_path.mkdir()
    out_path.mkdir()
    monkeypatch.setattr(bruker2nifti._getters, "get_list_scans", lambda p, print_structure=False: ["scan1", "scan2", "scan3"])
    monkeypatch.setattr(bruker2nifti._getters, "get_subject_name", lambda p: "MySubj")
    bru = Bruker2Nifti(str(in_path), str(out_path), study_name="MySubj")
    bru.scans_list = ["scan1", "scan2", "scan3"]
    bru.list_new_name_each_scan = ["n1", "n2", "n3"]
    # Should not raise
    bru.explore_study()
    assert bru.list_new_name_each_scan == ["n1", "n2", "n3"]

