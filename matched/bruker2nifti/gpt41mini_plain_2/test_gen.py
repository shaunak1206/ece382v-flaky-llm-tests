import os
import builtins
import pytest
from bruker2nifti.converter import Bruker2Nifti

# Mocks for imported functions in bruker2nifti.converter
# We patch them on the class attribute for isolation

def mock_get_list_scans(path, print_structure=False):
    return ["scan1", "scan2"]

def mock_get_subject_name(path):
    return "subject 1"

def mock_scan2struct(
    pfo_input_scan,
    correct_slope,
    correct_offset,
    sample_upside_down,
    nifti_version,
    qform_code,
    sform_code,
    get_acqp,
    get_method,
    get_reco,
    frame_body_as_frame_head,
):
    return {"some": "struct"}

def mock_write_struct(
    struct_scan,
    pfo_output_converted,
    fin_scan,
    save_human_readable,
    save_b0_if_dwi,
    verbose,
):
    # simulate writing nothing
    pass

def mock_bruker_read_files(filetype, path):
    return {"ACQ_sw_version": ["1.0.0"]}


@pytest.fixture(autouse=True)
def patch_converter_functions(monkeypatch):
    # Patch all imports used internally
    monkeypatch.setattr("bruker2nifti.converter.get_list_scans", mock_get_list_scans)
    monkeypatch.setattr("bruker2nifti.converter.get_subject_name", mock_get_subject_name)
    monkeypatch.setattr("bruker2nifti.converter.scan2struct", mock_scan2struct)
    monkeypatch.setattr("bruker2nifti.converter.write_struct", mock_write_struct)
    monkeypatch.setattr("bruker2nifti.converter.bruker_read_files", mock_bruker_read_files)

@pytest.fixture
def tmp_study_folders(tmp_path):
    # Create tmp folder structure for bruker input and nifti output
    input_path = tmp_path / "bruker_input"
    input_path.mkdir()
    (input_path / "scan1").mkdir()
    (input_path / "scan2").mkdir()
    output_path = tmp_path / "nifti_output"
    output_path.mkdir()
    return str(input_path), str(output_path)


def test_init_calls_explore_study_and_sets_defaults(tmp_study_folders, monkeypatch):
    input_folder, output_folder = tmp_study_folders

    # Because explore_study is called in __init__, patch it to track call
    called = {}

    def fake_explore(self):
        called['yes'] = True

    monkeypatch.setattr(Bruker2Nifti, "explore_study", fake_explore)

    conv = Bruker2Nifti(input_folder, output_folder)
    assert conv.pfo_study_bruker_input == input_folder
    assert conv.pfo_study_nifti_output == output_folder
    assert conv.study_name is None
    assert called.get('yes')

def test_explore_study_assigns_scans_and_study_name(tmp_study_folders):
    input_folder, output_folder = tmp_study_folders
    b2n = Bruker2Nifti.__new__(Bruker2Nifti)  # bypass __init__
    b2n.pfo_study_bruker_input = input_folder
    b2n.pfo_study_nifti_output = output_folder
    b2n.study_name = None
    b2n.scans_list = None
    b2n.list_new_name_each_scan = None

    b2n.explore_study()

    # scans_list is a list returned by patched get_list_scans
    assert isinstance(b2n.scans_list, list)
    assert b2n.scans_list == ["scan1", "scan2"]
    # study_name was derived from patched get_subject_name and cleaned
    assert b2n.study_name == "subject1"
    # list_new_name_each_scan is list of new names with study_name prefix
    assert all(b2n.study_name in name for name in b2n.list_new_name_each_scan)
    assert len(b2n.list_new_name_each_scan) == len(b2n.scans_list)

def test_explore_study_raises_when_input_folder_not_dir(tmp_path):
    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
    b2n.pfo_study_bruker_input = str(tmp_path / "nonexistent_input")
    b2n.pfo_study_nifti_output = str(tmp_path)
    b2n.study_name = None
    b2n.scans_list = None
    b2n.list_new_name_each_scan = None

    with pytest.raises(IOError, match="Input folder does not exist"):
        b2n.explore_study()

def test_explore_study_raises_when_output_folder_not_dir(tmp_path):
    input_folder = tmp_path / "input"
    input_folder.mkdir()
    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
    b2n.pfo_study_bruker_input = str(input_folder)
    b2n.pfo_study_nifti_output = str(tmp_path / "nonexistent_output")
    b2n.study_name = None
    b2n.scans_list = None
    b2n.list_new_name_each_scan = None

    with pytest.raises(IOError, match="Output folder does not exist."):
        b2n.explore_study()

def test_explore_study_when_no_scans_found_raises(tmp_path, monkeypatch):
    input_folder = tmp_path / "input"
    input_folder.mkdir()
    output_folder = tmp_path / "output"
    output_folder.mkdir()

    def return_empty_list(p, print_structure=False):
        return []

    monkeypatch.setattr("bruker2nifti.converter.get_list_scans", return_empty_list)

    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
    b2n.pfo_study_bruker_input = str(input_folder)
    b2n.pfo_study_nifti_output = str(output_folder)
    b2n.study_name = None
    b2n.scans_list = None
    b2n.list_new_name_each_scan = None

    with pytest.raises(IOError, match="No scans found, are you sure the input folder contains a Bruker study?"):
        b2n.explore_study()

def test_explore_study_raises_if_list_new_name_each_scan_length_mismatch(tmp_study_folders):
    input_folder, output_folder = tmp_study_folders
    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
    b2n.pfo_study_bruker_input = input_folder
    b2n.pfo_study_nifti_output = output_folder
    b2n.scans_list = ["scan1", "scan2"]
    b2n.study_name = "mystudy"
    b2n.list_new_name_each_scan = ["only_one_name"]
    with pytest.raises(IOError, match="list_name_each_scan"):
        b2n.explore_study()

def test_show_study_structure_prints_correctly(tmp_study_folders, capsys):
    input_folder, output_folder = tmp_study_folders

    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
    b2n.pfo_study_bruker_input = input_folder

    b2n.show_study_structure()
    captured = capsys.readouterr()

    assert "Study folder structure" in captured.out
    assert "List of scans" in captured.out
    assert "scan1" in captured.out
    assert "Version: 1.0.0" in captured.out

def test_show_study_structure_raises_with_invalid_input(tmp_path):
    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
    b2n.pfo_study_bruker_input = str(tmp_path / "nonexistent")

    with pytest.raises(IOError, match="Input folder does not exist"):
        b2n.show_study_structure()

def test_convert_scan_creates_output_folder_and_calls_write(tmp_path, monkeypatch):
    scan_input = tmp_path / "scan"
    scan_input.mkdir()
    output_folder = tmp_path / "output"
    # Do not create output_folder to test creation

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

    # We patch scan2struct to verify it gets called
    scan2struct_called = {}

    def fake_scan2struct(*args, **kwargs):
        scan2struct_called['called'] = True
        return {"struct": "data"}

    def fake_write_struct(*args, **kwargs):
        scan2struct_called['write_called'] = True

    monkeypatch.setattr("bruker2nifti.converter.scan2struct", fake_scan2struct)
    monkeypatch.setattr("bruker2nifti.converter.write_struct", fake_write_struct)

    b2n.convert_scan(str(scan_input), str(output_folder), nifti_file_name="testfile.nii")

    assert scan2struct_called.get('called')
    assert scan2struct_called.get('write_called')
    assert os.path.isdir(output_folder)

def test_convert_scan_raises_when_input_not_folder(tmp_path):
    input_path = tmp_path / "not_a_dir"
    input_path.write_text("file contents")

    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
    with pytest.raises(IOError, match="Input folder does not exist"):
        b2n.convert_scan(str(input_path), str(tmp_path / "out"))

def test_convert_scan_does_not_create_output_folder_if_flag_false(tmp_path, monkeypatch):
    scan_input = tmp_path / "scan"
    scan_input.mkdir()
    output_folder = tmp_path / "output"
    # Do not create output folder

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

    monkeypatch.setattr("bruker2nifti.converter.scan2struct", lambda *a, **k: {"struct": 1})
    monkeypatch.setattr("bruker2nifti.converter.write_struct", lambda *a, **k: None)

    b2n.convert_scan(str(scan_input), str(output_folder), create_output_folder_if_not_exists=False)

    # output_folder should NOT have been created
    assert not os.path.exists(output_folder)

def test_convert_calls_convert_scan_for_all_scans(tmp_study_folders, monkeypatch):
    input_folder, output_folder = tmp_study_folders

    b2n = Bruker2Nifti(input_folder, output_folder, study_name="my_study")
    # Replace scans_list and list_new_name_each_scan for test
    b2n.scans_list = ["scan1", "scan2"]
    b2n.list_new_name_each_scan = ["name1", "name2"]

    called_scans = []

    def fake_convert_scan(pfi_scan, pfo_nifti, nifti_file_name=None, create_output_folder_if_not_exists=True):
        called_scans.append((pfi_scan, pfo_nifti, nifti_file_name, create_output_folder_if_not_exists))

    monkeypatch.setattr(b2n, "convert_scan", fake_convert_scan)
    # monkeypatch os.makedirs to avoid real directory creation on join path for study folder
    monkeypatch.setattr("os.makedirs", lambda p, exist_ok=True: None)

    b2n.convert()

    assert len(called_scans) == 2
    # Each call uses the right parameters and nifti_file_name = scan_name given in list_new_name_each_scan
    for (pfi_scan, pfo_nifti, fname, create_flag), scan_name, new_name in zip(
        called_scans, b2n.scans_list, b2n.list_new_name_each_scan
    ):
        assert pfi_scan.endswith(scan_name)
        assert pfo_nifti.endswith(new_name)
        assert fname == new_name
        assert create_flag is True

def test_convert_creates_study_output_folder(monkeypatch, tmp_study_folders):
    input_folder, output_folder = tmp_study_folders

    b2n = Bruker2Nifti(input_folder, output_folder, study_name="studyA")

    made_dirs = []

    def fake_makedirs(path, exist_ok=False):
        made_dirs.append(path)

    monkeypatch.setattr("os.makedirs", fake_makedirs)
    # Patch convert_scan to avoid side effects
    monkeypatch.setattr(b2n, "convert_scan", lambda *a, **k: None)
    b2n.scans_list = ["scan1"]
    b2n.list_new_name_each_scan = ["studyA_scan1"]

    b2n.convert()

    expected_path = os.path.join(output_folder, "studyA")
    assert expected_path in made_dirs

def test_convert_prints_to_stdout(monkeypatch, capsys, tmp_study_folders):
    input_folder, output_folder = tmp_study_folders

    b2n = Bruker2Nifti(input_folder, output_folder, study_name="myStudy")
    b2n.scans_list = ["scan1"]
    b2n.list_new_name_each_scan = ["myStudy_scan1"]

    monkeypatch.setattr(b2n, "convert_scan", lambda *a, **k: None)
    monkeypatch.setattr("os.makedirs", lambda *a, **k: None)

    b2n.convert()
    captured = capsys.readouterr()

    assert "Study conversion" in captured.out
    assert "started" in captured.out
    assert "Converting experiment scan1" in captured.out
    assert "Study converted and saved in" in captured.out

def test_study_name_empty_string_gets_fallback(tmp_study_folders):
    input_folder, output_folder = tmp_study_folders
    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
    b2n.pfo_study_bruker_input = input_folder
    b2n.pfo_study_nifti_output = output_folder
    b2n.study_name = ""
    b2n.scans_list = None
    b2n.list_new_name_each_scan = None
    b2n.explore_study()
    # study_name should be non empty string after cleanup
    assert b2n.study_name == "subject1"

def test_explore_study_accepts_non_none_list_new_name_each_scan(tmp_study_folders):
    input_folder, output_folder = tmp_study_folders
    b2n = Bruker2Nifti.__new__(Bruker2Nifti)
    b2n.pfo_study_bruker_input = input_folder
    b2n.pfo_study_nifti_output = output_folder
    b2n.study_name = "myStudy"
    b2n.scans_list = ["scan1", "scan2"]
    b2n.list_new_name_each_scan = ["new_name1", "new_name2"]
    # Should not raise
    b2n.explore_study()
    assert b2n.list_new_name_each_scan == ["new_name1", "new_name2"]

def test_verbose_and_flags_defaults(tmp_study_folders):
    input_folder, output_folder = tmp_study_folders
    conv = Bruker2Nifti(input_folder, output_folder)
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
    assert conv.scans_list is not None
    assert conv.list_new_name_each_scan is not None
    assert conv.verbose == 1
