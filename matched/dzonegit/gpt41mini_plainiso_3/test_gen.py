import io
import os
import sys
import re
import tempfile
import types
import json
import datetime
import builtins
import shutil
import subprocess
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

import dzonegit


def test_HookException_str_message_only():
    e = dzonegit.HookException("error msg")
    s = str(e)
    assert "error msg" in s
    assert e.fname is None
    assert e.stderr is None


def test_HookException_str_with_fname_and_stderr():
    e = dzonegit.HookException("error msg", fname="file.zone", stderr="stderr text")
    s = str(e)
    assert "file.zone" in s
    assert "error msg" in s
    assert "stderr text" in s


@patch("subprocess.run")
def test_get_head_returns_head_hash(mock_run):
    proc = MagicMock()
    proc.returncode = 0
    proc.stdout = b"123456abcdef\n"
    mock_run.return_value = proc
    assert dzonegit.get_head() == "123456abcdef"
    mock_run.assert_called_with(
        ["git", "rev-parse", "--verify", "HEAD"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )


@patch("subprocess.run")
def test_get_head_return_empty_tree_hash_if_no_head(mock_run):
    proc = MagicMock()
    proc.returncode = 1
    proc.stdout = b""
    mock_run.return_value = proc
    assert (
        dzonegit.get_head()
        == "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
    )


@patch("subprocess.run")
def test_check_whitespace_errors_raises_on_error(mock_run):
    proc = MagicMock()
    proc.returncode = 1
    proc.stdout = b"whitespace error\nline 2"
    mock_run.return_value = proc
    with pytest.raises(dzonegit.HookException) as e:
        dzonegit.check_whitespace_errors("against")
    assert "Whitespace errors" in str(e.value)
    assert "whitespace error" in e.value.stderr


@patch("subprocess.run")
def test_check_whitespace_errors_success(mock_run):
    proc = MagicMock()
    proc.returncode = 0
    proc.stdout = b""
    mock_run.return_value = proc
    # Should not raise
    dzonegit.check_whitespace_errors("against", revision="rev")
    mock_run.assert_called_with(
        ["git", "diff-tree", "--check", "against", "rev"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


@patch("subprocess.run")
def test_get_file_contents_calls_git_show(mock_run):
    proc = MagicMock()
    proc.stdout = b"file contents"
    proc.returncode = 0
    mock_run.return_value = proc
    result = dzonegit.get_file_contents("file.txt", "rev")
    mock_run.assert_called_with(
        ["git", "show", "rev:file.txt"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    assert result == b"file contents"


def test_unixtime_directive_replaces_unix_time():
    data = b"line $UNIXTIME\nline2 $unixtime extra"
    t = dzonegit.unixtime_directive(data, unixtime=1234567890)
    assert b"1234567890" in t
    assert b"$UNIXTIME" not in t.lower()


def test_check_missing_trailing_dot_raises_for_bad_ptr(monkeypatch):
    zonename = "example.com"
    # Create a line with missing trailing dot for PTR record
    bad_line = b"192.168.0.1\tPTR\thost.example.com"  # no trailing dot
    good_line = b"192.168.0.2\tPTR\thost.example.com."
    # Compose compiled zone data containing the bad line
    compiled = bad_line + b"\n" + good_line
    with pytest.raises(dzonegit.HookException) as e:
        dzonegit.check_missing_trailing_dot(zonename, compiled)
    assert "missing trailing dot" in str(e.value).lower()
    assert bad_line.decode() in str(e.value)


@patch("subprocess.run")
def test_compile_zone_success_and_missing_dot_checked(mock_run):
    # dummy stdout with PTR that triggers dot check if missing_dot=True
    out_data = b"zone data content\nPTR host.example.com"
    err_data = "zone example.com loaded serial 1234\n"
    proc = MagicMock()
    proc.returncode = 0
    proc.stdout = out_data
    proc.stderr = err_data.encode("utf-8")
    mock_run.return_value = proc

    # should raise due to missing dot in PTR record
    with pytest.raises(dzonegit.HookException):
        dzonegit.compile_zone("example.com", b"data", unixtime=0, missing_dot=True)

    # success case no missing dot check
    result = dzonegit.compile_zone("example.com", b"data", unixtime=0, missing_dot=False)
    assert result.success is True
    assert result.serial == "1234"
    assert isinstance(result.zonehash, str)
    assert err_data in result.stderr


@patch("subprocess.run")
def test_compile_zone_failure_returns_false(mock_run):
    proc = MagicMock()
    proc.returncode = 1
    proc.stdout = b""
    proc.stderr = b"error message"
    mock_run.return_value = proc
    result = dzonegit.compile_zone("example.com", b"data")
    assert result.success is False
    assert result.serial is None
    assert result.zonehash is None
    assert "error message" in result.stderr


@pytest.mark.parametrize(
    "old,new,expected",
    [
        ("1", "2", True),
        ("4294967295", "0", True),  # rollover case
        ("100", "50", False),
        ("0", "0", False),
        ("0", "2147483647", True),
        ("0", "2147483648", False),
    ],
)
def test_is_serial_increased(old, new, expected):
    assert dzonegit.is_serial_increased(old, new) is expected


@patch("time.time", return_value=1650000000)
@patch("datetime.date")
def test_get_increased_serial_unix_and_date(mock_date, mock_time):
    # Serial unix timestamp style
    unix_serial = 1600000000
    mock_date.today.return_value = datetime.date(2022, 4, 15)
    new_serial = dzonegit.get_increased_serial(unix_serial)
    assert new_serial == str(int(mock_time.return_value))

    # Serial date style lower than today
    old_date_serial = 2022041400
    mock_time.return_value = 0
    new_serial = dzonegit.get_increased_serial(old_date_serial)
    assert new_serial == "2022041500"

    # No recognized pattern, just increase by 1
    new_serial = dzonegit.get_increased_serial(100)
    assert new_serial == "101"


@patch("subprocess.run")
def test_get_altered_files_returns_paths(mock_run):
    b = b"file1.zone\0file2.zone\0"
    proc = MagicMock()
    proc.stdout = b
    proc.returncode = 0
    mock_run.return_value = proc
    paths = list(dzonegit.get_altered_files("against"))
    assert all(isinstance(p, Path) for p in paths)
    assert str(paths[0]) == "file1.zone"
    assert str(paths[1]) == "file2.zone"


@patch("subprocess.run")
def test_get_altered_files_no_files(mock_run):
    proc = MagicMock()
    proc.stdout = b""
    proc.returncode = 0
    mock_run.return_value = proc
    files = dzonegit.get_altered_files("against")
    assert files == []


def test_get_zone_origin_returns_origin():
    zonedata = b"""
$ORIGIN example.com.
@ 3600 IN SOA ns.example.com hostmaster.example.com 2021010101 7200 3600 1209600 3600
"""
    origin = dzonegit.get_zone_origin(zonedata)
    assert origin == "example.com"


def test_get_zone_origin_returns_none_if_no_origin():
    zonedata = b"""
@ 3600 IN SOA ns.example.com hostmaster.example.com 2021010101 7200 3600 1209600 3600
"""
    origin = dzonegit.get_zone_origin(zonedata)
    assert origin is None


def test_get_zone_name_matches_origin(monkeypatch):
    zone_path = "example.com.zone"
    zonedata = b"$ORIGIN example.com.\n"
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: False)
    # exact match - no exception
    zone_name = dzonegit.get_zone_name(zone_path, zonedata)
    assert zone_name == "example.com"


def test_get_zone_name_diff_origin_and_stem_raises(monkeypatch):
    zone_path = "example2.com.zone"
    zonedata = b"$ORIGIN example.com.\n"
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: False)  # allowfancynames = False
    with pytest.raises(dzonegit.HookException):
        dzonegit.get_zone_name(zone_path, zonedata)


def test_get_zone_name_diff_origin_and_stem_allowed(monkeypatch):
    zone_path = "example2.com.zone"
    zonedata = b"$ORIGIN example.com.\n"
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: True)  # allowfancynames = True
    zone_name = dzonegit.get_zone_name(zone_path, zonedata)
    assert zone_name == "example.com"


def test_replace_serial_updates_and_returns_true(tmp_path):
    data = """
$TTL 86400
@    IN    SOA    ns.example.com. hostmaster.example.com. 2021010101 (
        7200 ; refresh
        3600 ; retry
        1209600 ; expire
        3600 ; minimum
)
"""
    file = tmp_path / "zonefile.zone"
    file.write_text(data)
    oldserial = "2021010101"
    newserial = "2021010102"
    assert dzonegit.replace_serial(file, oldserial, newserial) is True
    updated_text = file.read_text()
    assert newserial in updated_text
    assert oldserial not in updated_text


def test_replace_serial_returns_false_if_not_found(tmp_path):
    data = "content without SOA serial"
    file = tmp_path / "zonefile.zone"
    file.write_text(data)
    assert dzonegit.replace_serial(file, "123456", "654321") is False


def test_get_zone_wildcards_yields_all_levels():
    name = "a.b.c"
    expected = ["a.b.c", "*.b.c", "*.c", "*"]
    result = list(dzonegit.get_zone_wildcards(name))
    assert result == expected


def test_template_config_basic(tmp_path):
    # Setup zone file
    zone_file = tmp_path / "example.com.zone"
    zone_file.write_text("$ORIGIN example.com.\n@ IN SOA ... 1\n")
    # Template JSON
    template_json = json.dumps({
        "header": "# Header\n",
        "footer": "# Footer\n",
        "item": "- zone: \"$zonename\"\n  file: \"$zonefile\"\n  var: $zonevar\n",
        "defaultvar": "defaultvar",
        "zonevars": {
            "*.com": "wildvar",
            "*": "fallbackvar"
        }
    })
    output = dzonegit.template_config(tmp_path, template_json)
    assert "# Header" in output
    assert "- zone: example.com" in output
    assert "var: wildvar" in output or "var: fallbackvar" in output
    assert "# Footer" in output


def test_load_set_file(tmp_path):
    file = tmp_path / "file"
    file.write_text("# comment\n\nvalue1\nvalue2\n #comment2\n")
    s = dzonegit.load_set_file(file)
    assert "value1" in s
    assert "value2" in s
    assert "# comment" not in s
    # None path returns empty set
    s2 = dzonegit.load_set_file(None)
    assert s2 == set()


@patch("dzonegit.check_whitespace_errors")
@patch("dzonegit.check_updated_zones")
@patch("dzonegit.get_config", side_effect=[False])  # ignorewhitespaceerrors = False
def test_do_commit_checks_calls_all(mock_get_config, mock_check_updated_zones, mock_check_whitespace):
    dzonegit.do_commit_checks("against", revision="rev", autoupdate_serial=False, missing_dot=False)
    mock_check_whitespace.assert_called_once()
    mock_check_updated_zones.assert_called_once()


@patch("dzonegit.check_whitespace_errors", side_effect=dzonegit.HookException("ws error"))
@patch("dzonegit.check_updated_zones")
def test_do_commit_checks_hookexception_raises(mock_check_updated, mock_check_ws, capsys):
    with pytest.raises(SystemExit) as excinfo:
        dzonegit.do_commit_checks("against")
    captured = capsys.readouterr()
    assert "ws error" in captured.out
    assert excinfo.value.code == 1
    mock_check_updated.assert_not_called()


@patch("dzonegit.get_head", return_value="abc123")
@patch("dzonegit.get_config", side_effect=lambda k, t=None: False)
@patch("dzonegit.do_commit_checks")
def test_pre_commit_calls_do_commit_checks(mock_do_checks, mock_get_config, mock_get_head):
    dzonegit.pre_commit()
    mock_get_head.assert_called_once()
    mock_do_checks.assert_called_once_with("abc123", autoupdate_serial=True, missing_dot=True)


def test_get_action_returns_function():
    assert dzonegit.get_action(["pre-commit"]) == dzonegit.pre_commit
    assert dzonegit.get_action(["update"]) == dzonegit.update
    assert dzonegit.get_action(["pre-receive"]) == dzonegit.pre_receive
    assert dzonegit.get_action(["post-receive"]) == dzonegit.post_receive
    assert dzonegit.get_action(["smudge"]) == dzonegit.smudge_serial


def test_get_action_none_for_unknown():
    assert dzonegit.get_action(["unknown"]) is None


@patch("dzonegit.pre_commit")
def test_main_calls_pre_commit(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pre-commit"])
    with patch("dzonegit.get_action", return_value=dzonegit.pre_commit):
        with patch("sys.exit") as mock_exit:
            dzonegit.main()
            mock_exit.assert_not_called()


@patch("dzonegit.get_action", return_value=None)
def test_main_exits_no_command(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["unknown"])
    with pytest.raises(SystemExit):
        dzonegit.main()


def test_smudge_serial_replaces(mocker):
    bstdin = io.BytesIO(b"data with $UNIXTIME\nand $unixtime stuff\n")
    bstdout = io.BytesIO()
    dzonegit.smudge_serial(bstdin, bstdout, unixtime=12345)
    result = bstdout.getvalue()
    assert b"12345" in result
    assert b"$UNIXTIME" not in result.lower()
