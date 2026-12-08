import builtins
import io
import os
import re
import sys
import types
import datetime
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock, call

import dzonegit
from dzonegit import HookException


def test_hook_exception_str_with_all_fields():
    ex = HookException("msg", "file", "err")
    s = str(ex)
    assert "file: " in s
    assert "msg" in s
    assert "err" in s
    assert s.endswith("\n\n")


def test_hook_exception_str_without_fname_stderr():
    ex = HookException("msg")
    s = str(ex)
    assert s.strip() == "msg"


@patch("dzonegit.subprocess.run")
def test_get_head_returns_head_if_exists(mock_run):
    mock_run.return_value.returncode = 0
    mock_run.return_value.stdout = b"abc123\n"
    val = dzonegit.get_head()
    assert val == "abc123"
    mock_run.assert_called_with(
        ["git", "rev-parse", "--verify", "HEAD"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )


@patch("dzonegit.subprocess.run")
def test_get_head_returns_empty_tree_if_head_absent(mock_run):
    mock_run.return_value.returncode = 1
    val = dzonegit.get_head()
    assert val == "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


@patch("dzonegit.subprocess.run")
def test_check_whitespace_errors_raises_on_errors(mock_run):
    mock_run.return_value.returncode = 1
    mock_run.return_value.stdout = b"whitespace error\n"
    with pytest.raises(HookException) as e:
        dzonegit.check_whitespace_errors("against", revision="rev")
    assert "Whitespace errors" in str(e.value)
    assert "whitespace error" in e.value.stderr


@patch("dzonegit.subprocess.run")
def test_check_whitespace_errors_passes_on_no_errors(mock_run):
    mock_run.return_value.returncode = 0
    # Should not raise
    dzonegit.check_whitespace_errors("against")


@patch("dzonegit.subprocess.run")
def test_get_file_contents_returns_bytes(mock_run):
    mock_run.return_value.stdout = b"contents"
    mock_run.return_value.returncode = 0
    val = dzonegit.get_file_contents("file.zone", revision=None)
    assert val == b"contents"
    mock_run.assert_called_once()
    # revision is "", so git show :file.zone should be called
    args = mock_run.call_args[0][0]
    assert ":file.zone" in args[1]


def test_unixtime_directive_replaces_unix_time():
    orig = b"some $UNIXTIME text $unixtime more $UNIXTIMEx"
    replaced = dzonegit.unixtime_directive(orig, unixtime=1234567)
    assert b"$UNIXTIME" not in replaced
    # The near matches should not be replaced:
    assert b"$UNIXTIMEx" in replaced
    assert b"1234567" in replaced


def test_check_missing_trailing_dot_raises_for_bad_lines(tmp_path):
    zone = "example.com"
    # Construct compiled_zonedata bytes with a line missing trailing dot after PTR
    line1 = b"  PTR somehost.example.com." + zone.encode() + b"."  # bad missing trailing dot
    line2 = b"PTR somehost." + zone.encode() + b"."  # good
    # mangle line1 to match regex, line2 to not match regex to trigger error
    # Actually line1 as above doesn't have missing trailing dot, so we append without final dot
    compiled = b"something\n" + b"   PTR something." + zone.encode() + b"\n" + b"PTR other." + zone.encode() + b"."
    # Actually need a line that triggers regex:
    bad_line = "  PTR abc.{}.{}".format(zone, "").encode()
    bad_line = b" PTR abc." + zone.encode() + b"."  # with missing trailing dot? The regex checks for trailing dot
    compiled_zonedata = bad_line + b"\nOther line"
    with pytest.raises(HookException):
        dzonegit.check_missing_trailing_dot(zone, compiled_zonedata)


@patch("dzonegit.subprocess.run")
def test_compile_zone_success_missing_dot_false(mock_run):
    # simulate named-compilezone success, with serial in stderr, and output bytes
    # no exception expected from missing_dot=False
    type_result = types.SimpleNamespace()
    type_result.returncode = 0
    type_result.stderr = b"zone \"example.com\" loaded serial 2023041501"
    type_result.stdout = b"zonefilecontent"
    mock_run.return_value = type_result

    result = dzonegit.compile_zone("example.com", b"dummy zone data")
    assert result.success is True
    assert result.serial == "2023041501"
    # zonehash is sha256 of b"zonefilecontent"
    import hashlib
    assert result.zonehash == hashlib.sha256(b"zonefilecontent").hexdigest()
    assert "loaded serial" in result.stderr


@patch("dzonegit.check_missing_trailing_dot")
@patch("dzonegit.subprocess.run")
def test_compile_zone_success_missing_dot_true_check_called(mock_run, mock_missing_dot):
    type_result = types.SimpleNamespace()
    type_result.returncode = 0
    type_result.stderr = b"zone \"example.com\" loaded serial 5"
    type_result.stdout = b"content"
    mock_run.return_value = type_result
    mock_missing_dot.return_value = None
    r = dzonegit.compile_zone("example.com", b"data", missing_dot=True)
    mock_missing_dot.assert_called_once_with("example.com", b"content")
    assert r.success


@patch("dzonegit.subprocess.run")
def test_compile_zone_failure_no_serial(mock_run):
    type_result = types.SimpleNamespace()
    type_result.returncode = 1
    type_result.stderr = b"error"
    type_result.stdout = b""
    mock_run.return_value = type_result
    r = dzonegit.compile_zone("example.com", b"data")
    assert r.success is False
    assert r.serial is None
    assert "error" in r.stderr


@pytest.mark.parametrize("old,new,expected", [
    ("1", "2", True),
    ("4294967295", "0", False),  # wrap around edge case
    ("0", "2147483647", True),
    ("2147483647", "0", False),
    ("10", "10", False),
])
def test_is_serial_increased(old, new, expected):
    assert dzonegit.is_serial_increased(old, new) == expected


def test_get_increased_serial_unix_timestamp(monkeypatch):
    # old between 1e9 and current time
    old = str(int(time.time()) - 1000)
    newtime = int(time.time()) + 5
    monkeypatch.setattr(dzonegit.time, "time", lambda: newtime)
    monkeypatch.setattr(dzonegit.datetime, "date", datetime.date)
    ret = dzonegit.get_increased_serial(old)
    assert ret == str(newtime)


def test_get_increased_serial_yyyymmdd(monkeypatch):
    # old between 2e9 and today's YYYYMMDDnn - 1
    todayserial = int(datetime.date.today().strftime("%Y%m%d00"))
    old = str(todayserial - 100)
    monkeypatch.setattr(dzonegit.time, "time", lambda: int(time.time()))
    monkeypatch.setattr(dzonegit.datetime, "date", datetime.date)
    ret = dzonegit.get_increased_serial(old)
    assert ret == str(todayserial)


def test_get_increased_serial_default(monkeypatch):
    old = "5"
    monkeypatch.setattr(dzonegit.time, "time", lambda: int(time.time()))
    monkeypatch.setattr(dzonegit.datetime, "date", datetime.date)
    new = dzonegit.get_increased_serial(old)
    assert new == "6"


@patch("dzonegit.subprocess.run")
def test_get_altered_files_with_revision(mock_run):
    mock_run.return_value.stdout = b"file1\0file2\0"
    mock_run.return_value.returncode = 0
    files = list(dzonegit.get_altered_files("against", diff_filter="A", revision="rev"))
    assert all(isinstance(f, Path) for f in files)
    assert "file1" in [str(p) for p in files]
    assert "file2" in [str(p) for p in files]


@patch("dzonegit.subprocess.run")
def test_get_altered_files_no_files(mock_run):
    mock_run.return_value.stdout = b""
    mock_run.return_value.returncode = 0
    files = list(dzonegit.get_altered_files("against"))
    assert files == []


def test_get_zone_origin_returns_origin():
    data = (b"$ORIGIN example.com. ; some comment\n"
            b"some line\n"
            b"something IN SOA extra\n")
    origin = dzonegit.get_zone_origin(data)
    assert origin == "example.com"


def test_get_zone_origin_no_origin():
    data = b"something else\nIN SOA\n"
    origin = dzonegit.get_zone_origin(data)
    assert origin is None


@patch("dzonegit.get_config")
def test_get_zone_name_with_origin_and_allowfancynames_false(mock_get_config):
    mock_get_config.return_value = False
    path = Path("/tmp/example.com.zone")
    zonedata = b"$ORIGIN example.com.\n"
    name = dzonegit.get_zone_name(path, zonedata)
    assert name == "example.com"


@patch("dzonegit.get_config")
def test_get_zone_name_raises_if_origin_mismatch_and_allowfancynames_false(mock_get_config):
    mock_get_config.return_value = False
    path = Path("/tmp/different.zone")
    zonedata = b"$ORIGIN example.com.\n"
    with pytest.raises(HookException):
        dzonegit.get_zone_name(path, zonedata)


@patch("dzonegit.get_config")
def test_get_zone_name_returns_stem_if_no_origin(mock_get_config):
    mock_get_config.return_value = False
    path = Path("/tmp/example.zone")
    zonedata = b"no origin here\n"
    name = dzonegit.get_zone_name(path, zonedata)
    assert name == "example"


@patch("dzonegit.get_altered_files")
@patch("dzonegit.get_file_contents")
@patch("dzonegit.get_zone_name")
@patch("dzonegit.compile_zone")
@patch("dzonegit.is_serial_increased")
@patch("dzonegit.get_increased_serial")
@patch("dzonegit.replace_serial")
def test_check_updated_zones_autoupdate_serial(
    mock_replace_serial,
    mock_get_increased_serial,
    mock_is_serial_increased,
    mock_compile_zone,
    mock_get_zone_name,
    mock_get_file_contents,
    mock_get_altered_files,
):
    # Setup mocks for files which suffix == .zone
    file_path = Path("file.zone")
    mock_get_altered_files.return_value = [file_path]
    mock_get_file_contents.side_effect = [b"old data", b"new data"]
    mock_get_zone_name.side_effect = ["example.com", "example.com"]
    # Set old compile success and new compile success are True, but zonehash different
    mock_compile_zone.side_effect = [
        types.SimpleNamespace(success=True, serial="1", zonehash="oldhash", stderr=""),
        types.SimpleNamespace(success=True, serial="1", zonehash="newhash", stderr=""),
    ]
    # is_serial_increased returns False simulating serial not increased
    mock_is_serial_increased.return_value = False
    mock_get_increased_serial.return_value = "2"
    mock_replace_serial.return_value = True

    # Should raise HookException with autoupdate_serial True causes replace_serial called
    with pytest.raises(HookException) as e:
        dzonegit.check_updated_zones("against", autoupdate_serial=True)
    assert "automatically increased" in str(e.value).lower()
    mock_replace_serial.assert_called_once_with(file_path, "1", "2")


@patch("dzonegit.get_altered_files")
@patch("dzonegit.get_file_contents")
@patch("dzonegit.get_zone_name")
@patch("dzonegit.compile_zone")
def test_check_updated_zones_old_version_missing(
    mock_compile_zone,
    mock_get_zone_name,
    mock_get_file_contents,
    mock_get_altered_files,
):
    file_path = Path("file.zone")
    mock_get_altered_files.return_value = [file_path]
    mock_get_file_contents.side_effect = [b"newdata"]
    mock_get_zone_name.return_value = "example.com"
    # new version compiles successfully
    mock_compile_zone.return_value = types.SimpleNamespace(success=True, serial="5", zonehash="hashnew", stderr="")
    # old version fails due to CalledProcessError (simulate by raising)
    def side_effect(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "git")
    mock_get_file_contents.side_effect = [b"newdata", side_effect]
    with patch("dzonegit.compile_zone") as compile_mock:
        compile_mock.side_effect = [types.SimpleNamespace(success=True, serial="5", zonehash="hashnew", stderr="")]
        # Should not raise because old version does not exist
        dzonegit.check_updated_zones("against")


@patch("dzonegit.subprocess.run")
def test_get_config_returns_none_on_nonzero_return(mock_run):
    mock_run.return_value.returncode = 1
    val = dzonegit.get_config("name")
    assert val is None


@patch("dzonegit.subprocess.run")
def test_get_config_returns_bool_true(mock_run):
    mock_run.return_value.returncode = 0
    mock_run.return_value.stdout = b"true\n"
    val = dzonegit.get_config("name", bool)
    assert val is True


@patch("dzonegit.subprocess.run")
def test_get_config_returns_int(mock_run):
    mock_run.return_value.returncode = 0
    mock_run.return_value.stdout = b"123\n"
    val = dzonegit.get_config("name", int)
    assert val == 123


@patch("dzonegit.subprocess.run")
def test_get_config_raises_invalid_type(mock_run):
    with pytest.raises(ValueError):
        dzonegit.get_config("name", float)


def test_replace_serial_success(tmp_path):
    p = tmp_path / "zonefile.zone"
    content = (
        "mydomain IN SOA ns.example.com. 12345678 3600 600 86400 3600\n"
        "other content\n"
    )
    p.write_text(content)
    res = dzonegit.replace_serial(p, "12345678", "87654321")
    assert res is True
    newcontent = p.read_text()
    assert "87654321" in newcontent
    assert "12345678" not in newcontent


def test_replace_serial_failure(tmp_path):
    p = tmp_path / "zonefile.zone"
    content = "no SOA record line\n"
    p.write_text(content)
    res = dzonegit.replace_serial(p, "12345", "54321")
    assert res is False
    assert p.read_text() == content


def test_get_zone_wildcards_basic():
    name = "sub.example.com"
    result = list(dzonegit.get_zone_wildcards(name))
    assert name in result
    assert "*" in result
    # The number of items equals number of labels + 1 (full + each label replaced)
    assert len(result) == len(name.split(".")) + 1


def test_load_set_file(tmp_path):
    f = tmp_path / "file.txt"
    f.write_text("# comment\none\n\ntwo\n# another\nthree")
    s = dzonegit.load_set_file(f)
    assert "one" in s
    assert "two" in s
    assert "three" in s
    assert "# comment" not in s
    empty = dzonegit.load_set_file(None)
    assert empty == set()


@patch("dzonegit.check_whitespace_errors")
@patch("dzonegit.check_updated_zones")
@patch("dzonegit.get_config")
def test_do_commit_checks_success_no_whitespace_error(mock_get_config, mock_check_updated, mock_check_whitespace):
    mock_get_config.return_value = False
    dzonegit.do_commit_checks("against")
    mock_check_whitespace.assert_called_once()
    mock_check_updated.assert_called_once()


@patch("dzonegit.check_whitespace_errors")
@patch("dzonegit.check_updated_zones")
@patch("dzonegit.get_config")
def test_do_commit_checks_raises_hookexception(mock_get_config, mock_check_updated, mock_check_whitespace):
    mock_get_config.return_value = False
    mock_check_whitespace.side_effect = HookException("fail")
    with pytest.raises(SystemExit):
        dzonegit.do_commit_checks("against")


@patch("dzonegit.get_head")
@patch("dzonegit.get_config")
@patch("dzonegit.do_commit_checks")
def test_pre_commit_calls_do_commit_checks(mock_do_commit, mock_get_config, mock_get_head):
    mock_get_head.return_value = "against"
    mock_get_config.side_effect = [False, False]
    dzonegit.pre_commit()
    mock_do_commit.assert_called_once_with(
        "against",
        autoupdate_serial=True,
        missing_dot=True,
    )


@patch("dzonegit.get_head")
@patch("dzonegit.get_config")
@patch("dzonegit.do_commit_checks")
def test_pre_commit_serial_update_and_missing_dot_flags(mock_do_commit, mock_get_config, mock_get_head):
    mock_get_head.return_value = "against"
    mock_get_config.side_effect = [True, True]  # noserialupdate True disables autoupdate_serial, nomissingdotcheck True disables missing_dot
    dzonegit.pre_commit()
    mock_do_commit.assert_called_once_with(
        "against",
        autoupdate_serial=False,
        missing_dot=False,
    )


@patch("dzonegit.do_commit_checks")
@patch("dzonegit.get_head")
def test_update_valid_master_branch(mock_get_head, mock_do_commit):
    mock_get_head.return_value = "headhash"
    args = ["script.py", "refs/heads/master", "against", "revision"]
    with patch.object(sys, "argv", args):
        dzonegit.update(args)
    mock_do_commit.assert_called_once_with("against", "revision")


@patch("dzonegit.get_head")
def test_update_empty_against_calls_get_head(mock_get_head):
    mock_get_head.return_value = "emptyhead"
    args = ["script.py", "refs/heads/master", "0000000000000000000000000000000000000000", "rev"]
    with patch.object(sys, "argv", args):
        with patch("dzonegit.do_commit_checks") as dcc:
            dzonegit.update(args)
            dcc.assert_called_once_with("emptyhead", "rev")


def test_update_invalid_branch_raises():
    with pytest.raises(SystemExit):
        dzonegit.update(["script.py", "refs/heads/other", "a", "b"])


def test_pre_receive_tty_raises(monkeypatch):
    stdin = io.StringIO()
    stdin.isatty = lambda: True
    with pytest.raises(SystemExit):
        dzonegit.pre_receive(stdin=stdin)


def test_pre_receive_calls_do_commit_checks(monkeypatch):
    lines = ["a b refs/heads/master\n"]
    stdin = io.StringIO("".join(lines))
    stdin.isatty = lambda: False
    with patch("dzonegit.get_head") as mock_get_head:
        mock_get_head.return_value = "head"
        with patch("dzonegit.do_commit_checks") as dcc:
            dzonegit.pre_receive(stdin=stdin)
            dcc.assert_called_once()


@patch("dzonegit.get_config")
@patch("dzonegit.load_set_file")
@patch("dzonegit.get_altered_files")
@patch("dzonegit.template_config")
@patch("dzonegit.subprocess.run")
def test_post_receive_templating_and_calls(
    mock_run, mock_template_config, mock_get_altered, mock_load_set_file, mock_get_config, tmp_path
):
    mock_get_config.side_effect = lambda n: {
        "dzonegit.zoneblacklist": None,
        "dzonegit.zonewhitelist": None,
        "dzonegit.checkoutpath": str(tmp_path),
        "dzonegit.conffilepath0": str(tmp_path / "conf0"),
        "dzonegit.conffiletemplate0": str(tmp_path / "tpl0"),
        "dzonegit.reconfigcmd0": None,
        "dzonegit.zonereloadcmd0": None,
    }.get(n, None)
    mock_load_set_file.return_value = set()
    # Write a tpl file for template_config to read
    tpl_file = tmp_path / "tpl0"
    tpl_file.write_text('{"header":"head","item":"$zonename $zonefile","footer":"foot"}')
    # Patch Path.glob to yield zone files
    zone_file = tmp_path / "example.zone"
    zone_file.write_text("zone data\n")
    # patch Path.glob to yield this zone file only
    orig_glob = Path.glob

    def glob_patch(self, pattern):
        if pattern == "**/*.zone":
            yield zone_file
        else:
            yield from orig_glob(self, pattern)

    with patch.object(Path, "glob", glob_patch):
        # Setup get_altered_files for reload and reconfig zones
        mock_get_altered.side_effect = [
            [Path("file.zone")],  # for "ACDRU"
            [Path("file.zone")],  # for "M"
        ]
        # Write content for zone file in checkoutpath/file.zone
        (tmp_path / "file.zone").write_text("content")
        # Run post_receive with fake stdin, non-tty
        stdin = io.StringIO("against revision refs/heads/master\n")
        stdin.isatty = lambda: False

        dzonegit.post_receive(stdin=stdin)

    # template_config was called once for templating config file
    mock_template_config.assert_called_once()
    # subprocess.run should be called at least once for git checkout
    calls = [c for c in mock_run.call_args_list if "git" in c[0][0]]
    assert any("checkout" in c[0][0] for c in calls)


def test_smudge_serial_replaces_and_writes_bytes():
    input_bytes = io.BytesIO(b"prefix $UNIXTIME suffix")
    output_bytes = io.BytesIO()
    dzonegit.smudge_serial(bstdin=input_bytes, bstdout=output_bytes, unixtime=1234)
    output_bytes.seek(0)
    out = output_bytes.read()
    assert b"$UNIXTIME" not in out
    assert b"1234" in out


def test_get_action_returns_correct_function():
    assert dzonegit.get_action(["pre-commit"]) == dzonegit.pre_commit
    assert dzonegit.get_action(["update"]) == dzonegit.update
    assert dzonegit.get_action(["pre-receive"]) == dzonegit.pre_receive
    assert dzonegit.get_action(["post-receive"]) == dzonegit.post_receive
    assert dzonegit.get_action(["smudge"]) == dzonegit.smudge_serial
    assert dzonegit.get_action(["unknown"]) is None


def test_main_calls_action(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pre-commit"])
    called = {}

    def fake_pre_commit():
        called["val"] = True

    monkeypatch.setattr(dzonegit, "pre_commit", fake_pre_commit)
    dzonegit.main()
    assert "val" in called


def test_main_exits_when_no_action(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["unknown"])
    with pytest.raises(SystemExit):
        dzonegit.main()

