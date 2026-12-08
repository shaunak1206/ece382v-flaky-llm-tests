import io
import sys
import os
import re
import time
import datetime
import builtins
import subprocess
import tempfile
from pathlib import Path
import types
import pytest

import dzonegit


# Helpers for patching
class DummyCompletedProcess:
    def __init__(self, returncode=0, stdout=b"", stderr=b""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


@pytest.fixture(autouse=True)
def patch_subprocess(monkeypatch):
    # Default dummy subprocess.run: returns success and empty output
    def dummy_run(*args, **kwargs):
        return DummyCompletedProcess(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "run", dummy_run)
    yield


def test_hookexception_str_minimal():
    ex = dzonegit.HookException("message")
    text = str(ex)
    assert "message" in text
    # no filename or stderr, so should not contain them
    assert "None" not in text


def test_hookexception_str_with_fname_and_stderr():
    ex = dzonegit.HookException("msg", fname="file.zone", stderr="errormsg")
    s = str(ex)
    assert "file.zone:" in s
    assert "msg" in s
    assert "errormsg" in s


def test_get_head_returns_git_head(monkeypatch):
    # simulate successful git rev-parse
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: DummyCompletedProcess(0, stdout=b"HEAD_SHA\n"),
    )
    ret = dzonegit.get_head()
    assert ret == "HEAD_SHA"


def test_get_head_returns_empty_commit_sha(monkeypatch):
    # simulate git rev-parse fails
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: DummyCompletedProcess(1, stdout=b"", stderr=b""),
    )
    ret = dzonegit.get_head()
    assert ret == "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def test_check_whitespace_errors_raises(monkeypatch):
    def run_fail(*a, **k):
        return DummyCompletedProcess(1, stdout=b"Whitespace\0error\n", stderr=b"")

    monkeypatch.setattr(subprocess, "run", run_fail)
    with pytest.raises(dzonegit.HookException) as e:
        dzonegit.check_whitespace_errors("against")
    assert "Whitespace errors" in str(e.value)
    assert "Whitespace" in e.value.stderr


def test_check_whitespace_errors_no_raise(monkeypatch):
    def run_ok(*a, **k):
        return DummyCompletedProcess(0, stdout=b"", stderr=b"")

    monkeypatch.setattr(subprocess, "run", run_ok)
    dzonegit.check_whitespace_errors("against", revision="rev")  # should not raise


def test_get_file_contents_success(monkeypatch):
    content = b"file contents"
    def run_show(*a, **k):
        return DummyCompletedProcess(0, stdout=content)
    monkeypatch.setattr(subprocess, "run", run_show)
    ret = dzonegit.get_file_contents("file.zone")
    assert ret == content


def test_unixtime_directive_replaces(monkeypatch):
    data = b"Time: $UNIXTIME and $unixtime"
    # set unixtime fixed
    replaced = dzonegit.unixtime_directive(data, 1234567890)
    assert b"1234567890" in replaced
    assert b"$UNIXTIME" not in replaced


def test_check_missing_trailing_dot_raises():
    # Create zonedata containing one line with PTR missing trailing dot
    bad_line = b"  IN PTR something.example.com"
    good_line = b"  IN PTR something.example.com."
    # Attach zonename so pattern matches
    zonename = "example.com"
    data = b"\n".join([
        bad_line,
        good_line,
    ])
    # The bad_line should trigger exception; good_line should not
    # But only lines with missing trailing dot trigger

    # Include a line that matches forcibly missing dot (no ending dot)
    lines = [
        b"something PTR somehost.example.com",
        b"something PTR somehost.example.com."
    ]
    # bad line missing trailing dot after zonename
    bad_line = b"some PTR badhost.example.com"
    zonedata = b"\n".join([bad_line, lines[1]])
    with pytest.raises(dzonegit.HookException) as e:
        dzonegit.check_missing_trailing_dot(zonename.encode("ascii"), bad_line + b"\n")
    # The input test should match one bad line raising exception

    # But this call with a line having trailing dot should pass
    dzonegit.check_missing_trailing_dot(zonename.encode("ascii"), lines[1])


@pytest.mark.parametrize("success,stderr_text,returncode", [
    (True, "zone example loaded serial 1234567890", 0),
    (False, "error in zone file", 1),
])
def test_compile_zone(monkeypatch, success, stderr_text, returncode):
    # Patch subprocess.run to simulate named-compilezone behavior
    def dummy_run(*a, **k):
        s = stderr_text.encode("utf-8")
        out = b"zone data binary"
        if success:
            return DummyCompletedProcess(returncode=returncode, stdout=out, stderr=s)
        else:
            # error returns failure and no match serial
            return DummyCompletedProcess(returncode=returncode, stdout=b"", stderr=s)
    monkeypatch.setattr(subprocess, "run", dummy_run)

    # missing_dot True should call check_missing_trailing_dot if success
    if success:
        monkeypatch.setattr(dzonegit, "check_missing_trailing_dot", lambda *a, **k: None)
    res = dzonegit.compile_zone("example.com", b"zone data", unixtime=1234567890, missing_dot=success)
    assert isinstance(res.success, bool)
    if success:
        assert res.serial == "1234567890"
        assert res.zonehash == dzonegit.sha256(b"zone data binary").hexdigest()
        assert res.stderr == stderr_text
    else:
        assert res.serial is None
        assert res.zonehash is None


@pytest.mark.parametrize("old,new,result", [
    ("1", "2", True),
    ("0", "2147483647", True),
    (str(2**31-1), str(2**31), True),
    ("100", "100", False),
    ("2", "1", False),  # decrease
    (str(2**31), "0", False),
])
def test_is_serial_increased(old, new, result):
    assert dzonegit.is_serial_increased(old, new) is result


def test_get_increased_serial(monkeypatch):
    old_unix_serial = int(time.time()) - 1000
    old_yyyymmdd_serial = int(datetime.date.today().strftime("%Y%m%d00")) - 10000

    # patch time.time and datetime.date.today for controlled values
    fixed_time = 1700000000
    fixed_date = datetime.date(year=2023, month=1, day=2)

    monkeypatch.setattr(time, "time", lambda: fixed_time)
    monkeypatch.setattr(datetime.date, "today", lambda: fixed_date)

    # old is unix timestamp style
    assert dzonegit.get_increased_serial(str(fixed_time - 5000)) == str(fixed_time)

    # old is yyyymmddnn style, before today
    before_today = int((fixed_date - datetime.timedelta(days=1)).strftime("%Y%m%d00"))
    increased = dzonegit.get_increased_serial(str(before_today))
    expected = int(fixed_date.strftime("%Y%m%d00"))
    assert int(increased) == expected

    # old is older or unrecognized style, normal increment
    assert dzonegit.get_increased_serial("0") == "1"


def test_get_altered_files(monkeypatch):
    files = "file1.zone\0file2.zone\0"
    def dummy_run(cmd, stdout, stderr, check=False):
        return DummyCompletedProcess(0, stdout=files.encode("utf-8"))
    monkeypatch.setattr(subprocess, "run", dummy_run)

    gen = dzonegit.get_altered_files("against")
    files_list = list(gen)
    assert all(isinstance(p, Path) for p in files_list)
    assert set(str(f) for f in files_list) == {"file1.zone", "file2.zone"}

    # test returns empty list if no output
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: DummyCompletedProcess(0, stdout=b""),
    )
    res = dzonegit.get_altered_files("against")
    assert isinstance(res, list)
    assert len(res) == 0


def test_get_zone_origin():
    # Contains $ORIGIN before SOA line
    zonedata = b"""
$ORIGIN example.com.
@ 3600 IN SOA ns1.example.com. admin.example.com. (
        1 3600 3600 3600 3600 )
"""
    origin = dzonegit.get_zone_origin(zonedata)
    assert origin == "example.com"

    # No $ORIGIN before SOA => None
    zonedata2 = b"""
@ 3600 IN SOA ns1.example.com. admin.example.com. (
        1 3600 3600 3600 3600 )
"""
    assert dzonegit.get_zone_origin(zonedata2) is None

    # $ORIGIN after SOA line: no detection
    zonedata3 = b"""
@ 3600 IN SOA ns1.example.com. admin.example.com. (
        1 3600 3600 3600 3600 )
$ORIGIN example.com.
"""
    assert dzonegit.get_zone_origin(zonedata3) is None


def test_get_zone_name_with_origin(monkeypatch):
    zonedata = b"$ORIGIN example.com.\n"
    # Patch get_config to force allowfancynames False
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: False)

    # file "Example.Zone" with origin example.com matches ignoring case and strip chars
    # intentionally contrived to match
    path = Path("/some/Example.Zone")
    result = dzonegit.get_zone_name(path, zonedata)
    assert result == "example.com"

    # force allowfancynames True disables exception
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: True)
    # origin differs from file stem
    zonedata2 = b"$ORIGIN different.com.\n"
    path2 = Path("/file.zone")
    result2 = dzonegit.get_zone_name(path2, zonedata2)
    assert result2 == "different.com"


def test_get_zone_name_without_origin():
    path = Path("/file.zone")
    result = dzonegit.get_zone_name(path, b"")
    assert result == "file"


def test_replace_serial(tmp_path):
    # Create a fake zone file content
    oldserial = "123456"
    newserial = "654321"
    text = f"""
$ORIGIN example.com.
@ IN SOA ns1.example.com. admin.example.com. (
    {oldserial} ; serial
    3600 ; refresh
    3600 ; retry
    3600 ; expire
    3600 ; minimum
)
"""
    path = tmp_path / "zonefile.zone"
    path.write_text(text)

    ret = dzonegit.replace_serial(path, oldserial, newserial)
    assert ret is True
    newtext = path.read_text()
    assert newserial in newtext
    assert oldserial not in newtext

    # Second call with wrong oldserial fails
    ret2 = dzonegit.replace_serial(path, oldserial, "999999")
    assert ret2 is False


def test_get_zone_wildcards():
    name = "sub.example.com"
    gen = list(dzonegit.get_zone_wildcards(name))
    assert gen[0] == name
    # The wildcards replace progressively from left labels
    assert "*" in gen[1]
    assert "." in gen[1]
    # Last yielded is "*"
    assert gen[-1] == "*"


def test_template_config(tmp_path):
    # Prepare fake zone files and template
    zone1_path = tmp_path / "zone1.zone"
    zone2_path = tmp_path / "zone2.zone"
    zone1_path.write_bytes(b"$ORIGIN zone1.com.\n")
    zone2_path.write_bytes(b"$ORIGIN zone2.com.\n")

    template_json = """
{
  "header": "#HEADER\\n",
  "footer": "#FOOTER\\n",
  "item": "- $zonename : $zonefile [$zonevar]\\n",
  "defaultvar": "template: default",
  "zonevars": {
    "zone1.com": "template: special1",
    "*": "template: specialstar"
  }
}
"""
    content = dzonegit.template_config(tmp_path, template_json)
    # Expect header, footer, and items for two zones
    assert "#HEADER" in content
    assert "#FOOTER" in content
    assert "zone1.com" in content
    assert "zone2.com" in content
    assert "template: special1" in content
    assert "template: default" not in content  # Because "*" key should match zone2.com


def test_load_set_file(tmp_path):
    file = tmp_path / "setfile"
    # Lines: comment, empty, normal, short
    file.write_text("# comment\n\nvalue1\n# another\nx\n")

    result = dzonegit.load_set_file(file)
    assert "value1" in result
    assert "x" in result
    assert "# comment" not in result
    # Empty lines not in set
    assert "" not in result

    # None returns empty set
    assert dzonegit.load_set_file(None) == set()


def test_do_commit_checks_calls(monkeypatch):
    # Patch dependencies
    monkeypatch.setattr(dzonegit, "get_config", lambda n, t=None: False)
    monkeypatch.setattr(dzonegit, "check_whitespace_errors", lambda a, revision=None: None)
    monkeypatch.setattr(dzonegit, "check_updated_zones", lambda *a, **kw: None)

    # Should not raise
    dzonegit.do_commit_checks("against", revision="rev")


def test_do_commit_checks_raises(monkeypatch):
    # Patch check_whitespace_errors to raise
    def raise_hook(*a, **kw):
        raise dzonegit.HookException("fail")
    monkeypatch.setattr(dzonegit, "get_config", lambda n, t=None: False)
    monkeypatch.setattr(dzonegit, "check_whitespace_errors", raise_hook)
    with pytest.raises(SystemExit):
        dzonegit.do_commit_checks("against")


def test_pre_commit(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_head", lambda: "head")
    monkeypatch.setattr(dzonegit, "get_config", lambda n, t=None: False)
    monkeypatch.setattr(dzonegit, "do_commit_checks", lambda *a, **k: None)

    dzonegit.pre_commit()  # Should run without error


def test_update_basic(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_head", lambda empty=False: "head" if not empty else "empty")
    monkeypatch.setattr(dzonegit, "do_commit_checks", lambda *a, **k: None)
    # Simulate argv with correct branch
    monkeypatch.setattr(sys, "argv", ["updatehook", "refs/heads/master", "oldrev", "newrev"])
    dzonegit.update(sys.argv)

    # Test fail if no GIT_DIR
    monkeypatch.setitem(os.environ, "GIT_DIR", "")
    with pytest.raises(SystemExit):
        sys.argv = ["updatehook", "refs/heads/master", "oldrev", "newrev"]
        dzonegit.update(sys.argv)
    # Remove GIT_DIR should raise
    monkeypatch.delenv("GIT_DIR", raising=False)


def test_update_invalid_branch(monkeypatch):
    monkeypatch.setitem(os.environ, "GIT_DIR", "1")
    with pytest.raises(SystemExit):
        sys.argv = ["updatehook", "refs/heads/feature", "old", "new"]
        dzonegit.update(sys.argv)


def test_update_usage_error(monkeypatch):
    monkeypatch.setitem(os.environ, "GIT_DIR", "1")
    with pytest.raises(SystemExit):
        sys.argv = ["updatehook", "refs/heads/master"]
        dzonegit.update(sys.argv)


def test_pre_receive(monkeypatch):
    monkeypatch.setitem(os.environ, "GIT_DIR", "1")
    lines = ["0000000000000000000000000000000000000000 rev1 refs/heads/master\n"]

    class DummyStdin:
        def __init__(self, lines):
            self._lines = lines
            self._idx = 0
            self.isatty_called = False

        def __iter__(self):
            return iter(self._lines)

        def isatty(self):
            self.isatty_called = True
            return False

    dummy_stdin = DummyStdin(lines)
    monkeypatch.setattr(dzonegit, "get_head", lambda empty=False: "head")
    monkeypatch.setattr(dzonegit, "do_commit_checks", lambda *a, **k: None)

    # Should not raise
    dzonegit.pre_receive(stdin=dummy_stdin)

    # Raise SystemExit if isatty True
    dummy_stdin2 = DummyStdin([])
    dummy_stdin2.isatty = lambda: True
    with pytest.raises(SystemExit):
        dzonegit.pre_receive(stdin=dummy_stdin2)


def test_post_receive_flow(tmp_path, monkeypatch):
    # Setup environment
    monkeypatch.setitem(os.environ, "GIT_DIR", "1")

    checkoutpath = tmp_path / "checkout"
    checkoutpath.mkdir()

    # patch get_config to return paths or values
    def config_stub(name):
        if name == "dzonegit.checkoutpath":
            return str(checkoutpath)
        if name == "dzonegit.zoneblacklist":
            return None
        if name == "dzonegit.zonewhitelist":
            return None
        if name.startswith("dzonegit.conffilepath"):
            return str(tmp_path / "conf.yaml")
        if name.startswith("dzonegit.conffiletemplate"):
            return str(tmp_path / "tmpl.json")
        if name.startswith("dzonegit.reconfigcmd"):
            return None
        if name.startswith("dzonegit.zonereloadcmd"):
            return None
        return None

    monkeypatch.setattr(dzonegit, "get_config", config_stub)

    # Write minimal template json
    tmpl_file = tmp_path / "tmpl.json"
    tmpl_file.write_text('{"header":"h","footer":"f","item":"- $zonename $zonefile\\n","defaultvar":"default","zonevars":{}}')
    # Write minimal conf file path (will be overwritten)
    conf_file = tmp_path / "conf.yaml"
    conf_file.write_text("old content")

    # Patch subprocess.run to a dummy function without error
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: DummyCompletedProcess(0))

    # Patch get_altered_files to simulate presence of changed .zone files
    monkeypatch.setattr(dzonegit, "get_altered_files", lambda *a, **k: [Path("changed.zone")])

    # Patch get_zone_name to return zone name
    monkeypatch.setattr(dzonegit, "get_zone_name", lambda f, d: "zone1")

    # Write zone file content for reading by post_receive
    (checkoutpath / "changed.zone").write_bytes(b"$ORIGIN zone1.\n")

    # Prepare dummy stdin iterable with valid input line
    dummy_stdin = iter(["0000000000000000000000000000000000000000 oldrev refs/heads/master\n"])

    # Patch print to capture output optionally if needed
    out = []
    monkeypatch.setattr(builtins, "print", lambda *a, **kw: out.append(" ".join(str(x) for x in a)))

    dzonegit.post_receive(stdin=dummy_stdin)

    # conf_file should be overwritten with templated content
    new_content = conf_file.read_text()
    assert "zone1" in new_content
    assert "h" in new_content and "f" in new_content
    # prints called at least once
    assert any("Checking out repository" in l for l in out)


def test_smudge_serial(monkeypatch):
    # Prepare inputs and outputs
    input_bytes = b"time is $UNIXTIME here\n"
    expected_unixtime = 1234567890
    output_buffer = io.BytesIO()
    input_buffer = io.BytesIO(input_bytes)

    dzonegit.smudge_serial(bstdin=input_buffer, bstdout=output_buffer, unixtime=expected_unixtime)

    result = output_buffer.getvalue()
    assert str(expected_unixtime).encode("ascii") in result
    assert b"$UNIXTIME" not in result


def test_get_action_names(monkeypatch):
    assert dzonegit.get_action(["pre-commit"]).__name__ == "pre_commit"
    assert dzonegit.get_action(["update"]).__name__ == "update"
    assert dzonegit.get_action(["pre-receive"]).__name__ == "pre_receive"
    assert dzonegit.get_action(["post-receive"]).__name__ == "post_receive"
    assert dzonegit.get_action(["smudge"]).__name__ == "smudge_serial"
    # No matching action returns None
    assert dzonegit.get_action(["unknowncmd"]) is None


def test_main_calls_action(monkeypatch):
    called = {}

    def dummy_action():
        called["ok"] = True

    monkeypatch.setattr(dzonegit, "get_action", lambda argv=None: dummy_action)
    # Save sys.argv, replace with dummy for safety
    old_argv = sys.argv
    sys.argv = ["test_main"]
    dzonegit.main()
    assert called.get("ok")
    sys.argv = old_argv


def test_main_no_action(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_action", lambda argv=None: None)
    # Save sys.argv, replace with dummy for safety
    old_argv = sys.argv
    sys.argv = ["test_main", "arg"]
    with pytest.raises(SystemExit):
        dzonegit.main()
    sys.argv = old_argv
