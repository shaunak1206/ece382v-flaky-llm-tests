import io
import os
import sys
import time
import datetime
import re
import types
import subprocess
import builtins
from pathlib import Path
import pytest

import dzonegit


class DummyPath:
    """Minimal dummy Path for testing read_text, write_text, read_bytes, write_bytes, suffix, stem"""
    def __init__(self, text="", bytes=None, suffix="", stem="dummy"):
        self._text = text
        self._bytes = bytes if bytes is not None else text.encode("utf-8")
        self.suffix = suffix
        self.stem = stem
        self._written_text = None
        self._written_bytes = None
        self._write_calls = 0

    def read_text(self):
        return self._text

    def write_text(self, value):
        self._written_text = value
        self._write_calls += 1

    def read_bytes(self):
        return self._bytes

    def write_bytes(self, value):
        self._written_bytes = value
        self._write_calls += 1

    def relative_to(self, base):
        # simulate relative path as str self._text for simplicity
        return self

    def __str__(self):
        return self._text

    def __repr__(self):
        return f"<DummyPath {self._text}>"


def test_hook_exception_str_basic():
    e = dzonegit.HookException("Error occurred")
    s = str(e)
    assert "Error occurred" in s
    assert "\n" in s


def test_hook_exception_str_with_fname_and_stderr():
    e = dzonegit.HookException("Bad error", fname="afile.zone", stderr="stderr output")
    s = str(e)
    assert s.startswith("afile.zone: ")
    assert "Bad error" in s
    assert "stderr output" in s


def test_get_head_return_commit_hash(monkeypatch):
    # Simulate subprocess.run returning a valid HEAD
    class Result:
        returncode = 0
        stdout = b"abcdef1234567890\n"
    monkeypatch.setattr(dzonegit.subprocess, "run", lambda *a, **k: Result())
    head = dzonegit.get_head()
    assert head == "abcdef1234567890"


def test_get_head_return_empty_tree(monkeypatch):
    # Returncode != 0 so fallback happens
    class Result:
        returncode = 1
        stdout = b""
    monkeypatch.setattr(dzonegit.subprocess, "run", lambda *a, **k: Result())
    head = dzonegit.get_head()
    assert head == "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def test_check_whitespace_errors_no_error(monkeypatch):
    # returncode == 0 means no exception
    class Result:
        returncode = 0
        stdout = b""
    def fake_run(*args, **kwargs):
        return Result()
    monkeypatch.setattr(dzonegit.subprocess, "run", fake_run)
    dzonegit.check_whitespace_errors("HEAD")  # should not raise


def test_check_whitespace_errors_raises(monkeypatch):
    class Result:
        returncode = 1
        stdout = b"Whitespace error line\n"
    monkeypatch.setattr(dzonegit.subprocess, "run", lambda *a, **k: Result())
    with pytest.raises(dzonegit.HookException) as e:
        dzonegit.check_whitespace_errors("HEAD")
    assert "Whitespace errors" in str(e.value)
    assert "Whitespace error line" in e.value.stderr


def test_get_file_contents(monkeypatch):
    class Result:
        returncode = 0
        stdout = b"file content"
    monkeypatch.setattr(dzonegit.subprocess, "run", lambda *a, **k: Result())
    content = dzonegit.get_file_contents("dummy.zone")
    assert content == b"file content"


def test_unixtime_directive_basic(monkeypatch):
    data = b"Time is $UNIXTIME now"
    fixed_time = 1234567890
    out = dzonegit.unixtime_directive(data, unixtime=fixed_time)
    assert str(fixed_time).encode("ascii") in out
    assert b"$UNIXTIME" not in out


def test_check_missing_trailing_dot_raises():
    zonename = "example.com"
    # Compose output with a bad line (missing trailing dot after PTR)
    compiled_data = (
        b"10 PTR badptr.example.com" + b"." + b"\n" +
        b"20 PTR something.example.com" + b"." + b"\n" +
        b"30 PTR badptr." + zonename.encode("ascii") + b"\n"
    )
    # This only the last line matches the regex that triggers exception
    with pytest.raises(dzonegit.HookException) as e:
        dzonegit.check_missing_trailing_dot(zonename, compiled_data)
    assert "missing trailing dot" in str(e.value).lower()
    assert "30 PTR badptr" in str(e.value)


def test_check_missing_trailing_dot_no_raise():
    zonename = "example.com"
    good_data = b"10 PTR goodptr.example.com."
    # Should not raise
    dzonegit.check_missing_trailing_dot(zonename, good_data)


def test_compile_zone_success_and_failure(monkeypatch):
    # Success case
    class ResultSuccess:
        returncode = 0
        stdout = b"zone example.com loaded serial 12345678\nzone data"
        stderr = b"zone example.com loaded serial 12345678\n"
    monkeypatch.setattr(dzonegit.subprocess, "run", lambda *a, **k: ResultSuccess())

    res = dzonegit.compile_zone("example.com", b"zone data", unixtime=10)
    assert res.success is True
    assert res.serial == "12345678"
    assert isinstance(res.zonehash, str)
    assert "loaded serial 12345678" in res.stderr

    # Failure case - no serial match
    class ResultFail:
        returncode = 0
        stdout = b"some output"
        stderr = b"error"
    monkeypatch.setattr(dzonegit.subprocess, "run", lambda *a, **k: ResultFail())
    res = dzonegit.compile_zone("example.com", b"zone data")
    assert res.success is False
    assert res.serial is None
    assert res.zonehash is None


def test_compile_zone_missing_dot_calls_check(monkeypatch):
    # The check_missing_trailing_dot should be called if missing_dot=True
    called = {}
    class ResultSuccess:
        returncode = 0
        stdout = b"zone example.com loaded serial 123\n10 PTR badptr.example.com"
        stderr = b"zone example.com loaded serial 123\n"

    monkeypatch.setattr(dzonegit.subprocess, "run", lambda *a, **k: ResultSuccess())

    def fake_check_missing_trailing_dot(zonename, compiled_zonedata):
        called["called"] = True
        assert zonename == "example.com"
        assert compiled_zonedata == ResultSuccess.stdout

    monkeypatch.setattr(dzonegit, "check_missing_trailing_dot", fake_check_missing_trailing_dot)
    dzonegit.compile_zone("example.com", b"zone data", missing_dot=True)
    assert called.get("called")


def test_is_serial_increased_basic():
    # Normal increase
    assert dzonegit.is_serial_increased(1000, 1001)
    # Wrap-around increase (new serial less than old)
    old = 0xFFFFFFFE
    new = 2
    assert dzonegit.is_serial_increased(old, new)
    # Not increased - identical
    assert not dzonegit.is_serial_increased(1234, 1234)
    # Not increased - negative diff
    assert not dzonegit.is_serial_increased(1000, 999)


def test_get_increased_serial_unix_timestamp(monkeypatch):
    now = int(time.time()) + 1000
    # old serial is unix timestamp (between 1e9 and now)
    old = str(int(time.time()) - 100)
    # Patch time.time() to return fixed now
    monkeypatch.setattr(dzonegit.time, "time", lambda: now)
    monkeypatch.setattr(dzonegit.datetime.date, "today", lambda: datetime.date.today())
    new_serial = dzonegit.get_increased_serial(old)
    assert new_serial == str(now)


def test_get_increased_serial_yyyymmdd(monkeypatch):
    # Old serial is YYYYMMDD00 format lower than todayserial
    todayserial = int(datetime.date.today().strftime("%Y%m%d00"))
    old = str(todayserial - 10000)
    new_serial = dzonegit.get_increased_serial(old)
    assert new_serial == str(todayserial)


def test_get_increased_serial_else(monkeypatch):
    old = "12345678"
    monkeypatch.setattr(dzonegit.datetime.date, "today", lambda: datetime.date.today())
    monkeypatch.setattr(dzonegit.time, "time", lambda: int(time.time()))
    new_serial = dzonegit.get_increased_serial(old)
    assert new_serial == str(int(old) + 1)


def test_get_altered_files_returns_paths(monkeypatch):
    class Result:
        returncode = 0
        stdout = b"file1.zone\0file2.zone\0"
    monkeypatch.setattr(dzonegit.subprocess, "run", lambda *a, **k: Result())
    files = list(dzonegit.get_altered_files("HEAD"))
    assert all(isinstance(f, Path) for f in files)
    names = [str(f) for f in files]
    assert "file1.zone" in names
    assert "file2.zone" in names


def test_get_altered_files_empty(monkeypatch):
    class Result:
        returncode = 0
        stdout = b""
    monkeypatch.setattr(dzonegit.subprocess, "run", lambda *a, **k: Result())
    files = list(dzonegit.get_altered_files("HEAD"))
    assert files == []


def test_get_zone_origin_and_get_zone_name():
    # Data with $ORIGIN before SOA
    data = b"""
$ORIGIN example.com.
@ 3600 IN SOA ns.example.com. hostmaster.example.com. 123 7200 3600 1209600 3600
"""
    origin = dzonegit.get_zone_origin(data)
    assert origin == "example.com"

    p = DummyPath(stem="example")
    name = dzonegit.get_zone_name(p, data)
    assert name == "example.com"


def test_get_zone_name_mode_allowfancynames(monkeypatch):
    data = b"$ORIGIN ex.ample.\n"
    p = DummyPath(stem="example")

    # By default, allowfancynames is False, so this should raise
    monkeypatch.setattr(dzonegit, "get_config", lambda name, t=None: False if name == "dzonegit.allowfancynames" else None)
    with pytest.raises(dzonegit.HookException):
        dzonegit.get_zone_name(p, data)

    # But if allowfancynames is True it should return originname
    monkeypatch.setattr(dzonegit, "get_config", lambda name, t=None: True if name == "dzonegit.allowfancynames" else None)
    name = dzonegit.get_zone_name(p, data)
    assert name == "ex.ample"


def test_replace_serial_monkeypatch(tmp_path):
    zonefile = tmp_path / "test.zone"
    old_serial = "123456"
    new_serial = "654321"
    zonefile.write_text(f"""@ 3600 IN SOA ns hostmaster  {old_serial} 7200 3600 1209600 3600
some other line
""")
    retval = dzonegit.replace_serial(zonefile, old_serial, new_serial)
    assert retval is True
    text = zonefile.read_text()
    assert new_serial in text
    assert old_serial not in text

    # Test when serial is not found: false
    zonefile.write_text("no serial here\n")
    retval = dzonegit.replace_serial(zonefile, old_serial, new_serial)
    assert retval is False


def test_get_zone_wildcards():
    name = "a.b.c.example.com"
    wildcards = list(dzonegit.get_zone_wildcards(name))
    expected = [
        "a.b.c.example.com",
        "*.b.c.example.com",
        "*.c.example.com",
        "*.example.com",
        "*"
    ]
    assert wildcards == expected


def test_template_config(tmp_path):
    # Make dummy zone files in subdir
    zone1 = tmp_path / "example.com.zone"
    zone1.write_text("""$ORIGIN example.com.\n@ IN SOA ns.example.com. hostmaster.example.com. 123 7200 3600 1209600 3600\n""")
    zone2 = tmp_path / "sub.example.com.zone"
    zone2.write_text("""$ORIGIN sub.example.com.\n@ IN SOA ns.sub.example.com. hostmaster.sub.example.com. 123 7200 3600 1209600 3600\n""")

    tpl = """
{
  "header": "HEADER\\n",
  "footer": "FOOTER\\n",
  "item": "ZONE: $zonename FILE: $zonefile VAR: $zonevar\\n",
  "defaultvar": "template: default",
  "zonevars": {
    "example.com": "template: ex",
    "*": "template: uberdefault"
  }
}
"""
    out = dzonegit.template_config(tmp_path, tpl)
    assert "HEADER" in out
    assert "FOOTER" in out
    assert "example.com" in out
    assert "sub.example.com" in out
    # zonevar assigned according to "example.com" zonevars or default
    assert ("template: ex" in out) or ("template: uberdefault" in out)


def test_load_set_file(tmp_path):
    fpath = tmp_path / "testsetfile.txt"
    fpath.write_text("""# comment line
line1
line2

# another comment
l3
x
""")
    s = dzonegit.load_set_file(fpath)
    assert "line1" in s
    assert "line2" in s
    assert "x" in s
    assert "# comment line" not in s
    assert "l3" in s


def test_load_set_file_none():
    s = dzonegit.load_set_file(None)
    assert s == set()


def test_do_commit_checks_raises(monkeypatch):
    # Setup get_config to always return False for ignorewhitespaceerrors so check_whitespace_errors is run
    monkeypatch.setattr(dzonegit, "get_config", lambda name, t=None: False if name == "dzonegit.ignorewhitespaceerrors" else None)
    def fake_check_whitespace_errors(*a, **k):
        raise dzonegit.HookException("Whitespace error")
    monkeypatch.setattr(dzonegit, "check_whitespace_errors", fake_check_whitespace_errors)
    monkeypatch.setattr(dzonegit, "check_updated_zones", lambda *a, **k: None)

    with pytest.raises(SystemExit):
        dzonegit.do_commit_checks("HEAD")


def test_do_commit_checks_pass(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda name, t=None: False if name == "dzonegit.ignorewhitespaceerrors" else None)
    monkeypatch.setattr(dzonegit, "check_whitespace_errors", lambda *a, **k: None)
    monkeypatch.setattr(dzonegit, "check_updated_zones", lambda *a, **k: None)
    dzonegit.do_commit_checks("HEAD")  # should not raise


def test_pre_commit_and_get_action(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_head", lambda empty=False: "HEAD")
    monkeypatch.setattr(dzonegit, "get_config", lambda name, t=None: False if name in ("dzonegit.noserialupdate", "dzonegit.nomissingdotcheck") else None)
    monkeypatch.setattr(dzonegit, "do_commit_checks", lambda *a, **k: None)
    # pre_commit runs without error
    dzonegit.pre_commit()

    # test get_action returns expected functions
    assert dzonegit.get_action(["pre-commit"]) == dzonegit.pre_commit
    assert dzonegit.get_action(["update"]) == dzonegit.update
    assert dzonegit.get_action(["pre-receive"]) == dzonegit.pre_receive
    assert dzonegit.get_action(["post-receive"]) == dzonegit.post_receive
    assert dzonegit.get_action(["smudge"]) == dzonegit.smudge_serial

    # unknown returns None
    assert dzonegit.get_action(["unknown"]) is None


def test_update_branch_not_master(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_head", lambda empty=False: "HEAD")
    monkeypatch.setattr(dzonegit, "do_commit_checks", lambda *a, **k: None)
    # Provide argv with wrong branch
    argv = ["update", "refs/heads/other", "oldrev", "newrev"]
    with pytest.raises(SystemExit):
        dzonegit.update(argv)


def test_update_too_few_args(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_head", lambda empty=False: "HEAD")
    argv = ["update", "refs/heads/master"]
    with pytest.raises(SystemExit):
        dzonegit.update(argv)


def test_update_empty_commit(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_head", lambda empty=False: "HEAD" if empty else "HEAD")
    monkeypatch.setattr(dzonegit, "do_commit_checks", lambda *a, **k: None)
    argv = ["update", "refs/heads/master", "0000000000000000000000000000000000000000", "newrev"]
    # should not raise
    dzonegit.update(argv)


def test_pre_receive_branch_not_master(monkeypatch):
    # stdin is not a tty and inputs branch != master
    data = "oldrev newrev refs/heads/feature\n"
    fake_stdin = io.StringIO(data)
    with pytest.raises(SystemExit):
        dzonegit.pre_receive(fake_stdin)


def test_pre_receive_empty_commit(monkeypatch):
    # stdin not tty, branch master, with zero commit
    data = "0000000000000000000000000000000000000000 oldrev refs/heads/master\n"
    fake_stdin = io.StringIO(data)
    monkeypatch.setattr(dzonegit, "get_head", lambda empty=False: "HEAD")
    monkeypatch.setattr(dzonegit, "do_commit_checks", lambda *a, **k: None)
    dzonegit.pre_receive(fake_stdin)


def test_post_receive_no_checkoutpath(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda name, t=None: None)
    with pytest.raises(SystemExit):
        dzonegit.post_receive(io.StringIO(""))


def test_post_receive_tty_stdin(monkeypatch,tmp_path):
    monkeypatch.setattr(dzonegit, "get_config", lambda name, t=None: str(tmp_path) if name == "dzonegit.checkoutpath" else None)
    # StdIn is TTY -> should exit
    class FakeStdin(io.StringIO):
        def isatty(self):
            return True
    with pytest.raises(SystemExit):
        dzonegit.post_receive(FakeStdin(""))


def test_smudge_serial_writes_replaced(monkeypatch):
    input_bytes = b"line $UNIXTIME line"
    output = io.BytesIO()
    input_io = io.BytesIO(input_bytes)
    fixed_time = 12345
    dzonegit.smudge_serial(bstdin=input_io, bstdout=output, unixtime=fixed_time)
    output.seek(0)
    out_bytes = output.read()
    assert str(fixed_time).encode() in out_bytes
    assert b"$UNIXTIME" not in out_bytes


def test_main_calls_action(monkeypatch):
    called = {}

    def fake_action():
        called["called"] = True
    monkeypatch.setattr(dzonegit, "get_action", lambda argv=None: fake_action)
    monkeypatch.setattr(dzonegit, "sys", types.SimpleNamespace(argv=["prog"]))
    # Should call fake_action without error
    dzonegit.main()
    assert called.get("called")


def test_main_no_action(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_action", lambda argv=None: None)
    monkeypatch.setattr(dzonegit, "sys", types.SimpleNamespace(argv=["prog", "arg1"]))
    with pytest.raises(SystemExit):
        dzonegit.main()
