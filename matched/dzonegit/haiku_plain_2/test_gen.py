import io
import os
import sys
import hashlib
import subprocess
from pathlib import Path

import pytest

# Make the project root importable regardless of where pytest is invoked from.
_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE, _HERE.parent, Path(os.getcwd())):
    if (_candidate / "dzonegit.py").exists() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import dzonegit  # noqa: E402


def _completed(args=None, returncode=0, stdout=b"", stderr=b""):
    return subprocess.CompletedProcess(args, returncode, stdout, stderr)


def test_hook_exception_str_with_fname_and_stderr():
    exc = dzonegit.HookException("Bad thing", fname="example.com.zone", stderr="details")
    text = str(exc)
    assert text.startswith("example.com.zone: ")
    assert "Bad thing" in text
    assert "details" in text


def test_hook_exception_str_message_only():
    exc = dzonegit.HookException("Just a message")
    assert str(exc) == "Just a message\n"


def test_is_serial_increased_basic():
    assert dzonegit.is_serial_increased("1", "2") is True


def test_is_serial_increased_wraparound():
    assert dzonegit.is_serial_increased(str(2**32 - 1), "0") is True


def test_is_serial_increased_same_or_decreased():
    assert dzonegit.is_serial_increased("10", "10") is False
    assert dzonegit.is_serial_increased("10", "9") is False


def test_get_increased_serial_plain_increment(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 1600000000.0)
    assert dzonegit.get_increased_serial("5") == "6"


def test_get_increased_serial_unixtime_serial(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 1600000000.0)
    assert dzonegit.get_increased_serial("1500000000") == "1600000000"


def test_get_increased_serial_date_based_serial(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 1600000000.0)
    import datetime
    expected = datetime.date.today().strftime("%Y%m%d00")
    assert dzonegit.get_increased_serial("2000010101") == expected


def test_unixtime_directive_replaces_case_insensitive():
    data = b"serial $UNIXTIME and $unixtime\n"
    assert dzonegit.unixtime_directive(data, 42) == b"serial 42 and 42\n"


def test_unixtime_directive_no_match_unchanged():
    data = b"nothing to see here\n"
    assert dzonegit.unixtime_directive(data, 42) == data


def test_get_zone_origin_parses_origin():
    data = b"$ORIGIN Example.COM.\n@ IN SOA ns. host. 1 2 3 4 5\n"
    assert dzonegit.get_zone_origin(data) == "example.com"


def test_get_zone_origin_none_when_soa_comes_first():
    data = b"@ IN SOA ns. host. 1 2 3 4 5\n$ORIGIN example.com.\n"
    assert dzonegit.get_zone_origin(data) is None


def test_get_zone_name_falls_back_to_stem():
    assert dzonegit.get_zone_name(Path("dir/foo.zone"), b"no origin here") == "foo"


def test_get_zone_name_mismatch_raises(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: False)
    data = b"$ORIGIN example.com.\n@ IN SOA ns. host. 1 2 3 4 5\n"
    with pytest.raises(dzonegit.HookException):
        dzonegit.get_zone_name(Path("wrong.zone"), data)


def test_get_zone_name_ignores_punctuation_differences(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: False)
    data = b"$ORIGIN example.com.\n@ IN SOA ns. host. 1 2 3 4 5\n"
    assert dzonegit.get_zone_name(Path("example_com.zone"), data) == "example.com"


def test_get_zone_name_allow_fancy_names(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: True)
    data = b"$ORIGIN example.com.\n@ IN SOA ns. host. 1 2 3 4 5\n"
    assert dzonegit.get_zone_name(Path("wrong.zone"), data) == "example.com"


def test_get_zone_wildcards_sequence():
    assert list(dzonegit.get_zone_wildcards("a.b.com")) == [
        "a.b.com", "*.b.com", "*.com", "*",
    ]


def test_load_set_file_skips_comments_and_blanks(tmp_path):
    f = tmp_path / "list.txt"
    f.write_text("# comment\nexample.com\n\n  other.org  \n")
    assert dzonegit.load_set_file(str(f)) == {"example.com", "other.org"}


def test_load_set_file_none_returns_empty_set():
    assert dzonegit.load_set_file(None) == set()


def test_get_file_contents_uses_revision(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return _completed(cmd, 0, stdout=b"zone data")

    monkeypatch.setattr(dzonegit.subprocess, "run", fake_run)
    assert dzonegit.get_file_contents(Path("x.zone"), "abc123") == b"zone data"
    assert calls[0] == ["git", "show", "abc123:x.zone"]


def test_get_altered_files_cached_and_parsed(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return _completed(cmd, 0, stdout=b"a.zone\0dir/b.zone\0")

    monkeypatch.setattr(dzonegit.subprocess, "run", fake_run)
    result = list(dzonegit.get_altered_files("HEAD", "AMCR"))
    assert result == [Path("a.zone"), Path("dir/b.zone")]
    assert "--cached" in calls[0]
    assert "--diff-filter=AMCR" in calls[0]


def test_get_altered_files_empty_output(monkeypatch):
    monkeypatch.setattr(
        dzonegit.subprocess, "run",
        lambda cmd, **kw: _completed(cmd, 0, stdout=b""),
    )
    assert dzonegit.get_altered_files("HEAD") == []


def test_compile_zone_success_applies_unixtime(monkeypatch):
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["input"] = kwargs["input"]
        return _completed(
            cmd, 0,
            stdout=b"compiled output",
            stderr=b"zone example.com/IN: loaded serial 2019\nOK\n",
        )

    monkeypatch.setattr(dzonegit.subprocess, "run", fake_run)
    res = dzonegit.compile_zone("example.com", b"serial $UNIXTIME", unixtime=2020)
    assert res.success is True
    assert res.serial == "2019"
    assert res.zonehash == hashlib.sha256(b"compiled output").hexdigest()
    assert seen["input"] == b"serial 2020"


def test_compile_zone_failure(monkeypatch):
    monkeypatch.setattr(
        dzonegit.subprocess, "run",
        lambda cmd, **kw: _completed(cmd, 1, stderr=b"syntax error"),
    )
    res = dzonegit.compile_zone("example.com", b"garbage")
    assert res.success is False
    assert res.serial is None
    assert res.zonehash is None
    assert "syntax error" in res.stderr


def test_check_whitespace_errors_raises_with_output(monkeypatch):
    monkeypatch.setattr(
        dzonegit.subprocess, "run",
        lambda cmd, **kw: _completed(cmd, 2, stdout=b"file.zone:3: trailing whitespace.\n"),
    )
    with pytest.raises(dzonegit.HookException) as info:
        dzonegit.check_whitespace_errors("HEAD")
    assert info.value.message == "Whitespace errors"
    assert "trailing whitespace" in info.value.stderr


def test_do_commit_checks_exits_on_hook_exception(monkeypatch, capsys):
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: False)

    def boom(against, revision=None):
        raise dzonegit.HookException("Whitespace errors", stderr="bad")

    monkeypatch.setattr(dzonegit, "check_whitespace_errors", boom)
    monkeypatch.setattr(dzonegit, "check_updated_zones", lambda *a, **k: None)
    with pytest.raises(SystemExit) as info:
        dzonegit.do_commit_checks("HEAD")
    assert info.value.code == 1
    assert "Whitespace errors" in capsys.readouterr().out


def test_get_action_dispatch():
    assert dzonegit.get_action(["/hooks/pre-commit"]) is dzonegit.pre_commit
    assert dzonegit.get_action(["/hooks/post-receive"]) is dzonegit.post_receive
    assert dzonegit.get_action(["/hooks/smudge"]) is dzonegit.smudge_serial
    assert dzonegit.get_action(["/hooks/unknown"]) is None


def test_smudge_serial_replaces_directive():
    stdin = io.BytesIO(b"serial $UNIXTIME\n")
    stdout = io.BytesIO()
    dzonegit.smudge_serial(bstdin=stdin, bstdout=stdout, unixtime=42)
    assert stdout.getvalue() == b"serial 42\n"


def test_update_refuses_command_line(monkeypatch):
    monkeypatch.delenv("GIT_DIR", raising=False)
    with pytest.raises(SystemExit):
        dzonegit.update(["update", "refs/heads/master", "a", "b"])


def test_template_config_renders_zones(tmp_path):
    (tmp_path / "example.com.zone").write_text("x")
    (tmp_path / "b.org.zone").write_text("x")
    template = (
        '{"item": "$zonename=$zonevar", "defaultvar": "dv",'
        ' "zonevars": {"example.com": "special"}}'
    )
    out = dzonegit.template_config(tmp_path, template)
    assert out == "b.org=dv\nexample.com=special"


def test_template_config_blacklist(tmp_path, capsys):
    (tmp_path / "example.com.zone").write_text("x")
    (tmp_path / "b.org.zone").write_text("x")
    template = '{"item": "$zonename", "defaultvar": ""}'
    out = dzonegit.template_config(tmp_path, template, blacklist={"b.org"})
    assert out == "example.com"
    assert "Ignoring zone b.org" in capsys.readouterr().out


def test_template_config_whitelist(tmp_path, capsys):
    (tmp_path / "example.com.zone").write_text("x")
    (tmp_path / "b.org.zone").write_text("x")
    template = '{"item": "$zonename", "defaultvar": ""}'
    out = dzonegit.template_config(tmp_path, template, whitelist={"example.com"})
    assert out == "example.com"
    assert "not whitelisted" in capsys.readouterr().out
