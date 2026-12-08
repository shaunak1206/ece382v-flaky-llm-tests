import io
import json
import datetime
from pathlib import Path
from types import SimpleNamespace
import subprocess

import pytest

import dzonegit


class DummyCompletedProcess:
    def __init__(self, returncode=0, stdout=b"", stderr=b""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_hookexception_str_with_fname_and_stderr():
    exc = dzonegit.HookException("oops", fname="zone.example", stderr="details")
    s = str(exc)
    assert "zone.example: oops" in s
    assert "details" in s
    assert s.endswith("\n\n")


def test_unixtime_directive_replaces_case_insensitively():
    data = b"one $UNIXTIME two $unixtime three $UnIxTiMeX"
    out = dzonegit.unixtime_directive(data, unixtime=12345)
    assert out == b"one 12345 two 12345 three 12345X"


def test_is_serial_increased_rfc1982_wraparound():
    assert dzonegit.is_serial_increased("1", "2") is True
    assert dzonegit.is_serial_increased("4294967295", "0") is True
    assert dzonegit.is_serial_increased("2", "1") is False


def test_get_increased_serial_detects_unix_timestamp(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 2000000000)
    monkeypatch.setattr(dzonegit.datetime, "date", SimpleNamespace(
        today=lambda: datetime.date(2020, 1, 1)
    ))
    assert dzonegit.get_increased_serial("1500000000") == "2000000000"


def test_get_increased_serial_detects_yyyymmddnn(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 100)
    monkeypatch.setattr(dzonegit.datetime, "date", SimpleNamespace(
        today=lambda: datetime.date(2024, 4, 5)
    ))
    assert dzonegit.get_increased_serial("2000010100") == "2024040500"


def test_get_increased_serial_falls_back_to_increment(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 100)
    monkeypatch.setattr(dzonegit.datetime, "date", SimpleNamespace(
        today=lambda: datetime.date(2024, 4, 5)
    ))
    assert dzonegit.get_increased_serial("42") == "43"


def test_get_zone_wildcards_generates_expected_sequence():
    assert list(dzonegit.get_zone_wildcards("a.b.c")) == [
        "a.b.c",
        "*.b.c",
        "*.*.c",
        "*.*.*",
    ]


def test_load_set_file_ignores_comments_and_blank_lines(tmp_path):
    p = tmp_path / "set.txt"
    p.write_text("# comment\n\n a \n#x\nbb\n \n")
    assert dzonegit.load_set_file(p) == {"a", "bb"}


def test_get_zone_origin_parses_origin_before_soa():
    zonedata = b"""$ORIGIN Example.COM.\n; comment\n@ IN SOA ns1 hostmaster. 1 2 3 4 5\n"""
    assert dzonegit.get_zone_origin(zonedata) == "example.com"


def test_get_zone_name_uses_origin_when_present(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: False)
    name = dzonegit.get_zone_name("my-zone.zone", b"$ORIGIN Example.COM.\n@ SOA ns1 hostmaster. 1 2 3 4 5\n")
    assert name == "example.com"


def test_get_zone_name_raises_on_mismatch_without_allowfancynames(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: False)
    with pytest.raises(dzonegit.HookException) as excinfo:
        dzonegit.get_zone_name("my-zone.zone", b"$ORIGIN other.example.\n@ SOA ns1 hostmaster. 1 2 3 4 5\n")
    assert "differs from zone file" in str(excinfo.value)
    assert excinfo.value.fname == "my-zone.zone"


def test_replace_serial_updates_only_first_soa_serial(tmp_path):
    p = tmp_path / "zone.zone"
    p.write_text(
        "@ IN SOA ns.example. hostmaster.example. 2024010101 3600 600 604800 86400\n"
        "@ IN NS ns.example.\n"
    )
    assert dzonegit.replace_serial(p, "2024010101", "2024010201") is True
    txt = p.read_text()
    assert "2024010201" in txt
    assert "2024010101" not in txt

    p2 = tmp_path / "bad.zone"
    p2.write_text("@ IN NS ns.example.\n")
    assert dzonegit.replace_serial(p2, "1", "2") is False


def test_template_config_renders_and_applies_zonevars(tmp_path, monkeypatch):
    z1 = tmp_path / "example.com.zone"
    z1.write_text("$ORIGIN example.com.\n@ IN SOA ns hostmaster 1 2 3 4 5\n")
    z2 = tmp_path / "sub.example.com.zone"
    z2.write_text("$ORIGIN sub.example.com.\n@ IN SOA ns hostmaster 1 2 3 4 5\n")

    tpl = {
        "header": "H $datetime",
        "footer": "F",
        "item": "zone=$zonename file=$zonefile rel=$zonerelfile var=$zonevar",
        "defaultvar": "DEFAULT",
        "zonevars": {
            "*.example.com": "WILDCARD",
            "example.com": "EXACT",
        },
    }

    out = dzonegit.template_config(str(tmp_path), json.dumps(tpl))
    assert "H " in out
    assert "F" in out
    assert "zone=example.com" in out
    assert "var=EXACT" in out
    assert "zone=sub.example.com" in out
    assert "var=WILDCARD" in out


def test_get_config_bool_and_int_and_string(monkeypatch):
    def fake_run(cmd, stdout=None, **kwargs):
        if "--bool" in cmd:
            return DummyCompletedProcess(0, b"true\n")
        if "--int" in cmd:
            return DummyCompletedProcess(0, b"123\n")
        return DummyCompletedProcess(0, b"hello\n")

    monkeypatch.setattr(dzonegit.subprocess, "run", fake_run)

    assert dzonegit.get_config("x", bool) is True
    assert dzonegit.get_config("y", int) == 123
    assert dzonegit.get_config("z") == "hello"


def test_get_config_invalid_type_raises():
    with pytest.raises(ValueError):
        dzonegit.get_config("x", float)


def test_compile_zone_success_and_missing_dot_check(monkeypatch):
    def fake_run(cmd, input=None, stdout=None, stderr=None):
        assert cmd[0] == "/usr/bin/env"
        return DummyCompletedProcess(
            0,
            stdout=b"compiled zone bytes\n",
            stderr=b"zone example.com/IN: loaded serial 2024010101\n",
        )

    monkeypatch.setattr(dzonegit.subprocess, "run", fake_run)
    monkeypatch.setattr(dzonegit, "check_missing_trailing_dot", lambda zonename, data: None)

    res = dzonegit.compile_zone("example.com", b"$ORIGIN example.com.\n@ SOA ns hostmaster 1 2 3 4 5\n", unixtime=1, missing_dot=True)
    assert res.success is True
    assert res.serial == "2024010101"
    assert len(res.zonehash) == 64
    assert "loaded serial" in res.stderr


def test_compile_zone_failure_returns_false(monkeypatch):
    def fake_run(cmd, input=None, stdout=None, stderr=None):
        return DummyCompletedProcess(1, stdout=b"", stderr=b"compile failed")

    monkeypatch.setattr(dzonegit.subprocess, "run", fake_run)
    res = dzonegit.compile_zone("example.com", b"bad", unixtime=1)
    assert res.success is False
    assert res.serial is None
    assert res.zonehash is None
    assert "compile failed" in res.stderr


def test_check_missing_trailing_dot_raises_for_ptr_record():
    compiled = b"www IN PTR target.example.com\n"
    with pytest.raises(dzonegit.HookException) as excinfo:
        dzonegit.check_missing_trailing_dot("example.com", compiled)
    assert "Possibly missing trailing dot" in str(excinfo.value)
    assert excinfo.value.fname == "example.com"


def test_do_commit_checks_prints_and_exits_on_hookexception(monkeypatch, capsys):
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: False)
    monkeypatch.setattr(dzonegit, "check_whitespace_errors", lambda against, revision=None: None)

    def boom(*args, **kwargs):
        raise dzonegit.HookException("bad things", fname="x.zone", stderr="diag")

    monkeypatch.setattr(dzonegit, "check_updated_zones", boom)

    with pytest.raises(SystemExit) as excinfo:
        dzonegit.do_commit_checks("old", "new")
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert "x.zone: bad things" in captured.out
    assert "diag" in captured.out


def test_get_action_recognizes_hook_names():
    assert dzonegit.get_action(["/path/pre-commit"]) == dzonegit.pre_commit
    assert dzonegit.get_action(["/path/update"]) == dzonegit.update
    assert dzonegit.get_action(["/path/pre-receive"]) == dzonegit.pre_receive
    assert dzonegit.get_action(["/path/post-receive"]) == dzonegit.post_receive
    assert dzonegit.get_action(["/path/smudge"]) == dzonegit.smudge_serial
    assert dzonegit.get_action(["/path/other"]) is None
