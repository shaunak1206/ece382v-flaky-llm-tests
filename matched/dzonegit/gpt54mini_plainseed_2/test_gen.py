import io
import json
import types
from pathlib import Path
from unittest.mock import Mock

import pytest

import dzonegit


class DummyRunResult:
    def __init__(self, returncode=0, stdout=b"", stderr=b""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_hookexception_str_with_fname_and_stderr():
    exc = dzonegit.HookException("bad things", fname="zone.zone", stderr="details")
    assert str(exc) == "zone.zone: bad things\n\ndetails\n\n"


def test_hookexception_str_without_optional_fields():
    exc = dzonegit.HookException("bad things")
    assert str(exc) == "bad things\n"


def test_unixtime_directive_replaces_case_insensitive_token():
    data = b"before $UNIXTIME after $unixtime and $UniXtImE\n"
    out = dzonegit.unixtime_directive(data, unixtime=12345)
    assert out == b"before 12345 after 12345 and 12345\n"


def test_is_serial_increased_rfc1982_basic():
    assert dzonegit.is_serial_increased(1, 2) is True
    assert dzonegit.is_serial_increased(2, 1) is False


def test_is_serial_increased_wraparound():
    old = 4294967294
    new = 1
    assert dzonegit.is_serial_increased(old, new) is True


def test_get_increased_serial_recognizes_unix_timestamp(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 1700000000)
    assert dzonegit.get_increased_serial(1500000000) == "1700000000"


def test_get_increased_serial_recognizes_yyyymmddnn(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 1700000000)

    class FakeDate:
        @staticmethod
        def today():
            return types.SimpleNamespace(strftime=lambda fmt: "2024123100")

    monkeypatch.setattr(dzonegit.datetime, "date", FakeDate)
    assert dzonegit.get_increased_serial(2100010100) == "2024123100"


def test_get_increased_serial_falls_back_to_increment(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 1700000000)
    assert dzonegit.get_increased_serial(42) == "43"


def test_get_zone_origin_parses_before_soa():
    zonedata = (
        b"$ORIGIN example.com.\n"
        b"@ 3600 IN SOA ns.example.com. hostmaster.example.com. 1 2 3 4 5\n"
    )
    assert dzonegit.get_zone_origin(zonedata) == "example.com"


def test_get_zone_name_uses_origin_when_filename_matches(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: None)
    assert dzonegit.get_zone_name("example.com.zone", b"$ORIGIN example.com.\n") == "example.com"


def test_get_zone_name_raises_on_mismatch_without_allowfancynames(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: False)
    with pytest.raises(dzonegit.HookException) as excinfo:
        dzonegit.get_zone_name("other.zone", b"$ORIGIN example.com.\n")
    assert "differs from zone file" in str(excinfo.value)
    assert excinfo.value.fname == "other.zone"


def test_get_zone_wildcards_sequence():
    assert list(dzonegit.get_zone_wildcards("a.b.c")) == [
        "a.b.c",
        "*.b.c",
        "*.*.c",
        "*.*.*",
    ]


def test_replace_serial_updates_first_soa_only(tmp_path):
    p = tmp_path / "zone.zone"
    p.write_text(
        "@ IN SOA ns.example.com. hostmaster.example.com. 2024010101 1 2 3 4\n"
        "other  IN SOA ns.example.com. hostmaster.example.com. 2024010101 1 2 3 4\n"
    )
    assert dzonegit.replace_serial(p, "2024010101", "2024010201") is True
    text = p.read_text()
    assert "2024010201" in text
    assert text.count("2024010201") == 1


def test_replace_serial_returns_false_when_not_found(tmp_path):
    p = tmp_path / "zone.zone"
    p.write_text("@ IN SOA ns.example.com. hostmaster.example.com. 1 2 3 4 5\n")
    assert dzonegit.replace_serial(p, "999", "1000") is False
    assert p.read_text().startswith("@ IN SOA")


def test_load_set_file_ignores_comments_and_short_lines(tmp_path):
    p = tmp_path / "set.txt"
    p.write_text("# comment\n\n a \nxx\n  #still comment\nvalue\n")
    assert dzonegit.load_set_file(p) == {"a", "xx", "value"}


def test_get_config_bool_int_and_string(monkeypatch):
    def fake_run(cmd, stdout=None, stderr=None, check=None):
        if "--bool" in cmd:
            return DummyRunResult(0, b"true\n")
        if "--int" in cmd:
            return DummyRunResult(0, b"42\n")
        return DummyRunResult(0, b"hello\n")

    monkeypatch.setattr(dzonegit.subprocess, "run", fake_run)
    assert dzonegit.get_config("x", bool) is True
    assert dzonegit.get_config("y", int) == 42
    assert dzonegit.get_config("z") == "hello"


def test_get_altered_files_returns_paths(monkeypatch):
    def fake_run(cmd, stdout=None, stderr=None, check=None):
        return DummyRunResult(0, b"one.zone\0dir/two.txt\0")

    monkeypatch.setattr(dzonegit.subprocess, "run", fake_run)
    result = list(dzonegit.get_altered_files("HEAD", "AM"))
    assert result == [Path("one.zone"), Path("dir/two.txt")]


def test_get_altered_files_empty_output_returns_list(monkeypatch):
    def fake_run(cmd, stdout=None, stderr=None, check=None):
        return DummyRunResult(0, b"")

    monkeypatch.setattr(dzonegit.subprocess, "run", fake_run)
    result = dzonegit.get_altered_files("HEAD", "AM")
    assert result == []


def test_do_commit_checks_prints_and_exits_on_hookexception(monkeypatch, capsys):
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: False)
    monkeypatch.setattr(dzonegit, "check_whitespace_errors", lambda *a, **kw: None)

    def boom(*args, **kwargs):
        raise dzonegit.HookException("boom", fname="x.zone", stderr="details")

    monkeypatch.setattr(dzonegit, "check_updated_zones", boom)
    with pytest.raises(SystemExit) as excinfo:
        dzonegit.do_commit_checks("HEAD")
    assert excinfo.value.code == 1
    out = capsys.readouterr().out
    assert "x.zone: boom" in out
    assert "details" in out


def test_get_action_maps_script_name_to_functions():
    assert dzonegit.get_action(["pre-commit"]) == dzonegit.pre_commit
    assert dzonegit.get_action(["update"]) == dzonegit.update
    assert dzonegit.get_action(["pre-receive"]) == dzonegit.pre_receive
    assert dzonegit.get_action(["post-receive"]) == dzonegit.post_receive
    assert dzonegit.get_action(["smudge"]) == dzonegit.smudge_serial
