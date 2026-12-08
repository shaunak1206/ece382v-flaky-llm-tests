import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import dzonegit


def test_hookexception_str_with_fname_and_stderr():
    err = dzonegit.HookException("problem", fname="zone.zone", stderr="detail")
    assert str(err) == "zone.zone: problem\n\n\ndetail\n\n"


def test_hookexception_str_without_optional_fields():
    err = dzonegit.HookException("problem")
    assert str(err) == "problem\n"


def test_unixtime_directive_replaces_case_insensitively():
    data = b"foo $UNIXTIME bar $unixtime baz $UnixTime"
    out = dzonegit.unixtime_directive(data, unixtime=12345)
    assert out == b"foo 12345 bar 12345 baz 12345"


def test_is_serial_increased_rfc1982_normal():
    assert dzonegit.is_serial_increased("10", "11") is True
    assert dzonegit.is_serial_increased("10", "10") is False
    assert dzonegit.is_serial_increased("11", "10") is False


def test_get_increased_serial_recognizes_unix_timestamp(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 2000)
    assert dzonegit.get_increased_serial("1500") == "2000"


def test_get_increased_serial_recognizes_yyyymmddnn(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 100)
    monkeypatch.setattr(dzonegit.datetime.date, "today", classmethod(lambda cls: dzonegit.datetime.date(2024, 1, 2)))
    assert dzonegit.get_increased_serial("2024010101") == "2024010200"


def test_get_increased_serial_falls_back_to_increment(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 9999999999)
    assert dzonegit.get_increased_serial("7") == "8"


def test_get_zone_origin_returns_lowercased_origin_before_soa():
    data = b"""
$ORIGIN Example.COM.
@ IN SOA ns.example.com. hostmaster.example.com. 1 2 3 4 5
"""
    assert dzonegit.get_zone_origin(data) == "example.com"


def test_get_zone_origin_stops_at_soa_and_ignores_late_origin():
    data = b"""
@ IN SOA ns.example.com. hostmaster.example.com. 1 2 3 4 5
$ORIGIN late.example.
"""
    assert dzonegit.get_zone_origin(data) is None


def test_get_zone_name_uses_stem_when_no_origin():
    assert dzonegit.get_zone_name("Example.Zone", b"@ IN SOA ns. host. 1 2 3 4 5\n") == "example"


def test_get_zone_name_allows_fancy_names_when_config_enabled(monkeypatch):
    data = b"$ORIGIN example-com.\n@ IN SOA ns. host. 1 2 3 4 5\n"
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: True)
    assert dzonegit.get_zone_name("example.com.zone", data) == "example-com"


def test_get_zone_name_raises_when_filename_and_origin_differ(monkeypatch):
    data = b"$ORIGIN other.example.\n@ IN SOA ns. host. 1 2 3 4 5\n"
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: False)
    with pytest.raises(dzonegit.HookException) as excinfo:
        dzonegit.get_zone_name("example.zone", data)
    assert "differs from zone file" in str(excinfo.value)
    assert excinfo.value.fname == "example.zone"


def test_get_zone_wildcards_sequence():
    assert list(dzonegit.get_zone_wildcards("a.b.c")) == [
        "a.b.c",
        "*.b.c",
        "*.*.c",
        "*.*.*",
    ]


def test_replace_serial_updates_first_soa_serial(tmp_path):
    path = tmp_path / "zone.zone"
    path.write_text("@ IN SOA ns.example. hostmaster.example. 2024010100 1 2 3 4\n")
    assert dzonegit.replace_serial(path, "2024010100", "2024010200") is True
    assert "2024010200" in path.read_text()
    assert "2024010100" not in path.read_text()


def test_replace_serial_returns_false_when_serial_not_found(tmp_path):
    path = tmp_path / "zone.zone"
    path.write_text("@ IN SOA ns.example. hostmaster.example. 1 2 3 4 5\n")
    assert dzonegit.replace_serial(path, "2024010100", "2024010200") is False
    assert path.read_text().startswith("@ IN SOA")


def test_load_set_file_ignores_comments_and_short_lines(tmp_path):
    p = tmp_path / "list.txt"
    p.write_text("# comment\n\n a \nxy\n# another\nvalue\n")
    assert dzonegit.load_set_file(p) == {"a", "xy", "value"}


def test_get_config_parses_bool_and_int_and_string(monkeypatch):
    def fake_run(cmd, stdout=None, **kwargs):
        if "--bool" in cmd:
            return SimpleNamespace(returncode=0, stdout=b"true\n")
        if "--int" in cmd:
            return SimpleNamespace(returncode=0, stdout=b"42\n")
        return SimpleNamespace(returncode=0, stdout=b"hello\n")

    monkeypatch.setattr(dzonegit.subprocess, "run", fake_run)
    assert dzonegit.get_config("x", bool) is True
    assert dzonegit.get_config("y", int) == 42
    assert dzonegit.get_config("z") == "hello"


def test_get_config_returns_none_on_missing(monkeypatch):
    monkeypatch.setattr(
        dzonegit.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=1, stdout=b""),
    )
    assert dzonegit.get_config("missing") is None


def test_get_altered_files_returns_paths(monkeypatch):
    def fake_run(cmd, stdout=None, stderr=None, check=None):
        assert "--name-only" in cmd
        return SimpleNamespace(returncode=0, stdout=b"one.zone\0two.txt\0")

    monkeypatch.setattr(dzonegit.subprocess, "run", fake_run)
    result = list(dzonegit.get_altered_files("HEAD", diff_filter="AM", revision="abc"))
    assert result == [Path("one.zone"), Path("two.txt")]


def test_template_config_applies_whitelist_blacklist_and_zonevars(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "example.com.zone").write_text(
        "$ORIGIN example.com.\n@ IN SOA ns. host. 1 2 3 4 5\n"
    )
    (checkout / "blocked.example.zone").write_text(
        "$ORIGIN blocked.example.\n@ IN SOA ns. host. 1 2 3 4 5\n"
    )
    (checkout / "other.zone").write_text(
        "$ORIGIN other.zone.\n@ IN SOA ns. host. 1 2 3 4 5\n"
    )

    template = json.dumps(
        {
            "header": "HEADER $datetime\n",
            "footer": "FOOTER\n",
            "item": "zone=$zonename file=$zonefile var=$zonevar\n",
            "defaultvar": "DEFAULT",
            "zonevars": {
                "example.com": "EXAMPLE",
                "*": "STAR",
            },
        }
    )

    monkeypatch.setattr(dzonegit, "get_zone_name", lambda path, zonedata: Path(path).stem.lower())
    out = dzonegit.template_config(
        checkout,
        template,
        blacklist={"blocked.example"},
        whitelist={"example.com", "other.zone"},
    )
    assert "HEADER " in out
    assert "FOOTER" in out
    assert "zone=example.com.zone" in out
    assert "var=EXAMPLE" in out
    assert "blocked.example" not in out
    assert "other.zone" in out
    assert "var=STAR" in out
