import io
import json
import types
from pathlib import Path

import pytest

import dzonegit


def test_hookexception_str_with_fname_and_stderr():
    exc = dzonegit.HookException("oops", fname="zone.example", stderr="bad stuff")
    assert str(exc) == "zone.example: oops\n\nbad stuff\n\n"


def test_hookexception_str_without_optional_fields():
    exc = dzonegit.HookException("oops")
    assert str(exc) == "oops\n"


def test_is_serial_increased_rfc1982_true_and_false():
    assert dzonegit.is_serial_increased("1", "2") is True
    assert dzonegit.is_serial_increased("2", "1") is False
    assert dzonegit.is_serial_increased(str(2**32 - 1), "0") is True


def test_get_increased_serial_unix_timestamp_branch(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 2000)
    assert dzonegit.get_increased_serial("1500") == "2000"


def test_get_increased_serial_yyyymmdd_branch(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 0)
    monkeypatch.setattr(dzonegit.datetime.date, "today", lambda: dzonegit.datetime.date(2024, 1, 2))
    assert dzonegit.get_increased_serial("2000010100") == "2024010200"


def test_get_increased_serial_fallback_branch(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 1234567890)
    assert dzonegit.get_increased_serial("42") == "43"


def test_unixtime_directive_replaces_case_insensitively():
    data = b"foo $UNIXTIME bar $unixtime baz $UnixTime1"
    out = dzonegit.unixtime_directive(data, 12345)
    assert out == b"foo 12345 bar 12345 baz $UnixTime1"


def test_get_zone_origin_parses_origin_before_soa():
    zonedata = b"""
$ORIGIN Example.COM.
@ IN SOA ns.example.com. hostmaster.example.com. 1 2 3 4 5
"""
    assert dzonegit.get_zone_origin(zonedata) == "example.com"


def test_get_zone_origin_stops_at_soa_without_origin():
    zonedata = b"""
@ IN SOA ns.example.com. hostmaster.example.com. 1 2 3 4 5
$ORIGIN ignored.example.
"""
    assert dzonegit.get_zone_origin(zonedata) is None


def test_get_zone_name_uses_origin_and_accepts_fancy_names(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: True)
    zonedata = b"$ORIGIN Ex-Ample.COM.\n@ IN SOA ns.example.com. hostmaster.example.com. 1 2 3 4 5\n"
    assert dzonegit.get_zone_name("other-file.zone", zonedata) == "example.com"


def test_get_zone_name_raises_when_origin_differs_and_not_allowed(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: False)
    zonedata = b"$ORIGIN example.com.\n@ IN SOA ns.example.com. hostmaster.example.com. 1 2 3 4 5\n"
    with pytest.raises(dzonegit.HookException) as excinfo:
        dzonegit.get_zone_name("different.zone", zonedata)
    assert "Zone origin example.com differs from zone file." in str(excinfo.value)


def test_get_zone_wildcards_generates_sequence():
    assert list(dzonegit.get_zone_wildcards("a.b.c")) == [
        "a.b.c",
        "*.b.c",
        "*.*.c",
        "*.*.*",
    ]


def test_replace_serial_updates_once(tmp_path):
    p = tmp_path / "zone.zone"
    p.write_text(
        "@ IN SOA ns.example. hostmaster.example. 2024010101 1 2 3 4\n"
    )
    assert dzonegit.replace_serial(p, "2024010101", "2024010102") is True
    assert "2024010102" in p.read_text()
    assert "2024010101" not in p.read_text()


def test_replace_serial_returns_false_when_serial_not_found(tmp_path):
    p = tmp_path / "zone.zone"
    p.write_text("@ IN SOA ns.example. hostmaster.example. 1 2 3 4 5\n")
    assert dzonegit.replace_serial(p, "2024010101", "2024010102") is False


def test_load_set_file_ignores_comments_and_short_lines(tmp_path):
    p = tmp_path / "list.txt"
    p.write_text("# comment\n\n a \nxy\n# another\nzone.example\n")
    assert dzonegit.load_set_file(p) == {"a", "xy", "zone.example"}


def test_get_config_parses_string_bool_and_int(monkeypatch):
    calls = []

    def fake_run(cmd, stdout=None):
        calls.append(cmd)
        if "--bool" in cmd:
            return types.SimpleNamespace(returncode=0, stdout=b"true\n")
        if "--int" in cmd:
            return types.SimpleNamespace(returncode=0, stdout=b"42\n")
        return types.SimpleNamespace(returncode=0, stdout=b"value\n")

    monkeypatch.setattr(dzonegit.subprocess, "run", fake_run)
    assert dzonegit.get_config("x") == "value"
    assert dzonegit.get_config("x", bool) is True
    assert dzonegit.get_config("x", int) == 42
    assert any("--bool" in c for c in calls)
    assert any("--int" in c for c in calls)


def test_get_config_invalid_type_raises():
    with pytest.raises(ValueError):
        dzonegit.get_config("x", float)


def test_get_action_recognizes_hook_names():
    assert dzonegit.get_action(["/path/pre-commit"]) is dzonegit.pre_commit
    assert dzonegit.get_action(["/path/update"]) is dzonegit.update
    assert dzonegit.get_action(["/path/pre-receive"]) is dzonegit.pre_receive
    assert dzonegit.get_action(["/path/post-receive"]) is dzonegit.post_receive
    assert dzonegit.get_action(["/path/smudge"]) is dzonegit.smudge_serial
    assert dzonegit.get_action(["/path/other"]) is None


def test_template_config_renders_and_applies_zonevars(tmp_path, monkeypatch):
    zone1 = tmp_path / "example.com.zone"
    zone1.write_text("$ORIGIN example.com.\n@ IN SOA ns.example.com. hostmaster.example.com. 1 2 3 4 5\n")
    zone2 = tmp_path / "sub.example.com.zone"
    zone2.write_text("$ORIGIN sub.example.com.\n@ IN SOA ns.example.com. hostmaster.example.com. 1 2 3 4 5\n")

    template = json.dumps(
        {
            "header": "HEADER $datetime\n",
            "footer": "FOOTER\n",
            "item": "zone=$zonename file=$zonefile var=$zonevar\n",
            "defaultvar": "default",
            "zonevars": {
                "*.example.com": "wild",
                "example.com": "root",
            },
        }
    )

    out = dzonegit.template_config(tmp_path, template)
    assert out.startswith("HEADER ")
    assert "zone=example.com" in out
    assert "var=root" in out
    assert "zone=sub.example.com" in out
    assert "var=wild" in out
    assert out.rstrip().endswith("FOOTER")


def test_template_config_respects_blacklist_and_whitelist(tmp_path, capsys):
    zone1 = tmp_path / "allowed.zone"
    zone1.write_text("$ORIGIN allowed.example.\n@ IN SOA ns.example. hostmaster.example. 1 2 3 4 5\n")
    zone2 = tmp_path / "blocked.zone"
    zone2.write_text("$ORIGIN blocked.example.\n@ IN SOA ns.example. hostmaster.example. 1 2 3 4 5\n")

    template = json.dumps({"item": "$zonename\n"})

    out = dzonegit.template_config(tmp_path, template, whitelist={"allowed.example"}, blacklist={"blocked.example"})
    assert "allowed.example" in out
    assert "blocked.example" not in out
    captured = capsys.readouterr()
    assert "not whitelisted" in captured.out


def test_smudge_serial_writes_directive_replacement():
    inp = io.BytesIO(b"before $UNIXTIME after")
    out = io.BytesIO()
    dzonegit.smudge_serial(bstdin=inp, bstdout=out, unixtime=777)
    assert out.getvalue() == b"before 777 after"
