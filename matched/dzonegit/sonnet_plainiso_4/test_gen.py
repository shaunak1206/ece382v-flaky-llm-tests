import io
import subprocess
from pathlib import Path

import pytest

import dzonegit
from dzonegit import HookException


def test_hook_exception_str_full():
    e = HookException("Bad thing", fname="a.zone", stderr="details")
    s = str(e)
    assert s.startswith("a.zone: Bad thing")
    assert "details" in s


def test_hook_exception_str_minimal():
    e = HookException("Only message")
    assert str(e) == "Only message\n"


def test_unixtime_directive_replaces_case_insensitive():
    data = b"$UNIXTIME\n$unixtime\n@ IN SOA a b ($UNIXTIME 1 2 3 4)\n"
    out = dzonegit.unixtime_directive(data, 12345)
    assert b"$UNIXTIME" not in out.upper()
    assert out.count(b"12345") == 3


def test_unixtime_directive_word_boundary():
    data = b"$UNIXTIMEX"
    assert dzonegit.unixtime_directive(data, 5) == data


def test_unixtime_directive_default_time():
    out = dzonegit.unixtime_directive(b"$UNIXTIME")
    assert int(out) > 1000000000


def test_is_serial_increased_basic():
    assert dzonegit.is_serial_increased("1", "2")
    assert not dzonegit.is_serial_increased("2", "1")
    assert not dzonegit.is_serial_increased("5", "5")


def test_is_serial_increased_wraparound():
    assert dzonegit.is_serial_increased(2**32 - 1, 1)
    assert not dzonegit.is_serial_increased(1, 2**32 - 1)


def test_get_increased_serial_plain():
    assert dzonegit.get_increased_serial("5") == "6"
    assert dzonegit.get_increased_serial("1999999999") != "1999999999"


def test_get_increased_serial_unixtime(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 1700000000.5)
    assert dzonegit.get_increased_serial("1600000000") == "1700000000"


def test_get_increased_serial_date_format():
    r = dzonegit.get_increased_serial("2000010101")
    assert r.endswith("00")
    assert int(r) > 2000010101


def test_get_zone_origin():
    data = b"$ORIGIN Example.COM.\n@ IN SOA ns. host. 1 2 3 4 5\n"
    assert dzonegit.get_zone_origin(data) == "example.com"


def test_get_zone_origin_after_soa_ignored():
    data = b"example.com. IN SOA ns. host. 1 2 3 4 5\n$ORIGIN other.com.\n"
    assert dzonegit.get_zone_origin(data) is None


def test_get_zone_name_from_filename_without_origin():
    assert dzonegit.get_zone_name("dir/Example.com.zone", b"; nothing\n") == "example.com"


def test_get_zone_name_origin_matches_with_slashes(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: False)
    data = b"$ORIGIN example.com.\n"
    assert dzonegit.get_zone_name("example-com.zone", data) == "example.com"


def test_get_zone_name_mismatch_raises(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: False)
    with pytest.raises(HookException):
        dzonegit.get_zone_name("foo.zone", b"$ORIGIN example.com.\n")


def test_get_zone_name_mismatch_allowed_fancy(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: True)
    assert dzonegit.get_zone_name("foo.zone", b"$ORIGIN example.com.\n") == "example.com"


def test_get_zone_wildcards():
    assert list(dzonegit.get_zone_wildcards("a.b.com")) == [
        "a.b.com", "*.b.com", "*.com", "*",
    ]


def test_check_missing_trailing_dot_detects():
    data = b"1.0.0.10 IN PTR host.example.com.example.com.\n"
    # Pattern: PTR name ending with zonename plus one char
    data = b"1 IN PTR host.example.com\n"
    with pytest.raises(HookException):
        dzonegit.check_missing_trailing_dot("example.com", data)


def test_check_missing_trailing_dot_ok():
    data = b"1 IN PTR host.other.net.\n"
    dzonegit.check_missing_trailing_dot("example.com", data)


def test_replace_serial(tmp_path):
    p = tmp_path / "x.zone"
    p.write_text("@ IN SOA ns. host. (\n 100 ; serial\n 3600 600 86400 300 )\n")
    assert dzonegit.replace_serial(p, "100", "101")
    assert "101 ; serial" in p.read_text()


def test_replace_serial_not_found(tmp_path):
    p = tmp_path / "x.zone"
    original = "@ IN SOA ns. host. (\n 100 ; serial\n 3600 )\n"
    p.write_text(original)
    assert not dzonegit.replace_serial(p, "999", "1000")
    assert p.read_text() == original


def test_load_set_file(tmp_path):
    p = tmp_path / "list"
    p.write_text("# comment\nexample.com\n\n  other.org  \n")
    assert dzonegit.load_set_file(str(p)) == {"example.com", "other.org"}
    assert dzonegit.load_set_file(None) == set()


def test_get_config_invalid_type():
    with pytest.raises(ValueError):
        dzonegit.get_config("foo.bar", str)


def test_get_config_bool_and_missing(monkeypatch):
    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, stdout=b"true\n")
    monkeypatch.setattr(dzonegit.subprocess, "run", fake_run)
    assert dzonegit.get_config("x", bool) is True

    def fake_fail(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, stdout=b"")
    monkeypatch.setattr(dzonegit.subprocess, "run", fake_fail)
    assert dzonegit.get_config("x") is None


def test_template_config(tmp_path, monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: False)
    (tmp_path / "example.com.zone").write_text("; z\n")
    (tmp_path / "other.org.zone").write_text("; z\n")
    tpl = (
        '{"header": "H", "footer": "F", "item": "$zonename=$zonevar",'
        ' "defaultvar": "def", "zonevars": {"example.com": "special"}}'
    )
    out = dzonegit.template_config(str(tmp_path), tpl)
    lines = out.split("\n")
    assert lines[0] == "H"
    assert "example.com=special" in lines
    assert "other.org=def" in lines
    assert lines[-1] == "F"


def test_template_config_blacklist_whitelist(tmp_path, monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: False)
    (tmp_path / "example.com.zone").write_text("; z\n")
    (tmp_path / "other.org.zone").write_text("; z\n")
    tpl = '{"item": "$zonename"}'
    out = dzonegit.template_config(str(tmp_path), tpl, blacklist={"*.org"})
    assert out == "example.com"
    out = dzonegit.template_config(str(tmp_path), tpl, whitelist={"other.org"})
    assert out == "other.org"


def test_get_action():
    assert dzonegit.get_action(["/x/hooks/pre-commit"]) is dzonegit.pre_commit
    assert dzonegit.get_action(["update"]) is dzonegit.update
    assert dzonegit.get_action(["pre-receive"]) is dzonegit.pre_receive
    assert dzonegit.get_action(["post-receive"]) is dzonegit.post_receive
    assert dzonegit.get_action(["smudge"]) is dzonegit.smudge_serial
    assert dzonegit.get_action(["unknown"]) is None


def test_smudge_serial():
    bin_ = io.BytesIO(b"serial $UNIXTIME;")
    bout = io.BytesIO()
    dzonegit.smudge_serial(bin_, bout, unixtime=42)
    assert bout.getvalue() == b"serial 42;"


def test_update_requires_git_dir(monkeypatch):
    monkeypatch.delenv("GIT_DIR", raising=False)
    with pytest.raises(SystemExit):
        dzonegit.update(["update", "refs/heads/master", "a", "b"])


def test_update_rejects_non_master(monkeypatch):
    monkeypatch.setenv("GIT_DIR", ".")
    with pytest.raises(SystemExit):
        dzonegit.update(["update", "refs/heads/dev", "a" * 40, "b" * 40])


def test_do_commit_checks_exits_on_hook_exception(monkeypatch, capsys):
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: True)

    def boom(*a, **k):
        raise HookException("fail", fname="f.zone")
    monkeypatch.setattr(dzonegit, "check_updated_zones", boom)
    with pytest.raises(SystemExit) as ei:
        dzonegit.do_commit_checks("HEAD")
    assert ei.value.code == 1
    assert "fail" in capsys.readouterr().out
