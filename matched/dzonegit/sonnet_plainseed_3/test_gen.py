import io
import subprocess
from pathlib import Path

import pytest

import dzonegit
from dzonegit import HookException


def test_hook_exception_str_full():
    e = HookException("bad thing", fname="a.zone", stderr="details")
    s = str(e)
    assert s.startswith("a.zone: bad thing\n")
    assert "details" in s


def test_hook_exception_str_minimal():
    e = HookException("oops")
    assert str(e) == "oops\n"
    assert e.fname is None
    assert e.stderr is None


def test_unixtime_directive_replaces_case_insensitive():
    data = b"$UNIXTIME and $unixtime and $UnixTime;"
    out = dzonegit.unixtime_directive(data, 12345)
    assert out == b"12345 and 12345 and 12345;"


def test_unixtime_directive_word_boundary():
    data = b"$UNIXTIMEX stays"
    assert dzonegit.unixtime_directive(data, 1) == data


def test_unixtime_directive_default_time(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 999.7)
    assert dzonegit.unixtime_directive(b"$UNIXTIME") == b"999"


def test_is_serial_increased():
    assert dzonegit.is_serial_increased(1, 2)
    assert dzonegit.is_serial_increased("10", "11")
    assert not dzonegit.is_serial_increased(5, 5)
    assert not dzonegit.is_serial_increased(5, 4)


def test_is_serial_increased_wraparound():
    assert dzonegit.is_serial_increased(2**32 - 1, 1)
    assert not dzonegit.is_serial_increased(1, 2**32 - 1)


def test_get_increased_serial_unixtime(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 1700000000.0)
    assert dzonegit.get_increased_serial("1600000000") == "1700000000"


def test_get_increased_serial_date(monkeypatch):
    class FakeDate:
        @staticmethod
        def today():
            import datetime as d
            return d.date(2020, 5, 17)
    monkeypatch.setattr(dzonegit.time, "time", lambda: 1589700000.0)
    monkeypatch.setattr(dzonegit.datetime, "date", FakeDate)
    # old is YYYYMMDDnn from before today, larger than now timestamp range
    assert dzonegit.get_increased_serial("2020051001") == "2020051700"


def test_get_increased_serial_plain(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 1700000000.0)
    assert dzonegit.get_increased_serial("5") == "6"
    assert dzonegit.get_increased_serial(42) == "43"


def test_get_zone_origin_found():
    data = b"$ORIGIN Example.COM.\n@ IN SOA ns. host. 1 2 3 4 5\n"
    assert dzonegit.get_zone_origin(data) == "example.com"


def test_get_zone_origin_after_soa_ignored():
    data = b"example.com. 3600 IN SOA ns. host. 1 2 3 4 5\n$ORIGIN foo.\n"
    assert dzonegit.get_zone_origin(data) is None


def test_get_zone_origin_with_comment():
    data = b"$ORIGIN example.org. ; comment\n"
    assert dzonegit.get_zone_origin(data) == "example.org"


def test_get_zone_name_from_filename_without_origin():
    assert dzonegit.get_zone_name("dir/Example.com.zone", b"; nothing\n") == "example.com"


def test_get_zone_name_mismatch_raises(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: False)
    with pytest.raises(HookException):
        dzonegit.get_zone_name("foo.zone", b"$ORIGIN bar.com.\n")


def test_get_zone_name_mismatch_allowed(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: True)
    assert dzonegit.get_zone_name("foo.zone", b"$ORIGIN bar.com.\n") == "bar.com"


def test_get_zone_name_slash_differences_ok(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: False)
    name = dzonegit.get_zone_name("10.0.0.0_24.zone", b"$ORIGIN 10.0.0.0/24.\n")
    assert name == "10.0.0.0/24"


def test_get_zone_wildcards():
    assert list(dzonegit.get_zone_wildcards("a.b.com")) == [
        "a.b.com", "*.b.com", "*.com", "*",
    ]
    assert list(dzonegit.get_zone_wildcards("com")) == ["com", "*"]


def test_replace_serial(tmp_path):
    p = tmp_path / "example.com.zone"
    p.write_text(
        "$ORIGIN example.com.\n"
        "@ IN SOA ns.example.com. host.example.com. (\n"
        "   2020010101 ; serial\n"
        "   3600 600 86400 300 )\n",
    )
    assert dzonegit.replace_serial(p, "2020010101", "2020010102")
    text = p.read_text()
    assert "2020010102 ; serial" in text
    assert "2020010101" not in text


def test_replace_serial_not_found(tmp_path):
    p = tmp_path / "x.zone"
    original = "@ IN SOA ns. host. 1 2 3 4 5\n"
    p.write_text(original)
    assert not dzonegit.replace_serial(p, "999", "1000")
    assert p.read_text() == original


def test_load_set_file(tmp_path):
    p = tmp_path / "list.txt"
    p.write_text("# comment\nexample.com\n\n  *.org  \n")
    assert dzonegit.load_set_file(str(p)) == {"example.com", "*.org"}
    assert dzonegit.load_set_file(None) == set()


def test_template_config(tmp_path, monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: True)
    (tmp_path / "example.com.zone").write_text("; zone\n")
    (tmp_path / "other.org.zone").write_text("; zone\n")
    tpl = (
        '{"header": "H", "footer": "F", "item": "$zonename|$zonerelfile|$zonevar",'
        ' "defaultvar": "def", "zonevars": {"*.org": "orgvar"}}'
    )
    out = dzonegit.template_config(tmp_path, tpl)
    lines = out.split("\n")
    assert lines[0] == "H"
    assert lines[-1] == "F"
    assert "example.com|example.com.zone|def" in lines
    assert "other.org|other.org.zone|orgvar" in lines


def test_template_config_blacklist_whitelist(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: True)
    (tmp_path / "a.com.zone").write_text("; z\n")
    (tmp_path / "b.org.zone").write_text("; z\n")
    tpl = '{"item": "$zonename"}'
    out = dzonegit.template_config(tmp_path, tpl, blacklist={"*.com"})
    assert out == "b.org"
    out = dzonegit.template_config(tmp_path, tpl, whitelist={"a.com"})
    assert out == "a.com"
    assert "WARNING" in capsys.readouterr().out


def test_get_action():
    assert dzonegit.get_action(["/hooks/pre-commit"]) is dzonegit.pre_commit
    assert dzonegit.get_action(["update"]) is dzonegit.update
    assert dzonegit.get_action(["pre-receive"]) is dzonegit.pre_receive
    assert dzonegit.get_action(["post-receive"]) is dzonegit.post_receive
    assert dzonegit.get_action(["git-smudge"]) is dzonegit.smudge_serial
    assert dzonegit.get_action(["unknown"]) is None


def test_smudge_serial():
    stdin = io.BytesIO(b"serial $UNIXTIME;")
    stdout = io.BytesIO()
    dzonegit.smudge_serial(stdin, stdout, unixtime=77)
    assert stdout.getvalue() == b"serial 77;"


def test_check_missing_trailing_dot():
    good = b"1.0.0.10.in-addr.arpa. IN PTR host.example.com.\n"
    dzonegit.check_missing_trailing_dot("example.com", good)
    bad = b"1 IN PTR host.example.com.example.com.\n"
    with pytest.raises(HookException):
        dzonegit.check_missing_trailing_dot("example.com", bad)


def test_get_config_invalid_type():
    with pytest.raises(ValueError):
        dzonegit.get_config("foo.bar", str)


def test_get_config_bool_and_missing(monkeypatch):
    def fake_run(cmd, stdout=None):
        return subprocess.CompletedProcess(cmd, 0, stdout=b"true\n")
    monkeypatch.setattr(dzonegit.subprocess, "run", fake_run)
    assert dzonegit.get_config("x.y", bool) is True

    def fake_fail(cmd, stdout=None):
        return subprocess.CompletedProcess(cmd, 1, stdout=b"")
    monkeypatch.setattr(dzonegit.subprocess, "run", fake_fail)
    assert dzonegit.get_config("x.y") is None


def test_update_requires_git_dir(monkeypatch):
    monkeypatch.delenv("GIT_DIR", raising=False)
    with pytest.raises(SystemExit):
        dzonegit.update(["update", "refs/heads/master", "a", "b"])


def test_update_rejects_other_branch(monkeypatch):
    monkeypatch.setenv("GIT_DIR", ".")
    with pytest.raises(SystemExit):
        dzonegit.update(["update", "refs/heads/dev", "a" * 40, "b" * 40])
