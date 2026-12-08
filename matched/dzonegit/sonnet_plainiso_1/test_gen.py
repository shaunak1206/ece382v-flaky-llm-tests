import io
import subprocess
from pathlib import Path

import pytest

import dzonegit
from dzonegit import HookException


def test_hook_exception_str_with_all_fields():
    e = HookException("Something bad", fname="a.zone", stderr="details")
    s = str(e)
    assert s.startswith("a.zone: Something bad")
    assert "details" in s


def test_hook_exception_str_minimal():
    e = HookException("Oops")
    assert str(e) == "Oops\n"


def test_unixtime_directive_replaces_case_insensitive():
    data = b"@ IN SOA a b ($UNIXTIME 1 2 3 4)\n$unixtime\n"
    out = dzonegit.unixtime_directive(data, 1234)
    assert out == b"@ IN SOA a b (1234 1 2 3 4)\n1234\n"


def test_unixtime_directive_word_boundary():
    data = b"$UNIXTIMEX $UNIXTIME"
    out = dzonegit.unixtime_directive(data, 5)
    assert out == b"$UNIXTIMEX 5"


def test_unixtime_directive_default_uses_time(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 999.7)
    assert dzonegit.unixtime_directive(b"$UNIXTIME") == b"999"


@pytest.mark.parametrize("old,new,expected", [
    (1, 2, True),
    (2, 1, False),
    (5, 5, False),
    (2**32 - 1, 0, True),
    (0, 2**32 - 1, False),
    ("10", "11", True),
])
def test_is_serial_increased(old, new, expected):
    assert dzonegit.is_serial_increased(old, new) is expected


def test_get_increased_serial_unixtime(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 1700000000)
    assert dzonegit.get_increased_serial(1600000000) == "1700000000"


def test_get_increased_serial_date(monkeypatch):
    import datetime

    class FakeDate(datetime.date):
        @classmethod
        def today(cls):
            return cls(2030, 1, 2)

    monkeypatch.setattr(dzonegit.time, "time", lambda: 1000000000 - 1)
    monkeypatch.setattr(dzonegit.datetime, "date", FakeDate)
    assert dzonegit.get_increased_serial(2020010101) == "2030010200"


def test_get_increased_serial_plain():
    assert dzonegit.get_increased_serial(5) == "6"
    assert dzonegit.get_increased_serial("41") == "42"


def test_get_zone_origin():
    data = b"$TTL 3600\n$ORIGIN Example.COM. ; comment\n@ IN SOA a b 1 2 3 4 5\n"
    assert dzonegit.get_zone_origin(data) == "example.com"


def test_get_zone_origin_after_soa_ignored_and_missing():
    data = b"example.com. 3600 IN SOA a b 1 2 3 4 5\n$ORIGIN foo.\n"
    assert dzonegit.get_zone_origin(data) is None
    assert dzonegit.get_zone_origin(b"") is None


def test_get_zone_name_from_filename_without_origin():
    assert dzonegit.get_zone_name("dir/Example.com.zone", b"; nothing\n") == "example.com"


def test_get_zone_name_origin_matches_ignoring_special_chars():
    data = b"$ORIGIN example.com.\n"
    assert dzonegit.get_zone_name("example_com.zone", data) == "example.com"


def test_get_zone_name_mismatch_raises(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: False)
    with pytest.raises(HookException) as ei:
        dzonegit.get_zone_name("other.zone", b"$ORIGIN example.com.\n")
    assert "differs" in str(ei.value)


def test_get_zone_name_mismatch_allowed_by_config(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: True)
    assert dzonegit.get_zone_name("other.zone", b"$ORIGIN example.com.\n") == "example.com"


def test_get_zone_wildcards():
    assert list(dzonegit.get_zone_wildcards("a.b.com")) == [
        "a.b.com", "*.b.com", "*.com", "*",
    ]


def test_check_missing_trailing_dot_raises():
    data = b"1 IN PTR host.example.com.example.com.\n"
    with pytest.raises(HookException):
        dzonegit.check_missing_trailing_dot("example.com", data)


def test_check_missing_trailing_dot_ok():
    data = b"1 IN PTR host.example.com.\n"
    dzonegit.check_missing_trailing_dot("example.com", data)


def test_replace_serial(tmp_path):
    p = tmp_path / "x.zone"
    p.write_text(
        "@ IN SOA ns.example.com. admin.example.com. (\n"
        "  100 ; serial\n 3600 600 86400 300 )\n"
    )
    assert dzonegit.replace_serial(p, "100", "101") is True
    assert "101 ; serial" in p.read_text()
    assert dzonegit.replace_serial(p, "999", "1000") is False


def test_load_set_file(tmp_path):
    p = tmp_path / "list.txt"
    p.write_text("# comment\nexample.com\n\n  *.org  \n")
    assert dzonegit.load_set_file(str(p)) == {"example.com", "*.org"}
    assert dzonegit.load_set_file(None) == set()


def test_template_config(tmp_path, monkeypatch):
    (tmp_path / "example.com.zone").write_text("; empty\n")
    (tmp_path / "foo.org.zone").write_text("; empty\n")
    (tmp_path / "skip.net.zone").write_text("; empty\n")
    tpl = (
        '{"header": "# hdr", "footer": "# end", '
        '"item": "$zonename|$zonerelfile|$zonevar", '
        '"defaultvar": "def", '
        '"zonevars": {"example.com": "special", "*.org": "org"}}'
    )
    out = dzonegit.template_config(tmp_path, tpl, blacklist={"skip.net"})
    lines = out.split("\n")
    assert lines[0] == "# hdr"
    assert lines[1] == "example.com|example.com.zone|special"
    assert lines[2] == "foo.org|foo.org.zone|org"
    assert lines[-1] == "# end"
    assert "skip.net" not in out


def test_template_config_whitelist_and_default(tmp_path):
    (tmp_path / "a.com.zone").write_text("")
    (tmp_path / "b.net.zone").write_text("")
    tpl = '{"item": "$zonename:$zonevar", "defaultvar": "d"}'
    out = dzonegit.template_config(tmp_path, tpl, whitelist={"*.com"})
    assert out == "a.com:d"


def test_get_config_invalid_type():
    with pytest.raises(ValueError):
        dzonegit.get_config("some.key", str)


def test_get_config_bool_and_missing(monkeypatch):
    class R:
        def __init__(self, rc, out):
            self.returncode = rc
            self.stdout = out

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R(0, b"true\n"))
    assert dzonegit.get_config("x", bool) is True
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R(0, b"false\n"))
    assert dzonegit.get_config("x", bool) is False
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R(1, b""))
    assert dzonegit.get_config("x") is None
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R(0, b"5\n"))
    assert dzonegit.get_config("x", int) == 5
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R(0, b"val\n"))
    assert dzonegit.get_config("x") == "val"


def test_smudge_serial():
    bin_ = io.BytesIO(b"serial $UNIXTIME;")
    bout = io.BytesIO()
    dzonegit.smudge_serial(bin_, bout, unixtime=42)
    assert bout.getvalue() == b"serial 42;"


@pytest.mark.parametrize("name,func", [
    ("/hooks/pre-commit", dzonegit.pre_commit),
    ("/hooks/update", dzonegit.update),
    ("/hooks/pre-receive", dzonegit.pre_receive),
    ("/hooks/post-receive", dzonegit.post_receive),
    ("/usr/bin/dzonegit-smudge", dzonegit.smudge_serial),
])
def test_get_action(name, func):
    assert dzonegit.get_action([name]) is func


def test_get_action_unknown():
    assert dzonegit.get_action(["/bin/other"]) is None


def test_update_requires_git_dir(monkeypatch):
    monkeypatch.delenv("GIT_DIR", raising=False)
    with pytest.raises(SystemExit):
        dzonegit.update(["update", "refs/heads/master", "a", "b"])


def test_update_rejects_non_master(monkeypatch):
    monkeypatch.setenv("GIT_DIR", ".")
    with pytest.raises(SystemExit) as ei:
        dzonegit.update(["update", "refs/heads/dev", "a" * 40, "b" * 40])
    assert "master" in str(ei.value)


def test_do_commit_checks_exits_on_hook_exception(monkeypatch, capsys):
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: False)

    def bad(*a, **k):
        raise HookException("Whitespace errors")

    monkeypatch.setattr(dzonegit, "check_whitespace_errors", bad)
    with pytest.raises(SystemExit) as ei:
        dzonegit.do_commit_checks("HEAD")
    assert ei.value.code == 1
    assert "Whitespace errors" in capsys.readouterr().out
