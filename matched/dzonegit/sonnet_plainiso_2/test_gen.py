import io
import subprocess
from pathlib import Path

import pytest

import dzonegit


def test_hook_exception_str_full():
    e = dzonegit.HookException("Problem", fname="a.zone", stderr="details")
    s = str(e)
    assert s.startswith("a.zone: Problem")
    assert "details" in s


def test_hook_exception_str_minimal():
    e = dzonegit.HookException("Problem")
    assert str(e) == "Problem\n"


def test_unixtime_directive_replaces_all_case_insensitive():
    data = b"a $UNIXTIME b $unixtime c $UNIXTIMEX"
    out = dzonegit.unixtime_directive(data, 12345)
    assert out == b"a 12345 b 12345 c $UNIXTIMEX"


def test_unixtime_directive_default_time(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 999.7)
    assert dzonegit.unixtime_directive(b"$UNIXTIME") == b"999"


@pytest.mark.parametrize("old,new,expected", [
    ("1", "2", True),
    ("2", "1", False),
    ("5", "5", False),
    (4294967295, 0, True),
    (0, 4294967295, False),
    ("10", "2147483657", False),
])
def test_is_serial_increased(old, new, expected):
    assert dzonegit.is_serial_increased(old, new) is expected


def test_get_increased_serial_unixtime(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 1600000000.0)
    assert dzonegit.get_increased_serial("1500000000") == "1600000000"


def test_get_increased_serial_date(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 1000.0)

    class FakeDate:
        @staticmethod
        def today():
            import datetime
            return datetime.date(2030, 5, 6)

    monkeypatch.setattr(dzonegit.datetime, "date", FakeDate)
    assert dzonegit.get_increased_serial("2020010101") == "2030050600"


def test_get_increased_serial_plain_increment(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 1000.0)
    assert dzonegit.get_increased_serial("5") == "6"


def test_get_zone_origin_found_and_lowercased():
    data = b"$ORIGIN Example.COM.\n@ IN SOA ns. host. 1 2 3 4 5\n"
    assert dzonegit.get_zone_origin(data) == "example.com"


def test_get_zone_origin_ignored_after_soa():
    data = b"example.com. 3600 IN SOA ns. host. 1 2 3 4 5\n$ORIGIN foo.\n"
    assert dzonegit.get_zone_origin(data) is None


def test_get_zone_name_from_filename_without_origin():
    assert dzonegit.get_zone_name("dir/Example.com.zone", b"; nothing\n") == \
        "example.com"


def test_get_zone_name_origin_mismatch_raises(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: False)
    with pytest.raises(dzonegit.HookException):
        dzonegit.get_zone_name("foo.zone", b"$ORIGIN bar.com.\n")


def test_get_zone_name_origin_mismatch_allowed(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: True)
    assert dzonegit.get_zone_name("foo.zone", b"$ORIGIN bar.com.\n") == \
        "bar.com"


def test_get_zone_name_slashes_ignored(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: False)
    name = dzonegit.get_zone_name(
        "1_0_168.192.in-addr.arpa.zone",
        b"$ORIGIN 1/0.168.192.in-addr.arpa.\n",
    )
    assert name == "1/0.168.192.in-addr.arpa"


def test_get_zone_wildcards():
    assert list(dzonegit.get_zone_wildcards("a.b.com")) == [
        "a.b.com", "*.b.com", "*.com", "*",
    ]


def test_replace_serial_success(tmp_path):
    p = tmp_path / "x.zone"
    p.write_text(
        "$ORIGIN x.\n@ IN SOA ns.x. host.x. (\n 100 ; serial\n 3600 )\n",
    )
    assert dzonegit.replace_serial(p, "100", "101") is True
    assert " 101 ; serial" in p.read_text()


def test_replace_serial_not_found(tmp_path):
    p = tmp_path / "x.zone"
    original = "@ IN SOA ns. host. (\n 100 ; serial\n 3600 )\n"
    p.write_text(original)
    assert dzonegit.replace_serial(p, "999", "1000") is False
    assert p.read_text() == original


def test_load_set_file(tmp_path):
    p = tmp_path / "list"
    p.write_text("# comment\nexample.com\n\n  *.org  \n")
    assert dzonegit.load_set_file(p) == {"example.com", "*.org"}
    assert dzonegit.load_set_file(None) == set()


def test_template_config(tmp_path, monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: False)
    (tmp_path / "example.com.zone").write_text("; zone\n")
    (tmp_path / "other.org.zone").write_text("; zone\n")
    (tmp_path / "black.net.zone").write_text("; zone\n")
    tpl = (
        '{"header": "H", "footer": "F", "item": "$zonename=$zonevar",'
        ' "defaultvar": "def", "zonevars": {"*.com": "dotcom"}}'
    )
    out = dzonegit.template_config(
        tmp_path, tpl, blacklist={"black.net"},
    )
    assert out == "H\nexample.com=dotcom\nother.org=def\nF"


def test_template_config_whitelist(tmp_path, monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda *a, **k: False)
    (tmp_path / "example.com.zone").write_text("; zone\n")
    (tmp_path / "other.org.zone").write_text("; zone\n")
    tpl = '{"item": "$zonename;"}'
    out = dzonegit.template_config(tmp_path, tpl, whitelist={"*.org"})
    assert out == "other.org;"


def test_get_action():
    assert dzonegit.get_action(["/x/pre-commit"]) is dzonegit.pre_commit
    assert dzonegit.get_action(["/x/update"]) is dzonegit.update
    assert dzonegit.get_action(["/x/pre-receive"]) is dzonegit.pre_receive
    assert dzonegit.get_action(["/x/post-receive"]) is dzonegit.post_receive
    assert dzonegit.get_action(["/x/smudge"]) is dzonegit.smudge_serial
    assert dzonegit.get_action(["/x/unknown"]) is None


def test_smudge_serial():
    out = io.BytesIO()
    dzonegit.smudge_serial(io.BytesIO(b"serial $UNIXTIME;"), out, unixtime=42)
    assert out.getvalue() == b"serial 42;"


def test_get_config_invalid_type():
    with pytest.raises(ValueError):
        dzonegit.get_config("foo.bar", str)


def test_get_config_bool_and_missing(monkeypatch):
    class R:
        def __init__(self, rc, out):
            self.returncode = rc
            self.stdout = out

    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: R(0, b"true\n"),
    )
    assert dzonegit.get_config("x", bool) is True
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R(1, b""))
    assert dzonegit.get_config("x") is None


def test_check_missing_trailing_dot_raises():
    data = b"1 IN PTR host.example.com.example.com.\n"
    with pytest.raises(dzonegit.HookException):
        dzonegit.check_missing_trailing_dot("example.com", data)


def test_check_missing_trailing_dot_ok():
    data = b"1 IN PTR host.example.com.\n"
    dzonegit.check_missing_trailing_dot("example.com", data)


def test_update_requires_git_dir(monkeypatch):
    monkeypatch.delenv("GIT_DIR", raising=False)
    with pytest.raises(SystemExit):
        dzonegit.update(["update", "refs/heads/master", "a", "b"])


def test_update_rejects_other_branch(monkeypatch):
    monkeypatch.setenv("GIT_DIR", ".")
    with pytest.raises(SystemExit):
        dzonegit.update(["update", "refs/heads/dev", "a", "b"])
