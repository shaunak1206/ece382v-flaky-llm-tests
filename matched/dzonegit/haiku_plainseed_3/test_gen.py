import hashlib
import io
import subprocess
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

import dzonegit


def test_hookexception_str_with_fname_and_stderr():
    exc = dzonegit.HookException("Whitespace errors", fname="a.zone", stderr="bad line")
    assert str(exc) == "a.zone: Whitespace errors\n\nbad line\n\n"


def test_unixtime_directive_replaces_case_insensitive():
    data = b"a $unixtime b $UNIXTIME c"
    assert dzonegit.unixtime_directive(data, 42) == b"a 42 b 42 c"


def test_is_serial_increased_basic():
    assert dzonegit.is_serial_increased("1", "2") is True
    assert dzonegit.is_serial_increased("2", "1") is False
    assert dzonegit.is_serial_increased("5", "5") is False


def test_is_serial_increased_wraparound():
    assert dzonegit.is_serial_increased("4294967295", "0") is True
    assert dzonegit.is_serial_increased("0", "4294967295") is False


def test_get_increased_serial_unix_timestamp(monkeypatch):
    fake_time = SimpleNamespace(time=lambda: 1700000000.0)
    monkeypatch.setattr(dzonegit, "time", fake_time)
    assert dzonegit.get_increased_serial("1699000000") == "1700000000"


def test_get_increased_serial_yyyymmddnn(monkeypatch):
    fake_time = SimpleNamespace(time=lambda: 1700000000.0)
    monkeypatch.setattr(dzonegit, "time", fake_time)
    today_serial = int(date.today().strftime("%Y%m%d00"))
    assert dzonegit.get_increased_serial("2019010100") == str(today_serial)


def test_get_increased_serial_plain_increment():
    assert dzonegit.get_increased_serial("5") == "6"


def test_get_zone_origin_parses_lowercase():
    data = b"; comment\n$ORIGIN Example.COM.\n@ IN SOA ns. admin. 1 2 3 4 5\n"
    assert dzonegit.get_zone_origin(data) == "example.com"


def test_get_zone_name_matching_uses_origin_without_config(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("get_config should not be called")
    monkeypatch.setattr(dzonegit, "get_config", fail)
    name = dzonegit.get_zone_name(
        Path("ex_ample.com.zone"), b"$ORIGIN example.com.\n"
    )
    assert name == "example.com"


def test_get_zone_name_mismatch_raises(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: False)
    path = Path("foo.zone")
    with pytest.raises(dzonegit.HookException) as excinfo:
        dzonegit.get_zone_name(path, b"$ORIGIN example.com.\n")
    assert excinfo.value.fname == path
    assert "example.com" in excinfo.value.message


def test_get_zone_name_mismatch_allowed_by_config(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: True)
    name = dzonegit.get_zone_name(Path("foo.zone"), b"$ORIGIN example.com.\n")
    assert name == "example.com"


def test_get_zone_name_falls_back_to_stem():
    assert dzonegit.get_zone_name(Path("Foo.zone"), b"") == "foo"


def test_get_zone_wildcards():
    assert list(dzonegit.get_zone_wildcards("a.b.example.com")) == [
        "a.b.example.com",
        "*.b.example.com",
        "*.example.com",
        "*.com",
        "*",
    ]


def test_template_config_renders_items(tmp_path):
    (tmp_path / "example.com.zone").write_text("")
    (tmp_path / "other.org.zone").write_text("")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.net.zone").write_text("")
    template = (
        '{"header": "HEADER", "footer": "FOOTER",'
        ' "item": "$zonename|$zonerelfile|$zonevar",'
        ' "defaultvar": "DEF",'
        ' "zonevars": {"example.com": "SIGNED"}}'
    )
    result = dzonegit.template_config(tmp_path, template)
    assert result == (
        "HEADER\n"
        "example.com|example.com.zone|SIGNED\n"
        "other.org|other.org.zone|DEF\n"
        "a.net|sub/a.net.zone|DEF\n"
        "FOOTER"
    )


def test_template_config_whitelist(tmp_path):
    (tmp_path / "example.com.zone").write_text("")
    (tmp_path / "other.org.zone").write_text("")
    template = '{"item": "$zonename", "defaultvar": ""}'
    result = dzonegit.template_config(
        tmp_path, template, whitelist={"other.org"}
    )
    assert result == "other.org"


def test_template_config_duplicate_zone_skipped(tmp_path):
    (tmp_path / "example.com.zone").write_text("")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "example.com.zone").write_text("")
    template = '{"item": "$zonerelfile"}'
    result = dzonegit.template_config(tmp_path, template)
    assert result == "example.com.zone"


def test_replace_serial_updates_file(tmp_path):
    zone = tmp_path / "example.com.zone"
    zone.write_text(
        "example.com. IN SOA ns. admin. 2024010101 3600 900 604800 86400\n"
    )
    assert dzonegit.replace_serial(zone, "2024010101", "2024010102") is True
    content = zone.read_text()
    assert "2024010102" in content
    assert "2024010101" not in content


def test_replace_serial_no_match_leaves_file(tmp_path):
    zone = tmp_path / "example.com.zone"
    original = "example.com. IN SOA ns. admin. 2024010101 3600 900 604800 86400\n"
    zone.write_text(original)
    assert dzonegit.replace_serial(zone, "999", "1000") is False
    assert zone.read_text() == original


def test_load_set_file_ignores_comments_and_blanks(tmp_path):
    f = tmp_path / "list.txt"
    f.write_text("# comment\nexample.com\n\n  other.org  \n")
    assert dzonegit.load_set_file(str(f)) == {"example.com", "other.org"}
    assert dzonegit.load_set_file(None) == set()


def test_compile_zone_success_with_fake_compiler(monkeypatch):
    captured = {}

    def fake_run(cmd, **kwargs):
        captured.update(kwargs)
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=b"ZONE DATA\n",
            stderr=b"zone example.com/IN: loaded serial 2024010101\n",
        )

    monkeypatch.setattr(dzonegit.subprocess, "run", fake_run)
    result = dzonegit.compile_zone("example.com", b"$UNIXTIME\n", unixtime=77)
    assert result.success is True
    assert result.serial == "2024010101"
    assert result.zonehash == hashlib.sha256(b"ZONE DATA\n").hexdigest()
    assert captured["input"] == b"77\n"


def test_compile_zone_failure(monkeypatch):
    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout=b"", stderr=b"bad syntax\n")

    monkeypatch.setattr(dzonegit.subprocess, "run", fake_run)
    result = dzonegit.compile_zone("example.com", b"garbage", unixtime=1)
    assert result.success is False
    assert result.serial is None
    assert result.zonehash is None
    assert result.stderr == "bad syntax\n"


def test_check_missing_trailing_dot_detects_double_origin():
    good = b"x.example.com. 3600 IN PTR host.example.com.\n"
    dzonegit.check_missing_trailing_dot("example.com", good)  # must not raise

    bad = b"x.example.com. 3600 IN PTR host.example.com.example.com.\n"
    with pytest.raises(dzonegit.HookException) as excinfo:
        dzonegit.check_missing_trailing_dot("example.com", bad)
    assert "Possibly missing trailing dot" in excinfo.value.message
    assert excinfo.value.fname == "example.com"


def test_get_head_empty_tree_fallback(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("subprocess should not be called")
    monkeypatch.setattr(dzonegit.subprocess, "run", fail)
    assert dzonegit.get_head(True) == "4b825dc642cb6eb9a060e54bf8d69288fbee4904"

    def failing_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 128, stdout=b"")

    monkeypatch.setattr(dzonegit.subprocess, "run", failing_run)
    assert dzonegit.get_head() == "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def test_get_action_selects_by_name():
    assert dzonegit.get_action(["/hooks/pre-commit"]) is dzonegit.pre_commit
    assert dzonegit.get_action(["/hooks/post-receive"]) is dzonegit.post_receive
    assert dzonegit.get_action(["/hooks/unknown"]) is None


def test_smudge_serial_replaces_directive():
    bstdin = io.BytesIO(b"serial $UNIXTIME")
    bstdout = io.BytesIO()
    dzonegit.smudge_serial(bstdin=bstdin, bstdout=bstdout, unixtime=5)
    assert bstdout.getvalue() == b"serial 5"
