import datetime
import hashlib
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import dzonegit  # noqa: E402


class FakeResult:
    def __init__(self, stdout=b"", stderr=b"", returncode=0):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


def no_config(name, type_=None):
    return False


def test_hookexception_str_includes_fname_and_stderr():
    exc = dzonegit.HookException("Bad thing", fname="example.com.zone", stderr="line 3")
    text = str(exc)
    assert text.startswith("example.com.zone: ")
    assert "Bad thing" in text
    assert "line 3" in text
    assert exc.message == "Bad thing"
    assert isinstance(exc, ValueError)


def test_is_serial_increased_normal_increase_is_true():
    assert dzonegit.is_serial_increased("1", "2") is True
    assert dzonegit.is_serial_increased("2010010101", "2010010102") is True


def test_is_serial_increased_rejects_equal_and_decrease():
    assert dzonegit.is_serial_increased("5", "5") is False
    assert dzonegit.is_serial_increased("10", "5") is False


def test_is_serial_increased_handles_wraparound():
    assert dzonegit.is_serial_increased(str(2**32 - 1), "0") is True


def test_unixtime_directive_replaces_case_insensitively():
    data = b"; $unixtime\nfoo $UNIXTIME\n"
    result = dzonegit.unixtime_directive(data, unixtime=123)
    assert result == b"; 123\nfoo 123\n"


def test_unixtime_directive_uses_current_time_when_not_given(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 1600000000.7)
    assert dzonegit.unixtime_directive(b"$UNIXTIME") == b"1600000000"


def test_get_zone_origin_returns_lowercased_origin():
    data = b"$ORIGIN Example.COM.\n@ IN SOA ns.example.com. admin.example.com. 1 2 3 4 5\n"
    assert dzonegit.get_zone_origin(data) == "example.com"


def test_get_zone_origin_ignores_origin_after_soa():
    data = b"@ IN SOA ns. host. 1 2 3 4 5\n$ORIGIN other.com.\n"
    assert dzonegit.get_zone_origin(data) is None


def test_get_zone_name_uses_matching_origin():
    data = b"$ORIGIN example.com.\n@ IN SOA ns. host. 1 2 3 4 5\n"
    assert dzonegit.get_zone_name(Path("example.com.zone"), data) == "example.com"


def test_get_zone_name_mismatch_raises_hookexception(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", no_config)
    data = b"$ORIGIN example.org.\n@ IN SOA ns. host. 1 2 3 4 5\n"
    with pytest.raises(dzonegit.HookException) as info:
        dzonegit.get_zone_name(Path("example.com.zone"), data)
    assert "example.org" in info.value.message
    assert info.value.fname == Path("example.com.zone")


def test_get_zone_name_mismatch_allowed_by_config(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: True)
    data = b"$ORIGIN example.org.\n@ IN SOA ns. host. 1 2 3 4 5\n"
    assert dzonegit.get_zone_name(Path("example.com.zone"), data) == "example.org"


def test_get_zone_wildcards_yields_name_then_wildcards():
    result = list(dzonegit.get_zone_wildcards("www.example.com"))
    assert result == ["www.example.com", "*.example.com", "*.com", "*"]


def test_get_increased_serial_plain_number_is_incremented():
    assert dzonegit.get_increased_serial("5") == "6"


def test_get_increased_serial_unixtime_uses_now(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 1600000000.0)
    assert dzonegit.get_increased_serial("1500000000") == "1600000000"


def test_get_increased_serial_date_format_uses_today():
    expected = datetime.date.today().strftime("%Y%m%d00")
    assert dzonegit.get_increased_serial("2010010101") == expected


def test_replace_serial_updates_file(tmp_path):
    zone = tmp_path / "example.com.zone"
    zone.write_text(
        "example.com. IN SOA ns.example.com. admin.example.com. "
        "2010010101 3600 900 604800 86400\n"
    )
    assert dzonegit.replace_serial(zone, "2010010101", "2010010102") is True
    content = zone.read_text()
    assert "2010010102" in content
    assert "2010010101" not in content


def test_replace_serial_returns_false_when_not_found(tmp_path):
    zone = tmp_path / "example.com.zone"
    original = "example.com. IN SOA ns. admin. 2010010101 3600 900 604800 86400\n"
    zone.write_text(original)
    assert dzonegit.replace_serial(zone, "9999", "10000") is False
    assert zone.read_text() == original


def test_template_config_renders_items_with_variables(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "example.com.zone").write_bytes(b"not a real zone")
    template = (
        '{"header": "H", "footer": "F", '
        '"item": "$zonename|$zonerelfile|$zonevar", '
        '"defaultvar": "dv", "zonevars": {"*.com": "tc"}}'
    )
    result = dzonegit.template_config(tmp_path, template)
    assert result.startswith("H")
    assert result.endswith("F")
    assert "example.com|sub/example.com.zone|tc" in result


def test_template_config_blacklist_skips_zone(tmp_path, capsys):
    (tmp_path / "example.com.zone").write_bytes(b"x")
    template = '{"item": "$zonename"}'
    result = dzonegit.template_config(
        tmp_path, template, blacklist={"example.com"},
    )
    assert result == ""
    assert "blacklisted" in capsys.readouterr().out


def test_load_set_file_skips_comments_and_blank_lines(tmp_path):
    path = tmp_path / "list.txt"
    path.write_text("# comment\nexample.com\n\n  *.com  \n")
    assert dzonegit.load_set_file(str(path)) == {"example.com", "*.com"}
    assert dzonegit.load_set_file(None) == set()


def test_get_action_dispatches_by_name():
    assert dzonegit.get_action(["/hooks/pre-commit"]) is dzonegit.pre_commit
    assert dzonegit.get_action(["update"]) is dzonegit.update
    assert dzonegit.get_action(["pre-receive"]) is dzonegit.pre_receive
    assert dzonegit.get_action(["post-receive"]) is dzonegit.post_receive
    assert dzonegit.get_action(["smudge"]) is dzonegit.smudge_serial
    assert dzonegit.get_action(["unknown"]) is None


def test_get_altered_files_parses_nul_separated_output(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return FakeResult(stdout=b"a.zone\0dir/b.txt\0")

    monkeypatch.setattr(dzonegit.subprocess, "run", fake_run)
    files = list(dzonegit.get_altered_files("HEAD", diff_filter="AMCR"))
    assert files == [Path("a.zone"), Path("dir/b.txt")]
    assert "--diff-filter=AMCR" in calls[0]
    assert "--cached" in calls[0]
    assert "HEAD" in calls[0]


def test_compile_zone_success_with_mocked_compiler(monkeypatch):
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["input"] = kwargs.get("input")
        return FakeResult(
            stdout=b"compiled-output",
            stderr=b"zone example.com/IN: loaded serial 42\nOK\n",
            returncode=0,
        )

    monkeypatch.setattr(dzonegit.subprocess, "run", fake_run)
    result = dzonegit.compile_zone("example.com", b"serial $UNIXTIME", unixtime=7)
    assert result.success is True
    assert result.serial == "42"
    assert result.zonehash == hashlib.sha256(b"compiled-output").hexdigest()
    assert seen["input"] == b"serial 7"


def test_do_commit_checks_converts_hookexception_to_systemexit(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", no_config)
    monkeypatch.setattr(dzonegit, "check_whitespace_errors", lambda *a, **k: None)

    def failing_check(*args, **kwargs):
        raise dzonegit.HookException("boom", fname="example.com.zone")

    monkeypatch.setattr(dzonegit, "check_updated_zones", failing_check)
    with pytest.raises(SystemExit) as info:
        dzonegit.do_commit_checks("HEAD")
    assert info.value.code == 1
