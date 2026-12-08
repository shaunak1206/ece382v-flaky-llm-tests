import datetime
import io
import json
import time
from pathlib import Path

import pytest

import dzonegit
from dzonegit import HookException


class FakeCompleted:
    """Minimal stand-in for subprocess.CompletedProcess."""

    def __init__(self, returncode=0, stdout=b"", stderr=b""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def make_fake_run(result, calls):
    def fake_run(*args, **kwargs):
        calls.append((args, kwargs))
        return result
    return fake_run


class TTYStream(io.StringIO):
    def isatty(self):
        return True


def test_hookexception_str_includes_fname_and_stderr():
    exc = HookException("Bad thing", fname="example.com.zone", stderr="details")
    text = str(exc)
    assert text.startswith("example.com.zone: ")
    assert "Bad thing" in text
    assert "details" in text


def test_unixtime_directive_replaces_case_insensitively():
    data = b"serial $UNIXTIME; other $unixtime;\n"
    result = dzonegit.unixtime_directive(data, unixtime=42)
    assert result == b"serial 42; other 42;\n"


def test_unixtime_directive_default_uses_clock(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 1234.9)
    assert dzonegit.unixtime_directive(b"$UNIXTIME") == b"1234"


def test_is_serial_increased_handles_increase_equal_and_wraparound():
    assert dzonegit.is_serial_increased("1", "2") is True
    assert dzonegit.is_serial_increased("2", "1") is False
    assert dzonegit.is_serial_increased("5", "5") is False
    # RFC 1982 wraparound: 4294967295 -> 0 is an increase
    assert dzonegit.is_serial_increased("4294967295", "0") is True


def test_get_increased_serial_plain_number():
    assert dzonegit.get_increased_serial("5") == "6"


def test_get_increased_serial_unix_timestamp(monkeypatch):
    monkeypatch.setattr(dzonegit.time, "time", lambda: 1700000000.0)
    assert dzonegit.get_increased_serial("1600000000") == "1700000000"


def test_get_increased_serial_yyyymmddnn():
    today = datetime.date.today().strftime("%Y%m%d00")
    # Old value in YYYYMMDDnn range, updated before today
    assert dzonegit.get_increased_serial("2000000001") == today


def test_get_zone_origin_parses_and_lowercases():
    data = (
        b"; comment\n"
        b"$ORIGIN Example.COM.\n"
        b"@ 3600 IN SOA ns.example.com. admin.example.com. 1 2 3 4 5\n"
    )
    assert dzonegit.get_zone_origin(data) == "example.com"


def test_get_zone_origin_ignores_origin_after_soa():
    data = (
        b"@ IN SOA ns. admin. 1 2 3 4 5\n"
        b"$ORIGIN late.org.\n"
    )
    assert dzonegit.get_zone_origin(data) is None


def test_get_zone_name_falls_back_to_filename_stem():
    assert dzonegit.get_zone_name(Path("foo.zone"), b"; no origin here\n") == "foo"


def test_get_zone_name_mismatch_raises_without_fancy_names(monkeypatch):
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: False)
    data = b"$ORIGIN example.com.\n"
    with pytest.raises(HookException) as exc:
        dzonegit.get_zone_name(Path("wrong.zone"), data)
    assert exc.value.fname == Path("wrong.zone")
    assert "example.com" in exc.value.message


def test_get_zone_name_ignores_slashes_and_underscores_in_filename():
    data = b"$ORIGIN example.com.\n"
    # Underscore is stripped during comparison, so this must not raise
    assert dzonegit.get_zone_name(Path("ex_ample.com.zone"), data) == "example.com"


def test_get_zone_wildcards_yields_expected_sequence():
    result = list(dzonegit.get_zone_wildcards("a.b.example.com"))
    assert result == [
        "a.b.example.com",
        "*.b.example.com",
        "*.example.com",
        "*.com",
        "*",
    ]


def test_replace_serial_updates_soa_serial(tmp_path):
    zf = tmp_path / "example.com.zone"
    zf.write_text(
        "@ IN SOA ns. admin. 2024010101 3600 600 604800 86400\n"
    )
    assert dzonegit.replace_serial(zf, "2024010101", "2024010102") is True
    assert "2024010102" in zf.read_text()
    assert "2024010101" not in zf.read_text()


def test_replace_serial_returns_false_when_serial_absent(tmp_path):
    zf = tmp_path / "example.com.zone"
    original = "@ IN SOA ns. admin. 2024010101 3600 600 604800 86400\n"
    zf.write_text(original)
    assert dzonegit.replace_serial(zf, "1999999999", "2000000000") is False
    assert zf.read_text() == original


def test_check_missing_trailing_dot_flags_doubled_name_only():
    bad = b"www IN PTR host.example.com.example.com.\n"
    good = b"www IN PTR host.other.net.\n"

    with pytest.raises(HookException) as exc:
        dzonegit.check_missing_trailing_dot("example.com", bad)
    assert exc.value.fname == "example.com"

    # Unrelated PTR target must not be flagged
    dzonegit.check_missing_trailing_dot("example.com", good)


def test_compile_zone_success_substitutes_time_and_hashes(monkeypatch):
    calls = []
    result = FakeCompleted(
        returncode=0,
        stdout=b"ZONE DATA",
        stderr=b"zone example.com/IN: loaded serial 2024010101\nOK\n",
    )
    monkeypatch.setattr(dzonegit.subprocess, "run", make_fake_run(result, calls))

    res = dzonegit.compile_zone("example.com", b"$UNIXTIME\n", unixtime=1000)

    assert res.success is True
    assert res.serial == "2024010101"
    assert res.zonehash == dzonegit.sha256(b"ZONE DATA").hexdigest()
    args, kwargs = calls[0]
    assert kwargs["input"] == b"1000\n"


def test_compile_zone_failure_returns_stderr(monkeypatch):
    calls = []
    result = FakeCompleted(returncode=1, stdout=b"", stderr=b"syntax error")
    monkeypatch.setattr(dzonegit.subprocess, "run", make_fake_run(result, calls))

    res = dzonegit.compile_zone("example.com", b"garbage", unixtime=1)

    assert res.success is False
    assert res.serial is None
    assert res.zonehash is None
    assert res.stderr == "syntax error"


def test_compile_zone_missing_dot_check_raises(monkeypatch):
    calls = []
    result = FakeCompleted(
        returncode=0,
        stdout=b"www IN PTR host.example.com.example.com.\n",
        stderr=b"zone example.com/IN: loaded serial 1\n",
    )
    monkeypatch.setattr(dzonegit.subprocess, "run", make_fake_run(result, calls))

    with pytest.raises(HookException):
        dzonegit.compile_zone(
            "example.com", b"$UNIXTIME\n", unixtime=1, missing_dot=True,
        )


def test_get_altered_files_builds_command_and_parses_output(monkeypatch):
    calls = []
    result = FakeCompleted(returncode=0, stdout=b"a.zone\0dir/b.zone\0")
    monkeypatch.setattr(dzonegit.subprocess, "run", make_fake_run(result, calls))

    files = list(dzonegit.get_altered_files("HEAD", diff_filter="AMCR"))

    assert files == [Path("a.zone"), Path("dir/b.zone")]
    cmd = calls[0][0][0]
    assert "--diff-filter=AMCR" in cmd
    assert "--cached" in cmd
    assert cmd[-1] == "HEAD"


def test_get_file_contents_uses_revision_syntax(monkeypatch):
    calls = []
    result = FakeCompleted(returncode=0, stdout=b"zone data")
    monkeypatch.setattr(dzonegit.subprocess, "run", make_fake_run(result, calls))

    data = dzonegit.get_file_contents("zones/x.zone", "HEAD")

    assert data == b"zone data"
    assert calls[0][0][0] == ["git", "show", "HEAD:zones/x.zone"]


def test_check_whitespace_errors_raises_on_nonzero(monkeypatch):
    calls = []
    result = FakeCompleted(
        returncode=2, stdout=b"x.zone:1: trailing whitespace.\n",
    )
    monkeypatch.setattr(dzonegit.subprocess, "run", make_fake_run(result, calls))

    with pytest.raises(HookException) as exc:
        dzonegit.check_whitespace_errors("HEAD")

    assert exc.value.message == "Whitespace errors"
    assert "trailing whitespace" in exc.value.stderr
    assert calls[0][0][0][1] == "diff-index"


def test_get_head_falls_back_to_empty_tree_when_no_head(monkeypatch):
    calls = []
    monkeypatch.setattr(
        dzonegit.subprocess, "run",
        make_fake_run(FakeCompleted(returncode=128, stdout=b""), calls),
    )
    assert dzonegit.get_head() == "4b825dc642cb6eb9a060e54bf8d69288fbee4904"

    # empty=True must not even query git
    calls.clear()
    assert dzonegit.get_head(True) == "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
    assert calls == []


def test_load_set_file_skips_comments_and_blank_lines(tmp_path):
    f = tmp_path / "list.txt"
    f.write_text("example.com\n# a comment\n\n*.com\n")
    assert dzonegit.load_set_file(str(f)) == {"example.com", "*.com"}
    assert dzonegit.load_set_file(None) == set()


def test_template_config_renders_and_respects_blacklist(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "example.com.zone").write_bytes(
        b"$ORIGIN example.com.\n@ IN SOA ns.example.com. h.example.com. 1 2 3 4 5\n"
    )
    (sub / "blocked.net.zone").write_bytes(
        b"$ORIGIN blocked.net.\n@ IN SOA ns.blocked.net. h.blocked.net. 1 2 3 4 5\n"
    )
    tpl = json.dumps({
        "header": "# header\n",
        "footer": "# footer\n",
        "item": "zone $zonename $zonevar\n",
        "defaultvar": "template: default",
        "zonevars": {"example.com": "template: signed"},
    })

    out = dzonegit.template_config(
        tmp_path, tpl, blacklist={"blocked.net"},
    )

    assert "# header" in out
    assert "# footer" in out
    assert "zone example.com template: signed" in out
    assert "blocked.net" not in out


def test_smudge_serial_replaces_directive():
    bin_in = io.BytesIO(b"serial $UNIXTIME\n")
    bin_out = io.BytesIO()
    dzonegit.smudge_serial(bin_in, bin_out, unixtime=42)
    assert bin_out.getvalue() == b"serial 42\n"


def test_get_action_dispatches_on_program_name():
    assert dzonegit.get_action(["/hooks/pre-commit"]) is dzonegit.pre_commit
    assert dzonegit.get_action(["smudge"]) is dzonegit.smudge_serial
    assert dzonegit.get_action(["unknown-tool"]) is None


def test_do_commit_checks_exits_1_on_hook_exception(monkeypatch, capsys):
    monkeypatch.setattr(dzonegit, "get_config", lambda name, type_=None: True)

    def failing_check(*args, **kwargs):
        raise HookException("bad zone")

    monkeypatch.setattr(dzonegit, "check_updated_zones", failing_check)

    with pytest.raises(SystemExit) as exc:
        dzonegit.do_commit_checks("HEAD")

    assert exc.value.code == 1
    assert "bad zone" in capsys.readouterr().out


def test_update_hook_rejects_bad_arguments_and_branch(monkeypatch):
    monkeypatch.setenv("GIT_DIR", "/fake/.git")

    with pytest.raises(SystemExit):
        dzonegit.update(["update", "refs/heads/master"])

    with pytest.raises(SystemExit):
        dzonegit.update(["update", "refs/heads/dev", "abc", "def"])


def test_pre_receive_refuses_tty_stdin():
    with pytest.raises(SystemExit):
        dzonegit.pre_receive(TTYStream(""))


def test_get_config_bool_parses_true(monkeypatch):
    calls = []
    monkeypatch.setattr(
        dzonegit.subprocess, "run",
        make_fake_run(FakeCompleted(returncode=0, stdout=b"true\n"), calls),
    )
    assert dzonegit.get_config("dzonegit.someflag", bool) is True
    assert "--bool" in calls[0][0][0]
