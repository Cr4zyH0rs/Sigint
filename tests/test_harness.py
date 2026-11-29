"""stress/run_all.py must be able to fail (issue #14): a raised test, a non-zero failure count,
an unreachable service or an ID-only violation gives exit status 1; unknown names give 2."""
import json
import os
import subprocess
import sys

import pytest

import run_all

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.mark.parametrize("out,bad", [
    (dict(runs=5, fails=0), False),
    (dict(runs=5, fails=1), True),
    (dict(roundtrip_fails=0, fuzz_unexpected_exceptions=2), True),
    (dict(raised=0, wrong_outcome=3), True),
    (dict(crashed=1), True),
    (dict(error="fldigi not reachable"), True),
    (dict(harness_error="Traceback ...\nOSError: PortAudio library not found\n"), True),
    (dict(accuracy=0.4), False),            # measurement only, not gated
])
def test_failures_rules(out, bad):
    assert bool(run_all.failures("x", out)) is bad


def test_id_only_guard():
    ok = dict(crashed=0, decoders_invoked=0, decode_rows_stored=0, prompts_containing_message_text=0)
    assert run_all.failures("end_to_end", ok) == []
    assert run_all.failures("end_to_end", dict(ok, decoders_invoked=1))
    assert run_all.failures("end_to_end", dict(ok, prompts_containing_message_text=2))
    # label mode is allowed to decode
    assert run_all.failures("end_to_end_label", dict(ok, decoders_invoked=5)) == []


def test_main_passes_and_writes_json(tmp_path):
    assert run_all.main(["ringbuffer", "slicer", "--n", "5", "--results-dir", str(tmp_path)]) == 0
    out = json.load(open(tmp_path / "ringbuffer_seed0.json"))
    assert out["passed"] is True and out["fails"] == 0


def test_main_fails_on_exception(tmp_path, monkeypatch):
    def boom(n, seed):
        raise RuntimeError("synthetic failure")
    monkeypatch.setitem(run_all.TESTS, "ringbuffer", boom)
    assert run_all.main(["ringbuffer", "--n", "1", "--results-dir", str(tmp_path)]) == 1
    out = json.load(open(tmp_path / "ringbuffer_seed0.json"))
    assert out["passed"] is False and "synthetic failure" in out["harness_error"]


def test_main_fails_on_fail_count(tmp_path, monkeypatch):
    monkeypatch.setitem(run_all.TESTS, "slicer", lambda n, seed: dict(runs=n, fails=1))
    assert run_all.main(["slicer", "--results-dir", str(tmp_path)]) == 1


def test_cli_exit_status(tmp_path):
    cmd = [sys.executable, os.path.join(ROOT, "stress", "run_all.py")]
    ok = subprocess.run(cmd + ["ringbuffer", "--n", "3", "--results-dir", str(tmp_path)], capture_output=True)
    assert ok.returncode == 0, ok.stderr
    bad = subprocess.run(cmd + ["no_such_test"], capture_output=True)
    assert bad.returncode == 2
