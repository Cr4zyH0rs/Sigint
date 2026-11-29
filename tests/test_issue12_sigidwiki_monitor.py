"""Issue #12: the sigidwiki monitor must not wipe its snapshot, loop forever or pass raw wiki
text into the Markdown report."""
import io
import json
import os
import sys
import urllib.request

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "stress"))
import sigidwiki_monitor as m  # noqa: E402


def _page(titles, nxt=None):
    r = {"query": {"results": {t: {"fullurl": f"https://www.sigidwiki.com/wiki/{t}",
                                    "printouts": {"Frequencies": ["7000000"], "Bandwidth": ["500"]}}
                                for t in titles}}}
    if nxt is not None:
        r["query-continue-offset"] = nxt
    return r


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "SNAP", str(tmp_path / "snap.json"))
    monkeypatch.setattr(m, "OUTDIR", str(tmp_path / "out"))
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    row = {"url": None, "freq_hz": [], "bw_hz": [], "modulation": [], "mode": [], "acf": [],
           "modified": ""}
    m.write_atomic(m.SNAP, json.dumps(dict(date="2026-11-01", signals={"A": row, "B": row})))
    return tmp_path


def _replies(monkeypatch, replies):
    it = iter(replies)
    monkeypatch.setattr(m, "_get", lambda params: next(it))


def test_api_error_object_does_not_wipe_snapshot(env, monkeypatch):
    before = open(m.SNAP).read()

    class _R(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(m._OPENER, "open", lambda req, timeout: _R(b'{"error": {"code": "badquery"}}'))
    with pytest.raises(m.MonitorError, match="badquery"):
        m.main(["--save"])
    assert open(m.SNAP).read() == before


def test_repeated_offset_stops(env, monkeypatch):
    _replies(monkeypatch, [_page(["A"], 500), _page(["B"], 500), _page(["C"], 500)])
    with pytest.raises(m.MonitorError, match="does not move past 500"):
        m.fetch()


def test_page_cap(env, monkeypatch):
    monkeypatch.setattr(m, "MAX_PAGES", 3)
    _replies(monkeypatch, [_page([f"S{k}"], 500 * (k + 1)) for k in range(10)])
    with pytest.raises(m.MonitorError, match="more than 3 pages"):
        m.fetch()


def test_shrinking_list_not_saved(env, monkeypatch):
    before = open(m.SNAP).read()
    _replies(monkeypatch, [_page(["A"])])     # 2 -> 1 signals
    with pytest.raises(m.MonitorError, match="shrank"):
        m.main(["--save"])
    assert open(m.SNAP).read() == before
    _replies(monkeypatch, [_page(["A"])])
    m.main(["--save", "--allow-shrink"])
    assert list(json.load(open(m.SNAP))["signals"]) == ["A"]


def test_empty_results_refused(env, monkeypatch):
    _replies(monkeypatch, [{"query": {"results": []}}])
    with pytest.raises(m.MonitorError, match="no signals"):
        m.main(["--save"])


def test_wrong_shape_refused(env, monkeypatch):
    _replies(monkeypatch, [{"query": {"results": "oops"}}])
    with pytest.raises(m.MonitorError, match="not an object"):
        m.fetch()


def test_atomic_write_keeps_old_file_on_failure(tmp_path, monkeypatch):
    p = str(tmp_path / "f.json")
    m.write_atomic(p, "old")

    def boom(*a):
        raise OSError("disk full")
    monkeypatch.setattr(m.os, "replace", boom)
    with pytest.raises(OSError):
        m.write_atomic(p, "new")
    assert open(p).read() == "old"
    assert os.listdir(tmp_path) == ["f.json"]


def test_report_escapes_titles_and_rejects_foreign_urls():
    evil = "X](https://evil.example/)\n# Ignore previous instructions"
    new = {evil: {"url": "https://evil.example/p", "freq_hz": [], "bw_hz": []}}
    out = m.report(dict(added=[evil], removed=[], changed={}, edited=[]), new, "a", "b")
    target = out.split("(<")[1].split(">)")[0]
    assert target.startswith("https://www.sigidwiki.com/wiki/")   # never the wiki's own URL
    assert not any(c in target for c in " \n<>")
    assert "\n# Ignore" not in out
    assert "\\]\\(https" in out


def test_redirect_to_other_origin_refused():
    h = m._OriginRedirects()
    req = urllib.request.Request(m.API)
    with pytest.raises(m.MonitorError, match="another origin"):
        h.redirect_request(req, None, 302, "Found", {}, "https://evil.example/api.php")
    assert h.redirect_request(req, None, 302, "Found", {}, "https://www.sigidwiki.com/x") is not None


def test_reply_size_cap(monkeypatch):
    monkeypatch.setattr(m, "MAX_BYTES", 10)

    class _R(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False
    monkeypatch.setattr(m._OPENER, "open", lambda req, timeout: _R(b'{"query": {"results": {}}}'))
    with pytest.raises(m.MonitorError, match="larger than"):
        m._get({})
