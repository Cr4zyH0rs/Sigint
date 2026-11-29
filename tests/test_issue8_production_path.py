"""Issue #8: live CAT dial/mode (rigctld), sideband-aware band plan, per-step provenance."""
import json
import socket
import sqlite3
import threading

import numpy as np
import pytest

from sigint import bandplan, cat
from sigint import pipeline as pl
from sigint.db import Log


class _FakeRigctld:
    """Minimal rigctld: answers "f" and "m" like Hamlib's plain-text protocol."""

    def __init__(self, freq="14074000", mode=("PKTUSB", "3000"), fail_mode=False):
        self.freq, self.mode, self.fail_mode = freq, mode, fail_mode
        self.srv = socket.socket()
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(4)
        self.port = self.srv.getsockname()[1]
        self.conns = 0
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                c, _ = self.srv.accept()
            except OSError:
                return
            self.conns += 1
            threading.Thread(target=self._client, args=(c,), daemon=True).start()

    def _client(self, c):
        f = c.makefile("rwb")
        for line in f:
            cmd = line.strip()
            if cmd == b"f":
                f.write(self.freq.encode() + b"\n")
            elif cmd == b"m":
                f.write(b"RPRT -11\n" if self.fail_mode else
                        ("\n".join(self.mode) + "\n").encode())
            else:
                f.write(b"RPRT -4\n")
            f.flush()

    def close(self):
        self.srv.close()


def test_rigctld_reads_freq_and_mode():
    srv = _FakeRigctld()
    r = cat.Rigctld("127.0.0.1", srv.port)
    assert r.read() == (14074000.0, "PKTUSB")
    srv.freq = "7074000"
    assert r.read() == (7074000.0, "PKTUSB")   # same connection, new value
    assert srv.conns == 1
    r.close()
    srv.close()


def test_rigctld_error_reply_and_no_server_do_not_raise():
    srv = _FakeRigctld(fail_mode=True)
    assert cat.Rigctld("127.0.0.1", srv.port).read() == (None, None)
    srv.close()
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()   # nothing listens here
    assert cat.Rigctld("127.0.0.1", port, timeout=0.2).read() == (None, None)


def test_sideband():
    assert cat.sideband("USB") == 1 and cat.sideband("pktusb") == 1
    assert cat.sideband("LSB") == -1 and cat.sideband("CWR") == -1
    assert cat.sideband("FM") is None and cat.sideband("AM") is None


def test_bandplan_uses_sideband():
    classes = ["ft8", "js8"]
    p = [0.6, 0.4]
    # USB at 14.074 MHz + 1500 Hz is on the FT8 plan; JS8 (14.078) is not
    assert bandplan.reweight(p, classes, 14.074e6, 1500, 1)[0] == "ft8"
    # LSB: RF = 14.078 MHz + 3000 - 1500 = 14.0795 MHz, on JS8's plan, off FT8's
    assert bandplan.reweight(p, classes, 14.078e6 + 3000, 1500, -1)[0] == "js8"
    # FM/AM: no prior at all
    lab, conf, q = bandplan.reweight(p, classes, 14.078e6, 1500, None)
    assert lab == "ft8" and np.allclose(q, p)


class _Clf:
    classes = ["ft8", "js8"]

    def featurize(self, x):
        return x

    def predict(self, spec):
        return "ft8", 0.8, np.array([0.8, 0.2])


def _window():
    rng = np.random.default_rng(8)
    t = np.arange(180000) / 12000
    return (0.1 * np.sin(2 * np.pi * 1500 * t) + 0.01 * rng.standard_normal(t.size)).astype(np.float32)


def test_process_records_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(pl.features, "occupancy_for", lambda label, x: (1500.0, 50.0, 20.0))
    db = tmp_path / "w.sqlite"
    p = pl.Pipeline(_Clf(), Log(str(db)), None, min_conf=0.5)
    r = p.process(_window(), 15.0, 14.078e6, "USB")   # JS8 frequency
    assert (r.clf_label, r.label) == ("ft8", "js8")
    assert r.steps == ["bandplan:ft8->js8"]
    r2 = p.process(_window(), 30.0, 14.078e6, "FM")    # no prior on FM
    assert r2.label == "ft8" and r2.steps == []
    rows = sqlite3.connect(db).execute(
        "SELECT label, clf_label, clf_confidence, steps, dial_source, rig_mode, dial_hz "
        "FROM windows ORDER BY utc_start").fetchall()
    assert rows[0][:2] == ("js8", "ft8") and rows[0][2] == pytest.approx(0.8)
    assert json.loads(rows[0][3]) == ["bandplan:ft8->js8"]
    assert rows[0][4:] == ("cat", "USB", 14.078e6)
    assert rows[1][4:6] == ("cat", "FM")


def test_cli_dial_source_and_confidence_step(tmp_path, monkeypatch):
    monkeypatch.setattr(pl.features, "occupancy_for", lambda label, x: (1500.0, 50.0, 20.0))
    p = pl.Pipeline(_Clf(), Log(str(tmp_path / "w.sqlite")), None, dial_hz=14.074e6, min_conf=0.99)
    # on FT8's plan the prior lifts ft8 from 0.8 to 0.976, still under 0.99
    r = p.process(_window(), 15.0)
    assert r.label == pl.UNKNOWN and r.steps == ["confidence:ft8->unknown"]
    row = sqlite3.connect(tmp_path / "w.sqlite").execute(
        "SELECT dial_source, rig_mode FROM windows").fetchone()
    assert row == ("cli", None)


def test_poll_once_reads_cat_each_window(tmp_path, monkeypatch):
    monkeypatch.setattr(pl.features, "occupancy_for", lambda label, x: (1500.0, 50.0, 20.0))
    monkeypatch.setattr(pl.slicer, "slice_window_status", lambda c, t: (_window(), "ok"))

    class _Cat:
        n = 0

        def read(self):
            self.n += 1
            return (14.078e6, "USB") if self.n == 1 else (None, None)

    class _Cap:
        fs = 12000

    p = pl.Pipeline(_Clf(), Log(str(tmp_path / "w.sqlite")), None, min_conf=0.5, cat=_Cat())
    p._last = 0.0
    out = p.poll_once(_Cap(), 15 * 3 + 1)   # windows 15 and 30 are due
    assert [r.label for r in out] == ["js8", "ft8"]   # second read failed: no dial, no prior
    rows = sqlite3.connect(tmp_path / "w.sqlite").execute(
        "SELECT dial_source FROM windows ORDER BY utc_start").fetchall()
    assert rows == [("cat",), (None,)]


def test_old_database_is_migrated(tmp_path):
    db = tmp_path / "old.sqlite"
    c = sqlite3.connect(db)
    c.execute("CREATE TABLE windows(id INTEGER PRIMARY KEY, utc_start REAL NOT NULL, label TEXT, "
              "confidence REAL, probs TEXT, freq_hz REAL, bw_hz REAL, snr_db REAL, dial_hz REAL)")
    c.execute("INSERT INTO windows(utc_start,label) VALUES(1.0,'cw')")
    c.commit()
    c.close()
    Log(str(db)).log_window(2.0, "ft8", 0.9, [0.9], clf_label="ft8", steps=[])
    cols = {r[1] for r in sqlite3.connect(db).execute("PRAGMA table_info(windows)")}
    assert {"clf_label", "clf_confidence", "steps", "dial_source", "rig_mode"} <= cols
    assert sqlite3.connect(db).execute("SELECT count(*) FROM windows").fetchone()[0] == 2
