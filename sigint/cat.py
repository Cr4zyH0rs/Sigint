"""Live dial frequency and mode from the rig over CAT, through Hamlib's rigctld (issue #8).

Run rigctld next to the pipeline, e.g. for an IC-7300 on USB (Hamlib model 3073):
    rigctld -m 3073 -r /dev/ttyUSB0 -s 115200
and start the pipeline with --rigctld localhost:4532. Each window then gets the dial frequency
and mode read when it is processed, instead of a fixed --dial-hz.

Protocol: rigctld's plain-text TCP commands "f" (get_freq, reply: Hz) and "m" (get_mode,
reply: mode then passband in Hz, one per line); an error reply is "RPRT -n".
(rigctld(1): https://hamlib.sourceforge.net/html/rigctld.1.html, rigctl(1) command list:
https://hamlib.sourceforge.net/html/rigctl.1.html)
"""
from __future__ import annotations

import logging
import socket

log = logging.getLogger("sigint")

# Hamlib mode names (rig.h rmode_t, rig_strrmode) -> sideband for RF = dial +/- audio offset
UPPER = {"USB", "PKTUSB", "RTTY", "CW", "USBD1", "USBD2", "USBD3"}
LOWER = {"LSB", "PKTLSB", "RTTYR", "CWR"}


def sideband(mode: str | None) -> int | None:
    """+1 for upper-sideband modes, -1 for lower, None when audio offset does not map to RF
    linearly (AM, FM, ...), so the band-plan step must be skipped."""
    if mode is None:
        return None
    m = mode.upper()
    return 1 if m in UPPER else -1 if m in LOWER else None


class Rigctld:
    def __init__(self, host="localhost", port=4532, timeout=1.0):
        self.addr, self.timeout = (host, int(port)), timeout
        self.sock = None
        self._buf = b""

    def _cmd(self, cmd: str, lines: int) -> list[str]:
        for attempt in range(2):   # reconnect once if rigctld was restarted
            try:
                if self.sock is None:
                    self.sock = socket.create_connection(self.addr, timeout=self.timeout)
                    self._buf = b""
                self.sock.sendall((cmd + "\n").encode())
                out = []
                while len(out) < lines:
                    while b"\n" not in self._buf:
                        chunk = self.sock.recv(4096)
                        if not chunk:
                            raise ConnectionError("rigctld closed the connection")
                        self._buf += chunk
                    line, self._buf = self._buf.split(b"\n", 1)
                    s = line.decode(errors="replace").strip()
                    if s.startswith("RPRT"):
                        raise RuntimeError(f"rigctld {cmd!r}: {s}")
                    out.append(s)
                return out
            except (OSError, ConnectionError):
                self.close()
                if attempt:
                    raise
        raise AssertionError("unreachable")

    def freq(self) -> float:
        return float(self._cmd("f", 1)[0])

    def mode(self) -> tuple[str, int]:
        m, pb = self._cmd("m", 2)
        return m, int(float(pb))

    def read(self) -> tuple[float | None, str | None]:
        """(dial Hz, mode) or (None, None) if the rig can't be read; never raises."""
        try:
            return self.freq(), self.mode()[0]
        except Exception as e:
            log.warning("CAT read failed: %s: %s", type(e).__name__, e)
            return None, None

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None
