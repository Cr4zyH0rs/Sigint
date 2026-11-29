"""Private runtime directory for the PulseAudio test rig (fixes GitHub issue #15).

The stress scripts used to hard-code XDG_RUNTIME_DIR=/tmp/xdg. On a shared host another
local user could create /tmp/xdg first and own the PulseAudio socket. This module:

- keeps an existing XDG_RUNTIME_DIR only if it is a real directory owned by this user with
  no group/other permissions (the XDG Base Directory spec requires owner-only 0700:
  https://specifications.freedesktop.org/basedir-spec/latest/#variables );
- otherwise, if none is set, makes a fresh private one with tempfile.mkdtemp, which creates
  the directory "readable, writable, and searchable only by the creating user ID"
  (https://docs.python.org/3/library/tempfile.html#tempfile.mkdtemp );
- points PULSE_SERVER at $XDG_RUNTIME_DIR/pulse/native, PulseAudio's default socket path
  (https://www.freedesktop.org/wiki/Software/PulseAudio/Documentation/User/ServerStrings/ ).

Start the null-sink PulseAudio server with the same XDG_RUNTIME_DIR (see README).
"""
from __future__ import annotations

import os
import stat
import tempfile


def check_private(path: str) -> None:
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode):
        raise RuntimeError(f"XDG_RUNTIME_DIR {path!r} is not a directory (or is a symlink)")
    if st.st_uid != os.getuid():
        raise RuntimeError(f"XDG_RUNTIME_DIR {path!r} is owned by uid {st.st_uid}, not {os.getuid()}")
    if st.st_mode & 0o077:
        raise RuntimeError(f"XDG_RUNTIME_DIR {path!r} has mode {oct(st.st_mode & 0o777)}; need 0700")


def setup() -> str:
    d = os.environ.get("XDG_RUNTIME_DIR")
    if d:
        check_private(d)
    else:
        d = tempfile.mkdtemp(prefix="sigint-xdg-")
        os.environ["XDG_RUNTIME_DIR"] = d
    os.environ.setdefault("PULSE_SERVER", "unix:" + os.path.join(d, "pulse", "native"))
    return d
