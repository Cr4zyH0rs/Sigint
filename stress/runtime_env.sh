# Sourced by the stress/*.sh runners (fixes GitHub issue #15). Shell twin of runtime_env.py.
# - XDG_RUNTIME_DIR: keep it only if owned by us with mode 0700 (XDG Base Directory spec,
#   https://specifications.freedesktop.org/basedir-spec/latest/#variables ); if unset, make a
#   private one with mktemp -d, which creates it with mode 0700
#   (https://www.gnu.org/software/coreutils/manual/html_node/mktemp-invocation.html ).
# - PULSE_SERVER defaults to $XDG_RUNTIME_DIR/pulse/native, PulseAudio's default socket
#   (https://www.freedesktop.org/wiki/Software/PulseAudio/Documentation/User/ServerStrings/ ).
# - SIGINT_STATE_DIR holds "seed done" markers so a rerun skips finished takes. Default
#   $XDG_STATE_HOME/sigint (~/.local/state/sigint), created with mode 0700.
if [ -n "${XDG_RUNTIME_DIR:-}" ]; then
  if [ ! -d "$XDG_RUNTIME_DIR" ] || [ -L "$XDG_RUNTIME_DIR" ] || [ ! -O "$XDG_RUNTIME_DIR" ] \
     || [ "$(stat -c %a "$XDG_RUNTIME_DIR" 2>/dev/null || stat -f %Lp "$XDG_RUNTIME_DIR")" != 700 ]; then
    echo "XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR must be a directory you own with mode 700" >&2
    exit 1
  fi
else
  XDG_RUNTIME_DIR="$(mktemp -d -t sigint-xdg-XXXXXXXX)"
fi
export XDG_RUNTIME_DIR
export PULSE_SERVER="${PULSE_SERVER:-unix:$XDG_RUNTIME_DIR/pulse/native}"
SIGINT_STATE_DIR="${SIGINT_STATE_DIR:-${XDG_STATE_HOME:-$HOME/.local/state}/sigint}"
mkdir -p -m 700 "$SIGINT_STATE_DIR"
export SIGINT_STATE_DIR
