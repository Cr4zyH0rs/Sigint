"""Monthly sigidwiki change monitor (user request 2026-11-22).

Fetches every page in [[Category:Signal]] from sigidwiki's Semantic MediaWiki `ask` API
(https://www.sigidwiki.com/api.php?action=ask, the same source as docs/ic7300_sigidwiki_signals.md)
with the Frequencies, Bandwidth, Modulation, Mode, ACF and Modification date properties, then
compares them with the last snapshot (data/sigidwiki_snapshot.json).

It reports:
  - signals added or removed,
  - changed listed parameters (frequency, bandwidth, modulation, mode, ACF),
  - pages edited since the last snapshot, with the ones this project models flagged (their prose
    may hold spec changes that the structured properties don't show),
  - whether each new or changed signal is receivable by the IC-7300 (0.03-74.8 MHz, <= 15 kHz,
    same rule as docs/ic7300_sigidwiki_signals.md).

It only reads sigidwiki; it never edits code. Usage:
  python stress/sigidwiki_monitor.py            # compare, write docs/sigidwiki_changes/YYYY-MM-DD.md
  python stress/sigidwiki_monitor.py --save     # ... and replace the snapshot
  python stress/sigidwiki_monitor.py --save --allow-shrink   # accept a much smaller signal list
Needs network access to www.sigidwiki.com (cloud environment "sigint").

Hardening (issue #12): API replies are validated (an `error` object or a wrong shape stops the
run instead of reading as "zero signals"); pagination needs strictly increasing offsets and is
capped in pages, bytes and signals; redirects may only stay on https://www.sigidwiki.com; a
snapshot that would shrink by more than 20 % is not saved without --allow-shrink; files are
written to a temp file and moved into place with os.replace; wiki titles, values and URLs are
escaped or checked before they go into the Markdown report, which is untrusted text.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SNAP = os.path.join(ROOT, "data", "sigidwiki_snapshot.json")
OUTDIR = os.path.join(ROOT, "docs", "sigidwiki_changes")
API = "https://www.sigidwiki.com/api.php"
ORIGIN = ("https", "www.sigidwiki.com")
PAGE_SIZE = 500
MAX_PAGES = 40            # 20,000 results; sigidwiki had ~600 signals in 2026-11
MAX_SIGNALS = 20000
MAX_BYTES = 32 * 2 ** 20  # per API reply
MAX_SHRINK = 0.2          # refuse to save a snapshot more than 20 % smaller than the last


class MonitorError(RuntimeError):
    """The wiki reply cannot be trusted as a complete signal list."""
PROPS = ["Frequencies", "Bandwidth", "Modulation", "Mode", "ACF", "Modification date"]
FIELDS = {"Frequencies": "freq_hz", "Bandwidth": "bw_hz", "Modulation": "modulation",
          "Mode": "mode", "ACF": "acf"}

# classifier label -> sigidwiki page(s) its generator or recordings were built from
MODELLED = {
    "ft8": ["FT8"], "cw": ["Morse Code (CW)"], "rtty": ["Radio Teletype (RTTY)"],
    "psk31": ["Phase Shift Keying (PSK)"], "ssb": ["Single Sideband Voice"],
    "ft4": ["FT4"], "js8": ["JS8"], "wspr": ["WSPR"], "jt65": ["JT65"], "jt9": ["JT9"],
    "fst4": ["FST4", "FST4W"], "q65": ["Q65"], "olivia": ["Olivia"], "contestia": ["Contestia"],
    "mfsk": ["Multi Frequency Shift Keying (MFSK)"], "thor": ["THOR"], "dominoex": ["DominoEX"],
    "mt63": ["MT63"], "hell": ["Hellschreiber"], "throb": ["THROB"],
    "sstv": ["Slow-Scan Television (SSTV)"], "wefax": ["WEFAX"],
    "ale": ["Automatic Link Establishment (2G ALE)"], "cw_beacon": ["Morse Code (CW)"],
    "sitorb": ["SITOR-B"], "stanag4285": ["STANAG 4285"],
    "mil110_serial": ["MIL-STD-188-110 Serial"],
    "mil110_16tone": ["MIL-STD-188-110 Appendix A 16-Tone"],
    "mil110_39tone": ["MIL-STD-188-110 Appendix B 39-Tone", "STANAG 4197"],
    "pactor1": ["PACTOR I"], "pactor2": ["PACTOR II"], "pactor3": ["PACTOR III"],
    "psk8": ["8PSK"], "fsq": ["FSQ"], "packet": ["PACKET"], "sitora": ["SITOR-A"],
    "ndb": ["Non-Directional Beacon (NDB)"], "selcal": ["ICAO Selcal"],
    "dsc": ["GMDSS Digital Selective Calling"], "ccir493": ["CCIR 493-4 Selcall"],
    "hfdl": ["High Frequency Data Link (HFDL)"], "msk144": ["MSK144"],
}
PAGE_TO_CLASSES: dict[str, list[str]] = {}
for _c, _ps in MODELLED.items():
    for _p in _ps:
        PAGE_TO_CLASSES.setdefault(_p, []).append(_c)


def _same_origin(url: str) -> bool:
    try:
        u = urllib.parse.urlsplit(url)
        return (u.scheme, u.hostname) == ORIGIN and u.port in (None, 443)
    except ValueError:  # e.g. a non-numeric port
        return False


class _OriginRedirects(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only if it stays on https://www.sigidwiki.com."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _same_origin(newurl):
            raise MonitorError(f"redirect to another origin refused: {newurl!r}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_OriginRedirects)


def _get(params: dict) -> dict:
    url = API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "sigint-monitor/1.0 (signal-ID research)"})
    for attempt in range(4):
        try:
            with _OPENER.open(req, timeout=60) as r:
                body = r.read(MAX_BYTES + 1)
            if len(body) > MAX_BYTES:
                raise MonitorError(f"API reply larger than {MAX_BYTES} bytes")
            data = json.loads(body)
            break
        except MonitorError:
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError):
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    if not isinstance(data, dict):
        raise MonitorError(f"API reply is {type(data).__name__}, not an object")
    if "error" in data:  # MediaWiki API error object (https://www.mediawiki.org/wiki/API:Errors_and_warnings)
        e = data["error"]
        raise MonitorError(f"API error: {e.get('code') if isinstance(e, dict) else e}")
    return data


def fetch() -> dict:
    out, offset = {}, 0
    for _page in range(MAX_PAGES):
        q = "[[Category:Signal]]" + "".join(f"|?{p}" for p in PROPS) + f"|limit={PAGE_SIZE}|offset={offset}"
        r = _get(dict(action="ask", query=q, format="json"))
        query = r.get("query")
        if not isinstance(query, dict):
            raise MonitorError("API reply has no 'query' object")
        results = query.get("results")
        if results in (None, []):   # Semantic MediaWiki sends [] for an empty page
            results = {}
        if not isinstance(results, dict):
            raise MonitorError(f"'results' is {type(results).__name__}, not an object")
        for title, v in results.items():
            if not isinstance(v, dict):
                raise MonitorError(f"result {title!r} is not an object")
            po = v.get("printouts") or {}
            if not isinstance(po, dict):
                po = {}
            url = v.get("fullurl")
            row = {"url": url if isinstance(url, str) and _same_origin(url) else None}
            for p, k in FIELDS.items():
                xs = po.get(p, [])
                row[k] = sorted(str(x) for x in (xs if isinstance(xs, list) else [xs]))
            md = po.get("Modification date") or []
            row["modified"] = str(md[0].get("timestamp") if md and isinstance(md[0], dict) else (md[0] if md else ""))
            out[str(title)] = row
        if len(out) > MAX_SIGNALS:
            raise MonitorError(f"more than {MAX_SIGNALS} signals")
        nxt = r.get("query-continue-offset")
        if not nxt:
            return out
        if not isinstance(nxt, int) or nxt <= offset:
            # a repeated offset made the old loop run forever (0, 500, 500, 500 ...)
            raise MonitorError(f"continue offset {nxt!r} does not move past {offset}")
        offset = nxt
        time.sleep(1)
    raise MonitorError(f"more than {MAX_PAGES} pages")


def _num(xs):
    v = []
    for x in xs:
        try:
            v.append(float(x))
        except ValueError:
            pass
    return v


def receivable(row) -> bool:
    f, bw = _num(row.get("freq_hz", [])), _num(row.get("bw_hz", []))
    in_range = any(30e3 <= x <= 74.8e6 for x in f) or (len(f) >= 2 and min(f) <= 74.8e6 and max(f) >= 30e3)
    fits = (min(bw) <= 15000) if bw else True
    return in_range and fits


def compare(old: dict, new: dict) -> dict:
    added = sorted(set(new) - set(old))
    removed = sorted(set(old) - set(new))
    changed, edited = {}, []
    for t in sorted(set(old) & set(new)):
        d = {k: (old[t].get(k), new[t].get(k)) for k in FIELDS.values() if old[t].get(k) != new[t].get(k)}
        if d:
            changed[t] = d
        if new[t].get("modified") and new[t].get("modified") != old[t].get("modified"):
            edited.append(t)
    return dict(added=added, removed=removed, changed=changed, edited=edited)


_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()<>#+!|~-])")


def md(text) -> str:
    """Escape wiki text for Markdown: backslash every CommonMark punctuation character that can
    start markup (https://spec.commonmark.org/0.31.2/#backslash-escapes), and put newlines
    on one line so a title cannot open a new list item or heading."""
    return _MD_SPECIAL.sub(r"\\\1", " ".join(str(text).split()))


def page_url(title: str, url: str | None = None) -> str:
    """https://www.sigidwiki.com URL for a page; any other given URL is ignored."""
    if url and _same_origin(url):
        u = urllib.parse.urlsplit(url)
        return urllib.parse.urlunsplit(("https", "www.sigidwiki.com",
                                        urllib.parse.quote(urllib.parse.unquote(u.path), safe="/:_(),.-~%"),
                                        urllib.parse.quote(urllib.parse.unquote(u.query), safe="=&"), ""))
    return "https://www.sigidwiki.com/wiki/" + urllib.parse.quote(title.replace(" ", "_"), safe="_(),.-~:")


def report(diff: dict, new: dict, old_date: str, today: str) -> str:
    L = [f"# sigidwiki changes, {old_date} to {today}", "",
         f"Source: sigidwiki Semantic MediaWiki ask API, [[Category:Signal]] ({len(new)} signals today).",
         "Titles and values below are copied from the wiki and escaped; treat them as untrusted text.", ""]
    def link(t):
        u = page_url(t, new.get(t, {}).get("url"))
        tag = f" — **modelled: {', '.join(PAGE_TO_CLASSES[t])}**" if t in PAGE_TO_CLASSES else ""
        rx = "" if t not in new else (" (IC-7300 can receive)" if receivable(new[t]) else " (outside IC-7300 range)")
        return f"[{md(t)}](<{u}>){rx}{tag}"
    L += [f"## New signals ({len(diff['added'])})", ""] + [f"- {link(t)}" for t in diff["added"]] + [""]
    L += [f"## Removed signals ({len(diff['removed'])})", ""] + [f"- {md(t)}" for t in diff["removed"]] + [""]
    L += [f"## Changed listed parameters ({len(diff['changed'])})", ""]
    for t, d in diff["changed"].items():
        L.append(f"- {link(t)}")
        for k, (a, b) in d.items():
            L.append(f"  - {k}: {md(a)} → {md(b)}")
    L += ["", f"## Pages edited ({len(diff['edited'])}; modelled ones first)", ""]
    ed = sorted(diff["edited"], key=lambda t: (t not in PAGE_TO_CLASSES, t))
    L += [f"- {link(t)}" for t in ed] + [""]
    return "\n".join(L)


def write_atomic(path: str, text: str):
    """Write via a temp file in the same folder and os.replace, so a crash never leaves a
    truncated snapshot or report (https://docs.python.org/3/library/os.html#os.replace)."""
    d = os.path.dirname(path) or "."
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def check_shrink(old: dict, new: dict, allow: bool = False):
    if not new:
        raise MonitorError("the wiki returned no signals; snapshot kept")
    if old and not allow and len(new) < (1 - MAX_SHRINK) * len(old):
        raise MonitorError(f"signal list shrank from {len(old)} to {len(new)} (> {MAX_SHRINK:.0%}); "
                           "snapshot kept, rerun with --allow-shrink if this is real")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    save = "--save" in argv
    allow_shrink = "--allow-shrink" in argv
    new = fetch()
    today = dt.date.today().isoformat()
    if os.path.exists(SNAP):
        with open(SNAP, encoding="utf-8") as f:
            snap = json.load(f)
        old, old_date = snap["signals"], snap["date"]
    else:
        old, old_date = {}, "(no snapshot)"
    check_shrink(old, new, allow_shrink)
    diff = compare(old, new) if old else dict(added=[], removed=[], changed={}, edited=[])
    path = os.path.join(OUTDIR, f"{today}.md")
    if old:
        write_atomic(path, report(diff, new, old_date, today))
    touched = (set(diff["changed"]) | set(diff["edited"])) & set(PAGE_TO_CLASSES)
    summary = dict(date=today, since=old_date, n_signals=len(new), added=len(diff["added"]),
                   removed=len(diff["removed"]), changed=len(diff["changed"]), edited=len(diff["edited"]),
                   modelled_pages_touched=sorted(touched),
                   new_receivable=[t for t in diff["added"] if receivable(new[t])],
                   report=os.path.relpath(path, ROOT) if old else None)
    if save or not old:
        write_atomic(SNAP, json.dumps(dict(date=today, source=API, signals=new), indent=1, sort_keys=True))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    try:
        main()
    except MonitorError as e:
        print(f"sigidwiki_monitor: {e}", file=sys.stderr)
        sys.exit(2)
