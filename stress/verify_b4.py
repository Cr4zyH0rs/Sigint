"""Check batch 4 audio against the published parameters it is meant to follow.

No SSTV/fax/ALE decoder is installed here (installing one from PyPI was not allowed), so each
check measures the on-air structure from the clean waveform (instantaneous frequency via the
Hilbert transform, scipy.signal.hilbert) and compares it with the spec values cited in
sigint/synth_b4.py. SITOR-B/NAVTEX audio is fldigi's own; its shift and baud are measured.

Usage: python stress/verify_b4.py N SEED [--no-fldigi-takes]  -> results/verify_b4_seed{SEED}.json
Exits 1 if any check fails (issue #14). --no-fldigi-takes skips the SITOR-B check, whose
fldigi WAVs (data/fldigi_tx/, regenerate with stress/record_fldigi.py) are not tracked in git;
the skip is recorded in the JSON, it does not count as a pass.
"""
import json, os, sys
import numpy as np
from scipy.signal import hilbert, welch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sigint import synth_b4 as b4, synth_fldigi
from sigint.synth import FS
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_common import Checks, cluster, symbol_s, tone_runs

REF_SSTV = "Dayton paper, sigint/synth_b4.py"
REF_WEFAX = "https://www.sigidwiki.com/wiki/WEFAX , https://www.qsl.net/5b4az/pkg/xwefax/xwefax.html"
REF_ALE = "MIL-STD-188-141A, https://www.wavecom.ch/content/ext/DecoderOnlineHelp/worddocuments/mil188141a.htm"
REF_NCDXF = "https://ncdxf.org/beacon/beaconschedule.html"
REF_SITORB = "https://www.sigidwiki.com/wiki/SITOR-B"

EXPECT_LINE_MS = {"Martin M1": 446.446, "Martin M2": 226.798, "Scottie S1": 428.22,
                  "Scottie S2": 277.692, "Robot 36": 150.0, "PD120": 508.48}
EXPECT_VIS = {k: v[0] for k, v in b4.SSTV_MODES.items()}


def inst_freq(x):
    a = hilbert(x)
    return np.diff(np.unwrap(np.angle(a))) * FS / (2 * np.pi)


def smooth(v, n):
    return np.convolve(v, np.ones(n) / n, mode="same")


def read_vis(f):
    """Decode the VIS byte: find the 30 ms 1200 Hz start bit after the 1900 Hz leader."""
    fs = smooth(f, 60)
    lead = np.flatnonzero(np.abs(fs - 1900) < 40)
    i = lead[0] + int(0.61 * FS)                     # 300 + 10 + 300 ms
    bits = [int(np.median(fs[i + int((0.03 * (k + 1) + 0.005) * FS): i + int((0.03 * (k + 2) - 0.005) * FS)]) < 1200)
            for k in range(8)]
    code = sum(b << k for k, b in enumerate(bits[:7]))
    return code, bits[7] == sum(bits[:7]) % 2


def line_period_ms(f, start):
    """Median spacing of 1200 Hz sync pulse starts."""
    sync = smooth(f[start:], 24) < 1300
    on = np.flatnonzero(np.diff(sync.astype(int)) == 1)
    d = np.diff(on) / FS * 1000
    d = d[d > 100]
    return float(np.median(d)) if len(d) else None


def check_sstv(rng, chk):
    out = []
    for mode in b4.SSTV_MODES:
        _, track = b4.sstv_transmission(rng, mode)
        x = b4.fm_tone(track)
        f = inst_freq(x)
        code, par = read_vis(f)
        lp = line_period_ms(f, int(0.91 * FS))
        exp = EXPECT_LINE_MS[mode] * (2 if mode == "PD120" else 1) / (2 if mode == "PD120" else 1)
        pix = f[int(1 * FS):]
        out.append(dict(mode=mode, vis=code, vis_ok=code == EXPECT_VIS[mode] and par,
                        line_ms=lp, line_ms_expected=exp,
                        line_ok=lp is not None and abs(lp - exp) < 1.0,
                        f_min=float(np.percentile(pix, 0.5)), f_max=float(np.percentile(pix, 99.5)),
                        total_s=len(track) / FS))
        chk.true(f"sstv {mode} VIS code {EXPECT_VIS[mode]} with even parity", out[-1]["vis_ok"],
                 measured=code, expected=EXPECT_VIS[mode], ref=REF_SSTV)
        chk.near(f"sstv {mode} line period ms", lp, exp, 1.0, REF_SSTV)
    return out


def check_wefax(rng, n, chk):
    res = []
    for _ in range(n):
        tr = b4.wefax_transmission(rng, 120, 576, lines=40)
        f = smooth(inst_freq(b4.fm_tone(tr)), 6)
        st = f[: 5 * FS]
        # start tone: count black->white transitions per second
        trans = np.sum(np.diff((st > 1900).astype(int)) == 1) / 5.0
        ph = f[5 * FS: 35 * FS]
        white = (ph > 1900).astype(float)
        ac = np.correlate(white - white.mean(), white - white.mean(), "full")[len(white) - 1:]
        lag = int(np.argmax(ac[int(0.3 * FS): int(0.7 * FS)])) + int(0.3 * FS)
        stop = f[-15 * FS: -10 * FS]
        trans_stop = np.sum(np.diff((stop > 1900).astype(int)) == 1) / 5.0
        res.append(dict(start_hz=float(trans), stop_hz=float(trans_stop), line_s=lag / FS,
                        black=float(np.percentile(f[35 * FS:-15 * FS], 1)),
                        white=float(np.percentile(f[35 * FS:-15 * FS], 99))))
    ok = all([chk.near("wefax start tone Hz", r["start_hz"], 300, 1, REF_WEFAX) &
              chk.near("wefax stop tone Hz", r["stop_hz"], 450, 1, REF_WEFAX) &
              chk.near("wefax line s (120 lpm)", r["line_s"], 0.5, 0.002, REF_WEFAX) &
              chk.near("wefax black Hz", r["black"], 1500, 25, REF_WEFAX) &
              chk.near("wefax white Hz", r["white"], 2300, 25, REF_WEFAX) for r in res])
    return dict(n=n, all_ok=ok, first=res[0])


def check_ale(rng, n, chk):
    errs, rates, syms, grids = [], [], [], []
    for _ in range(n):
        tr = b4.ale_burst(rng, 10)
        x = b4.fm_tone(tr)
        f = inst_freq(x)
        # measured from the audio, not from b4.ALE_SPS / b4.ALE_TONES (issue #14)
        t, runs = tone_runs(x, FS, 250, smooth_ms=1, min_run_ms=2)
        syms.append(symbol_s(runs, 0.004, 0.012))
        grids.append(cluster(t, 30))
        # sample each symbol centre and snap to nearest tone
        q = b4.ALE_SPS // 4   # middle half of each 8 ms symbol, away from the tone steps
        c = np.median(f[: len(f) // b4.ALE_SPS * b4.ALE_SPS].reshape(-1, b4.ALE_SPS)[:, q:-q], 1)
        errs.append(float(np.max(np.min(np.abs(c[:, None] - b4.ALE_TONES[None]), 1))))
        rates.append(len(tr) / FS / 10)
    sym_ms = 1000 * float(np.median([v for v in syms if v is not None])) if any(v is not None for v in syms) else None
    tones = cluster(np.concatenate([np.array(g) for g in grids]), 30)
    ok = all([chk.all_near("ale 8 tones 750..2500 Hz step 250", tones, 750 + 250 * np.arange(8), 10, REF_ALE),
              chk.near("ale worst symbol-centre tone error Hz", max(errs), 0, 10, REF_ALE),
              chk.near("ale symbol ms (125 Bd)", sym_ms, 8.0, 0.1, REF_ALE),
              chk.near("ale word s (3 x 49 symbols)", float(np.mean(rates)), 0.392, 1e-6, REF_ALE)])
    return dict(n=n, tones_measured_hz=[round(v, 1) for v in tones], max_tone_err_hz=max(errs),
                word_s=float(np.mean(rates)), symbol_ms=sym_ms, all_ok=ok)


def check_ncdxf(chk):
    out = []
    for call in b4.NCDXF_ORDER:
        env = b4._ncdxf_slot(call)
        on = env > 1e-4
        # last four key-down runs are the dashes
        edges = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
        runs = list(zip(edges[::2], edges[1::2]))[-4:]
        lens = [(b - a) / FS for a, b in runs]
        lv = [20 * np.log10(env[(a + b) // 2]) for a, b in runs]
        out.append(dict(call=call, dash_s=[round(v, 3) for v in lens],
                        level_db=[round(v, 1) for v in lv],
                        call_end_s=round(runs[0][0] / FS, 2)))
    ok = all([chk.all_near(f"ncdxf {o['call']} four 1 s dashes", o["dash_s"], [1.0] * 4, 0.02, REF_NCDXF) &
              chk.all_near(f"ncdxf {o['call']} dash levels dB", o["level_db"], [0, -10, -20, -30], 0.2, REF_NCDXF) &
              chk.between(f"ncdxf {o['call']} callsign ends s", o["call_end_s"], 0, 6, REF_NCDXF) for o in out])
    return dict(all_ok=ok, slots=out)


def check_sitorb(chk):
    out = []
    for split in ("train", "test"):
        for sub, x in synth_fldigi._takes(split, "sitorb"):
            # shift: the two strongest modes of the instantaneous-frequency histogram
            # that are > 120 Hz apart (fldigi's NAVTEX idle/phasing adds a mid peak)
            fi = smooth(inst_freq(x), 40)
            env = np.abs(hilbert(x))[1:]
            hist, e = np.histogram(fi[env > 0.3 * env.max()], bins=np.arange(200, 3000, 5))
            c = (e[:-1] + e[1:]) / 2
            k1 = int(np.argmax(hist))
            k2 = int(np.argmax(np.where(np.abs(c - c[k1]) > 120, hist, 0)))
            shift = abs(c[k2] - c[k1])
            # baud: spectrum of |d inst_freq| (symbol transitions) peaks at the baud rate
            fi = smooth(inst_freq(x[: 20 * FS]), 12)
            tr = np.abs(np.diff(np.sign(fi - (c[k1] + c[k2]) / 2)))  # slice at the mark/space midpoint
            ff, pp = welch(tr, fs=FS, nperseg=FS)
            sel = (ff > 50) & (ff < 200)
            baud = float(ff[sel][np.argmax(pp[sel])])
            out.append(dict(split=split, submode=sub, shift_hz=round(float(shift), 1), baud=baud))
    ok = all([chk.near(f"sitorb {o['split']} {o['submode']} shift Hz", o["shift_hz"], 170, 6, REF_SITORB) &
              chk.near(f"sitorb {o['split']} {o['submode']} baud", o["baud"], 100, 2, REF_SITORB) for o in out])
    return dict(all_ok=ok, takes=out)


def main(n, seed, fldigi_takes=True, exit=True):
    rng = np.random.default_rng(seed)
    chk = Checks()
    r = dict(sstv=check_sstv(rng, chk), wefax=check_wefax(rng, min(n, 10), chk), ale=check_ale(rng, n, chk),
             ncdxf=check_ncdxf(chk))
    r["sitorb"] = check_sitorb(chk) if fldigi_takes else dict(skipped="--no-fldigi-takes")
    return chk.finish(r, f"verify_b4_seed{seed}.json", print_limit=6000, exit=exit)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(int(args[0]), int(args[1]), fldigi_takes="--no-fldigi-takes" not in sys.argv)
