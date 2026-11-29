"""Batch 8 checks on clean generator audio against the published specs (see sigint/synth_b8.py).
Usage: python stress/verify_b8.py -> results/verify_b8_seed8.json. Exits 1 if any check fails
(issue #14). Needs tools/freedv_tx_min (gcc -O2 -o tools/freedv_tx_min tools/freedv_tx_min.c -lcodec2)."""
import json, os, sys
import numpy as np
from scipy.signal import welch, find_peaks
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sigint import synth_b8 as b8
from sigint.synth import FS
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_common import Checks

RFDMDV = "https://www.sigidwiki.com/wiki/Frequency_Division_Multiplex_Digital_Voice_(FDMDV)"
RCOH = "https://www.sigidwiki.com/wiki/FreeDV_COHPSK"
RFDV = "https://github.com/drowe67/codec2/blob/main/README_freedv.md"
RRPR = "https://www.sigidwiki.com/wiki/Robust_PACKET , https://wavecom.ch/content/pdf/advanced_protocol_robust-packet.pdf"
RDTMF = "https://en.wikipedia.org/wiki/Dual-tone_multi-frequency_signaling , https://www.sigidwiki.com/wiki/Dual_Tone_Multi_Frequency_(DTMF)"
# Independent copy of the DTMF table (Wikipedia / ITU-T Q.23), not the generator's lists
DTMF_ROW_HZ = (697, 770, 852, 941)
DTMF_COL_HZ = (1209, 1336, 1477, 1633)

def obw99(x, fs=FS):
    f, p = welch(x, fs, nperseg=8192); c = np.cumsum(p) / p.sum()
    return float(f[np.searchsorted(c, 0.995)] - f[np.searchsorted(c, 0.005)]), f, p

def carriers(f, p, lo, hi, min_hz):
    m = (f > lo) & (f < hi); db = 10 * np.log10(p[m] + 1e-30)
    k, _ = find_peaks(db, distance=max(1, int(min_hz / (f[1] - f[0]))), prominence=3)
    return f[m][k]

def two_strongest(seg):
    """Frequencies of the two strongest separate spectral peaks of a tone burst (no table used)."""
    F = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 1 << 15))
    fr = np.fft.rfftfreq(1 << 15, 1 / FS)
    pk, _ = find_peaks(F, distance=int(60 / (fr[1] - fr[0])))
    return sorted(float(v) for v in fr[pk[np.argsort(F[pk])[-2:]]])


def main(exit=True):
    chk = Checks()
    out = {}
    for mode, exp, ref, lo, hi in [
            ("1600", "14 DQPSK carriers 75 Hz apart + centre pilot, 1.125-1.3 kHz", RFDMDV, 1125, 1300),
            # 700C/D/E: the published widths are nominal; a 99% figure also counts the roll-off
            # (docs/batch8_results.md), so the window is the nominal width -10 % / +20 %
            ("700C", "14 carriers, 1.5 kHz", RCOH, 1350, 1800),
            ("700D", "17 carriers, 1.0 kHz", RFDV, 900, 1200),
            ("700E", "21 carriers, 1.5 kHz", RFDV, 1350, 1800)]:
        x = b8.freedv_audio(mode, 60, 7)
        bw, f, p = obw99(x)
        cen = float((f * p).sum() / p.sum())
        out["freedv" + mode] = dict(obw99_hz=round(bw), centroid_hz=round(cen), expected=exp)
        chk.between(f"freedv {mode} 99% bandwidth Hz", bw, lo, hi, ref)
        chk.near(f"freedv {mode} spectral centre Hz (codec2 centre 1500 Hz)", cen, 1500, 50, ref)
    # FDMDV pilot: strongest line, at 2x carrier power near the centre (8192-point welch, 1.5 Hz bins)
    x = b8.freedv_audio("1600", 60, 7)
    f, p = welch(x, FS, nperseg=8192)
    out["freedv1600"]["strongest_line_hz"] = round(float(f[np.argmax(p)]), 1)
    chk.near("freedv 1600 pilot (strongest line) Hz", out["freedv1600"]["strongest_line_hz"], 1500, 20, RFDMDV)

    rng = np.random.default_rng(8)
    for q in (False, True):
        x = b8.rpr_packet(rng, 20, q, 1500.0)
        bw, f, p = obw99(x)
        # DBPSK: x^2 removes the 0/pi phase steps -> a line at 2 f_k per carrier; DQPSK: x^4 -> 4 f_k
        pw = 4 if q else 2
        f2, p2 = welch(x ** pw, FS, nperseg=1 << 14)
        pk = carriers(f2, p2, pw * 1250, pw * 1750, pw * 40) / pw
        name = "rpr_" + ("qpsk" if q else "bpsk")
        r = dict(obw99_hz=round(bw), expected="8 carriers, 60 Hz, centre 1500 Hz, 500 Hz")
        chk.near(f"{name} 99% bandwidth Hz", bw, 500, 30, RRPR)
        if not q:   # the x^4 lines for DQPSK are buried in cross-products; same carrier grid code
            r.update(carriers_hz=[round(v) for v in pk], spacing_hz=round(float(np.median(np.diff(pk))), 1))
            chk.true("rpr 8 carriers", len(pk) == 8, measured=len(pk), expected=8, ref=RRPR)
            chk.near("rpr carrier spacing Hz", float(np.median(np.diff(pk))), 60, 0.5, RRPR)
            chk.near("rpr carrier-grid centre Hz", float(np.mean(pk)), 1500, 2, RRPR)
        out[name] = r
    # (the old "rpr_preamble_ms" field was 8 / RPR_BAUD, a generator constant, not a measurement;
    # removed for issue #14)

    # DTMF: each burst's two strongest peaks must be one row and one column tone of the table,
    # within the ITU-T Q.23 1.5 % frequency tolerance
    x, meta = b8.gen_dtmf(np.random.default_rng(3), 200.0)
    from scipy.signal import hilbert
    a = np.convolve(np.abs(hilbert(x)), np.ones(30) / 30, "same")
    env = a > 0.3 * a.max()
    edges = np.flatnonzero(np.diff(env.astype(int)))
    pairs, durs = [], []
    for i, (a, b) in enumerate(zip(edges[::2], edges[1::2])):
        lo, hi = two_strongest(x[a:b])
        rr = min(DTMF_ROW_HZ, key=lambda h: abs(h - lo))
        cc = min(DTMF_COL_HZ, key=lambda h: abs(h - hi))
        chk.true(f"dtmf digit {i}: one row + one column tone within 1.5 %",
                 abs(lo - rr) <= 0.015 * rr and abs(hi - cc) <= 0.015 * cc,
                 measured=[round(lo, 1), round(hi, 1)], expected=[rr, cc], ref=RDTMF)
        pairs.append((round(lo, 1), round(hi, 1)))
        durs.append(round((b - a) / FS * 1000))
    chk.true("dtmf at least 3 digits", len(pairs) >= 3, measured=len(pairs), expected=">= 3", ref=RDTMF)
    # one keying profile per call: tone lengths agree within 5 ms (2.5 ms envelope smoothing),
    # and sit in sigidwiki's 20-1000 ms range; manual keying varies, so it is not checked
    if meta["submode"] != "manual" and durs:
        chk.true("dtmf tone lengths equal within 5 ms", max(durs) - min(durs) <= 5, measured=durs[:6],
                 expected="equal", ref=RDTMF)
        chk.between("dtmf tone ms", float(np.median(durs)), 18, 1005, RDTMF)
    out["dtmf"] = dict(profile=meta["submode"], n_digits=len(pairs), pairs=pairs[:6], tone_ms=durs[:6],
                       expected="row 697/770/852/941 + column 1209/1336/1477/1633 Hz; timing per profile")
    return chk.finish(out, "verify_b8_seed8.json", exit=exit)


if __name__ == "__main__":
    main()
