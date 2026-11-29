"""Measure batch 6 audio against the published parameters (sigint/synth_b6.py docstring).
Clean (noise-free) waveforms; also frequency/bandwidth estimates at 0..15 dB.
Usage: python stress/verify_b6.py N SEED -> results/verify_b6_seed{SEED}.json
Exits 1 if any check fails (issue #14). FSQ tones, IFK repeats and symbol length are measured from
the audio (verify_common.tone_runs), not from the generator's tone list."""
import json, os, sys
import numpy as np
from scipy.signal import welch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sigint import synth_b6 as b6, synth, features
from sigint.synth import FS
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_b5 import obw99, acf_peak_ms, tone_grid, burst_lengths, env_period
from verify_common import Checks, cluster, symbol_s, tone_runs

RFSQ = "https://www.qsl.net/zl1bpu/MFSK/FSQweb.htm , https://www.sigidwiki.com/wiki/FSQ"
RPKT = "https://www.sigidwiki.com/wiki/PACKET"
RSIA = "https://www.sigidwiki.com/wiki/SITOR-A , https://cartoonman.github.io/Shoc/sitora.htm"
RNDB = "https://www.sigidwiki.com/wiki/Non-Directional_Beacon_(NDB)"


def main(n, seed, exit=True):
    rng = np.random.default_rng(seed)
    out = {}
    chk = Checks()
    # FSQ: tone grid spacing and count, symbol rate from instantaneous-frequency changes
    tones = b6.fsq_tones(rng, 600)
    x = b6.mfsk_phase_coherent(tones, b6.FSQ_BAUDS["6"], 1000.0, b6.FSQ_SPACING)
    out["fsq"] = dict(obw99_hz=round(obw99(x)), expected="33 tones, 8.79 Hz, no repeated tones, 300 Hz, 6 Bd")
    # measured from the audio: steady-tone runs of the instantaneous frequency
    t, runs = tone_runs(x, FS, b6.FSQ_SPACING, smooth_ms=10, min_run_ms=40)
    grid = cluster(t, 3)
    sym = symbol_s(runs, 0.1, 0.25)
    out["fsq"].update(measured_tones=len(grid), measured_grid_hz=round(float(np.median(np.diff(grid))), 4),
                      measured_symbols=len(t), symbols_sent=len(tones), measured_symbol_s=sym)
    chk.true("fsq 33 tones used", len(grid) == 33, measured=len(grid), expected=33, ref=RFSQ)
    chk.near("fsq tone spacing Hz", float(np.median(np.diff(grid))), 8.7890625, 0.05, RFSQ)
    # IFK+: a tone never repeats, so every symbol is its own steady run
    chk.true("fsq no repeated tones (runs == symbols)", len(t) == len(tones), measured=len(t),
             expected=len(tones), ref=RFSQ)
    chk.near("fsq 6 Bd symbol s", sym, 1 / 5.859375, 0.001, RFSQ)
    chk.near("fsq 99% bandwidth Hz", out["fsq"]["obw99_hz"], 300, 30, RFSQ)
    # packet: shift from tone grid, bit rate from envelope of FM discriminator
    xb = b6.fsk(b6.hdlc_bits(rng, 200, 30), 300, 1400, 1600)
    from scipy.signal import hilbert
    fi = np.diff(np.unwrap(np.angle(hilbert(xb)))) * FS / (2 * np.pi)
    h, e = np.histogram(fi, bins=np.arange(1200, 1800, 10))
    c = e[:-1] + 5
    two = [c[c < 1500][np.argmax(h[c < 1500])], c[c > 1500][np.argmax(h[c > 1500])]]
    trans = np.flatnonzero(np.diff((fi > 1500).astype(int)) != 0)
    run = np.diff(trans) / FS
    out["packet"] = dict(inst_freq_peaks_hz=[float(v) for v in two], shift_hz=float(two[1] - two[0]),
                         shortest_run_s=round(float(np.percentile(run, 5)), 5), bit_s_expected=round(1 / 300, 5),
                         obw99_hz=round(obw99(xb)),
                         expected="200 Hz shift, 300 Bd, 730 Hz listed")
    t, runs = tone_runs(xb, FS, 200, smooth_ms=1, min_run_ms=2)
    pk2 = cluster(t, 30)
    bit = symbol_s(runs, 0.002, 0.005)
    out["packet"].update(steady_tones_hz=[round(v, 1) for v in pk2], measured_bit_s=bit)
    chk.true("packet two tones", len(pk2) == 2, measured=len(pk2), expected=2, ref=RPKT)
    chk.near("packet shift Hz", pk2[-1] - pk2[0], 200, 5, RPKT)
    chk.near("packet bit s (300 Bd)", bit, 1 / 300, 0.0001, RPKT)
    # SITOR-A: ACF of envelope (cycle) and burst lengths
    x, m = b6.gen_sitora(np.random.default_rng(seed), 200.0)
    out["sitora"] = dict(cycle_s=env_period(x - x.mean(), 0.3, 0.6),
                         bursts_s=sorted(set(burst_lengths(x)[1:-1]))[:4],
                         expected="ACF 450 ms, bursts 0.065-0.290 s, pauses >= 0.2 s")
    chk.near("sitora ARQ cycle s", out["sitora"]["cycle_s"], 0.45, 0.005, RSIA)
    for i, bl in enumerate(out["sitora"]["bursts_s"]):
        chk.between(f"sitora burst s #{i}", bl, 0.065, 0.290, RSIA)
    # NDB: carrier + sidebands at +-400/1020 Hz
    x, m = b6.gen_ndb(np.random.default_rng(seed + 1), 200.0)
    f, p = welch(x, fs=FS, nperseg=FS)
    fc, tn = m["centre"], float(m["submode"][:-2])
    lvl = lambda fr: float(10 * np.log10(p[np.abs(f - fr) <= 2].max() / np.median(p)))
    out["ndb"] = dict(meta=m, carrier_db=round(lvl(fc), 1), usb_db=round(lvl(fc + tn), 1),
                      lsb_db=round(lvl(fc - tn), 1) if fc - tn > 150 else None,
                      off_line_db=round(lvl(fc + tn / 2), 1),
                      expected="carrier, sidebands at +-400 or 1020 Hz (dB above median PSD)")
    nd = out["ndb"]
    chk.true("ndb carrier is the strongest line", nd["carrier_db"] >= nd["usb_db"], measured=nd["carrier_db"],
             expected=f">= {nd['usb_db']}", ref=RNDB)
    chk.true("ndb sideband >= 40 dB above the half-way point", nd["usb_db"] - nd["off_line_db"] >= 40,
             measured=nd["usb_db"] - nd["off_line_db"], expected=">= 40", ref=RNDB)
    # occupancy at 0..15 dB
    occ = {}
    for c in ("fsq", "packet", "sitora", "ndb"):
        r = np.random.default_rng(seed + 7)
        rows = []
        for i in range(n):
            x, m = synth.generate(c, r, float(r.uniform(0, 15)))
            fc, bw, _ = features.occupancy_for(c, x)
            rows.append((m["submode"], None if fc is None else abs(fc - m["centre"]), bw))
        by = {}
        for s, e, bw in rows:
            by.setdefault(s, []).append((e, bw))
        occ[c] = {s: dict(n=len(v), none=sum(e is None for e, _ in v),
                          centre_err_med=round(float(np.median([e for e, _ in v if e is not None])), 1) if any(e is not None for e, _ in v) else None,
                          bw_med=round(float(np.median([b for _, b in v if b])), 1) if any(b for _, b in v) else None)
                  for s, v in by.items()}
    out["occupancy_0_15db"] = occ
    # occupancy figures are estimates under noise and stay informational; only "no signal found"
    # at 0..15 dB SNR is a failure
    for c, by in occ.items():
        for sub, v in by.items():
            chk.true(f"occupancy {c} {sub} found a signal at 0..15 dB", v["none"] == 0, measured=v["none"],
                     expected=0, ref="sigint/features.py occupancy_for")
    return chk.finish(out, f"verify_b6_seed{seed}.json", exit=exit)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
