"""Absolute-timing check with the GPS 1 pps channel (ch3) of the PWING files.

For each file the rising edge of the 1 pps pulse is located (sub-sample) and its
time is computed the way the pipeline does, header time + index / 40 kHz. The true
edge time is a whole UTC second, so the deviation from the nearest second is the
timing error of the header/sample clock (+ any pulse/ADC latency). Also fits the
edge positions to estimate the real sample rate.

Usage: python check_pps_timing.py STATION [pattern]     e.g. KAP, MOS
OUJ and KAG files have no usable pulse on ch3 (checked for 2024-08-20 21:00).
"""
import sys, glob
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "pwing_filtering"))
import PWING_processing as pp

def edges(c, fs=40000):
    """Sub-sample rising edges of the 1 pps train (pulse train may be 50% duty or short).

    Threshold = midpoint of the 5th/95th percentile; glitch edges are rejected by
    requiring each edge to lie within 20 samples of a regular train (period fitted
    from edge spacings close to 1 s).
    """
    lo, hi_ = np.percentile(c, [5, 95]); thr = 0.5 * (lo + hi_)
    up = np.flatnonzero((c[:-1] <= thr) & (c[1:] > thr))
    if len(up) < 10:
        return np.array([])
    dif = np.diff(up); good = dif[(dif > fs - 50) & (dif < fs + 50)]
    if len(good) < 10:
        return np.array([])
    P = np.median(good)
    k = np.round((up - up[0]) / P).astype(int)
    for _ in range(3):                       # refit the train on its own inliers
        res = up - (up[0] + k * P)
        ok = np.abs(res) < 20
        P = np.polyfit(k[ok], up[ok], 1)[0]
    keep = np.flatnonzero(np.abs(up - (up[0] + k * P)) < 20)
    keep = keep[np.unique(k[keep], return_index=True)[1]]
    e = up[keep].astype(float)
    # linear sub-sample interpolation of the crossing
    return e + (thr - c[up[keep]]) / (c[up[keep] + 1] - c[up[keep]])

def time_model(c, dt64):
    """GPS-disciplined sample-time model from the 1 pps channel.

    Returns (t0_ns, rate) so that UTC [ns since epoch] of sample i is t0_ns + i / rate * 1e9,
    or None if no pulse train is found. Each pulse edge is a whole UTC second; the second
    number is taken from the header time (valid while the header error is < 0.5 s).
    """
    e = edges(c)
    if len(e) < 10:
        return None
    t_hdr = dt64.astype("datetime64[ns]").astype("int64") / 1e9 + e / 40000.
    sec = np.round(t_hdr)
    rate, icpt = np.polyfit(sec, e, 1)           # samples per second, sample index at sec=0
    t0 = -icpt / rate
    return t0 * 1e9, rate

if __name__ == "__main__":
    st = sys.argv[1]
    print("file, header, n_edges, offset_ms (header+idx/40k minus nearest second), fs_fit [Hz], jitter_us")
    for f in sorted(glob.glob(str(ROOT / f"tmp/{st}_240820/*.{st}"))):
        dt, fs, _, _, d = pp.read_pwing_data(f)
        e = edges(d[2])
        if len(e) < 10:
            print(Path(f).name, "no pulse found"); continue
        t = (dt.astype("datetime64[ns]").astype("int64") / 1e9) + e / 40000.
        off = (t - np.round(t)) * 1e3
        k = np.arange(len(e)); p = np.polyfit(k, e, 1)
        res = (e - np.polyval(p, k)) / 40000 * 1e6
        print(f"{Path(f).name} {str(dt)[11:23]} {len(e)} offset_ms median {np.median(off):+.3f} (min {off.min():+.3f}, max {off.max():+.3f})  fs_fit {p[0]:.4f}  jitter_rms {res.std():.0f} us, glitch-free edges {len(e)}")
