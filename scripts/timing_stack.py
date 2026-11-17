"""Timing check: bearing-projected epoch stacking of VLF sferics on Blitzortung strokes.

For every located stroke the expected arrival at the station is t_stroke + d/c. The
horizontal magnetic field of a sferic is perpendicular to the propagation direction, so
the band-limited field is rotated into P (perpendicular to the stroke bearing; should
contain the sferic) and Q (along the bearing; should not). The statistic is
    D(lag) = median over strokes of [ log(P^2) - log(Q^2) ]  (minus its per-stroke median),
which is insensitive to the dense, heavy-tailed sferic background and to the amplitude
of individual strokes. A peak at a lag gives (propagation delay + clock offset).
Null distribution: the same stack with stroke times shifted by random +-2..30 s.

Usage: python timing_stack.py STATION   (OUJ | KAP | MOS | KAG)
Stroke JSON files: tmp/blitzortung/S<region>_<date>_<HHMM>.json (see blitz_fetch.py).
"""
import sys, glob, json
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.signal as sg
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "pwing_filtering"))
import PWING_processing as pp
sys.path.insert(0, str(ROOT / 'scripts'))
import check_pps_timing as pps

C_KM_S = 299792.458
STATIONS = {  # lat, lon (deg E), source of the coordinates
    "OUJ": (64.51, 27.23, "ISEE CDF header"),
    "KAP": (49.39, -82.19, "ISEE CDF header"),
    "MOS": (44.37, 142.27, "ISEE CDF header"),
    "KAG": (31.5, 130.2, "ASSUMED (Kagoshima), please confirm"),
}
BAND = (3000., 12000.)
WH = 600          # half window [samples] = 15 ms
NB = 4            # samples per block (0.1 ms)
KNULL = 40
USE_PPS = True
SWAPPED = ('MOS', 'KAP')
BINS = {"d<1500 km": (0, 1500), "1500-4000 km": (1500, 4000), "all 300-6000 km": (0, 6000)}


def load_strokes(pattern="tmp/blitzortung/S*_20240820_*.json"):
    rows = []
    for f in sorted(glob.glob(str(ROOT / pattern))):
        for line in open(f):
            d = json.loads(line)
            rows.append((d["time"], d["lat"], d["lon"], d["mds"], d["mcg"]))
    df = pd.DataFrame(rows, columns=["t_ns", "lat", "lon", "mds", "mcg"]).sort_values("t_ns").reset_index(drop=True)
    t, la, lo = df.t_ns.values, df.lat.values, df.lon.values
    keep = np.ones(len(df), bool)          # same stroke reported by several regions
    for i in range(len(df)):
        if not keep[i]:
            continue
        j = i + 1
        while j < len(df) and t[j] - t[i] < 2_000_000:
            if abs(la[j] - la[i]) < 0.05 and abs(lo[j] - lo[i]) < 0.05:
                keep[j] = False
            j += 1
    return df[keep & (df.mcg < 270) & (df.mds < 15000)].reset_index(drop=True)


def geo(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    a = np.sin((p2 - p1) / 2)**2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2)**2
    d = 2 * 6371.0 * np.arcsin(np.sqrt(a))
    br = np.arctan2(np.sin(dl) * np.cos(p2), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl))
    return d, br   # km, rad clockwise from north


def segment_D(a_ns, a_ew, i, theta):
    """log(P^2/Q^2) per 0.1 ms block for a window centred on sample i, minus its median."""
    if i - WH < 0 or i + WH > len(a_ns):
        return None
    ns, ew = a_ns[i - WH:i + WH], a_ew[i - WH:i + WH]
    s, c = np.sin(theta), np.cos(theta)
    P = np.abs(-s * ns + c * ew)**2     # perpendicular to the bearing (field of a sferic from there)
    Q = np.abs(c * ns + s * ew)**2      # along the bearing
    P = P.reshape(-1, NB).mean(1); Q = Q.reshape(-1, NB).mean(1)
    D = np.log(P + 1e-30) - np.log(Q + 1e-30)
    return D - np.median(D)


def main(station):
    lat, lon, src = STATIONS[station]
    print(f"{station}: lat {lat}, lon {lon} ({src})")
    st = load_strokes()
    d, th = geo(lat, lon, st.lat.values, st.lon.values)
    st["d"], st["th"] = d, th
    st = st[(st.d > 300) & (st.d < 6000)].reset_index(drop=True)
    print("strokes 300-6000 km:", len(st))
    rng = np.random.default_rng(1)
    shifts = rng.uniform(2, 30, KNULL) * rng.choice([-1, 1], KNULL) * 1e9      # ns
    obs, nul = [], [[] for _ in range(KNULL)]
    dist = []
    for f in sorted(glob.glob(str(ROOT / f"tmp/{station}_240820/*.{station}"))):
        dt64, fs, _, _, data = pp.read_pwing_data(f)
        if station in SWAPPED:    # ISEE: MOS ch1 = EW, ch2 = NS (reverse of the others); KAP behaves the same (found with this test); the reader flipped ch0
            data = np.vstack([-data[1], -data[0], data[2]])
        fs = 40000.
        t0_ns = dt64.astype("datetime64[ns]").astype("int64")
        mod = pps.time_model(data[2], dt64) if (USE_PPS and station in ("KAP", "MOS")) else None
        if mod:
            t0_ns, fs = mod
            print("  pps time model: t0 shift vs header %+.2f ms, rate %.3f Hz" % ((t0_ns - dt64.astype("datetime64[ns]").astype("int64")) / 1e6, fs))
        sos = sg.butter(4, BAND, "bandpass", fs=fs, output="sos")
        a_ns = sg.hilbert(sg.sosfiltfilt(sos, data[0])).astype("complex64")
        a_ew = sg.hilbert(sg.sosfiltfilt(sos, data[1])).astype("complex64")
        t0 = t0_ns
        n = len(a_ns)
        sel = st[(st.t_ns > t0 + 4e7 + 3e10) & (st.t_ns < t0 + n / fs * 1e9 - 4e7 - 3e10)]
        for _, s in sel.iterrows():
            texp = s.t_ns + s.d / C_KM_S * 1e9
            r = segment_D(a_ns, a_ew, int(round((texp - t0) / 1e9 * fs)), s.th)
            if r is None:
                continue
            obs.append(r); dist.append(s.d)
            for k in range(KNULL):
                nul[k].append(segment_D(a_ns, a_ew, int(round((texp + shifts[k] - t0) / 1e9 * fs)), s.th))
        print(Path(f).name, "strokes so far", len(obs), flush=True)
    obs = np.array(obs); dist = np.array(dist)
    lag = ((np.arange(WH * 2 // NB) + 0.5) * NB - WH) / 40000. * 1e3     # ms
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(BINS), 1, figsize=(10, 3 * len(BINS)), sharex=True, constrained_layout=True)
    out = []
    for ax, (name, (lo_, hi_)) in zip(axs, BINS.items()):
        m = (dist >= lo_) & (dist < hi_)
        if m.sum() < 20:
            ax.set_title(f"{name}: only {m.sum()} strokes"); continue
        S = np.median(obs[m], 0)
        N = []
        for k in range(KNULL):
            rows = [r for r, mm in zip(nul[k], m) if mm and r is not None]
            if len(rows) == m.sum():
                N.append(np.median(np.array(rows), 0))
        N = np.array(N); mu, sd = N.mean(), N.std()
        z = (S - mu) / sd
        j = np.argmax(z)
        out.append((station, name, int(m.sum()), lag[j], z[j], S[j]))
        print(f"{station} {name}: N={m.sum()}  peak z={z[j]:.1f} at lag {lag[j]:+.2f} ms (D={S[j]:.3f}, null sd={sd:.3f})")
        ax.plot(lag, S, lw=.9, label="observed"); ax.axhspan(mu - 3 * sd, mu + 3 * sd, color="0.8", label="null +-3 sd (time-shifted)")
        ax.axvline(0, c="k", ls=":"); ax.set_ylabel("median log(P²/Q²)"); ax.set_title(f"{station}  {name}  N={m.sum()}  peak z={z[j]:.1f} @ {lag[j]:+.2f} ms", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    axs[-1].set_xlabel("lag from expected arrival t_stroke + d/c [ms]")
    fig.savefig(ROOT / f"output/figures/timing_stack_{station}{"_pps" if USE_PPS and station in ("KAP", "MOS") else ""}_20240820.png", dpi=110)
    pd.DataFrame(out, columns=["station", "bin", "N", "peak_lag_ms", "peak_z", "peak_D"]).to_csv(
        ROOT / f"output/figures/timing_stack_{station}{"_pps" if USE_PPS and station in ("KAP", "MOS") else ""}_20240820.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
