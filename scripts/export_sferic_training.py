#!/usr/bin/env python3
"""Export labelled windows for training a sferic recognition / removal model.

For every input file the signal is read, filtered with the power-line and
transmitter filters (but NOT the sferic filter) and passed through the
event-based detector (src/pwing_filtering/sferics.py). Fixed-length windows are
cut out and saved with a per-sample label (1 = inside a detected sferic).

IMPORTANT: the labels are WEAK labels produced by a threshold detector. A model
trained on them will learn that detector. Better labels can be obtained by
(a) keeping only events that match lightning from a detection network
(see ``matched`` below if you add it), (b) hand-correcting a subset, or
(c) injecting synthetic sferics into noise.

Output (.npz)
  X          float32 (N, 2, L)  [V] NS and EW channels (positive N / E)
  y          uint8   (N, L)     weak label, 1 inside detected events
  sigma      float32 (N,)       noise sigma of the window [V]
  start_utc  str     (N,)       UTC time of the first sample of the window
  source_file str    (N,)       source file name
  start_idx  int64   (N,)       index of the first sample in the source file
  event_id   int64   (N,)       catalog row of the event the window was built around (-1: background window)
  fs         float               sampling frequency [Hz]
A JSON file with the same stem records the parameters.
"""
import argparse, json, logging, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "pwing_filtering"))
import PWING_processing as P
import sferics as SF


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True, help="output .npz path")
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    ap.add_argument("--window", type=float, default=0.1, help="window length [s]")
    ap.add_argument("--n-pos", type=int, default=2000, help="windows with an event per file")
    ap.add_argument("--neg-ratio", type=float, default=1.0, help="event-free windows per positive window")
    ap.add_argument("--max-neg-frac", type=float, default=0.02,
                    help="negative windows may have at most this fraction of labelled samples (sferics are dense: event-free windows are rare)")
    ap.add_argument("--label-min-snr", type=float, default=15.,
                    help="only events at least this strong are labelled as sferics; weaker ones count as background "
                         "(at this SNR threshold the labelled fraction of time is set by the class boundary, see docstring)")
    ap.add_argument("--min-snr", type=float, default=10., help="minimum SNR of the event a positive window is built around (>= --label-min-snr)")
    ap.add_argument("--source", choices=["prefiltered", "raw"], default="prefiltered")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg = json.load(open(a.config))
    log = logging.getLogger("export"); log.addHandler(logging.NullHandler())
    rng = np.random.default_rng(a.seed)
    fs = 40000.
    L = int(round(a.window * fs))
    out = {k: [] for k in ("X", "y", "sigma", "start_utc", "source_file", "start_idx", "event_id")}

    for f in a.files:
        d = P.read_pwing_data(f)
        t0 = d[0]
        raw = d[-1][0] + 1j * d[-1][1]
        sig, *_ = P.make_filtered_signal(d, cfg, log, sferics=False)
        det_kw = {k: v for k, v in cfg.get("sferic_detection", {}).items() if k in SF.DEFAULTS}
        if "band" in det_kw:
            det_kw["band"] = tuple(det_kw["band"])
        ev, info = SF.detect_sferics(sig, fs, **det_kw)
        n = len(sig)
        ev = ev[ev["snr"] >= a.label_min_snr]   # events below the class boundary are background
        y = SF.events_to_labels(ev, n, fs)
        x = sig if a.source == "prefiltered" else raw
        print(f"{Path(f).name}: {len(ev)} events with SNR >= {a.label_min_snr:g}, {100 * y.mean():.0f}% of samples labelled")

        cand = np.flatnonzero((ev["snr"] >= max(a.min_snr, a.label_min_snr)) & (ev["t_peak"] * fs > L) & (ev["t_peak"] * fs < n - L))
        pos = rng.choice(cand, size=min(a.n_pos, len(cand)), replace=False) if len(cand) else []
        starts, ids = [], []
        for k in pos:
            ip = int(ev["t_peak"][k] * fs)
            starts.append(ip - int(rng.uniform(0.1, 0.9) * L)); ids.append(int(k))
        # (nearly) event-free windows
        cs = np.concatenate([[0], np.cumsum(y)])
        want, tries = int(round(len(starts) * a.neg_ratio)), 0
        while want > 0 and tries < 50 * max(1, want):
            tries += 1
            s0 = int(rng.integers(0, n - L))
            if (cs[s0 + L] - cs[s0]) <= a.max_neg_frac * L:
                starts.append(s0); ids.append(-1); want -= 1
        n_bg, n_bg_wanted = ids.count(-1), int(round(len(pos) * a.neg_ratio))
        if n_bg < n_bg_wanted:
            print(f"  warning: only {n_bg} background windows found (wanted {n_bg_wanted}); "
                  "lower --window, raise --max-neg-frac or --label-min-snr")
        for s0, k in zip(starts, ids):
            w = x[s0:s0 + L]
            out["X"].append(np.stack([w.real, w.imag]).astype("float32"))
            out["y"].append(y[s0:s0 + L])
            out["sigma"].append(np.float32(np.median(info["sigma"][s0:s0 + L])))
            out["start_utc"].append(np.datetime_as_string(t0 + np.timedelta64(int(round(s0 / fs * 1e6)), "us"), unit="us"))
            out["source_file"].append(Path(f).name); out["start_idx"].append(s0); out["event_id"].append(k)

    arrs = dict(X=np.stack(out["X"]), y=np.stack(out["y"]), sigma=np.array(out["sigma"], "float32"),
                start_utc=np.array(out["start_utc"]), source_file=np.array(out["source_file"]),
                start_idx=np.array(out["start_idx"], "int64"), event_id=np.array(out["event_id"], "int64"), fs=fs)
    np.savez_compressed(a.out, **arrs)
    meta = dict(vars(a), n_windows=int(len(arrs["y"])), positive=int((arrs["event_id"] >= 0).sum()),
                note="weak labels from the threshold detector sferics.py")
    json.dump(meta, open(str(Path(a.out).with_suffix("")) + ".json", "w"), indent=2)
    print(f"saved {a.out}: X {arrs['X'].shape}, {meta['positive']} positive windows")


if __name__ == "__main__":
    main()
