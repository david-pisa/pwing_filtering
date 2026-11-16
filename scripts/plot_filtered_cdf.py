"""Spectrogram overview (BSUM, ellipticity, tau, Dp2) for every filtered CDF in a folder.

Usage: python plot_filtered_cdf.py CDF_DIR OUT_DIR
Fill values (-1e31, notched bands) are shown blank. BSUM is in V^2/Hz unless the
run was calibrated (units are read from the CDF).
"""
import sys
from pathlib import Path
import numpy as np
import cdflib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PANELS = [("BSUM", "BSUM (PSD)", "viridis", None, True),
          ("ellipticity", "Ellipticity", "RdBu_r", (-1, 1), False),
          ("tau", "Tau [deg]", "twilight", (0, 180), False),
          ("Dp2", "Degree of polarization", "magma", (0, 1), False)]


def plot_file(path, out):
    c = cdflib.CDF(str(path))
    f = c.varget("Frequency")
    t = cdflib.cdfepoch.to_datetime(c.varget("Epoch"))
    t = np.array(t, dtype="datetime64[ms]")
    tt = (t - t[0]).astype(float) / 1e3
    fig, axs = plt.subplots(4, 1, figsize=(12, 11), sharex=True, constrained_layout=True)
    for ax, (v, lab, cmap, lim, log) in zip(axs, PANELS):
        d = c.varget(v).astype(float)
        d = np.where(d < -1e30, np.nan, d)
        if log:
            units = c.varattsget("BSUM").get("UNITS", "")
            lab = f"BSUM [{units}]"
            d = np.log10(np.where(d > 0, d, np.nan))
            lab += " [log10]"
            lim = tuple(np.nanpercentile(d[:, f >= 1000.], [2, 99.5]))  # ignore <1 kHz (gain rolls off, noise blows up when calibrated)
        im = ax.pcolormesh(tt, f / 1e3, d.T, cmap=cmap, vmin=lim[0], vmax=lim[1], shading="auto", rasterized=True)
        ax.set_ylabel("f [kHz]")
        fig.colorbar(im, ax=ax, label=lab, pad=0.01)
        ax.set_facecolor("0.85")
    axs[-1].set_xlabel(f"seconds since {str(t[0])[:23]} UTC")
    fig.suptitle(f"{Path(path).stem} (filtered; grey = fill/notched)")
    fig.savefig(out, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.rglob("*.cdf")):
        name = f"filtered_{p.parent.name.replace('out_', '')}_{p.stem}.png"
        plot_file(p, dst / name)
        print(name)
