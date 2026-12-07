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


def plot_file(path, out, fmin=None, fmax=None, logf=False, mask_pct=None, dop_reversed=False):
    """Plot one CDF. Defaults reproduce the original overview (linear 0-20 kHz).

    fmin, fmax [Hz]: frequency range shown (fmin defaults to the first non-zero bin with logf).
    logf: logarithmic frequency axis.
    mask_pct: blank ellipticity/tau/Dp2 where BSUM is below this percentile, computed
        separately for each frequency bin over the file (so the mask follows the
        spectral background at every frequency, not the steep overall spectrum).
    dop_reversed: reversed Dp2 colormap (higher polarization = darker).
    """
    c = cdflib.CDF(str(path))
    f = c.varget("Frequency")
    t = cdflib.cdfepoch.to_datetime(c.varget("Epoch"))
    t = np.array(t, dtype="datetime64[ms]")
    tt = (t - t[0]).astype(float) / 1e3
    lo = fmin if fmin is not None else (f[f > 0][0] if logf else f[0])
    hi = fmax if fmax is not None else f[-1]
    sel = (f >= lo) & (f <= hi)
    f = f[sel]
    bsum = c.varget("BSUM").astype(float)[:, sel]
    bsum = np.where(bsum < -1e30, np.nan, bsum)
    mask = None
    if mask_pct is not None:
        with np.errstate(invalid="ignore"):
            mask = bsum < np.nanpercentile(bsum, mask_pct, axis=0, keepdims=True)
    fig, axs = plt.subplots(4, 1, figsize=(12, 11), sharex=True, constrained_layout=True)
    for ax, (v, lab, cmap, lim, log) in zip(axs, PANELS):
        if v == "BSUM":
            d = bsum.copy()
        else:
            d = c.varget(v).astype(float)[:, sel]
            d = np.where(d < -1e30, np.nan, d)
            if mask is not None:
                d[mask] = np.nan
        if v == "Dp2" and dop_reversed:
            cmap = cmap + "_r"
        if log:
            units = c.varattsget("BSUM").get("UNITS", "")
            lab = f"BSUM [{units}]"
            d = np.log10(np.where(d > 0, d, np.nan))
            lab += " [log10]"
            # colour range: ignore <1 kHz (gain rolls off, noise blows up when calibrated),
            # unless fmin was given explicitly, then use the whole displayed band
            lim = tuple(np.nanpercentile(d if fmin is not None else d[:, f >= 1000.], [2, 99.5]))
        im = ax.pcolormesh(tt, f / 1e3, d.T, cmap=cmap, vmin=lim[0], vmax=lim[1], shading="auto", rasterized=True)
        ax.set_ylabel("f [kHz]")
        if logf:
            ax.set_yscale("log")
        ax.set_ylim(lo / 1e3, hi / 1e3)
        fig.colorbar(im, ax=ax, label=lab, pad=0.01)
        ax.set_facecolor("0.85")
    axs[-1].set_xlabel(f"seconds since {str(t[0])[:23]} UTC")
    title = f"{Path(path).stem} (filtered; grey = fill/notched"
    if mask_pct is not None:
        title += f"; polarization panels masked below BSUM P{mask_pct:g} per frequency"
    fig.suptitle(title + ")")
    fig.savefig(out, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.rglob("*.cdf")):
        name = f"filtered_{p.parent.name.replace('out_', '')}_{p.stem}.png"
        plot_file(p, dst / name)
        print(name)
