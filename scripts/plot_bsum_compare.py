"""BSUM of the unfiltered (raw) vs filtered data for one file, same calibration.

Usage: python plot_bsum_compare.py RAW_FILE FILTERED_CDF CONFIG_JSON OUT_PNG
The raw spectra use the same FFT settings and calibration as the pipeline; no
filtering (no PLHR / transmitter / sferic removal) is applied to them.
"""
import sys, json, logging
from pathlib import Path
import numpy as np
import cdflib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "pwing_filtering"))
import PWING_processing as pp

raw, cdf, cfgp, out = sys.argv[1:5]
cfg = json.load(open(cfgp))
dt64, fs, n_ch, _, data = pp.read_pwing_data(raw)
sig = data[0] + 1j * data[1]
SM, freq, times = pp.get_smx(sig, dt64, fftlen=8192, nmax=65535)
B_raw = np.real(SM[:, :, 0, 0] + SM[:, :, 1, 1])
code = Path(raw).suffix.lstrip(".").upper()
B_raw, units = pp.calibrate_bsum(B_raw, freq, cfg.get("calibration", {}), code, logging.getLogger("x"))

c = cdflib.CDF(cdf)
fr = c.varget("Frequency")
B_f = c.varget("BSUM").astype(float)
B_f = np.where(B_f < -1e30, np.nan, B_f)
t = (np.arange(B_f.shape[0]) + 0.5) * (data.shape[1] / 40000. / B_f.shape[0])  # header fs is unreliable; nominal 40 kHz

lraw = np.log10(np.where(B_raw > 0, B_raw, np.nan))
lflt = np.log10(np.where(B_f > 0, B_f, np.nan))
sel = freq >= 1000.
lim = np.nanpercentile(np.concatenate([lraw[:, sel].ravel(), lflt[:, sel].ravel()]), [2, 99.5])

fig = plt.figure(figsize=(13, 11), constrained_layout=True)
gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.1])
ax = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1])]
ax[1].sharex(ax[0])
for a, d, lab in zip(ax, (lraw, lflt), ("Unfiltered", "Filtered")):
    im = a.pcolormesh(t, freq / 1e3, d.T, cmap="viridis", vmin=lim[0], vmax=lim[1], shading="auto", rasterized=True)
    a.set_ylabel("f [kHz]"); a.set_title(lab, loc="left", fontsize=10); a.set_facecolor("0.85")
    fig.colorbar(im, ax=a, label=f"log10 BSUM [{units}]", pad=0.01)
ax[1].set_xlabel(f"seconds since {str(dt64)[:23]} UTC")
a3 = fig.add_subplot(gs[2])
a3.semilogy(freq / 1e3, np.nanmedian(B_raw, 0), label="unfiltered (median)", lw=1)
a3.semilogy(fr / 1e3, np.nanmedian(B_f, 0), label="filtered (median)", lw=1)
a3.set_xlim(0.5, 20); a3.set_xlabel("f [kHz]"); a3.set_ylabel(f"BSUM [{units}]"); a3.grid(alpha=.3, which="both")
a3.legend(frameon=False)
a3.set_ylim(np.nanpercentile(np.nanmedian(B_f, 0)[fr > 500], 0.5) / 3, np.nanmax(np.nanmedian(B_raw, 0)[freq > 500]) * 3)
fig.suptitle(f"{Path(raw).name}: BSUM unfiltered vs filtered")
fig.savefig(out, dpi=110)
