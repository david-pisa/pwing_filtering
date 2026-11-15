#!/usr/bin/env python3
"""
compare_plhr_noise.py
---------------------
Compares Power Line Harmonic Radiation (PLHR) noise across three synchronized VLF stations:
  - ATH: Athabasca, Canada (North American 60 Hz power grid)
  - ANG: Angeli, Finland (European/Nordic 50 Hz power grid)
  - OUJ: Oulujärvi, Finland (European/Nordic 50 Hz power grid)

Generates:
1. High-resolution Power Spectral Density (PSD) comparison highlighting 50 Hz vs 60 Hz combs.
2. Multi-station stacked spectrograms showing horizontal PLHR lines over time.
3. Quantitative harmonic peak-to-background ratio analysis across harmonic numbers.

Usage:
  python3 scripts/compare_plhr_noise.py [--duration 30.0] [--max-freq 2500] [--save] [--no-show]
"""
import os, sys, argparse
from pathlib import Path
import numpy as np
import scipy.signal
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src" / "pwing_filtering"))
from scripts.pwing_common import fast_read_pwing, load_config, setup_logger

DEFAULT_FILES = {
    "ATH": "tmp/VLF01_20241231235000_40k_03.ATH",
    "ANG": "tmp/VLF04_20241231235000_40k_03.ANG",
    "OUJ": "tmp/VLF10_20241231235000_40k_03.OUJ",
}

STATION_INFO = {
    "ATH": {"name": "Athabasca (Canada)", "grid_f0": 60.0, "color": "#d62728"},
    "ANG": {"name": "Angeli (Finland)", "grid_f0": 50.0, "color": "#1f77b4"},
    "OUJ": {"name": "Oulujärvi (Finland)", "grid_f0": 50.0, "color": "#2ca02c"},
}

def compute_highres_psd(data_v, fs=40000.0, nperseg=40000):
    """
    Computes high-resolution PSD (df = 1.0 Hz) summing Bx and By channels.
    """
    noverlap = nperseg // 2
    f, psd_x = scipy.signal.welch(data_v[0, :], fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap)
    _, psd_y = scipy.signal.welch(data_v[1, :], fs=fs, window="hann", nperseg=nperseg, noverlap=noverlap)
    return f, psd_x + psd_y

def analyze_harmonics(f, psd, f0=50.0, max_harmonic=50, tolerance=2.0):
    """
    Identifies harmonic peaks at multiples of f0 and computes line-to-background ratio.
    """
    df = f[1] - f[0]
    harmonics = []
    powers = []
    snrs_db = []
    for k in range(1, max_harmonic + 1):
        f_target = k * f0
        if f_target > f[-1]:
            break
        idx = int(np.round(f_target / df))
        window_pts = max(1, int(np.round(tolerance / df)))
        i_min = max(0, idx - window_pts)
        i_max = min(len(psd), idx + window_pts + 1)
        peak_val = np.max(psd[i_min:i_max])
        bgr_min = max(0, idx - 4 * window_pts)
        bgr_max = min(len(psd), idx + 4 * window_pts + 1)
        bgr_val = np.median(np.concatenate([psd[bgr_min:i_min], psd[i_max:bgr_max]])) if bgr_max > i_max else psd[idx]
        snr = 10.0 * np.log10(peak_val / max(bgr_val, 1e-25))
        harmonics.append(k)
        powers.append(peak_val)
        snrs_db.append(snr)
    return np.array(harmonics), np.array(powers), np.array(snrs_db)

def plot_spectra_comparison(data_dict, max_freq=2500.0, outfile=None):
    """
    Plots 3-panel spectrum comparison: Full band (0-max_freq), Zoom (50-600 Hz), Zoom (1000-2000 Hz).
    """
    fig = plt.figure(figsize=(13, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1.0])
    fig.suptitle("PLHR Noise Comparison Across VLF Stations (ATH, ANG, OUJ)", fontsize=14, fontweight="bold")

    ax_overview = fig.add_subplot(gs[0, :])
    ax_zoom1 = fig.add_subplot(gs[1, 0])
    ax_zoom2 = fig.add_subplot(gs[1, 1])

    for stn, d in data_dict.items():
        f = d["f"]
        psd = d["psd"]
        info = STATION_INFO[stn]
        label = f"{stn} - {info['name']} ({info['grid_f0']:.0f} Hz grid)"
        color = info["color"]

        mask = f <= max_freq
        ax_overview.semilogy(f[mask], psd[mask], label=label, color=color, lw=1.2, alpha=0.85)

        mask1 = (f >= 40.0) & (f <= 650.0)
        ax_zoom1.semilogy(f[mask1], psd[mask1], label=label, color=color, lw=1.2, alpha=0.85)

        mask2 = (f >= 1000.0) & (f <= 2000.0)
        ax_zoom2.semilogy(f[mask2], psd[mask2], label=label, color=color, lw=1.2, alpha=0.85)

    for h60 in range(60, 650, 60):
        ax_zoom1.axvline(h60, color="#d62728", ls=":", alpha=0.35, lw=0.8)
    for h50 in range(50, 650, 50):
        ax_zoom1.axvline(h50, color="#1f77b4", ls="--", alpha=0.3, lw=0.8)

    ax_overview.set_xlabel("Frequency (Hz)", fontsize=14)
    ax_overview.set_ylabel("PSD ($nT^2/Hz$)", fontsize=14)
    ax_overview.set_xlim(0, max_freq)
    ax_overview.set_title(f"(a) Overview Power Spectral Density (0 - {max_freq:.0f} Hz)", fontsize=11, fontweight="semibold", loc="left")
    ax_overview.grid(True, which="both", alpha=0.3)
    ax_overview.legend(loc="upper right", framealpha=0.9)

    ax_zoom1.set_xlabel("Frequency (Hz)", fontsize=14)
    ax_zoom1.set_ylabel("PSD ($nT^2/Hz$)", fontsize=14)
    ax_zoom1.set_xlim(40, 650)
    ax_zoom1.set_title("(b) Low-Frequency Zoom (40 - 650 Hz): 50 Hz vs 60 Hz Harmonics", fontsize=11, fontweight="semibold", loc="left")
    ax_zoom1.grid(True, which="both", alpha=0.3)
    ax_zoom1.legend(loc="upper right", framealpha=0.9, fontsize=9)

    ax_zoom2.set_xlabel("Frequency (Hz)", fontsize=14)
    ax_zoom2.set_ylabel("PSD ($nT^2/Hz$)", fontsize=14)
    ax_zoom2.set_xlim(1000, 2000)
    ax_zoom2.set_title("(c) Higher Harmonic Band (1000 - 2000 Hz)", fontsize=11, fontweight="semibold", loc="left")
    ax_zoom2.grid(True, which="both", alpha=0.3)

    if outfile:
        plt.savefig(outfile, dpi=200)
        print(f"Saved: {outfile}")
    return fig

def plot_spectrograms_comparison(data_dict, max_freq=2500.0, fs=40000.0, nfft=2048, outfile=None):
    """
    Plots 3 stacked spectrograms showing PLHR horizontal lines for ATH, ANG, OUJ.
    """
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, constrained_layout=True)
    fig.suptitle("PLHR Horizontal Harmonic Lines Across Stations (0 - 2.5 kHz)", fontsize=14, fontweight="bold")

    noverlap = nfft * 3 // 4
    spec_results = []
    vmin_list, vmax_list = [], []

    for stn in ["ATH", "ANG", "OUJ"]:
        d = data_dict[stn]
        sig = d["signal"]
        f, t, Sxx = scipy.signal.spectrogram(sig, fs=fs, window="hann", nperseg=nfft, noverlap=noverlap, return_onesided=False)
        mask = (f >= 0) & (f <= max_freq)
        f_sub = f[mask]
        Sxx_sub = np.abs(Sxx[mask, :])**2
        spec_results.append((stn, t, f_sub, Sxx_sub))
        vals = Sxx_sub[Sxx_sub > 0]
        vmin_list.append(np.percentile(vals, 10))
        vmax_list.append(np.percentile(vals, 99.0))

    vmin = max(min(vmin_list), 1e-13)
    vmax = max(vmax_list)

    for i, (stn, t, f_sub, Sxx_sub) in enumerate(spec_results):
        ax = axes[i]
        info = STATION_INFO[stn]
        extent = [t[0], t[-1], f_sub[0], f_sub[-1]]
        im = ax.imshow(np.clip(Sxx_sub, 1e-15, None), origin="lower", extent=extent, aspect="auto", cmap="turbo", norm=LogNorm(vmin=vmin, vmax=vmax))
        ax.set_ylabel("Freq (Hz)")
        ax.set_title(f"({chr(97+i)}) {stn} - {info['name']} ({info['grid_f0']:.0f} Hz grid)", fontsize=11, loc="left", fontweight="semibold")
        fig.colorbar(im, ax=ax, pad=0.01).set_label("^2/Hz$")

    axes[-1].set_xlabel("Elapsed Time (s)")
    if outfile:
        plt.savefig(outfile, dpi=200)
        print(f"Saved: {outfile}")
    return fig

def plot_harmonic_snr(data_dict, outfile=None):
    """
    Plots the line-to-background ratio (dB) as a function of harmonic frequency.
    """
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    fig.suptitle("PLHR Harmonic Line-to-Background Ratio Comparison", fontsize=14, fontweight="bold")

    for stn, d in data_dict.items():
        info = STATION_INFO[stn]
        f0 = info["grid_f0"]
        harmonics, powers, snrs = analyze_harmonics(d["f"], d["psd"], f0=f0, max_harmonic=40)
        freqs = harmonics * f0
        ax.plot(freqs, snrs, marker="o", ms=4, label=f"{stn} (f0 = {f0:.0f} Hz)", color=info["color"], lw=1.2, alpha=0.85)

    ax.set_xlabel("Harmonic Frequency (Hz)")
    ax.set_ylabel("Peak-to-Background (dB)")
    ax.set_title("Relative PLHR Line Strength Above Noise Floor", fontsize=11, loc="left")
    ax.set_xlim(0, 2100)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper right", framealpha=0.9)

    if outfile:
        plt.savefig(outfile, dpi=200)
        print(f"Saved: {outfile}")
    return fig

def main():
    parser = argparse.ArgumentParser(description="Compare PLHR noise across ATH, ANG, and OUJ stations.")
    parser.add_argument("--ath", default=DEFAULT_FILES["ATH"], help="Path to ATH binary file")
    parser.add_argument("--ang", default=DEFAULT_FILES["ANG"], help="Path to ANG binary file")
    parser.add_argument("--ouj", default=DEFAULT_FILES["OUJ"], help="Path to OUJ binary file")
    parser.add_argument("--duration", type=float, default=30.0, help="Duration in seconds to analyze (default: 30s)")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Start offset in seconds (default: 0s)")
    parser.add_argument("--max-freq", type=float, default=2500.0, help="Maximum frequency to display in Hz (default: 2500)")
    parser.add_argument("--outdir", default="output/figures", help="Output directory for saved figures")
    parser.add_argument("--save", action="store_true", default=True, help="Save figures to outdir")
    parser.add_argument("--no-show", action="store_true", default=True, help="Skip showing GUI window")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logs")
    args = parser.parse_args()

    if args.no_show:
        matplotlib.use("Agg")
    logger = setup_logger("plhr_comparison", args.verbose)
    os.makedirs(args.outdir, exist_ok=True)

    files = {"ATH": args.ath, "ANG": args.ang, "OUJ": args.ouj}
    data_dict = {}

    print("=" * 75)
    print("  PLHR NOISE COMPARISON: ATH (Canada) vs ANG (Finland) vs OUJ (Finland)")
    print("=" * 75)

    for stn, fpath in files.items():
        if not os.path.exists(fpath):
            logger.error(f"File not found for station {stn}: {fpath}")
            continue
        logger.info(f"Loading {stn} from {fpath} (duration: {args.duration}s)...")
        dt64, fs, station, data_v, signal = fast_read_pwing(fpath, start_sec=args.start_sec, duration=args.duration)
        f_axis, psd = compute_highres_psd(data_v, fs=fs, nperseg=40000)
        data_dict[stn] = {"dt": dt64, "data_v": data_v, "signal": signal, "f": f_axis, "psd": psd}

        info = STATION_INFO[stn]
        harmonics, powers, snrs = analyze_harmonics(f_axis, psd, f0=info["grid_f0"], max_harmonic=30)
        bgr_median = np.median(psd[(f_axis >= 200) & (f_axis <= 2000)])
        max_snr_idx = np.argmax(snrs)
        best_h = harmonics[max_snr_idx]
        best_f = best_h * info["grid_f0"]
        best_snr = snrs[max_snr_idx]
        print(f"{stn:4s} | Grid: {info['grid_f0']:.0f} Hz | Median Floor: {bgr_median:.2e} V^2/Hz | Strongest Line: {best_f:.0f} Hz (H{best_h:d}, +{best_snr:.1f} dB)")

    print("-" * 75)

    logger.info("Plotting high-resolution spectral comparison...")
    spec_fig_path = os.path.join(args.outdir, "plhr_01_comparison_spectra.png") if args.save else None
    plot_spectra_comparison(data_dict, max_freq=args.max_freq, outfile=spec_fig_path)

    logger.info("Plotting multi-station spectrograms...")
    sgram_fig_path = os.path.join(args.outdir, "plhr_02_comparison_spectrograms.png") if args.save else None
    plot_spectrograms_comparison(data_dict, max_freq=args.max_freq, outfile=sgram_fig_path)

    logger.info("Plotting harmonic line-to-background analysis...")
    snr_fig_path = os.path.join(args.outdir, "plhr_03_harmonic_snr.png") if args.save else None
    plot_harmonic_snr(data_dict, outfile=snr_fig_path)

    logger.info("PLHR comparison complete!")
    if not args.no_show and matplotlib.get_backend().lower() != "agg":
        plt.show()

if __name__ == "__main__":
    main()
