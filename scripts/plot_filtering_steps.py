#!/usr/bin/env python3
"""
plot_filtering_steps.py
-----------------------
Demonstrates each step of the PWING VLF filtering pipeline for the ANG station:
1. Raw unfiltered data: BSUM, Ellipticity, Planarity (DOP), and Tau angle.
2. Step-by-step filtering progression for BSUM:
   - Stage 0: Raw unfiltered signal
   - Stage 1: Power Line Harmonic Radiation (PLHR) filter
   - Stage 2: VLF transmitter attenuation
   - Stage 3: Sferics / peak amplitude removal
3. Integrated spectral comparison across all 4 stages.
4. Fully filtered Stokes / polarization parameters.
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
from PLHRfilter import PLHRfilter
from attenuateVLFstations import attenuateVLFstations
from removepeakvalues import removepeakvalues
from PWING_processing import get_smx, get_stokes

def apply_stepwise_filtering(signal, config, logger, fs=40000.0, step_sec=5.0):
    datalen = len(signal)
    nstep = int(np.floor(step_sec * fs))
    sig_raw = np.copy(signal)
    sig_plhr = np.zeros(datalen, dtype=np.complex128)
    sig_vlf = np.zeros(datalen, dtype=np.complex128)
    sig_sferic = np.zeros(datalen, dtype=np.complex128)
    edges = scipy.signal.windows.kaiser(1001, 10)
    wind = np.ones(nstep)
    wind[0:500] = edges[0:500]
    wind[-500:] = edges[501:]
    plhr_cfg = config.get("plhr_filter", {})
    vlf_cfg = config.get("attenuate_vlf", {})
    peak_cfg = config.get("remove_peaks", {})
    num_blocks = int(np.ceil(datalen / nstep))
    logger.info(f"Processing {num_blocks} blocks of {step_sec}s...")
    for idx, s in enumerate(range(0, datalen, nstep)):
        dat = signal[s:s + nstep].copy()
        w = wind[:len(dat)]
        dat *= w
        dat_plhr = PLHRfilter(dat, plhr_cfg, logger, fs=fs)
        dat_vlf = attenuateVLFstations(dat_plhr, vlf_cfg, logger, fs=fs)
        dat_sferic = removepeakvalues(dat_vlf, peak_cfg, logger, fs=fs)
        sig_plhr[s:s + nstep] = dat_plhr
        sig_vlf[s:s + nstep] = dat_vlf
        sig_sferic[s:s + nstep] = dat_sferic
    return {
        "Raw (Unfiltered)": sig_raw,
        "After PLHR Filter": sig_plhr,
        "After VLF Transmitter Attenuation": sig_vlf,
        "After Sferics Removal": sig_sferic
    }

def compute_spectrogram_params(wave, dt64, fs=40000.0, fftlen=4096, nmax=16384):
    SM, freq, times = get_smx(wave, dt64, fftlen=fftlen, nmax=nmax)
    ell, tau, Dp2, Dl2, Dc2 = get_stokes(SM)
    tau = np.rad2deg(tau)
    tau += 90.0
    tau[np.where(tau < 0)] += 180.0
    BSUM = np.real(SM[:, :, 0, 0] + SM[:, :, 1, 1])
    t_sec = np.array([(t - dt64) / np.timedelta64(1, "s") for t in times])
    return {
        "times": times, "t_sec": t_sec, "freq": freq / 1000.0,
        "BSUM": BSUM, "ell": ell, "planarity": Dp2, "tau": tau
    }

def plot_four_parameters(params, title_prefix, outfile=None):
    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True, constrained_layout=True)
    fig.suptitle(f"{title_prefix} - Stokes & Spectral Parameters", fontsize=14, fontweight="bold")
    t = params["t_sec"]
    f = params["freq"]
    dt_half = (t[1] - t[0]) / 2.0 if len(t) > 1 else 0.5
    df_half = (f[1] - f[0]) / 2.0 if len(f) > 1 else 0.1
    extent = [t[0] - dt_half, t[-1] + dt_half, f[0] - df_half, f[-1] + df_half]
    bsum_pos = np.clip(params["BSUM"].T, 1e-15, None)
    vmin = max(np.percentile(bsum_pos, 5.), 1e-13)
    vmax = max(np.percentile(bsum_pos, 95.), 1e-10)
    im0 = axes[0].imshow(bsum_pos, origin="lower", extent=extent, aspect="auto", cmap="turbo", norm=LogNorm(vmin=vmin, vmax=vmax))
    axes[0].set_ylabel("Freq (kHz)")
    axes[0].set_title("B-field Power Sum ({sum}$) [$nT^2/Hz$]", fontsize=11)
    fig.colorbar(im0, ax=axes[0], pad=0.01).set_label("$nT^2/Hz$")
    im1 = axes[1].imshow(params["ell"].T, origin="lower", extent=extent, aspect="auto", cmap="coolwarm", vmin=-1.0, vmax=1.0)
    axes[1].set_ylabel("Freq (kHz)")
    axes[1].set_title("Ellipticity (LH < 0, RH > 0)", fontsize=11)
    fig.colorbar(im1, ax=axes[1], pad=0.01).set_label("Ellipticity")
    im2 = axes[2].imshow(params["planarity"].T, origin="lower", extent=extent, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    axes[2].set_ylabel("Freq (kHz)")
    axes[2].set_title("Degree of Polarization / Planarity ({p2}$)", fontsize=11)
    fig.colorbar(im2, ax=axes[2], pad=0.01).set_label("DOP")
    im3 = axes[3].imshow(params["tau"].T, origin="lower", extent=extent, aspect="auto", cmap="twilight", vmin=0.0, vmax=180.0)
    axes[3].set_ylabel("Freq (kHz)")
    axes[3].set_xlabel("Elapsed Time (s)")
    axes[3].set_title("Wave Tilt Angle ($	au$)", fontsize=11)
    fig.colorbar(im3, ax=axes[3], pad=0.01).set_label("Degrees [0-180°]")
    if outfile:
        plt.savefig(outfile, dpi=200)
        print(f"Saved: {outfile}")
    return fig

def plot_progression_bsum(stages_params, outfile=None):
    stage_names = list(stages_params.keys())
    fig, axes = plt.subplots(len(stage_names), 1, figsize=(11, 2.5 * len(stage_names)), sharex=True, constrained_layout=True)
    fig.suptitle(f"PWING/OUJ Filtering Progression - B-field Power Spectrogram (2022-11-08 02:50:00)", fontsize=14, fontweight="bold")
    all_bsum = [p["BSUM"] for p in stages_params.values()]
    all_vals = np.concatenate([b.flatten() for b in all_bsum])
    all_vals = all_vals[all_vals > 0]
    vmin = max(np.percentile(all_vals, 5.), 1e-13)
    vmax = max(np.percentile(all_vals, 95.), 1e-9)
    for i, name in enumerate(stage_names):
        p = stages_params[name]
        t = p["t_sec"]
        f = p["freq"]
        dt_half = (t[1] - t[0]) / 2.0 if len(t) > 1 else 0.5
        df_half = (f[1] - f[0]) / 2.0 if len(f) > 1 else 0.1
        extent = [t[0] - dt_half, t[-1] + dt_half, f[0] - df_half, f[-1] + df_half]
        bsum_clipped = np.clip(p["BSUM"].T, 1e-15, None)
        im = axes[i].imshow(bsum_clipped, origin="lower", extent=extent, aspect="auto", cmap="turbo", norm=LogNorm(vmin=vmin, vmax=vmax))
        axes[i].set_ylabel("Freq (kHz)", fontsize=14)
        axes[i].set_title(f"Stage {i}: {name}", fontsize=11, fontweight="semibold", loc="left")
        axes[i].tick_params(axis='both', labelsize=14)
        fig.colorbar(im, ax=axes[i], pad=0.01).set_label("$nT^2/Hz$")
    axes[-1].set_xlabel("Elapsed Time (s)", fontsize=14)
    axes[-1].tick_params(axis='both', labelsize=14)
    if outfile:
        plt.savefig(outfile, dpi=200)
        print(f"Saved: {outfile}")
    return fig

def plot_spectral_comparison(filtered_signals, fs, outfile=None):
    fig = plt.figure(figsize=(12, 8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    ax_full = fig.add_subplot(gs[0, :])
    ax_plhr = fig.add_subplot(gs[1, 0])
    ax_vlf = fig.add_subplot(gs[1, 1])
    fig.suptitle("PWING Filtering Stages - Frequency Spectrum Comparison", fontsize=14, fontweight="bold")
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    styles = ["-", "--", "-.", ":"]
    for idx, (name, sig) in enumerate(filtered_signals.items()):
        f_axis, psd_x = scipy.signal.welch(np.real(sig), fs=fs, window="hann", nperseg=8192, noverlap=4096, scaling="density")
        _, psd_y = scipy.signal.welch(np.imag(sig), fs=fs, window="hann", nperseg=8192, noverlap=4096, scaling="density")
        psd = psd_x + psd_y
        f_khz = f_axis / 1000.0
        c = colors[idx % len(colors)]
        ls = styles[idx % len(styles)]
        alpha = 0.85 if idx == len(filtered_signals) - 1 else 0.7
        ax_full.semilogy(f_khz, psd, label=name, color=c, linestyle=ls, alpha=alpha, lw=1.2)
        ax_plhr.semilogy(f_axis, psd, label=name, color=c, linestyle=ls, alpha=alpha, lw=1.2)
        ax_vlf.semilogy(f_khz, psd, label=name, color=c, linestyle=ls, alpha=alpha, lw=1.2)
    ax_full.set_xlabel("Frequency (kHz)", fontsize=14)
    ax_full.set_ylabel("PSD ($nT^2/Hz$)", fontsize=14)
    ax_full.set_xlim(0, 20)
    ax_full.set_title("Full VLF Band (0 - 20 kHz)", fontsize=11, fontweight="semibold")
    ax_full.grid(True, which="both", alpha=0.3)
    ax_full.tick_params(axis='both', labelsize=14)
    ax_full.legend(loc="lower left", framealpha=0.9, fontsize=12)
    ax_plhr.set_xlabel("Frequency (Hz)", fontsize=14)
    ax_plhr.set_ylabel("PSD ($nT^2/Hz$)", fontsize=14)
    ax_plhr.set_xlim(0, 2000)
    ax_plhr.set_title("Zoom: PLHR Band (0 - 2 kHz, 50 Hz Harmonics)", fontsize=11, fontweight="semibold")
    ax_plhr.grid(True, which="both", alpha=0.3)
    ax_plhr.tick_params(axis='both', labelsize=14)
    for harmonic in range(100, 2000, 100):
        ax_plhr.axvline(harmonic, color="gray", linestyle=":", alpha=0.35, lw=0.8)
    ax_vlf.set_xlabel("Frequency (kHz)", fontsize=14)
    ax_vlf.set_ylabel("PSD ($nT^2/Hz$)", fontsize=14)
    ax_vlf.set_xlim(11, 20)
    ax_vlf.set_title("Zoom: VLF Transmitter Band (11 - 20 kHz)", fontsize=11, fontweight="semibold")
    ax_vlf.grid(True, which="both", alpha=0.3)
    ax_vlf.tick_params(axis='both', labelsize=14)
    if outfile:
        plt.savefig(outfile, dpi=200)
        print(f"Saved: {outfile}")
    return fig

def main():
    parser = argparse.ArgumentParser(description="Demonstrate PWING filtering steps on ANG station data.")
    parser.add_argument("--file", default="tmp/VLF04_20241231235000_40k_03.ANG", help="Input ANG file")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--duration", type=float, default=30.0, help="Duration in seconds to process (default: 30)")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Start offset in seconds (default: 0)")
    parser.add_argument("--outdir", default="output/figures", help="Output directory for saved figures")
    parser.add_argument("--save", action="store_true", default=True, help="Save figures to outdir")
    parser.add_argument("--no-show", action="store_true", default=True, help="Skip showing GUI window")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logs")
    args = parser.parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    logger = setup_logger("filtering_steps", args.verbose)
    os.makedirs(args.outdir, exist_ok=True)
    config = load_config(args.config)
    logger.info(f"Loading ANG data from {args.file} (start: {args.start_sec}s, duration: {args.duration}s)...")
    dt64, fs, station, data_v, raw_signal = fast_read_pwing(args.file, start_sec=args.start_sec, duration=args.duration)
    logger.info(f"Loaded station: {station}, timestamp: {dt64}, samples: {len(raw_signal)}")
    logger.info("Computing raw spectral and polarization parameters...")
    raw_params = compute_spectrogram_params(raw_signal, dt64, fs=fs, fftlen=4096, nmax=16384)
    raw_fig_path = os.path.join(args.outdir, "ang_01_raw_parameters.png") if args.save else None
    plot_four_parameters(raw_params, f"ANG Station (Raw Unfiltered - {dt64})", outfile=raw_fig_path)
    logger.info("Applying sequential filtering (PLHR -> VLF -> Sferics)...")
    filtered_signals = apply_stepwise_filtering(raw_signal, config, logger, fs=fs, step_sec=5.0)
    stages_params = {}
    for name, sig in filtered_signals.items():
        logger.info(f"Calculating spectrogram for {name}...")
        stages_params[name] = compute_spectrogram_params(sig, dt64, fs=fs, fftlen=4096, nmax=16384)
    prog_fig_path = os.path.join(args.outdir, "ang_02_filtering_progression_bsum.png") if args.save else None
    plot_progression_bsum(stages_params, outfile=prog_fig_path)
    spec_fig_path = os.path.join(args.outdir, "ang_03_spectral_comparison.png") if args.save else None
    plot_spectral_comparison(filtered_signals, fs, outfile=spec_fig_path)
    clean_params = stages_params["After Sferics Removal"]
    clean_fig_path = os.path.join(args.outdir, "ang_04_filtered_parameters.png") if args.save else None
    plot_four_parameters(clean_params, f"ANG Station (Fully Filtered - {dt64})", outfile=clean_fig_path)
    logger.info("All filtering step plots successfully generated!")
    if not args.no_show and matplotlib.get_backend().lower() != "agg":
        plt.show()

if __name__ == "__main__":
    main()
