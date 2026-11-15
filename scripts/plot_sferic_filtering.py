#!/usr/bin/env python3
"""
plot_sferic_filtering.py
-----------------------
Demonstrates sferics (lightning impulse) removal on PWING VLF data:
1. Time Domain:
   - Raw/input waveform with impulsive sferic spikes
   - Bandpass detection power and adaptive threshold (refvalue)
   - Gating function (peakfiltvector)
   - Cleaned output signal waveform
   - Filtered-out signal waveform (isolated sferic impulses)
2. Frequency Domain:
   - Time-frequency spectrograms of Input vs Cleaned vs Removed Sferics
   - Power Spectral Density (PSD) comparison showing noise floor depression

Usage:
  python3 scripts/plot_sferic_filtering.py [--duration 5.0] [--zoom-sec 0.5] [--save] [--no-show]
"""
import os, sys, argparse
from pathlib import Path
import numpy as np
import scipy.signal
import scipy.fft as scifft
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

def extract_sferic_components(vlfdata, config, logger, fs=40000.0):
    """
    Performs sferic filtering while extracting the internal detection envelope,
    adaptive threshold, gating vector, and the filtered-out sferic signal.
    """
    rempeakvalue = config.get("rempeakvalue", 0.15)
    rempvmaxfreq = config.get("rempvmaxfreq", 15800)
    rempvminfreq = config.get("rempvminfreq", 800)
    Sfericlosspercent = config.get("sfericlosspercent", 30)
    Rempvlimit = config.get("rempvlimit", 0.01)
    corrstep = config.get("corrstep", 0.0001)
    trackcounterlimit = config.get("trackcounterlimit", 500)
    datalen = len(vlfdata)
    detectingdivision = int(datalen / fs / config.get("detectingdivision_factor", 0.0025))
    BGRdivision = int(datalen / fs / config.get("bgrdivision_factor", 0.05))

    PLfft = scifft.fft(vlfdata)
    Freq = scifft.fftfreq(datalen, 1.0 / fs)
    dF = Freq[1]
    fmax = int(rempvmaxfreq / dF)
    fmin = int(rempvminfreq / dF)
    valdiff = fmax - fmin
    PLfftwindow = scipy.signal.windows.kaiser(valdiff, 10)
    RPfft = np.zeros(len(PLfft), dtype=complex)
    RPfft[fmin:fmax] = PLfft[fmin:fmax] * PLfftwindow
    RPfft[-fmax:-fmin] = PLfft[-fmax:-fmin] * PLfftwindow

    RPvlfdata = scifft.ifft(RPfft)
    RPvlfdata = RPvlfdata - np.mean(RPvlfdata)
    RPvlfdata = np.real(RPvlfdata * np.conjugate(RPvlfdata))

    rawstep = datalen / detectingdivision
    dind = (np.ceil(np.arange(0, detectingdivision + 1, dtype=np.int32) * rawstep)).astype(int)
    for div in range(0, detectingdivision):
        RPvlfdata[dind[div]:dind[div+1]] = np.sqrt(np.mean(RPvlfdata[dind[div]:dind[div+1]]))

    rawstep_bgr = datalen / BGRdivision
    dind_bgr = (np.ceil(np.arange(0, BGRdivision + 1, dtype=np.int32) * rawstep_bgr)).astype(int)
    BRPvlfdatava = np.zeros(datalen)
    for div in range(0, BGRdivision):
        BRPvlfdatava[dind_bgr[div]:dind_bgr[div+1]] = np.min(RPvlfdata[dind_bgr[div]:dind_bgr[div+1]])

    trackcounter = 0
    trackaccuracy = 10.0
    while trackaccuracy > 1.0:
        refvalue = np.sqrt(rempeakvalue**2 + 4 * (BRPvlfdatava * BRPvlfdatava))
        peakfiltvector = 0.5 * np.sign(-RPvlfdata + refvalue) + 0.5
        datalossestimate = 100.0 * (1.0 - (np.sum(np.real(peakfiltvector)) / datalen))
        corrdir = np.sign(datalossestimate - Sfericlosspercent)
        corrsize = abs((datalossestimate - Sfericlosspercent) * corrstep)
        trackaccuracy = abs(Sfericlosspercent - datalen if False else (datalossestimate - Sfericlosspercent))
        rempeakvalue = rempeakvalue + corrdir * corrsize
        if rempeakvalue < Rempvlimit:
            rempeakvalue = Rempvlimit
            trackaccuracy = 0.1
        trackcounter += 1
        if trackcounter >= trackcounterlimit:
            break

    refvalue = np.sqrt(rempeakvalue**2 + 4 * (BRPvlfdatava * BRPvlfdatava))
    peakfiltvector = 0.5 * np.sign(-RPvlfdata + refvalue) + 0.5
    clean_signal = np.real(peakfiltvector) * vlfdata
    removed_signal = vlfdata - clean_signal

    return {
        "input": vlfdata,
        "clean": clean_signal,
        "removed": removed_signal,
        "envelope": RPvlfdata,
        "threshold": refvalue,
        "mask": np.real(peakfiltvector),
        "rempeakvalue": rempeakvalue
    }

def plot_time_domain(sferic_dict, fs=40000.0, zoom_start=0.5, zoom_sec=0.5, outfile=None):
    datalen = len(sferic_dict["input"])
    t_total = np.arange(datalen) / fs
    i0 = int(zoom_start * fs)
    i1 = int((zoom_start + zoom_sec) * fs)
    i1 = min(i1, datalen)
    t_zoom = (t_total[i0:i1] - zoom_start) * 1000.0

    fig, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=True, constrained_layout=True)
    fig.suptitle(f'Sferic Filtering in Time Domain (Zoom: {zoom_sec*1000:.0f} ms); Rejection rate: {100*(1 - np.sum(sferic_dict["mask"][i0:i1]) / len(sferic_dict["mask"][i0:i1])):.1f} %', fontsize=14, fontweight="bold")

    axes[0].plot(t_zoom, np.real(sferic_dict["input"][i0:i1]), color="#1f77b4", lw=0.9, label="Input Waveform ($)")
    axes[0].set_ylabel("Input (V)")
    axes[0].set_title("(a) Input Signal (Waves + Impulsive Sferic Spikes)", fontsize=11, loc="left")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t_zoom, sferic_dict["envelope"][i0:i1], color="#ff7f0e", lw=1.0, label="RMS Power (800-15800 Hz)")
    axes[1].plot(t_zoom, sferic_dict["threshold"][i0:i1], color="red", ls="--", lw=1.2, label="Adaptive Threshold ($)")
    axes[1].set_ylabel("Level")
    axes[1].set_title("(b) Detection Envelope vs. Adaptive Threshold", fontsize=11, loc="left")
    axes[1].legend(loc="upper left", framealpha=0.9)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t_zoom, sferic_dict["mask"][i0:i1], color="#2ca02c", lw=1.2)
    axes[2].set_ylabel("Gating (0/1)")
    axes[2].set_ylim(-0.1, 1.1)
    axes[2].set_title("(c) Filter Gate Mask ($: 1 = Retain, 0 = Suppress)", fontsize=11, loc="left")
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(t_zoom, np.real(sferic_dict["clean"][i0:i1]), color="#2ca02c", lw=0.9)
    axes[3].set_ylabel("Clean (V)")
    axes[3].set_title("(d) Retained Clean Signal (Impulses Suppressed)", fontsize=11, loc="left")
    axes[3].grid(True, alpha=0.3)

    axes[4].plot(t_zoom, np.real(sferic_dict["removed"][i0:i1]), color="#d62728", lw=0.9)
    axes[4].set_ylabel("Removed (V)")
    axes[4].set_xlabel("Time relative to start (ms)")
    axes[4].set_title("(e) Filtered-Out Piece of Signal (Isolated Sferic Impulses)", fontsize=11, loc="left")
    axes[4].grid(True, alpha=0.3)

    if outfile:
        plt.savefig(outfile, dpi=200)
        print(f"Saved: {outfile}")
    return fig

def plot_frequency_domain(sferic_dict, fs=40000.0, nfft=1024, outfile=None):
    signals = {
        "Input Signal (Before Sferic Filter)": sferic_dict["input"],
        "Retained Signal (Cleaned Background Waves)": sferic_dict["clean"],
        "Filtered-Out Signal (Removed Sferics)": sferic_dict["removed"],
    }

    fig = plt.figure(figsize=(13, 11), constrained_layout=True)
    gs = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1, 1.2])
    fig.suptitle("Sferic Filtering in Frequency Domain: Time-Frequency & PSD Comparison", fontsize=14, fontweight="bold")

    axes_spec = [fig.add_subplot(gs[i]) for i in range(3)]
    ax_psd = fig.add_subplot(gs[3])

    noverlap = nfft // 2
    vmin_list, vmax_list = [], []
    spec_data = []
    for name, sig in signals.items():
        f, t, Sxx = scipy.signal.spectrogram(
            sig, fs=fs, window="hann", nperseg=nfft, noverlap=noverlap, return_onesided=False
        )
        pos_mask = f >= 0
        f_pos = f[pos_mask] / 1000.0
        Sxx_pos = np.abs(Sxx[pos_mask, :])**2
        spec_data.append((t, f_pos, Sxx_pos, name))
        vals = Sxx_pos[Sxx_pos > 0]
        vmin_list.append(np.percentile(vals, 5))
        vmax_list.append(np.percentile(vals, 99.5))

    vmin = max(min(vmin_list), 1e-13)
    vmax = max(vmax_list)

    for i, (t, f_pos, Sxx_pos, name) in enumerate(spec_data):
        ax = axes_spec[i]
        extent = [t[0], t[-1], f_pos[0], f_pos[-1]]
        im = ax.imshow(
            np.clip(Sxx_pos, 1e-15, None), origin="lower", extent=extent, aspect="auto",
            cmap="turbo", norm=LogNorm(vmin=vmin, vmax=vmax)
        )
        ax.set_ylabel("Freq (kHz)", fontsize=14)
        ax.set_title(f"({chr(97+i)}) Spectrogram: {name}", fontsize=11, loc="left", fontweight="semibold")
        ax.tick_params(axis='both', labelsize=14)

        cb = fig.colorbar(im, ax=ax, pad=0.01)
        cb.set_label("$nT^2/Hz$", fontsize=14)
        if i < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Elapsed Time (s)", fontsize=14)

    colors = ["#1f77b4", "#2ca02c", "#d62728"]
    styles = ["-", "--", "-."]
    for i, (name, sig) in enumerate(signals.items()):
        f_x, psd_x = scipy.signal.welch(np.real(sig), fs=fs, window="hann", nperseg=4096, noverlap=2048)
        f_y, psd_y = scipy.signal.welch(np.imag(sig), fs=fs, window="hann", nperseg=4096, noverlap=2048)
        psd_total = psd_x + psd_y
        ax_psd.semilogy(f_x / 1000.0, psd_total, label=name, color=colors[i], ls=styles[i], lw=1.5, alpha=0.85)
    ax_psd.set_xlabel("Frequency (kHz)", fontsize=14)
    ax_psd.set_ylabel("Total PSD ($nT^2/Hz$)", fontsize=14)
    ax_psd.tick_params(axis='both', labelsize=14)
    ax_psd.set_xlim(0, 20)
    ax_psd.set_title("(d) Power Spectral Density Comparison (0 - 20 kHz)", fontsize=11, loc="left", fontweight="semibold")
    ax_psd.grid(True, which="both", alpha=0.3)
    ax_psd.legend(loc="lower left", framealpha=0.9)


    if outfile:
        plt.savefig(outfile, dpi=200)
        print(f"Saved: {outfile}")
    return fig

def main():
    parser = argparse.ArgumentParser(description="Demonstrate sferic filtering in time and frequency domains.")
    parser.add_argument("--file", default="tmp/VLF04_20241231235000_40k_03.ANG", help="Input binary data file")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--duration", type=float, default=5.0, help="Duration in seconds to analyze (default: 5.0s)")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Start offset in seconds (default: 0s)")
    parser.add_argument("--zoom-start", type=float, default=0.5, help="Start of time zoom in seconds (default: 0.5s)")
    parser.add_argument("--zoom-sec", type=float, default=0.5, help="Duration of time zoom in seconds (default: 0.5s)")
    parser.add_argument("--outdir", default="output/figures", help="Output directory for saved figures")
    parser.add_argument("--save", action="store_true", default=True, help="Save figures to outdir")
    parser.add_argument("--no-show", action="store_true", default=True, help="Skip showing GUI window")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logs")
    args = parser.parse_args()

    if args.no_show:
        matplotlib.use("Agg")
    logger = setup_logger("sferic_demo", args.verbose)
    os.makedirs(args.outdir, exist_ok=True)
    config = load_config(args.config)

    logger.info(f"Loading data from {args.file} (start: {args.start_sec}s, duration: {args.duration}s)...")
    dt64, fs, station, data_v, raw_signal = fast_read_pwing(args.file, start_sec=args.start_sec, duration=args.duration)

    logger.info("Applying PLHR and VLF transmitter filters prior to sferic analysis...")
    sig_plhr = PLHRfilter(raw_signal, config.get("plhr_filter", {}), logger, fs=fs)
    sig_vlf = attenuateVLFstations(sig_plhr, config.get("attenuate_vlf", {}), logger, fs=fs)

    logger.info("Extracting sferic filtering components...")
    peak_cfg = config.get("remove_peaks", {})
    sferic_dict = extract_sferic_components(sig_vlf, peak_cfg, logger, fs=fs)

    logger.info("Plotting time-domain sferic filtering details...")
    t_fig_path = os.path.join(args.outdir, "sferic_01_time_domain.png") if args.save else None
    plot_time_domain(sferic_dict, fs=fs, zoom_start=args.zoom_start, zoom_sec=args.zoom_sec, outfile=t_fig_path)

    logger.info("Plotting frequency-domain sferic filtering details...")
    f_fig_path = os.path.join(args.outdir, "sferic_02_frequency_domain.png") if args.save else None
    plot_frequency_domain(sferic_dict, fs=fs, outfile=f_fig_path)

    logger.info("Sferic filtering demonstration complete!")
    if not args.no_show and matplotlib.get_backend().lower() != "agg":
        plt.show()

if __name__ == "__main__":
    main()
