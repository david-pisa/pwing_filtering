# Implementation Plan: PWING Filtering Demonstration and Analysis Scripts

Develop three standalone, modular, and publication-ready Python scripts to demonstrate and analyze the PWING VLF filtering pipeline using the binary files in `tmp/`:

1. **Script 1 (`scripts/plot_filtering_steps.py`)**: Demonstrates each step of the PWING filtering pipeline on the ANG station (`tmp/VLF04_20241231235000_40k_03.ANG`).
   - Computes and plots raw unfiltered parameters: $B_{\text{sum}}$, ellipticity, degree of polarization / planarity, and $\tau$ angle.
   - Computes and plots the sequential filtering progression:
     - Stage 0: Raw unfiltered signal
     - Stage 1: Power Line Harmonic Radiation (PLHR) notch filtering
     - Stage 2: VLF transmitter attenuation (`attenuateVLFstations`)
     - Stage 3: Sferics / peak value removal (`removepeakvalues`)
   - Produces multi-panel spectrograms and spectral slice comparisons showing where noise lines and sferics are suppressed.

2. **Script 2 (`scripts/plot_sferic_filtering.py`)**: Detailed analysis of sferics removal.
   - Shows the exact pieces of signal filtered out by `removepeakvalues`.
   - Time Domain: Waveform comparison of raw vs. cleaned vs. removed sferic impulses with detection threshold and gating envelope.
   - Frequency Domain: 3-panel spectrogram comparison (Input, Clean, and Removed sferics displaying vertical broadband lightning tracks) and Power Spectral Density (PSD) comparison.

3. **Script 3 (`scripts/compare_plhr_noise.py`)**: Compares PLHR noise across three synchronized VLF stations in `tmp/`:
   - **ATH** (`tmp/VLF01_...ATH`): Athabasca, Canada (North American 60 Hz power grid)
   - **ANG** (`tmp/VLF04_...ANG`): Angeli, Finland (Nordic 50 Hz power grid)
   - **OUJ** (`tmp/VLF10_...OUJ`): Oulujärvi, Finland (Nordic 50 Hz power grid)
   - Highlights the 50 Hz vs. 60 Hz harmonic combs, line amplitudes, and spectral noise floors.

## Verification Plan
- Run `python3 scripts/plot_filtering_steps.py --duration 30 --save` and verify generated figures.
- Run `python3 scripts/plot_sferic_filtering.py --duration 5 --save` and verify time/frequency figures.
- Run `python3 scripts/compare_plhr_noise.py --duration 30 --save` and verify cross-station comparison figures.
