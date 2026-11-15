# Walkthrough: PWING Filtering Demonstration and Analysis Scripts

All three requested scripts have been implemented, verified, and saved to scripts/.

## 1. Script 1: Multi-stage Filtering for ANG (scripts/plot_filtering_steps.py)
- Plots raw data: BSUM, ELL, planarity (DOP), and tau.
- Sequentially applies PLHR filter, VLF transmitter attenuation, and sferics removal.
- Outputs:
  - output/figures/ang_01_raw_parameters.png
  - output/figures/ang_02_filtering_progression_bsum.png
  - output/figures/ang_03_spectral_comparison.png
  - output/figures/ang_04_filtered_parameters.png

## 2. Script 2: Sferic Filtering in Time & Frequency (scripts/plot_sferic_filtering.py)
- Extracts pieces of signal filtered out by sferic removal.
- Outputs:
  - output/figures/sferic_01_time_domain.png (input, detection envelope, threshold, clean, and isolated removed impulses)
  - output/figures/sferic_02_frequency_domain.png (spectrograms of input, clean, and removed sferics + PSD)

## 3. Script 3: PLHR Noise Comparison for ATH, ANG, OUJ (scripts/compare_plhr_noise.py)
- Compares 60 Hz harmonics (ATH) vs 50 Hz harmonics (ANG, OUJ).
- Outputs:
  - output/figures/plhr_01_comparison_spectra.png
  - output/figures/plhr_02_comparison_spectrograms.png
  - output/figures/plhr_03_harmonic_snr.png
