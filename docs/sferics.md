# Sferic detection, catalogs and training data

`src/pwing_filtering/sferics.py` is an event-based detector, separate from the
adaptive removal filter (`removepeakvalues.py`). The adaptive filter removes whatever
fraction of the data you ask for (`sfericlosspercent`); the detector finds *individual*
sferics regardless of how many there are and measures them.

## Algorithm
1. Zero-phase 4th-order Butterworth band-pass (default 1.5-15 kHz) of both channels,
   applied to the signal after the power-line and transmitter filters.
2. Envelope of the horizontal field vector: `sqrt(|a_NS|^2 + |a_EW|^2)` with `a` the analytic signal.
3. Noise sigma from a low quantile (25%) of the envelope in 0.25 s blocks (robust against
   the sferics themselves; for Gaussian noise `env^2 ~ sigma^2 chi2(4)`).
4. Hysteresis threshold: runs above `k_edge` (3) sigma that contain a peak above `k_detect` (6.5) sigma.
5. Bursts are split into one event per stroke at the valleys between prominent envelope
   peaks (`split_*` parameters).
6. Per event: onset/end, sub-sample peak time, 50% rise time, peak amplitude [V], SNR,
   energy, azimuth of the B-field axis (PCA of NS/EW around the peak) and linearity.

Validation on synthetic data (`tests/test_sferics.py`): no false alarms on 60 s of noise,
all injected sferics found, timing scatter ~20 us, azimuth error ~1.6 deg, 112/112
strokes of multi-stroke bursts recovered (77/112 without splitting).

## Catalog
`sferic_detection.write_catalog: true` in `config.json` writes
`<catalog_dir>/<file>_sferics.csv` per input file (default `<output_dir>/sferics/`).
Columns: `t_peak_utc`, `t_50_utc`, `t_onset_utc` (UTC, microsecond resolution),
`t_peak_s` (seconds since first sample), `duration_ms`, `peak_V`, `snr`, `energy_V2s`,
`b_az_deg` (azimuth of the field axis, clockwise from North, 0-180), `bearing_mod180_deg`
(`b_az + 90`, direction of the source modulo 180), `linearity`.

## Things to know before using the catalog for timing or source studies
* **Time base.** UTC time = file header time + sample index / 40 kHz. The header has 1 ms
  resolution and the nominal sampling rate is assumed exact (the reader contains a note that
  the stored rate is wrong). Neither has been verified against an absolute reference.
  File start times differ between stations by up to ~1 s (e.g. OUJ 21:00:00.190,
  KAP 21:00:01.138), so the header time is the only way to align them.
* **`t_peak` has a waveform-dependent bias** relative to the true onset of the discharge
  (about +80 us for a 6 kHz damped oscillation in the synthetic test) with ~20 us scatter.
  A constant bias does not matter when you look for a station clock offset of milliseconds or
  more; compare residual *distributions* rather than single events. `t_50` is a second proxy.
* **Propagation.** ~3.3 us per km at c; VLF group velocity in the Earth-ionosphere waveguide is
  slightly lower and frequency dependent, so long paths disperse the waveform (also
  shifting the envelope peak).
* **Bearing.** The 180 deg ambiguity of a magnetic-only measurement is not resolved, and the
  sensor orientation (NS channel sign, North alignment) is assumed from the reader's comment,
  not checked.
* **Density.** In the 52 test files (OUJ, KAP, MOS, KAG, ATH, ANG; 2022-2024) the detector finds
  150-440 events per second (23-54% of the time lies inside event extents at SNR >= 6.5; KAP is the
  densest, ATH and OUJ 2024-12-31 the sparsest), so nearest-neighbour
  matching between stations or against a lightning list has a high chance-coincidence rate.
  Match with distance/bearing constraints and use the strongest events.

## Training data
`scripts/export_sferic_training.py FILES --out set.npz` cuts fixed windows
(default 0.1 s) around events and from background and saves per-sample labels. The labels
are *weak* (they come from this detector); events weaker than `--label-min-snr` (15) count as
background. Because sferics are so dense here, windows free of labelled samples are rare:
at `--label-min-snr 15` only ~100-250 of 500 requested background windows exist per file, at 25
about 230-650. See the script docstring for the array layout.

## Removal with the detector
`remove_peaks.method: "events"` builds the removal mask from the detected events instead of
the adaptive threshold. Keys in `remove_peaks`:

| key | meaning |
|---|---|
| `events_pad_before_s`, `events_pad_after_s` | padding of each event (0.5 ms / 1 ms) |
| `events_min_snr` | drop events below this detector SNR (default 0) |
| `events_min_rms_pT` | remove only *rejected parts* whose RMS of \|B\| in the detection band is at least this value [pT] |
| `events_max_loss_percent` | upper limit of the data loss per `chunk_seconds` block; if exceeded, the strongest parts (highest RMS, else SNR) are removed first |

A rejected part is a contiguous run of padded events (overlapping events merge). Its RMS is
computed after converting the band-limited channels to pT with the station's gain table
(`calibration.stations.<CODE>`, incl. `correction_factor`; `sferics.to_tesla`), so the
threshold is a physical field amplitude and transfers between stations with calibrated sensors.

Current setting: `events_min_rms_pT: 1.5`, `events_max_loss_percent: 30`.
Removing every detected event discards 50-67 % of the data at ANG/OUJ (the detector also finds
the continuous background of distant sferics). Statistics (`scripts/sferic_stats.py`,
`scripts/sferic_threshold_stats.py`): ANG 2024-12..2025-02 and OUJ (all data). 1.5 pT
corresponds to ~0.5 V part RMS (pT/V ~ 3.1 over 1.5-15 kHz); in volts this gave a mean
rejection of 14 % (ANG) / 17 % (OUJ) without the cap, ~0-10 % around local noon and up to the
30 % cap on active evenings (~9-10 % of 5 s windows). A noise-relative threshold (multiple of
the daily noise floor) was not transferable: the OUJ floor is ~2x higher than ANG with the same
sensor type. The `"adaptive"` method is still available.
