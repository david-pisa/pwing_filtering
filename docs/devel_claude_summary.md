# Summary of the `devel_claude` work

Branch `devel_claude` (from `devel`). Detailed sferic documentation: `sferics.md`.

## 1. Pipeline changes (`PWING_processing.py` and filters)

| Area | Change |
|---|---|
| Correctness | `tau` computed with `arctan2`; binary reader uses `np.frombuffer` with `n_ch` reshape; removed a huge unused time list; output dir created with `os.makedirs` |
| Robustness | `safe_process_single_file` – one failing file no longer aborts a batch |
| Blocks | Filter blocks overlap (`general.chunk_seconds` = 5, `chunk_overlap_s` = 0.5) to avoid edge effects |
| Spectra | `get_smx` returns a proper one-sided PSD; BSUM in nT²/Hz when `calibration.nT_per_V` is set (null → V²/Hz with a warning; flat sensitivity assumed) |
| Fill values | NaN/inf → `-1e31` (`apply_fillval`); VALIDMAX taken from valid data |
| Notched bands | `general.fill_notched_bands`: bins attenuated >20 dB by transmitter notches become fill values in BSUM, ellipticity, tau, Dp2 |

### PLHR filter (`PLHRfilter.py`)
- Mains-frequency tracking, two passes: coarse from harmonics ≤ `coarsemaxline` (1 kHz) within `checkband` (7 Hz), then all harmonics within `finecheckband` (3 Hz) of n·f_coarse; median peak/nominal ratio; state carried between blocks. (Single pass with `plchecklines` up to 8.5 kHz lost lock during ~0.1 Hz grid dips, ANG 2025-01-23 13:12–13:21.)
- `plchecklines` now up to 8500 Hz (config).
- `plchecklines` = every 50 Hz harmonic 50–3850 Hz plus 572, 575, 739 Hz (80 entries).
- `correctplhrfilterlosses` is still **not implemented**.

### Transmitter filter (`attenuateVLFstations.py`)
- List entries may be dicts `{"f","zero","win","beta"}` (per-station widths).
- `minpeakratio` (6): a notch is applied only if a transmitter is actually present.
- `return_bands`; frequencies above Nyquist are skipped.
- Config: 16550 → `{16610, zero 260, win 300}`, 18080 → `{18100, zero 130, win 300}`, added `{18900, zero 140, win 300}`.

### Adaptive sferic removal (`removepeakvalues.py`, rewritten)
- Bisection (log space) on the threshold to reach `sfericlosspercent` ± `losstolerance`.
- Kaiser-smoothed mask edges (`roundingbeeta`, `roundingwidth_s`); smoothing acts only inside the removed region.
- `return_mask=True` returns `(data, mask, rempeakvalue)`; the mask feeds a power-loss correction in `get_smx` (`correctprloss`, `prlossresetlimit`).
- `remove_peaks.method`: `"adaptive"` or `"events"` (detector-based; now used with `events_min_rms_pT` 1.5 and `events_max_loss_percent` 30, see docs/sferics.md).

## 2. Sferic detector (`sferics.py`, new)

`detect_sferics(sig, fs)` → events + info. Band 1.5–15 kHz, analytic envelope of the NS/EW vector, noise sigma from a low quantile in 0.25 s blocks, hysteresis thresholds (`k_edge` = 3, `k_detect` = 6.5), one event per stroke (splitting).

Per event: `i_onset`, `i_end`, `t_peak` (sub-sample), `t_50`, `peak`, `snr`, `energy`, `b_az` (0–180°, clockwise from N), `linearity`.

- Catalog: `sferic_detection.write_catalog` writes CSV (`event_id, t_peak_utc, t_50_utc, t_onset_utc, t_peak_s, duration_ms, peak_V, snr, energy_V2s, b_az_deg, bearing_mod180_deg, linearity`).
- Training export: `scripts/export_sferic_training.py` → `.npz` + JSON (X (N,2,L) float32, weak labels y, sigma, start_utc, source_file, start_idx, event_id, fs). Options: `--label-min-snr` (15), `--min-snr`, `--max-neg-frac` (0.02), `--neg-ratio`, `--source prefiltered|raw`, `--n-pos`.
- Tests: `tests/test_sferics.py` (pytest not installed; call the functions directly).

### Synthetic validation
- 0 false alarms on 60 s of noise (rare marginal triggers at SNR ≈ 6.6).
- All injected sferics found; timing scatter ≈ 19 µs, constant waveform bias of ≈ +78 µs for `t_peak`.
- Bearing error: median 0.1°, std 1.6°.
- Multi-stroke bursts: 112/112 recovered with splitting vs 77/112 without.

## 3. Test on all data files

52 raw files from `tmp/` (KAG, KAP, MOS, OUJ × 12 each; ATH, ANG, OUJ_2022, OUJ_2024NY). `output/` held only figures.

- 0 failures, 0 warnings; no NaN; ellipticity ∈ [-1, 1], tau ∈ [0, 180], Dp2 ≤ 1.
- Sferic filter converged in all 6136 blocks: loss min/mean/max = 9.7 / 28.6 / 31.0 %.
- Fill fraction 0–6.2 % per file (OUJ/ANG ≈ 6 %, KAP ≈ 1.5 %, KAG/MOS ≈ 0.1 %).
- BSUM levels differ by orders of magnitude between stations (different gains) → per-station calibration needed.
- Sferic catalogs: 8,827,455 events total; events/s: KAG 190, KAP 422, MOS 260, OUJ 304, ATH 151, ANG 274, OUJ_2022 250, OUJ_2024NY 164; 23–54 % of the time lies inside event extents.
- Event-free training windows are rare (label-min-snr 15: ~0–240 of 500 background windows per file; 25: ~230–650).
- `remove_peaks.method: "events"` without a threshold removes too much in dense conditions (50–67 % at ANG/OUJ) → use `events_min_rms_pT` (calibrated part RMS) + `events_max_loss_percent`.

## 4. Absolute timing

- UTC = file header time (1 ms resolution) + sample index / 40 kHz; nominal fs assumed exact; **not verified** against an absolute reference.
- Header start times differ between stations by up to ≈ 1 s (e.g. OUJ 21:00:00.190, KAP 21:00:01.138).
- Cross-station coincidence test (OUJ/KAP/MOS/KAG, ±15 ms): delay histograms centred within ≈ ±1 ms of 0, but dominated by chance coincidences → inconclusive.
- Caveats: `t_peak` bias ≈ +80 µs; 180° bearing ambiguity with magnetic channels only; sensor orientation/sign convention assumed.
- Plan: match detected sferics to located lightning (expected arrival = t_lightning + distance/c, with bearing constraint), histogram the residuals per station → offset estimate.

## 5. Open items / needed input

- Calibration: ATH/KAP/ANG/OUJ now use the ISEE gain tables (nT²/Hz). **MOS has no calibration data and KAG is not in the IDL station list** – both stay in V²/Hz. Corrections ×1/1.1 (KAP, OUJ) follow the IDL script.
- Lightning network data format and station coordinates (for the timing matcher).
- ML framework preference (torch/sklearn not installed; h5py, pandas available).
- Improve labels: lightning-matched events, hand correction, synthetic injection; tune `split_*` (possible over-splitting at ~300 events/s).
- DoP ≈ 0.8 in valid bins next to notched 17.8–19.5 kHz (could widen fill threshold to 10 dB); 17.95/18.34 kHz notches still fire; PLHR notches are not filled.
- cdflib "invalid value encountered in cast" warning from Epoch conversion is benign.

## 6. Commits on `devel_claude`

`71f50ea` tau/reader/chunk overlap/error handling · `5b4e6a2` PLHR tracking, fill values, PSD in nT² · `6cd6beb` sferic bisection/smoothing/power-loss correction · `a370818` transmitter widths, minpeakratio, 18.9 kHz · `2881587` fill notched bands, 1050/1150/1250 Hz · `386faed` all 50 Hz harmonics · `34a323f` sferic detector, catalogs, training export, tests · `5694499` docs density correction.
