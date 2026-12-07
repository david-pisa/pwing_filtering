# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.2] - 2026-12-07

### Fixed
- Polarization angle tau now uses `arctan2` (full quadrant); previously folded into +-45 deg.
- Removed unused per-sample `time` list (multi-GB memory waste per worker).
- Output directory is created automatically; default `output_dir` is now `output`.
- Channel reshape uses the header channel count; reader uses `np.frombuffer`.
- Filtering blocks now overlap (0.5 s, discarded) instead of being tapered with no overlap, which put an amplitude dip every 5 s.
- One failing file no longer aborts the whole batch.
- `get_stokes` raises `ValueError` for bad input dimensions.
- `attenuate_vlf` and `remove_peaks` now honour their `config.json` parameters (previously hard-coded); `removepeakvalues: false` disables the sferic filter.
- Sferic-filter tracking failure is now logged as a warning instead of silently skipping the filter.
- NaN/inf in the CDF output are replaced by the fill value (-1e31); VALIDMAX of BSUM is computed from valid data only.

### Added
- Frequency-dependent B-field calibration of BSUM (nT²/Hz) from the ISEE gain tables (`calibration/`, `calibration.stations` in `config.json`); verified against the gain tables stored in the ISEE reference CDFs (OUJ, KAP).
- Single-channel processing (`general.channels`: `"both"`, `"NS"`, `"EW"`): filters and BSUM use only the selected component; ellipticity, tau and Dp2 are written as fill values, sferic catalog `b_az`/`linearity` as NaN.
- CDF output options `general.cdf_float32` (store BSUM, ellipticity, tau, Dp2 as CDF_FLOAT) and `general.cdf_compression` (gzip level 0-9); both enabled in the default config (float32, level 6).
- `plot_filtered_cdf.plot_file`: optional frequency range (`fmin`, `fmax`), logarithmic frequency axis (`logf`), polarization panels masked below a per-frequency BSUM percentile (`mask_pct`) and reversed DOP colormap (`dop_reversed`); defaults unchanged.
- `__version__` in the `pwing_filtering` package.
- PLHR mains-frequency tracking (median peak/nominal ratio of the 50 Hz harmonics per block, carried between blocks); `filtermode`, `checkband`, `prevcorrfactor`, `plhrmaxline` now used. `correctplhrfilterlosses` is still not implemented.
- `calibration.nT_per_V` config option; BSUM is written in nT^2/Hz when set.

### Changed
- `get_smx` now returns a proper one-sided PSD (window-power normalised, unit^2/Hz). BSUM values are ~6.5x larger than before (old normalisation was not a PSD); polarization parameters are unaffected.

### Sferic filter (`removepeakvalues`)
- Threshold search is now a bisection instead of a tiny fixed-step iteration, which failed to converge in 6 of 8 blocks (sferic filter was silently skipped). Converges in all blocks of the test file and is ~4x faster.
- Mask edges are smoothed (`roundingbeeta`, new `roundingwidth_s`, default 1 ms) without un-removing any detected sferic.
- Power-loss correction implemented (`correctprloss`, `prlossresetlimit`): `get_smx(..., mask=, resetlimit=)` scales every FFT segment by 1/(remaining power fraction) and excludes segments below the reset limit from the block average; blocks with no valid segment become fill values.
- Per-block `rempeakvalue` and data loss are logged (`saverempeakvalue`).
- Removed obsolete keys `corrstep`, `lossestim`; added `losstolerance`, `roundingwidth_s`. `removepeakvalues(..., return_mask=True)` additionally returns the mask and threshold (default return value unchanged).

### VLF transmitter attenuation (`attenuateVLFstations`)
- Station list entries may be `{"f","zero","win","beta"}` objects; the broad transmitters near 16.6, 18.1 and 18.9 kHz now get plateau notches (16.55/18.08 kHz entries replaced, 18.9 kHz added). Their residual in the test file dropped by 2-4 orders of magnitude and no longer smears into the neighbouring spectrum when the sferic mask is applied.
- New `minpeakratio` (default 6): notch only if the transmitter is present. Previously every listed frequency was notched, e.g. 12.09, 14.5 and 16.25 kHz where nothing is transmitted.
- Frequencies above Nyquist are skipped instead of ending the loop (list order no longer matters).

### Notched bands and PLHR lines
- `attenuateVLFstations(..., return_bands=True)` also returns the (f_low, f_high) ranges attenuated by more than 20 dB; the pipeline writes those bins as fill values (`general.fill_notched_bands`). 6.2% of the bins in the test file.
- Added 1050, 1150 and 1250 Hz (21st/23rd/25th mains harmonics) to `plchecklines`; the strong 1150 Hz line dropped from ~2e-3 to ~2e-6.
- `plchecklines` now contains every 50 Hz harmonic from 50 to 3850 Hz (plus the non-mains lines 572, 575, 739 Hz). Harmonics are only notched where detected (`maxmeanratio`). In the test file the 49 Hz line fell from 6.4e-3 to 3.2e-5 and the 850 Hz line from 4.4e-4 to 2.1e-6; broadband levels are unchanged.

### Sferic detection
- New `sferics.py`: event-based sferic detector with per-stroke splitting, sub-sample peak time, amplitude, SNR, duration and B-field azimuth; catalog CSV writer; event-based removal mask (`remove_peaks.method: "events"`, see below) and label generation.
- `sferic_detection.write_catalog` writes a per-file CSV catalog.
- `scripts/export_sferic_training.py` exports labelled windows for model training.
- `make_filtered_signal(..., sferics=False)` returns the signal before sferic removal.
- `tests/test_sferics.py`: synthetic tests (run with pytest or by calling the test functions).
- See `docs/sferics.md` for algorithm, caveats on timing and the density of events.

### Sferic removal with the detector (`remove_peaks.method: "events"`, now the default)
- Only rejected parts (merged padded events) whose calibrated RMS of |B| in the detection band is at least `events_min_rms_pT` (1.5 pT) are removed (`sferics.to_tesla`, `sferics.part_rms`).
- The loss per `chunk_seconds` block is capped at `events_max_loss_percent` (30 %), removing the strongest parts first (`sferics.events_to_mask_capped`).
- Requires a calibrated station (`calibration.stations.<CODE>` or `nT_per_V`). The `"adaptive"` method is still available.

### PLHR mains-frequency tracking
- Two passes: coarse estimate from harmonics up to `coarsemaxline` (1 kHz) within `checkband`, then all harmonics within `finecheckband` (3 Hz) of n times the coarse estimate. Keeps high harmonics locked when the grid frequency drifts by ~0.1 Hz. `plchecklines` extended to 8.5 kHz.

### VLF transmitter list
- Broad MSK entries for 16.4, 17.0 and 18.3 kHz.

### Repository
- `.gitignore`: ignore the root `tmp/`, `output/` and the `data` symlink.

## [1.0.0] - 2026-07-07

### Added
- Initial release of the PWING VLF Data Processing and Filtering pipeline.
- `ANG_processing_v02.py`: Main parallel processing script that reads binary `.ANG` files, processes them, computes Stokes parameters, and outputs NASA CDF files.
- `PLHRfilter.py`: Filter to dynamically detect and remove Power Line Harmonic Radiation.
- `attenuateVLFstations.py`: Notch filter for known strong VLF transmitters (e.g., Russian Alpha system) to prevent sidelobe interference.
- `removepeakvalues.py`: Adaptive sferic filter for removing impulsive atmospheric noise.
- `requirements.txt`: Specified project dependencies (`cdflib`, `numpy`, `scipy`, `xarray`).
- `README.md`: Comprehensive documentation on project features, installation, and usage.
