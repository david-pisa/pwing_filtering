# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-07-07

### Added
- Initial release of the PWING VLF Data Processing and Filtering pipeline.
- `ANG_processing_v02.py`: Main parallel processing script that reads binary `.ANG` files, processes them, computes Stokes parameters, and outputs NASA CDF files.
- `PLHRfilter.py`: Filter to dynamically detect and remove Power Line Harmonic Radiation.
- `attenuateVLFstations.py`: Notch filter for known strong VLF transmitters (e.g., Russian Alpha system) to prevent sidelobe interference.
- `removepeakvalues.py`: Adaptive sferic filter for removing impulsive atmospheric noise.
- `requirements.txt`: Specified project dependencies (`cdflib`, `numpy`, `scipy`, `xarray`).
- `README.md`: Comprehensive documentation on project features, installation, and usage.

## [Unreleased]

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
