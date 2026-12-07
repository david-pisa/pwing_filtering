import os
import json
import logging
import glob
import numpy as np
from pathlib import Path
import cdflib
import cdflib.xarray
from multiprocessing import Pool
from PLHRfilter import *
from attenuateVLFstations import *
from removepeakvalues import *
import sferics as sfx
import struct as st
import scipy as sci
import scipy.signal
import xarray as xr

def read_pwing_data(fpath):
    with open(fpath, mode='rb') as file: # b is important -> binary
        fileContent = file.read()
        d = st.unpack('<BBBBBBHBHBI3s13B', fileContent[0:32])
        dt = np.datetime64(f'{2000+d[0]}-{d[1]:02d}-{d[2]:02d}T{d[3]:02d}:{d[4]:02d}:{d[5]:02d}.{d[6]:03d}', 'us')
        fs = float(d[7]) # there is a bug, it should be 40e3
        if fs != 40000.:
            fs = fs
        exp0 = d[8]
        n_ch = d[9]
        station = d[11]
        nrec = len(fileContent[32:])//2
        nrec -= nrec % n_ch # drop an incomplete trailing sample frame
        data_raw = np.frombuffer(fileContent, dtype='<i2', count=nrec, offset=32).astype('float')
        data_v = np.reshape(data_raw, (n_ch, nrec//n_ch), 'F')
        data_v *= 20. / 65536. # raw -> V 
        # flip North-South -> South-North, then an incident angle can be called azimuth
        data_v[0, :] *= -1.
    return (dt, fs, n_ch, station, data_v)

def get_B_dipole(r, lat):
    B0 = 3.12e-5 # T
    lat = np.pi/2. - np.deg2rad(lat)
    return B0/r**3 * np.sqrt(1 + 3 * np.cos(lat)**2)


def get_logger(log_file):
    logger = logging.getLogger("PWING")
    if not logger.handlers:
        logger.setLevel(logging.DEBUG)
        fh = logging.FileHandler(log_file)
        ch = logging.StreamHandler()
        formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        logger.addHandler(fh)
        logger.addHandler(ch)
    return logger

def get_smx(wave, stime, fftlen=1024, nmax=32768, mask=None, resetlimit=0.5):
    """Spectral matrices from overlapping Hann-windowed FFTs, averaged over blocks of nmax samples.

    mask: optional per-sample multiplier (0..1) that the sferic filter applied to `wave`.
    For every FFT segment the remaining power fraction (Hann^2-weighted mean of mask^2)
    is computed; the segment's spectrum is divided by it (power-loss correction), and
    segments with less than `resetlimit` remaining are left out of the average. Blocks
    with no valid segment come out as NaN.
    """
    fs = 40000. # Hz
    Bx = np.real(wave)
    By = np.imag(wave)
    nsize = len(wave)
    hann = sci.signal.windows.hann(fftlen)
    hann2 = hann**2
    # scale so that J*conj(J) is the one-sided power spectral density [unit^2/Hz]
    psd_scale = np.sqrt(2. / (fs * np.sum(hann2)))
    Freq = sci.fft.fftfreq(fftlen, 1./fs)
    fftstep = fftlen // 2
    nseg = (nmax - fftlen) // fftstep + 1
    smx = []
    time = []
    for w in range(0, nsize, nmax // 2):
        if w + nmax > nsize:
            break
        Bxx = Bx[w:w+nmax]
        Byy = By[w:w+nmax]
        Jx = np.zeros((fftlen//2, nseg), dtype='complex')
        Jy = np.zeros((fftlen//2, nseg), dtype='complex')
        gain = np.ones(nseg)    # power-loss correction per segment
        weight = np.ones(nseg)  # 0 = segment reset (too much data removed)
        for k in range(nseg):
            s = k * fftstep
            Jx[:, k] = (sci.fft.fft(Bxx[s:s+fftlen] * hann) * psd_scale)[0:fftlen//2]
            Jy[:, k] = (sci.fft.fft(Byy[s:s+fftlen] * hann) * psd_scale)[0:fftlen//2]
            if mask is not None:
                m = mask[w+s:w+s+fftlen]
                frac = np.sum(hann2 * m**2) / np.sum(hann2)
                if frac < resetlimit or frac <= 0.:
                    weight[k] = 0.
                else:
                    gain[k] = 1. / frac
        Jxy = np.conjugate(Jy) * Jx
        gw = gain * weight
        wsum = np.sum(weight)
        with np.errstate(divide='ignore', invalid='ignore'):
            av_Jxx = np.real(np.sum(Jx*np.conjugate(Jx) * gw, axis=1)) / wsum
            av_Jyy = np.real(np.sum(Jy*np.conjugate(Jy) * gw, axis=1)) / wsum
            av_Jxy = np.sum(Jxy * gw, axis=1) / wsum
        sm = np.zeros((fftlen//2,2,2), dtype='complex')
        sm[:, 0, 0] = av_Jxx
        sm[:, 1, 1] = av_Jyy
        sm[:, 0, 1] = av_Jxy
        sm[:, 1, 0] = np.conjugate(av_Jxy)
        smx.append(sm)
        time.append(stime + np.timedelta64(int((w + nmax //2) / fs * 1e6), 'us'))
        
    return np.array(smx), np.array(Freq[0: fftlen // 2]), time
        
def get_stokes(sm):
    if sm.ndim == 4:
        Jxx = sm[:, :, 0, 0]
        Jyy = sm[:, :, 1, 1]
        Jxy = sm[:, :, 0, 1]
    elif sm.ndim == 3:
        Jxx = sm[:, 0, 0]
        Jyy = sm[:, 1, 1]
        Jxy = sm[:, 0, 1]
    elif sm.ndim == 2:
        Jxx = sm[0, 0]
        Jyy = sm[1, 1]
        Jxy = sm[0, 1]
    else:
        raise ValueError(f'Not allowed SMX dimension (expected 2,3,4 and given {sm.ndim})')
    #+= Stokes' parameters, Taubenschuss and Santolik, 2019 Springer
    # S = BxBx* + ByBy*
    # Q = BxBx* - ByBy*
    # U = 2 * Re(BxBy*)
    # V = 2 * Im(BxBy*)
    # tau = 0.5 * np.arctan(U/Q)
    # beta = 0.5 * np.arcsin(V/np.sqrt(Q**2+U**2+V**2))
    S = np.real(Jxx + Jyy)
    Q = np.real(Jxx - Jyy)
    U = 2. * np.real(Jxy)
    V = 2. * np.imag(Jxy)
    #-=
    tau = 0.5 * np.arctan2(U, Q) # (-90, 90] deg, full quadrant range
    with np.errstate(divide='ignore', invalid='ignore'):
        ellip = np.tan(0.5 * np.arcsin(np.clip(V/np.sqrt(Q**2 + U**2 + V**2), -1., 1.)))
    with np.errstate(divide='ignore', invalid='ignore'):
        Dp2 = np.sqrt(Q**2 + U**2 + V**2) / S
        Dl2 = np.sqrt(Q**2 + U**2) / S
        Dc2 = V / S
    #
    #ellip *= -1.
    #Dc2 *= -1.
    #
    return ellip, tau, Dp2, Dl2, Dc2

def add_istp_var(cdf, var_name, rec_vary, data, catdesc, fieldnam, units, vartype,
                 fillval, depend_0, display_type, validmin=None, validmax=None, format_type=None, scaletyp=None):
    cdf.write_var({"Variable": var_name, 
                   "Data_type": "",
                   "Num_elements": 1,
                   "Rec_vary": rec_vary}, var_data=data)
    cdf.write_attribute(var_name, 'CATDESC', catdesc)
    cdf.write_attribute(var_name, 'FIELDNAM', fieldnam)
    cdf.write_attribute(var_name, 'VAR_TYPE', vartype)
    cdf.write_attribute(var_name, 'UNITS', units)
    cdf.write_attribute(var_name, 'FILLVAL', fillval)
    cdf.write_attribute(var_name, 'DEPEND_0', depend_0)
    cdf.write_attribute(var_name, 'DISPLAY_TYPE', display_type)
    if validmin is not None:
        cdf.write_attribute(var_name, 'VALIDMIN', validmin)
    if validmax is not None:
        cdf.write_attribute(var_name, 'VALIDMAX', validmax)
    if format_type is not None:
        cdf.write_attribute(var_name, 'FORMAT', format_type)
    if scaletyp is not None:
        cdf.write_attribute(var_name, 'SCALETYP', scaletyp)

FILLVAL = -1e31

def apply_fillval(arr):
    # replace NaN/inf (e.g. empty spectra, zeroed data) by the CDF fill value
    arr = np.array(arr, dtype='float64')
    arr[~np.isfinite(arr)] = FILLVAL
    return arr

def save_to_cdf(out_path, times, freq, BSUM, ell, tau, Dp2, Dl2, Dc2, fs, station_cfg, bsum_units="V^2/Hz",
                channels="both", float32=False, compression=0):
    """float32: store BSUM/ellipticity/tau/Dp2 as CDF_FLOAT (half the size; the fill value
    -1e31 is representable). compression: CDF gzip level 0 (none) ... 9."""
    BSUM, ell, tau, Dp2 = (apply_fillval(a) for a in (BSUM, ell, tau, Dp2))
    if float32:
        BSUM, ell, tau, Dp2 = (a.astype('float32') for a in (BSUM, ell, tau, Dp2))
    if channels == "both":
        bsum_desc = "Sum of B-field Power"
    else:
        bsum_desc = f"B-field Power of the {channels} component only (single-channel processing)"
    # VALIDMAX must come from valid data only
    bsum_valid = BSUM[BSUM != FILLVAL]
    bsum_max = float(bsum_valid.max()) if bsum_valid.size else 0.0
    ds = xr.Dataset(
    {
        "BSUM": xr.DataArray(
            BSUM,
            dims=("Epoch", "Frequency"),
            coords={"Frequency": freq, "Epoch": times},
            attrs={
                "CATDESC": bsum_desc,
                "FIELDNAM": "BSUM",
                "VAR_TYPE": "data",
                "UNITS": bsum_units,
                "FILLVAL": FILLVAL,
                "DEPEND_0": "Epoch",
                "DEPEND_1": "Frequency",
                "DISPLAY_TYPE": "spectrogram",
                "VALIDMIN": 0.0,
                "VALIDMAX": bsum_max,
                "FORMAT": "F10.2",
                "SCALETYP": "log"
            },
        ),
        "ellipticity": xr.DataArray(
            ell,
            dims=("Epoch", "Frequency"),
            coords={"Frequency": freq, "Epoch": times},
            attrs={
                "CATDESC": "Ellipticity",
                "FIELDNAM": "ELL",
                "VAR_TYPE": "data",
                "UNITS": "none",
                "FILLVAL": FILLVAL,
                "DEPEND_0": "Epoch",
                "DEPEND_1": "Frequency",
                "DISPLAY_TYPE": "spectrogram",
                "VALIDMIN": -1.0,
                "VALIDMAX": 1.0,
                "FORMAT": "F7.3",
                "SCALETYP": "linear"
            },
        ),
        "tau": xr.DataArray(
            tau,
            dims=("Epoch", "Frequency"),
            coords={"Frequency": freq, "Epoch": times},
            attrs={
                "CATDESC": "Tau angle",
                "FIELDNAM": "TAU",
                "VAR_TYPE": "data",
                "UNITS": "deg",
                "FILLVAL": FILLVAL,
                "DEPEND_0": "Epoch",
                "DEPEND_1": "Frequency",
                "DISPLAY_TYPE": "spectrogram",
                "VALIDMIN": 0.0,
                "VALIDMAX": 180.0,
                "FORMAT": "F8.2",
                "SCALETYP": "linear"
            },
        ),
        "Dp2": xr.DataArray(
            Dp2,
            dims=("Epoch", "Frequency"),
            coords={"Frequency": freq, "Epoch": times},
            attrs={
                "CATDESC": "Degree of polarization",
                "FIELDNAM": "DOP",
                "VAR_TYPE": "data",
                "UNITS": "none",
                "FILLVAL": FILLVAL,
                "DEPEND_0": "Epoch",
                "DEPEND_1": "Frequency",
                "DISPLAY_TYPE": "spectrogram",
                "VALIDMIN": 0.0,
                "VALIDMAX": 1.0,
                "FORMAT": "F6.3",
                "SCALETYP": "linear",
                "LABELAXIS": "DOP"
            },
        ),
    },
    coords={
        "Frequency": xr.DataArray(
            freq,
            dims="Frequency",
            attrs={
                "CATDESC": "Frequency",
                "FIELDNAM": "Frequency",
                "VAR_TYPE": "support_data",
                "UNITS": "Hz",
                "FILLVAL": FILLVAL,
                "VALIDMIN": float(np.nanmin(freq)),
                "VALIDMAX": float(np.nanmax(freq)),
                "FORMAT": "E8.2"
            }
        ),
        "Epoch": xr.DataArray(
            times,
            dims="Epoch",
            attrs={
                "CATDESC": "Time tags (UTC)",
                "FIELDNAM": "Epoch",
                "VAR_TYPE": "support_data",
                "UNITS": "ms",
                "FILLVAL": FILLVAL,
                "FORMAT": "E12.3"
            }
        ),
    },
    attrs={
        "Station": station_cfg.get("name", " "),
        "Sampling_frequency": fs,
        "Channels": "NS+EW" if channels == "both" else f"{channels} only; ellipticity, tau, Dp2 are fill",
        "Project": station_cfg.get("project", " "),
        "Source_name": station_cfg.get("source_name", " "),
        "Discipline": station_cfg.get("discipline", " "),
        "Data_type": station_cfg.get("data_type", " "),
        "Descriptor": station_cfg.get("descriptor", " "),
        "Data_version": station_cfg.get("data_version", " "),
        "Logical_file_id": station_cfg.get("logical_file_id", " "),
        "PI_name": station_cfg.get("pi_name", " "),
        "PI_affiliation": station_cfg.get("pi_affiliation", " "),
        "TEXT": station_cfg.get("text", " "),
        "Instrument_type": station_cfg.get("instrument_type", " "),
        "Mission_group": station_cfg.get("mission_group", " "),
        "Logical_source": station_cfg.get("logical_source", " "),
        "Logical_source_description": station_cfg.get("logical_source_description", " "),
    }
    )

    # Export to NASA CDF using cdflib's xarray interface
    cdflib.xarray.xarray_to_cdf(ds, out_path, compression=int(compression))

CHANNEL_MODES = ("both", "NS", "EW")

def get_channel_mode(config):
    """general.channels: "both" (default, signal = NS + i EW), "NS" or "EW" (single component).

    Use a single channel when the other one is contaminated: every filter decision
    (PLHR/transmitter line detection, sferic threshold and mask) is then made from the
    selected component only. Polarization (ellipticity, tau, Dp2) cannot be computed
    from one component and is written as fill values.
    """
    mode = str(config.get("general", {}).get("channels", "both")).strip()
    for m in CHANNEL_MODES:
        if mode.lower() == m.lower():
            return m
    raise ValueError(f'general.channels must be one of {CHANNEL_MODES}, got "{mode}"')

def compose_signal(data, mode="both"):
    """Ch1 (data[0]) = NS, Ch2 (data[1]) = EW.
    "both": NS + i EW; single channel: the selected component as a real-valued signal
    (imaginary part zero)."""
    if mode == "both":
        return data[0, :] + 1j * data[1, :]
    return data[0 if mode == "NS" else 1, :].astype('complex')

def make_filtered_signal(ang, config, logger, sferics=True):
    """PLHR + transmitter (+ adaptive sferic) filtering in overlapping blocks.

    sferics=False skips the adaptive sferic removal (mask = 1), giving the signal that
    the event-based detector in sferics.py should work on.
    With general.channels = "NS" or "EW" only that component is filtered; the result is
    real-valued (returned as complex with zero imaginary part).
    """
    fs = 4e4
    data = ang[-1]
    gen = config.get("general", {})
    step = gen.get("chunk_seconds", 5.) # s, length of the block that is kept from each filter pass
    overlap = gen.get("chunk_overlap_s", 0.5) # s, extra data filtered on each side and then discarded
    ntaper = 500 # samples of the Kaiser edge taper of an interior chunk boundary
    mode = get_channel_mode(config)
    single = mode != "both"
    signal = compose_signal(data, mode)
    datalen = len(signal)
    nstep = int(np.floor(step * fs))
    npad = int(np.floor(overlap * fs))
    edges = sci.signal.windows.kaiser(2 * ntaper + 1, 10)
    sigi = np.zeros((datalen), dtype='complex')
    mask = np.ones(datalen, dtype='float32') # total sferic-removal multiplier
    chunk_bands = [] # transmitter bands notched deeper than 20 dB, per block
    plhr_state = {} # keeps the last mains-frequency correction between blocks
    for s in range(0, datalen, nstep):
        lo = max(0, s - npad)
        hi = min(datalen, s + nstep + npad)
        dat = signal[lo:hi].copy()
        # taper only the interior boundaries; the overlap is discarded so the taper
        # never reaches the kept samples, and the file edges are left untouched
        if lo > 0:
            dat[:ntaper] *= edges[:ntaper]
        if hi < datalen:
            dat[-ntaper:] *= edges[ntaper + 1:]
        a = PLHRfilter(dat, config.get("plhr_filter", {}), logger, state=plhr_state)
        b, bands = attenuateVLFstations(a, config.get("attenuate_vlf", {}), logger, return_bands=True)
        chunk_bands.append(bands)
        if sferics:
            c, m, _ = removepeakvalues(b, config.get("remove_peaks", {}), logger, return_mask=True)
        else:
            c, m = b, np.ones(len(b))
        keep = min(nstep, datalen - s)
        if single:
            # the filters notch symmetric frequency bins, so the output of a real input is
            # real; drop the round-off imaginary part (and any leak of the band-limited
            # sferic detector) so that nothing appears in the unused component
            c = np.real(c)
        sigi[s:s+keep] = c[s-lo:s-lo+keep]
        mask[s:s+keep] = m[s-lo:s-lo+keep]
    return sigi, mask, chunk_bands, nstep

def notched_bins(chunk_bands, freq, ntimes, nstep, nmax):
    """Boolean (time, frequency) array: True where a transmitter notch (>20 dB) was applied
    in any filtering block overlapping the spectrum's time span."""
    df = freq[1] - freq[0]
    flag = np.zeros((ntimes, len(freq)), dtype=bool)
    for i in range(ntimes):
        w = i * (nmax // 2)
        for k in range(w // nstep, min((w + nmax - 1) // nstep, len(chunk_bands) - 1) + 1):
            for lo, hi in chunk_bands[k]:
                flag[i] |= (freq + df/2 > lo) & (freq - df/2 < hi)
    return flag

def load_gain_table(path):
    """Amplitude gain table [V/T] as (freq [Hz], gain) from a two-column text file."""
    p = Path(path)
    if not p.is_absolute():
        p = Path(__file__).resolve().parents[2] / p
    tab = np.loadtxt(p)
    return tab[:, 0], tab[:, 1]

def station_gain(cal_cfg, station_code):
    """Amplitude gain (freq [Hz], gain [V/T]) of a station incl. its correction_factor.

    Falls back to the flat calibration.nT_per_V; raises if the station has no calibration.
    """
    st = cal_cfg.get("stations", {}).get(station_code)
    if st and st.get("table"):
        f, g = load_gain_table(st["table"])
        return f, g * float(st.get("correction_factor", 1.0))
    if cal_cfg.get("nT_per_V"):
        return np.array([0., 1e9]), np.full(2, 1e9 / float(cal_cfg["nT_per_V"]))
    raise ValueError(f"No calibration for station {station_code}: needed for remove_peaks.events_min_rms_pT")

def calibrate_bsum(BSUM, freq, cal_cfg, station_code, logger):
    """Convert BSUM from V^2/Hz to nT^2/Hz.

    Frequency-dependent: B[T]^2 = V^2 / (G(f) * correction_factor)^2 with G(f) the
    amplitude gain [V/T] from the station's table (config calibration.stations.<CODE>:
    {"table", "correction_factor"}; the same convention as the ISEE IDL code, which
    multiplies the table by correction_factor). Frequencies outside the table become NaN.
    Without a table for the station: flat calibration.nT_per_V if given, else V^2/Hz.
    """
    st = cal_cfg.get("stations", {}).get(station_code)
    if st and st.get("table"):
        f, g = load_gain_table(st["table"])
        gain = np.interp(freq, f, g, left=np.nan, right=np.nan) * float(st.get("correction_factor", 1.0))
        return BSUM * 1e18 / gain[None, :]**2, "nT^2/Hz"
    nT_per_V = cal_cfg.get("nT_per_V")
    if nT_per_V:
        logger.warning(f"No gain table for station {station_code}: flat sensitivity nT_per_V used")
        return BSUM * float(nT_per_V)**2, "nT^2/Hz"
    logger.warning(f"No calibration for station {station_code}: BSUM is left in V^2/Hz")
    return BSUM, "V^2/Hz"

def process_single_file(args):
    ang_file, config = args
    logger = get_logger(config["general"]["log_file"])
    fs = 40000. # Hz
    data = read_pwing_data(ang_file)
    dt64 = data[0]
    mode = get_channel_mode(config)
    if mode != "both":
        logger.info(f"{Path(ang_file).name}: single-channel processing ({mode} only), polarization set to fill")
    rp = config.get("remove_peaks", {})
    sd = config.get("sferic_detection", {})
    method = rp.get("method", "adaptive") # "adaptive" (loss-target threshold) or "events" (detector mask)
    if method == "events" or sd.get("write_catalog", False):
        # signal before any sferic removal -> event detection
        sig_pre, _, chunk_bands, nstep = make_filtered_signal(data, config, logger, sferics=False)
        det_kw = {k: v for k, v in sd.items() if k in sfx.DEFAULTS}
        if "band" in det_kw:
            det_kw["band"] = tuple(det_kw["band"])
        events, det_info = sfx.detect_sferics(sig_pre, fs, **det_kw)
        if mode != "both": # field direction needs both components
            events["b_az"] = np.nan
            events["linearity"] = np.nan
        logger.info(f"Detected {len(events)} sferics in {Path(ang_file).name}")
        if sd.get("write_catalog", False):
            cdir = sd.get("catalog_dir") or os.path.join(config["general"]["output_dir"], "sferics")
            os.makedirs(cdir, exist_ok=True)
            sfx.write_catalog(events, os.path.join(cdir, f"{Path(ang_file).stem}_sferics.csv"), dt64, fs)
    if method == "events":
        mask_kw = dict(pad_before_s=rp.get("events_pad_before_s", 0.0005),
                       pad_after_s=rp.get("events_pad_after_s", 0.001))
        sel = events["snr"] >= rp.get("events_min_snr", 0.)
        prio = None
        min_pT = rp.get("events_min_rms_pT")
        if min_pT is not None:
            # RMS of |B| [pT] in the detection band over each rejected part (merged padded
            # events, computed from all detected events); parts below min_pT stay in the data
            gf, gg = station_gain(config.get("calibration", {}), Path(ang_file).suffix.lstrip(".").upper())
            ns_pT, ew_pT = sfx.to_tesla(det_info["ns"], det_info["ew"], fs, gf, gg)
            rms_pT, _, _, _ = sfx.part_rms(events, len(sig_pre), ns_pT, ew_pT, fs, **mask_kw)
            del ns_pT, ew_pT
            sel &= rms_pT >= min_pT
            prio = rms_pT[sel]
        strong = events[sel]
        max_loss = rp.get("events_max_loss_percent")
        if max_loss is None: # no limit: remove every selected event
            mask = sfx.events_to_mask(strong, len(sig_pre), fs, **mask_kw)
            nrem = len(strong)
        else: # remove the strongest events, at most max_loss % of each block
            mask, rem = sfx.events_to_mask_capped(strong, len(sig_pre), fs, max_loss_percent=max_loss,
                                                  block_s=config["general"].get("chunk_seconds", 5.),
                                                  priority=prio, **mask_kw)
            nrem = int(rem.sum())
        logger.info(f"Sferic filter (events): removed {nrem} of {len(events)} detected sferics "
                    f"({len(strong)} selected" + (f", part RMS >= {min_pT:g} pT" if min_pT is not None else "")
                    + f"), data loss={100 * (1 - mask.mean()):.1f}%")
        sigi = sig_pre * mask
    else:
        sigi, mask, chunk_bands, nstep = make_filtered_signal(data, config, logger)
    if rp.get("correctprloss", True) and rp.get("removepeakvalues", True):
        SM, freq, times = get_smx(sigi, dt64, fftlen=8192, nmax=65535, mask=mask,
                                  resetlimit=rp.get("prlossresetlimit", 0.5))
    else:
        SM, freq, times = get_smx(sigi, dt64, fftlen=8192, nmax=65535)
    ell, tau, Dp2, Dl2, Dc2 = get_stokes(SM)
    notched = None
    if config["general"].get("fill_notched_bands", True):
        notched = notched_bins(chunk_bands, freq, len(times), nstep, nmax=65535)
    tau = np.rad2deg(tau); tau += 90.; tau[np.where(tau < 0)] += 180.
    if mode == "both":
        BSUM = np.real(SM[:,:,0,0] + SM[:,:,1,1]) # V^2/Hz
    else:
        # the selected component is in the real part -> Jxx; no polarization from one component
        BSUM = np.real(SM[:,:,0,0])
        ell, tau, Dp2, Dl2, Dc2 = (np.full(BSUM.shape, np.nan) for _ in range(5))
    BSUM, bsum_units = calibrate_bsum(BSUM, freq, config.get("calibration", {}), Path(ang_file).suffix.lstrip(".").upper(), logger)
    odir = config["general"]["output_dir"]
    os.makedirs(odir, exist_ok=True)
    out_path = os.path.join(odir, f"{Path(ang_file).stem}.cdf")
    if notched is not None: # bands removed by the transmitter filter carry no real signal
        for arr in (BSUM, ell, tau, Dp2):
            arr[notched] = np.nan
    save_to_cdf(out_path, times, freq, BSUM, ell, tau, Dp2, Dl2, Dc2, fs, config.get("station", {}), bsum_units,
                channels=mode, float32=config["general"].get("cdf_float32", False),
                compression=config["general"].get("cdf_compression", 0))
    logger.info(f"Processed and saved: {out_path}")
    return out_path

def safe_process_single_file(args):
    # one failing file must not abort the whole batch
    try:
        return process_single_file(args)
    except Exception:
        logger = get_logger(args[1]["general"]["log_file"])
        logger.exception(f"FAILED to process {args[0]}")
        return None

def process_multiple_files_parallel(ang_files, config):
    num_workers = config["general"].get("num_cpus", -1)
    if num_workers == -1:
        num_workers = max(1, os.cpu_count() - 1)
    with Pool(processes=num_workers) as pool:
        args = [(f, config) for f in ang_files]
        cdf_files = pool.map(safe_process_single_file, args)
    return cdf_files

# --- Running the pipeline ---
if __name__ == "__main__":
    with open("config.json", "r") as f:
        config = json.load(f)
    logger = get_logger(config["general"]["log_file"])
    idir = config["general"]["input_dir"]
    file_list = glob.glob(os.path.join(idir, config["station"]["file_pattern"]))
    logger.info(f"Found {len(file_list)} files to process in {idir}")
    cdf_file_list = process_multiple_files_parallel(file_list, config)
    n_fail = sum(f is None for f in cdf_file_list)
    logger.info(f"Processing complete. {len(cdf_file_list) - n_fail} ok, {n_fail} failed.")