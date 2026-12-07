import numpy as np
import scipy
import scipy.signal
import scipy.fft as scifft

def PLHRfilter(sig, config, logger, fs=40000., state=None):
    '''
    DO NOT BELIEVE THAT IT ALWAYS FILTERS ALL LINES AS YOUR WISH. IT CAN BE
    DISTURBED BY YOUR OWN NOISE, SUDDEN CHANGES IN PLHR FREQUENCIES,
    GEOPHYSICAL REASONS (!!!), ELF TRANSMITTER HARMONICS AND NUMEROUS NOT CLEARLY
    RECOGNIZED REASONS......
    '''
    filtermode = config.get("filtermode", 1)
    PLHRmaxline = config.get("plhrmaxline", 8500)
    checkband = config.get("checkband", 7)
    PLchecklines = config.get("plchecklines", [150,300,550,572,575,739,750,950,1350,1450,1550,1650,1750,1850,2150,2250,2350,2400,2450,2550,2650,2750,2850,2950,3150,3250,3350,3450,3550,3750,3850])
    maxmeanratio = config.get("maxmeanratio", 2.5)
    prevcorrfactor = config.get("prevcorrfactor", 1)
    taperingband = config.get("taperingband", 10)
    rejectbeeta = config.get("rejectbeeta", 20)
    # config key 'correctplhrfilterlosses' is not implemented
    '''
    %
    % Checking the real powerline frequency and making correction to the
    % nominal ones. Without this the powerline harmonic filtering is nonsense.
    % The assumption is after this that the mean frequency obtained from the
    % computation is really constant enough in timescale of "blockduration"
    % parameter given in the analysis control, and short term frequency
    % variations do not wander outside the notch filter rejection frequencies.
    % Notch filters is firned below 
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    '''   
# defining powerline harmonic frequencies to be filtered
    deltaPLH = 100 if filtermode == 2 else 50 # spacing of the filtered harmonics [Hz]

    Pfft = scifft.fft(sig)
    Pfft2 = np.abs(Pfft)**2
    dF = fs / len(sig)
    taperstep = 2*int((0.5*(taperingband)/dF))
    nhalf = len(sig) // 2
    logger.debug(f'FFTLEN={len(sig)},dF={dF},taperstep:{taperstep}')

    lines = [f for f in PLchecklines if f <= PLHRmaxline]
    # harmonics of the mains frequency; the other lines are non-mains and are
    # notched at their nominal frequency only
    is_harm = [(f % deltaPLH) == 0 for f in lines]

    # --- Mains frequency tracking (two passes) -------------------------------
    # For each harmonic find the strongest peak within a search band around
    # its expected frequency; peak/nominal estimates f_mains/f_nominal and the
    # median over the detected harmonics is the correction factor applied to
    # all harmonic lines.
    # Pass 1 (coarse): harmonics <= coarsemaxline, +-checkband around the
    #   nominal frequency. A mains deviation of d Hz shifts harmonic n by n*d,
    #   so only low harmonics stay inside a fixed band when the grid frequency
    #   drifts (e.g. 49.90 Hz moves 4 kHz by 8 Hz).
    # Pass 2 (fine): all harmonics, +-finecheckband around n*f_coarse.
    # If nothing is detected the previous value is used.
    coarsemaxline = config.get("coarsemaxline", 1000)
    finecheckband = config.get("finecheckband", 3)

    def track(factor, maxline, band_hz):
        hb = max(1, int(round(band_hz / dF)))
        out = []
        for f, harm in zip(lines, is_harm):
            if not harm or f > maxline:
                continue
            c_ind = int(round(f * factor / dF))
            lo, hi = c_ind - hb, c_ind + hb + 1
            if lo < 1 or hi >= nhalf:
                continue
            band = Pfft2[lo:hi]
            if np.max(band) / np.mean(band) > maxmeanratio:
                out.append((lo + np.argmax(band)) * dF / f)
        return out

    if state is not None:
        prevcorrfactor = state.get("corrfactor", prevcorrfactor)
    ratios = track(1.0, coarsemaxline, checkband)
    if not ratios:  # no low harmonic visible: coarse estimate from all lines
        ratios = track(1.0, np.inf, checkband)
    coarse = float(np.median(ratios)) if ratios else prevcorrfactor
    ratios = track(coarse, np.inf, finecheckband)
    corrfactor = float(np.median(ratios)) if ratios else coarse
    if state is not None:
        state["corrfactor"] = corrfactor
    logger.debug(f'PLHR correction factor={corrfactor:.6f} (mains={50*corrfactor:.4f} Hz, {len(ratios)} harmonics detected)')

    for f, harm in zip(lines, is_harm):
        fc = f * corrfactor if harm else f
        center_ind = int(round(fc / dF))
        f0 = center_ind - taperstep // 2
        f1 = center_ind + taperstep // 2 + 1
        if f0 < 1 or f1 >= nhalf:
            logger.warning(f'Warning: Frequency {fc:.2f} out of bounds or not found.')
            continue
        logger.debug(f'Checking line at f={fc:.2f} ({f0}-{f1} bins)')
        if np.max(Pfft2[f0:f1])/np.mean(Pfft2[f0:f1]) > maxmeanratio:
            PLrejectwindow=1.-(scipy.signal.windows.kaiser((f1-f0),rejectbeeta))
            Pfft[f0:f1] *= PLrejectwindow
            Pfft[len(Pfft)-f1+1:len(Pfft)-f0+1] *= PLrejectwindow

    vlfdata = scifft.ifft(Pfft)

    return vlfdata
