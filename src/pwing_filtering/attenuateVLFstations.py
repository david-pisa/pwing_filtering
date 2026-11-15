import numpy as np
import scipy
import scipy.signal
import scipy.fft as scifft

def attenuateVLFstations(sig, config, logger, fs=40000., return_bands=False):
    '''
    Notch out narrow-band VLF transmitters.

    Every entry of vlfstationlist is either a frequency [Hz] (taper/plateau/beta
    from the band defaults vzero*/vtaplen*/vbeeta*) or a dict
    {"f": Hz, "zero": plateau Hz, "win": taper Hz, "beta": Kaiser beta} whose
    missing keys fall back to the band defaults. The 'zero' plateau fully removes
    a band of that width (needed for broad MSK transmitters).

    If minpeakratio > 0 an entry is only notched when the maximum power inside its
    notch exceeds minpeakratio x the median power of the surrounding spectrum,
    i.e. when a transmitter is actually present (power smoothed over ~2 Hz first). This avoids carving holes in the
    real spectrum at the frequencies of stations that are off or not received.

    With return_bands=True the function returns (data, bands) where bands is a list
    of (f_low, f_high) [Hz] ranges that were attenuated by more than 20 dB.
    '''
    debug = config.get("debug", False)
    VLFfreqlowlim = config.get("vlffreqlowlim", 14990)
    vzero1 = config.get("vzero1", 0)
    vtaplen1 = config.get("vtaplen1", 300)
    vbeeta1 = config.get("vbeeta1", 4)
    vzero2 = config.get("vzero2", 3)
    vtaplen2 = config.get("vtaplen2", 120)
    vbeeta2 = config.get("vbeeta2", 3)
    SPECIALfreqhighlim = config.get("specialfreqhighlim", 4000)
    vzero3 = config.get("vzero3", 0)
    vtaplen3 = config.get("vtaplen3", 4)
    vbeeta3 = config.get("vbeeta3", 4)
    minpeakratio = config.get("minpeakratio", 0)
    VLFstationlist = config.get("vlfstationlist", [150,250,300,350,400,543,550,572,650,739,848,944,1143,1146,1154,1240,1249,1450,1545,1850,2050,2346,2356,2394,2947,3309,3166,3462,3471,3757,11890,11905,11920,12090,12630,12649,12670,14500,14860,14881,14900,15840,16250,16400,16550,17950,18080,18340,19580,19880])
    
    # take signal as complex series and calculate spectrum from the full length
    Pfft = scifft.fft(sig)
    Pfft2 = np.abs(Pfft)**2
    Freqmax = fs / 2.0
    dF = fs / len(sig)
    nhalf = len(sig) // 2
    if minpeakratio:
        # smooth over ~2 Hz so that the maximum of pure noise stays close to its median
        nsm = max(3, int(round(2. / dF)))
        Psm = np.convolve(Pfft2[:nhalf + 1], np.ones(nsm) / nsm, mode='same')

    bands = []
    for entry in VLFstationlist:
        spec = entry if isinstance(entry, dict) else {"f": entry}
        f = spec["f"]
        if f >= Freqmax:
            if debug:
                logger.debug(f'Max. freq={Freqmax} exceeded ({f})')
            continue
        if f > VLFfreqlowlim:
            zerovec, winlen, beeta = vzero1, vtaplen1, vbeeta1
        elif f > SPECIALfreqhighlim:
            zerovec, winlen, beeta = vzero2, vtaplen2, vbeeta2
        else:
            zerovec, winlen, beeta = vzero3, vtaplen3, vbeeta3
        zerovec = spec.get("zero", zerovec)
        winlen = spec.get("win", winlen)
        beeta = spec.get("beta", beeta)
        winsize = int(np.round(winlen / dF))
        zerosize = int(np.round(zerovec / dF)) if zerovec else 0
        find = int(f / dF)
        kaiser = 1. - scipy.signal.windows.kaiser(winsize, beeta)
        if zerosize:
            win = np.concatenate((kaiser[0:winsize//2], np.zeros((zerosize), dtype='double'),
                                  kaiser[winsize//2:]))
        else:
            win = kaiser
        f0 = int(find - winsize // 2 - zerosize // 2)
        winsize = len(win)
        if f0 < 1 or f0 + winsize >= nhalf:
            continue
        if minpeakratio:
            ctx = Psm[max(1, f0 - 2*winsize):min(nhalf, f0 + 3*winsize)]
            ratio = np.max(Psm[f0:f0+winsize]) / max(np.median(ctx), 1e-300)
            if ratio < minpeakratio:
                if debug:
                    logger.debug(f'No transmitter at f={f} Hz (peak/median={ratio:.1f}); skipped')
                continue
            if debug:
                logger.debug(f'VLF transmitter at f={f} Hz (peak/median={ratio:.0f})')
        Pfft[f0:f0+winsize] *= win
        deep = np.where(win < 0.1)[0] # amplitude < 0.1 = more than 20 dB
        if deep.size:
            bands.append(((f0 + deep[0]) * dF, (f0 + deep[-1] + 1) * dF))
        Pfft[len(Pfft)-f0-winsize+1:len(Pfft)-f0+1] *= win

    vlfdata = scifft.ifft(Pfft)

    if return_bands:
        return vlfdata, bands
    return vlfdata
