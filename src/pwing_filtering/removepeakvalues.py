import numpy as np
import scipy
import scipy.fft as scifft
import scipy.signal
from scipy.ndimage import minimum_filter1d, convolve1d


def _piecewise_rms(x, ndiv):
    """Replace x (a power series) by the RMS amplitude of each of `ndiv` pieces."""
    n = len(x)
    ind = np.ceil(np.arange(0, ndiv + 1) * (n / ndiv)).astype(int)
    out = np.empty(n)
    for i in range(ndiv):
        out[ind[i]:ind[i + 1]] = np.sqrt(np.mean(x[ind[i]:ind[i + 1]]))
    return out


def _piecewise_min(x, ndiv):
    n = len(x)
    ind = np.ceil(np.arange(0, ndiv + 1) * (n / ndiv)).astype(int)
    out = np.empty(n)
    for i in range(ndiv):
        out[ind[i]:ind[i + 1]] = np.min(x[ind[i]:ind[i + 1]])
    return out


def removepeakvalues(vlfdata, config, logger, fs=40000., return_mask=False):
    '''
    Adaptive sferic (lightning impulse) removal.

    Sferics are detected in a band (rempvminfreq-rempvmaxfreq) that must be free
    from strong narrow-band disturbances. The detected samples are zeroed in the
    WHOLE band. The detection threshold (rempeakvalue) is tuned per block by
    bisection so that the data loss is sfericlosspercent (+- losstolerance).
    The on/off mask is smoothed with a Kaiser kernel (roundingbeeta,
    roundingwidth_s); the smoothing only acts inside the removed region, so the
    sferics themselves are always fully zeroed.

    With return_mask=True the function returns (data, mask, rempeakvalue) where
    mask in [0, 1] is the per-sample multiplier that was applied. It is used
    downstream to correct the spectral power lost to the removal.
    '''
    if not config.get("removepeakvalues", True):
        if return_mask:
            return vlfdata, np.ones(len(vlfdata)), None
        return vlfdata

    rempeakvalue = config.get("rempeakvalue", 0.15)
    rempvmaxfreq = config.get("rempvmaxfreq", 15800)
    rempvminfreq = config.get("rempvminfreq", 800)
    debug = config.get("debug", False)
    track = config.get("automaticstart", True) or config.get("tracksfericlevel", True)
    sfericlosspercent = config.get("sfericlosspercent", 30)
    rempvlimit = config.get("rempvlimit", 0.01)
    losstolerance = config.get("losstolerance", 1.0) # percent
    maxiter = config.get("trackcounterlimit", 500)
    roundingbeeta = config.get("roundingbeeta", 10)
    roundingwidth = config.get("roundingwidth_s", 0.001) # s
    saverempeakvalue = config.get("saverempeakvalue", True)

    datalen = len(vlfdata)

    # Time divisions: "detecting" pieces for a single RMS level estimate, and
    # "background" pieces whose minimum RMS gives the background noise level.
    detectingdivision = int(datalen / fs / config.get("detectingdivision_factor", 0.0025))
    BGRdivision = int(datalen / fs / config.get("bgrdivision_factor", 0.05))
    logger.debug(f'Detecting division={detectingdivision} intervals ({(datalen / detectingdivision) / fs * 1000} ms)')
    logger.debug(f'Detecting BGRdivision={BGRdivision} intervals ({(datalen / BGRdivision) / fs * 1000} ms)')

    # Band-limited signal power used for the detection
    PLfft = scipy.fft.fft(vlfdata)
    dF = fs / datalen
    fmax = int(rempvmaxfreq / dF)
    fmin = int(rempvminfreq / dF)
    PLfftwindow = scipy.signal.windows.kaiser(fmax - fmin, 10)
    RPfft = np.zeros((len(PLfft),), dtype='complex')
    RPfft[fmin:fmax] = PLfft[fmin:fmax] * PLfftwindow
    RPfft[-fmax:-fmin] = PLfft[-fmax:-fmin] * PLfftwindow
    RPvlfdata = scipy.fft.ifft(RPfft)
    RPvlfdata = RPvlfdata - np.mean(RPvlfdata)
    RPvlfdata = np.real(RPvlfdata * np.conjugate(RPvlfdata)) # power
    RPvlfdata = _piecewise_rms(RPvlfdata, detectingdivision) # RMS amplitude per piece
    logger.debug(f'RMS mean:{np.mean(RPvlfdata)},min:{np.min(RPvlfdata)},max:{np.max(RPvlfdata)}')
    BRPvlfdata = _piecewise_min(RPvlfdata, BGRdivision) # background level

    # Smoothing kernel for the switching edges
    nsm = int(round(roundingwidth * fs))
    if nsm > 1:
        kernel = scipy.signal.windows.kaiser(nsm, roundingbeeta)
        kernel /= kernel.sum()
    else:
        kernel = None

    def make_mask(rv):
        ref = np.sqrt(rv**2 + 4 * BRPvlfdata**2)
        mask = (RPvlfdata < ref).astype(float)
        if kernel is not None:
            # widen the removed regions by half a kernel, then smooth: the
            # transition ends exactly at the border of the detected sferic
            mask = minimum_filter1d(mask, size=nsm, mode='nearest')
            mask = convolve1d(mask, kernel, mode='nearest')
        return mask

    def loss_of(mask):
        return 100. * (1. - mask.mean())

    mask = make_mask(rempeakvalue)
    if track:
        # The loss decreases monotonically with rempeakvalue -> bisection in log space.
        lo = rempvlimit
        hi = max(rempeakvalue, rempvlimit * 2)
        m_hi = make_mask(hi)
        n = 0
        while loss_of(m_hi) > sfericlosspercent and n < maxiter: # bracket from above
            lo = hi
            hi *= 2.
            m_hi = make_mask(hi)
            n += 1
        m_lo = make_mask(lo)
        if loss_of(m_lo) <= sfericlosspercent:
            rempeakvalue, mask = lo, m_lo # target loss not reachable even with the lowest threshold
            if debug:
                logger.debug('Rempvlimit reached!')
        else:
            best_rv, best_mask, best_err = hi, m_hi, abs(loss_of(m_hi) - sfericlosspercent)
            for _ in range(maxiter):
                if hi / lo < 1.001:
                    break
                mid = np.sqrt(lo * hi)
                m_mid = make_mask(mid)
                loss = loss_of(m_mid)
                err = abs(loss - sfericlosspercent)
                if err < best_err:
                    best_rv, best_mask, best_err = mid, m_mid, err
                if err <= losstolerance:
                    break
                if loss > sfericlosspercent:
                    lo = mid
                else:
                    hi = mid
            rempeakvalue, mask = best_rv, best_mask
            if best_err > losstolerance:
                logger.warning(f'Sferic loss tracking reached only {100 - loss_of(mask):.1f}% on-time '
                               f'(target loss {sfericlosspercent}% +-{losstolerance}%)')

    meandataloss = loss_of(mask)
    if saverempeakvalue:
        logger.info(f'Sferic filter: rempeakvalue={rempeakvalue:.4f}, data loss={meandataloss:.1f}%')
    if debug:
        logger.debug(f'mean data loss = {meandataloss:.1f} percent, rempeakvalue={rempeakvalue}')

    out = vlfdata * mask
    if return_mask:
        return out, mask, rempeakvalue
    return out
