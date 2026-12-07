"""Event-based sferic (lightning impulse) detection for PWING VLF data.

Unlike ``removepeakvalues`` (which tunes a threshold until a fixed fraction of the
data is removed), this detector finds individual sferics independently of how many
there are, and measures them: sample-accurate times, amplitude, duration and the
direction of the horizontal magnetic field. The output is meant for

* a catalog of events (lightning source studies, timing checks against a
  lightning detection network),
* weak labels for training a sferic recognition / removal model,
* building a removal mask (``events_to_mask``) as an alternative to the adaptive
  threshold filter.

Input is the complex two-channel signal ``x = B_NS + i B_EW`` [V] sampled at ``fs``
(as produced by ``PWING_processing.read_pwing_data``), ideally after the power-line
and transmitter filters so that narrow-band interference does not trigger events.

Conventions
-----------
* ``B_NS`` is positive towards North and ``B_EW`` towards East (the reader flips the
  NS channel to achieve this), so angles are azimuths clockwise from North.
* A sferic's horizontal magnetic field is perpendicular to the direction of
  propagation. ``b_az`` is the axis of the field (0..180 deg); the bearing of the
  source is ``b_az + 90`` modulo 180. The 180 deg ambiguity cannot be resolved
  with magnetic channels alone.
* The sensor orientation / sign conventions are assumed, not verified.
"""
import numpy as np
import scipy.signal as sg
from scipy.ndimage import minimum_filter1d, convolve1d
from scipy.stats import chi2

DEFAULTS = dict(
    band=(1500., 15000.),   # Hz, detection band (avoid strong transmitters / mains region)
    k_detect=6.5,           # an event needs a peak above k_detect x noise sigma
    k_edge=3.0,             # event extent: contiguous samples above k_edge x noise sigma
    bg_quantile=0.25,       # low quantile of the envelope used as robust noise estimate
    bg_block_s=0.25,        # noise level is estimated in blocks of this length
    merge_gap_s=0.0005,     # runs separated by less than this belong to one event
    pol_halfwin_s=0.0005,   # half window around the peak for the polarization estimate
    split=True,             # split bursts into one event per stroke (peak of the envelope)
    split_min_sep_s=0.0008, # strokes closer than this are not separated
    split_rel_prom=0.35,    # a peak must stand out by this fraction of its height ...
    split_sigma_prom=3.0,   # ... and by at least this many noise sigma
)

EVENT_DTYPE = np.dtype([
    ("i_onset", "i8"),     # first sample above the edge threshold
    ("i_end", "i8"),       # one past the last sample above the edge threshold
    ("t_peak", "f8"),      # [s since first sample] sub-sample envelope maximum
    ("t_50", "f8"),        # [s] rising 50% crossing of the peak (robust timing proxy)
    ("peak", "f8"),        # [V] peak of the horizontal-field envelope
    ("snr", "f8"),         # peak / noise sigma
    ("energy", "f8"),      # [V^2 s] integral of envelope^2 over the event
    ("b_az", "f8"),        # [deg] azimuth of the B-field axis, 0..180
    ("linearity", "f8"),   # 0 (circular / noise) .. 1 (perfectly linear)
])


def band_envelope(sig, fs, band):
    """Zero-phase band-pass of both channels and the analytic envelope of the field vector.

    Returns (ns, ew, env): band-limited channels and
    env = sqrt(|a_ns|^2 + |a_ew|^2) with a_x the analytic signal of channel x.
    """
    sos = sg.butter(4, band, btype="band", fs=fs, output="sos")
    ns = sg.sosfiltfilt(sos, np.real(sig))
    ew = sg.sosfiltfilt(sos, np.imag(sig))
    env = np.sqrt(np.abs(sg.hilbert(ns))**2 + np.abs(sg.hilbert(ew))**2)
    return ns, ew, env


def noise_sigma(env, fs, quantile=0.25, block_s=0.25):
    """Per-sample noise level, robust against the sferics themselves.

    For Gaussian noise in both channels env^2 follows sigma^2 x chi-square(4 dof),
    so a low quantile of env converts to sigma with a known factor. The level is
    estimated per block and linearly interpolated between block centres.
    """
    n = len(env)
    nb = max(1, int(round(n / (block_s * fs))))
    edges = np.linspace(0, n, nb + 1).astype(int)
    q = np.array([np.quantile(env[edges[i]:edges[i+1]], quantile) for i in range(nb)])
    centres = 0.5 * (edges[:-1] + edges[1:])
    sigma_blocks = q / np.sqrt(chi2.ppf(quantile, 4))
    return np.interp(np.arange(n), centres, sigma_blocks)


def detect_sferics(sig, fs=40000., **kw):
    """Detect sferics. Returns (events, info).

    events : structured array (see EVENT_DTYPE), sorted in time.
    info   : dict with the band-limited channels ``ns``/``ew``, the envelope ``env``
             and the noise ``sigma`` (arrays of the signal length) for plotting
             and for building labels.
    """
    p = dict(DEFAULTS)
    p.update(kw)
    ns, ew, env = band_envelope(sig, fs, p["band"])
    sigma = noise_sigma(env, fs, p["bg_quantile"], p["bg_block_s"])
    n = len(env)

    low = env > p["k_edge"] * sigma
    d = np.diff(low.astype(np.int8), prepend=0, append=0)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)                      # exclusive
    if len(starts) == 0:
        return np.zeros(0, EVENT_DTYPE), dict(ns=ns, ew=ew, env=env, sigma=sigma)
    # merge runs closer than merge_gap
    gap = starts[1:] - ends[:-1]
    cut = gap > int(round(p["merge_gap_s"] * fs))
    starts = starts[np.r_[True, cut]]
    ends = ends[np.r_[cut, True]]

    env_p = np.append(env, 0.)
    seg_max = np.maximum.reduceat(env_p, np.ravel(np.column_stack([starts, ends])))[::2]
    hi = seg_max > p["k_detect"] * sigma[np.minimum(starts, n - 1)]
    starts, ends = starts[hi], ends[hi]

    # one event per stroke: split each run at the valleys between prominent envelope peaks
    bounds = []   # (i_onset, i_end, i_peak)
    mind = max(1, int(round(p["split_min_sep_s"] * fs)))
    for s, e in zip(starts, ends):
        seg = env[s:e]
        if not p["split"]:
            bounds.append((s, e, s + int(np.argmax(seg))))
            continue
        thr = p["k_detect"] * sigma[s]
        pk, pr = sg.find_peaks(seg, height=thr, distance=mind, prominence=0.)
        prom = pr["prominences"]
        ok = (prom >= p["split_rel_prom"] * seg[pk]) & (prom >= p["split_sigma_prom"] * sigma[s])
        pk = pk[ok]
        if len(pk) == 0:   # keep the dominant peak (it passed the detection threshold)
            bounds.append((s, e, s + int(np.argmax(seg))))
            continue
        cuts = [0] + [a + int(np.argmin(seg[a:b])) for a, b in zip(pk[:-1], pk[1:])] + [len(seg)]
        for k, ipk in enumerate(pk):
            bounds.append((s + cuts[k], s + cuts[k+1], s + int(ipk)))

    hw = max(2, int(round(p["pol_halfwin_s"] * fs)))
    ev = np.zeros(len(bounds), EVENT_DTYPE)
    for k, (s, e, ip) in enumerate(bounds):
        # parabolic refinement of the envelope maximum
        dp = 0.
        if 0 < ip < n - 1:
            y0, y1, y2 = env[ip-1], env[ip], env[ip+1]
            den = y0 - 2. * y1 + y2
            if den < 0:
                dp = float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
        peak = env[ip]
        # rising 50% crossing, linearly interpolated
        half = 0.5 * peak
        j = ip
        while j > s and env[j] > half:
            j -= 1
        t50 = j + (half - env[j]) / (env[j+1] - env[j]) if env[j+1] != env[j] else float(j)
        # polarization of the band-limited field around the peak
        a, b = max(0, ip - hw), min(n, ip + hw + 1)
        x, y = ns[a:b], ew[a:b]
        cxx, cyy, cxy = np.dot(x, x), np.dot(y, y), np.dot(x, y)
        tr = cxx + cyy
        lam_d = np.sqrt(((cxx - cyy) / 2.)**2 + cxy**2)
        l1, l2 = tr / 2. + lam_d, tr / 2. - lam_d
        az = np.rad2deg(0.5 * np.arctan2(2. * cxy, cxx - cyy)) % 180.
        ev[k] = (s, e, (ip + dp) / fs, t50 / fs, peak, peak / sigma[ip],
                 np.sum(env[s:e]**2) / fs, az, (l1 - l2) / l1 if l1 > 0 else 0.)
    return ev, dict(ns=ns, ew=ew, env=env, sigma=sigma)


def events_to_mask(events, n, fs=40000., pad_before_s=0.0005, pad_after_s=0.001,
                   smooth_s=0.001, beta=10.):
    """Removal mask (1 = keep, 0 = removed) from detected events.

    Each event [i_onset - pad_before, i_end + pad_after] is set to zero; the
    switching edges are smoothed with a Kaiser kernel that only acts outside the
    removed region (same scheme as the adaptive filter).
    """
    keep = np.ones(n, dtype="float64")
    nb, na = int(round(pad_before_s * fs)), int(round(pad_after_s * fs))
    for s, e in zip(events["i_onset"], events["i_end"]):
        keep[max(0, s - nb):min(n, e + na)] = 0.
    nsm = int(round(smooth_s * fs))
    if nsm > 1:
        kernel = sg.windows.kaiser(nsm, beta)
        kernel /= kernel.sum()
        keep = minimum_filter1d(keep, size=nsm, mode="nearest")
        keep = convolve1d(keep, kernel, mode="nearest")
    return keep.astype("float32")


def to_tesla(ns, ew, fs, gain_f, gain_g):
    """Convert band-limited channels [V] to magnetic field [pT] with a gain table.

    gain_g is the amplitude gain [V/T] at frequencies gain_f [Hz]; the spectrum of
    ns + i*ew is divided by G(|f|). Bins outside the table are set to zero (the input
    is band-limited well inside it). Returns (ns_pT, ew_pT).
    """
    x = np.fft.fft(np.asarray(ns) + 1j * np.asarray(ew))
    f = np.abs(np.fft.fftfreq(len(x), 1. / fs))
    g = np.interp(f, gain_f, gain_g, left=np.inf, right=np.inf)
    x = np.fft.ifft(x / g) * 1e12
    return x.real, x.imag


def part_rms(events, n, ns, ew, fs=40000., pad_before_s=0.0005, pad_after_s=0.001, **_):
    """RMS of |B| over the rejected part containing each event.

    A rejected part is a contiguous run of the padded event intervals (overlapping or
    touching events merge into one part, as in events_to_mask without the edge
    smoothing). ns, ew are the band-limited channels in the unit the RMS is wanted in
    (e.g. pT from to_tesla). Returns (rms_per_event, part_start, part_len, part_rms).
    """
    if len(events) == 0:
        z = np.zeros(0)
        return z, z.astype(int), z.astype(int), z
    nb, na = int(round(pad_before_s * fs)), int(round(pad_after_s * fs))
    d = np.zeros(n + 1, dtype=np.int32)
    np.add.at(d, np.maximum(0, events["i_onset"] - nb), 1)
    np.add.at(d, np.minimum(n, events["i_end"] + na), -1)
    rej = np.cumsum(d[:-1]) > 0
    e = np.diff(np.r_[0, rej.astype(np.int8), 0])
    s0, s1 = np.flatnonzero(e == 1), np.flatnonzero(e == -1)
    c = np.r_[0., np.cumsum(np.asarray(ns, float)**2 + np.asarray(ew, float)**2)]
    prms = np.sqrt((c[s1] - c[s0]) / (s1 - s0))
    k = np.searchsorted(s0, np.maximum(0, events["i_onset"] - nb), side="right") - 1
    return prms[k], s0, s1 - s0, prms


def events_to_mask_capped(events, n, fs=40000., max_loss_percent=30., block_s=5., priority=None, **mask_kw):
    """Removal mask from events with the data loss limited to max_loss_percent per block.

    Every block of block_s seconds is handled separately: if removing all its events
    (assigned by onset) would cost more than max_loss_percent of the block, only the
    strongest events are removed, as many as fit under the limit. Strength is
    ``priority`` (array over events, e.g. part_rms) or the snr if None. Blocks
    without events lose nothing. Returns (mask, removed) with removed a boolean array
    over events.
    """
    mask = np.ones(n, dtype="float32")
    removed = np.zeros(len(events), dtype=bool)
    if len(events) == 0:
        return mask, removed
    prio = events["snr"] if priority is None else np.asarray(priority)
    nblk = max(1, int(round(block_s * fs)))
    pad = int(round((mask_kw.get("pad_after_s", 0.001) + mask_kw.get("smooth_s", 0.001)) * fs)) + 1
    for b0 in range(0, n, nblk):
        b1 = min(n, b0 + nblk)
        idx = np.flatnonzero((events["i_onset"] >= b0) & (events["i_onset"] < b1))
        if len(idx) == 0:
            continue
        idx = idx[np.argsort(-prio[idx], kind="stable")]     # strongest first
        lo, hi = max(0, b0 - pad), min(n, b1 + pad)
        loc = events[idx].copy()
        loc["i_onset"] -= lo; loc["i_end"] -= lo

        def local(k):
            return events_to_mask(loc[:k], hi - lo, fs, **mask_kw)

        def loss(m):
            return 100. * (1. - m[b0 - lo:b1 - lo].mean())

        k = len(idx)
        m = local(k)
        if loss(m) > max_loss_percent:                        # loss grows with k -> bisection
            a, b = 0, k                                       # loss(a) <= limit < loss(b)
            while b - a > 1:
                c = (a + b) // 2
                if loss(local(c)) <= max_loss_percent:
                    a = c
                else:
                    b = c
            k = a
            m = local(k)
        mask[lo:hi] = np.minimum(mask[lo:hi], m)
        removed[idx[:k]] = True
    return mask, removed


def events_to_labels(events, n, fs=40000., pad_s=0.0002):
    """Per-sample binary label (uint8) marking detected sferic extents."""
    y = np.zeros(n, dtype="uint8")
    pad = int(round(pad_s * fs))
    for s, e in zip(events["i_onset"], events["i_end"]):
        y[max(0, s - pad):min(n, e + pad)] = 1
    return y


CATALOG_COLUMNS = ["event_id", "t_peak_utc", "t_50_utc", "t_onset_utc", "t_peak_s", "duration_ms",
                   "peak_V", "snr", "energy_V2s", "b_az_deg", "bearing_mod180_deg", "linearity"]


def _iso(t0, seconds):
    return np.datetime_as_string(t0 + np.timedelta64(int(round(seconds * 1e6)), "us"), unit="us")


def write_catalog(events, path, t0, fs=40000.):
    """Write the event catalog as CSV. ``t0`` is the UTC time (datetime64) of the first sample."""
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CATALOG_COLUMNS)
        for k, e in enumerate(events):
            w.writerow([k, _iso(t0, e["t_peak"]), _iso(t0, e["t_50"]), _iso(t0, e["i_onset"] / fs),
                        f"{e['t_peak']:.6f}", f"{(e['i_end'] - e['i_onset']) / fs * 1e3:.3f}",
                        f"{e['peak']:.6g}", f"{e['snr']:.2f}", f"{e['energy']:.6g}",
                        f"{e['b_az']:.1f}", f"{(e['b_az'] + 90.) % 180.:.1f}", f"{e['linearity']:.3f}"])
