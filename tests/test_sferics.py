"""Synthetic-data tests for the event-based sferic detector (run: python -m pytest tests)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "pwing_filtering"))
import sferics as SF

FS = 40000.


def _noise(n, rng, sigma=0.25):
    return (rng.normal(size=n) + 1j * rng.normal(size=n)) * sigma


def _inject(y, t, az_deg, amp, rng=None):
    tt = np.arange(int(0.01 * FS)) / FS
    i0 = int(t * FS)
    frac = (t * FS - i0) / FS
    w = amp * np.exp(-(tt - frac) / 0.0008) * np.sin(2 * np.pi * 6000 * (tt - frac)) * (tt >= frac)
    y[i0:i0 + len(tt)] += w * np.cos(np.deg2rad(az_deg)) + 1j * w * np.sin(np.deg2rad(az_deg))


def test_no_false_alarms_on_noise():
    ev, _ = SF.detect_sferics(_noise(int(60 * FS), np.random.default_rng(1)), FS)
    assert len(ev) == 0


def test_detects_timing_and_azimuth():
    rng = np.random.default_rng(2)
    y = _noise(int(30 * FS), rng)
    T = np.arange(1., 29., 0.5) + rng.uniform(0, 0.1, 56)
    AZ = rng.uniform(0, 180, len(T))
    for t, az in zip(T, AZ):
        _inject(y, t, az, rng.uniform(3, 20))
    ev, _ = SF.detect_sferics(y, FS)
    # every injected sferic is found; an occasional noise trigger just above threshold is tolerated
    idx = [int(np.argmin(np.abs(ev["t_peak"] - t))) for t in T]
    assert len(set(idx)) == len(T) and np.all(np.abs(ev["t_peak"][idx] - T) < 3e-4)
    extra = np.setdiff1d(np.arange(len(ev)), idx)
    assert len(extra) <= 2 and np.all(ev["snr"][extra] < 8.)
    ev = ev[idx]
    dt = ev["t_peak"] - T
    assert abs(np.median(dt)) < 150e-6 and dt.std() < 40e-6   # constant waveform-shape bias, small scatter
    daz = (ev["b_az"] - AZ + 90) % 180 - 90
    assert np.abs(daz).max() < 10


def test_burst_is_split_into_strokes():
    rng = np.random.default_rng(3)
    y = _noise(int(30 * FS), rng)
    truth = []
    for b0 in np.arange(2, 28, 3.):
        t = b0
        for _ in range(4):
            t += rng.uniform(0.002, 0.006)
            truth.append(t)
            _inject(y, t, rng.uniform(0, 180), rng.uniform(5, 15))
    ev, _ = SF.detect_sferics(y, FS)
    found = sum(np.abs(ev["t_peak"] - t).min() < 3e-4 for t in truth)
    assert found == len(truth)


def test_mask_zeroes_events():
    rng = np.random.default_rng(4)
    y = _noise(int(5 * FS), rng)
    _inject(y, 2.0, 45., 15.)
    ev, _ = SF.detect_sferics(y, FS)
    m = SF.events_to_mask(ev, len(y), FS)
    i = int(ev["t_peak"][0] * FS)
    assert m[i] == 0. and m[0] == 1.
    assert SF.events_to_labels(ev, len(y), FS)[i] == 1


def test_part_rms_merges_and_measures():
    n, fs = 40000, 40000.
    ev = np.zeros(3, SF.EVENT_DTYPE)
    ev["i_onset"] = [1000, 1050, 20000]; ev["i_end"] = [1040, 1100, 20040]; ev["snr"] = [10, 20, 30]
    ns = np.zeros(n); ew = np.zeros(n)
    ns[900:1200] = 2.0; ew[19000:21000] = 1.0
    r, s, l, prms = SF.part_rms(ev, n, ns, ew, fs, pad_before_s=0.0005, pad_after_s=0.001)
    assert len(s) == 2                                   # first two events merge
    assert r[0] == r[1] and np.isclose(prms[1], 1.0)
    assert np.isclose(r[0], 2.0)


def test_to_tesla_flat_gain():
    fs = 40000.; t = np.arange(4000) / fs
    ns = np.sin(2 * np.pi * 5000 * t); ew = np.zeros_like(ns)
    a, b = SF.to_tesla(ns, ew, fs, np.array([0., 20000.]), np.array([2e12, 2e12]))  # 2 V/pT
    assert np.allclose(a, ns / 2, atol=1e-9) and np.allclose(b, 0, atol=1e-9)


def test_capped_mask_uses_priority():
    n, fs = 200000, 40000.
    ev = np.zeros(2, SF.EVENT_DTYPE)
    ev["i_onset"] = [1000, 100000]; ev["i_end"] = [40000, 140000]; ev["snr"] = [50, 10]
    _, rem = SF.events_to_mask_capped(ev, n, fs, max_loss_percent=30, block_s=5., priority=np.array([1., 5.]))
    assert rem.tolist() == [False, True]
