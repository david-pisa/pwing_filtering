"""Single-channel processing (general.channels). Run: python -m pytest tests  (or python tests/test_single_channel.py)"""
import sys, logging
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "pwing_filtering"))
import PWING_processing as P

FS = 40000.
LOG = logging.getLogger("test_single_channel")


def _data(seed=0, n=int(12 * FS)):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    ns = 0.1 * rng.normal(size=n) + 0.5 * np.sin(2 * np.pi * 150 * t)        # noise + power line
    ns[int(3 * FS):int(3 * FS) + 200] += 8 * np.hanning(200)                   # a "sferic"
    ew = 0.1 * rng.normal(size=n)
    return ns, ew


def _cfg(mode):
    return {"general": {"channels": mode, "chunk_seconds": 5, "chunk_overlap_s": 0.5},
            "plhr_filter": {}, "attenuate_vlf": {}, "remove_peaks": {"saverempeakvalue": False}}


def _run(ns, ew, mode):
    ang = (None, FS, 3, b"OUJ", np.vstack([ns, ew, np.zeros_like(ns)]))
    return P.make_filtered_signal(ang, _cfg(mode), LOG)


def test_mode_parsing():
    assert P.get_channel_mode({}) == "both"
    assert P.get_channel_mode({"general": {"channels": "ns"}}) == "NS"
    try:
        P.get_channel_mode({"general": {"channels": "Z"}})
    except ValueError:
        pass
    else:
        raise AssertionError("invalid mode accepted")


def test_single_channel_ignores_other_component():
    ns, ew = _data()
    sig1, m1, *_ = _run(ns, ew, "NS")
    ew_bad = ew + 3.0 * np.sin(2 * np.pi * 2500 * np.arange(len(ew)) / FS) * (np.arange(len(ew)) > 6 * FS)
    sig2, m2, *_ = _run(ns, ew_bad, "NS")
    assert np.all(np.imag(sig1) == 0)
    assert np.array_equal(sig1, sig2) and np.array_equal(m1, m2)
    # the selected component was really filtered (150 Hz line removed)
    f = np.fft.rfftfreq(len(ns), 1 / FS)
    k = np.argmin(np.abs(f - 150))
    assert np.abs(np.fft.rfft(np.real(sig1)))[k] < 0.01 * np.abs(np.fft.rfft(ns))[k]


def test_ew_mode_uses_ew():
    ns, ew = _data()
    sig, *_ = _run(ns, ew, "EW")
    sig_swapped, *_ = _run(ew, ns, "NS")
    assert np.array_equal(sig, sig_swapped)


def test_both_mode_unchanged():
    ns, ew = _data()
    sig, *_ = _run(ns, ew, "both")
    assert np.any(np.imag(sig) != 0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
