import os, sys, json, logging
from pathlib import Path
import numpy as np
import scipy.signal

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src" / "pwing_filtering"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from PLHRfilter import PLHRfilter
from attenuateVLFstations import attenuateVLFstations
from removepeakvalues import removepeakvalues
from PWING_processing import get_smx, get_stokes

def setup_logger(name="pwing_demo", verbose=False):
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(ch)
    return logger

def fast_read_pwing(fpath, start_sec=0.0, duration=None):
    import struct as st
    with open(fpath, "rb") as f:
        hdr = f.read(32)
        d = st.unpack("<BBBBBBHBHBI3s13B", hdr)
        dt = np.datetime64(f"{2000+d[0]}-{d[1]:02d}-{d[2]:02d}T{d[3]:02d}:{d[4]:02d}:{d[5]:02d}.{d[6]:03d}", "us")
        fs = 40000.0
        n_ch = d[9]
        station = d[11].decode("ascii", errors="ignore").strip()
        start_sample = int(start_sec * fs)
        bytes_per_sample = 2 * n_ch
        start_byte = 32 + start_sample * bytes_per_sample
        f.seek(start_byte, os.SEEK_SET)
        if duration is not None:
            max_samples = int(duration * fs)
            raw_bytes = f.read(max_samples * bytes_per_sample)
        else:
            raw_bytes = f.read()
    nrec = len(raw_bytes) // 2
    raw = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float64)
    nsamp = nrec // n_ch
    data_v = np.reshape(raw[:nsamp * n_ch], (n_ch, nsamp), order="F")
    data_v *= 20.0 / 65536.0
    data_v[0, :] *= -1.0
    signal = data_v[0, :] + 1j * data_v[1, :]
    start_dt = dt + np.timedelta64(int(start_sec * 1e6), "us")
    return start_dt, fs, station, data_v, signal

def load_config(config_path="config.json"):
    with open(config_path, "r") as f:
        return json.load(f)
