"""Minimal authenticated fetch from data.blitzortung.org (HTTP basic auth).

Credentials are read from tmp/.blitzortung ("user:" and "pass:" lines) and are only
sent to data.blitzortung.org. Nothing secret is printed.
Usage: python blitz_fetch.py URL_PATH [OUT_FILE]   (URL_PATH relative to https://data.blitzortung.org/)
"""
import sys, base64, urllib.request, urllib.error
from pathlib import Path

CRED = Path(__file__).resolve().parents[1] / "tmp" / ".blitzortung"
BASE = "https://data.blitzortung.org/"

def credentials():
    d = {}
    for line in CRED.read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            d[k.strip()] = v.strip()
    return d["user"], d["pass"]

def fetch(path, timeout=60):
    u, p = credentials()
    req = urllib.request.Request(BASE + path.lstrip("/"))
    req.add_header("Authorization", "Basic " + base64.b64encode(f"{u}:{p}".encode()).decode())
    with urllib.request.urlopen(req, timeout=timeout) as r:   # no redirects to other hosts are followed with the header
        return r.status, r.read()

if __name__ == "__main__":
    try:
        status, body = fetch(sys.argv[1])
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.reason); sys.exit(1)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_bytes(body); print("HTTP", status, len(body), "bytes ->", sys.argv[2])
    else:
        print("HTTP", status); print(body[:3000].decode(errors="replace"))
