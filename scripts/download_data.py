"""
Download the real Foursquare NYC + Tokyo check-in dataset (TSMC2014, Yang et al. 2015).

Official source: https://sites.google.com/site/yangdingqi/home/foursquare-dataset (dataset_tsmc2014.zip).
That page needs a browser, so this script fetches the two original files from public research repositories
that redistribute them unchanged, and verifies the MD5 checksums of the original files.

    python scripts/download_data.py
"""
import hashlib
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import RAW_FILES, RAW_MD5  # noqa: E402

SOURCES = {
    "NYC": ("https://github.com/hhy-huang/ARNN", "data/dataset_TSMC2014_NYC.txt.zip"),
    "TKY": ("https://github.com/alipay/Spatio-Temporal-Hypergraph-Model", "data/tky/raw.zip"),
}


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(city):
    dst = RAW_FILES[city]
    if dst.exists() and md5(dst) == RAW_MD5[city]:
        print(f"{city}: already present, checksum OK")
        return
    repo, path = SOURCES[city]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        run = lambda *a: subprocess.run(a, cwd=tmp, check=True, capture_output=True)
        run("git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", repo, "repo")
        subprocess.run(["git", "sparse-checkout", "set", "--no-cone", "/" + path], cwd=tmp / "repo", check=True,
                       capture_output=True)
        with zipfile.ZipFile(tmp / "repo" / path) as z:
            name = next(n for n in z.namelist() if n.endswith(f"dataset_TSMC2014_{city}.txt"))
            with z.open(name) as src, open(dst, "wb") as out:
                shutil.copyfileobj(src, out)
    got = md5(dst)
    if got != RAW_MD5[city]:
        raise SystemExit(f"{city}: checksum mismatch ({got}); delete {dst} and download the official zip instead")
    print(f"{city}: downloaded, checksum OK -> {dst}")


if __name__ == "__main__":
    for c in RAW_MD5:   # NYC and Tokyo; Bangalore comes from scripts/extract_city.py
        fetch(c)
