"""
Cut one city out of Foursquare's *global* check-in dataset and save it in the same format as the
NYC / Tokyo files, so the rest of the pipeline treats it like any other city.

Bangalore is not in the NYC/Tokyo dataset (TSMC2014). It is in the global-scale dataset by the same authors
(Yang et al., 33M check-ins in 415 cities). Get it from
    https://sites.google.com/site/yangdingqi/home/foursquare-dataset   ("Global-scale Check-in Dataset", ~775 MB zip)
The LBSN2Vec++ version (https://doi.org/10.4121/15112308) works too.

Usage (standard library only, no installs; reads the zip directly, no need to unzip):
    python scripts/extract_city.py path/to/dataset_TIST2015.zip                # Bangalore (default)
    python scripts/extract_city.py path/to/unzipped_folder --city BLR
    python extract_city.py .                     # run inside the unzipped folder; writes the file there
Writes data/raw/dataset_TSMC2014_BLR.txt (a few MB). Then run:  python run_all.py
"""
import argparse
import fnmatch
import io
import os
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# city code -> (name, south, west, north, east)
BOXES = {
    "BLR": ("Bangalore", 12.80, 77.42, 13.25, 77.82),
}


def find(names, patterns):
    # skip the hidden "__MACOSX/._name" copies that macOS-made zips carry
    names = [n for n in names if "__MACOSX" not in n and not os.path.basename(n).startswith("._")]
    for p in patterns:
        hits = [n for n in names if fnmatch.fnmatch(os.path.basename(n).lower(), p)]
        if hits:
            return sorted(hits, key=len)[0]
    return None


def opener(src):
    """Return (list of member names, open function) for a zip file or a folder."""
    src = Path(src)
    if src.is_file() and zipfile.is_zipfile(src):
        z = zipfile.ZipFile(src)
        return z.namelist(), lambda n: io.TextIOWrapper(z.open(n), encoding="utf-8", errors="replace")
    if src.is_dir():
        names = [str(p) for p in src.rglob("*.txt")]
        return names, lambda n: open(n, encoding="utf-8", errors="replace")
    sys.exit(f"Not a zip file or folder: {src}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="the downloaded zip, or the folder you unzipped it into")
    ap.add_argument("--city", default="BLR", choices=sorted(BOXES))
    ap.add_argument("--out", default=None, help="output file (default data/raw/dataset_TSMC2014_<CITY>.txt)")
    a = ap.parse_args()

    name, s, w, n, e = BOXES[a.city]
    names, op = opener(a.source)
    pois_f = find(names, ["*tist2015_pois*.txt", "raw_pois*.txt", "*pois*.txt"])
    chk_f = find(names, ["*tist2015_checkins*.txt", "raw_checkins*.txt", "*checkins*.txt"])
    if not pois_f or not chk_f:
        sys.exit("Couldn't find the POIs and Checkins files. Expected names like dataset_TIST2015_POIs.txt "
                 "and dataset_TIST2015_Checkins.txt.\nFiles found: " + ", ".join(os.path.basename(x) for x in names[:20]))
    print(f"POIs:      {pois_f}\nCheck-ins: {chk_f}\nCity:      {name} ({s}..{n} N, {w}..{e} E)")

    # 1. venues inside the city box: venue_id, lat, lon, category, country
    venues = {}
    with op(pois_f) as f:
        for i, line in enumerate(f):
            p = line.rstrip("\n").split("\t")
            if len(p) < 4:
                continue
            try:
                lat, lon = float(p[1]), float(p[2])
            except ValueError:
                continue
            if s <= lat <= n and w <= lon <= e:
                cat = re.sub("Caf[\x1a\ufffd]+", "Café", p[3].strip())   # the source stores "Café" with broken bytes
                venues[p[0]] = (lat, lon, cat)
            if i % 1_000_000 == 0 and i:
                print(f"  scanned {i:,} venues, {len(venues):,} in {name}", flush=True)
    print(f"{len(venues):,} venues in {name}")
    if not venues:
        sys.exit("No venues fell inside the city box; check the file.")

    # 2. check-ins at those venues: user, venue, utc time, timezone offset (minutes)
    cat_id = {}
    default = ROOT / "data" / "raw" if (ROOT / "src").is_dir() else Path.cwd()   # standalone copy: write next to you
    out = Path(a.out) if a.out else default / f"dataset_TSMC2014_{a.city}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with op(chk_f) as f, open(out, "w", encoding="utf-8", newline="\n") as g:
        for i, line in enumerate(f):
            p = line.rstrip("\n").split("\t")
            if len(p) < 4 or p[1] not in venues:
                continue
            lat, lon, cat = venues[p[1]]
            cid = cat_id.setdefault(cat, f"c{len(cat_id):05d}")
            # same columns as TSMC2014: userId, venueId, venueCategoryId, venueCategory, lat, lon, tzOffset, utcTimestamp
            g.write(f"{p[0]}\t{p[1]}\t{cid}\t{cat}\t{lat}\t{lon}\t{int(float(p[3]))}\t{p[2].strip()}\n")
            kept += 1
            if i % 5_000_000 == 0 and i:
                print(f"  scanned {i:,} check-ins, kept {kept:,}", flush=True)
    print(f"Wrote {kept:,} {name} check-ins ({len(cat_id)} categories) to {out}")
    print("Next: python run_all.py   (or: cd src && python preprocess.py --city BLR && python experiments.py --city BLR)")


if __name__ == "__main__":
    main()
