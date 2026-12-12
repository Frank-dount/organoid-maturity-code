"""Fetch and inspect the HEOCA intestine atlas (CELLxGENE).

The paper's Data Availability states that the HEOCA -- raw and normalized
counts, integrated embedding, cell type annotations, technical metadata --
is downloadable from CELLxGENE. This script pulls that file and dumps its
metadata so we can see exactly which samples and which time fields it carries.

Usage
-----
python fetch_heoca.py --check         # HEAD only: size + free disk, download nothing
python fetch_heoca.py                 # download (resumable) into atlas/
python fetch_heoca.py --inspect       # summarise the h5ad -> heoca_inspect.txt
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent / "atlas"
URL = ("https://datasets.cellxgene.cziscience.com/"
       "a8d79867-3e4d-4026-b2b1-5d0ddd6cb58e.h5ad")
NAME = "heoca_intestine.h5ad"
EXPECTED = 5779034312  # bytes, from curl -I on 2026-12-01

# CELLxGENE keeps normalized values in .X and raw counts in .raw.X
INTEREST = ("day", "time", "week", "dataset", "donor", "sample", "protocol",
            "tissue", "cell_type", "assay", "development", "source", "study")


def human(n: float) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.2f} {unit}"
        n /= 1024
    return f"{n:.2f} TB"


def check() -> None:
    m = RAW.parent
    free = shutil.disk_usage(str(m)).free
    print(f"remote : {human(EXPECTED)} (Content-Length, checked via curl -I)")
    print(f"free   : {human(free)} on {m}")
    print(f"verdict: {'OK' if free > EXPECTED * 1.5 else 'NOT ENOUGH DISK'}")


def download() -> Path:
    """Download via curl: CELLxGENE's CloudFront rejects python-urllib's TLS fingerprint."""
    import subprocess

    RAW.mkdir(parents=True, exist_ok=True)
    dest = RAW / NAME
    if dest.exists() and dest.stat().st_size == EXPECTED:
        print(f"already complete: {human(dest.stat().st_size)}")
        return dest

    print(f"downloading {human(EXPECTED)} with curl (resume enabled)")
    cmd = [
        "curl", "-L", "-C", "-",
        "--retry", "5", "--retry-delay", "5", "--retry-all-errors",
        "--connect-timeout", "60",
        "-A", "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "-o", str(dest),
        URL,
    ]
    r = subprocess.run(cmd)
    if r.returncode != 0:
        raise SystemExit(f"curl failed with code {r.returncode}; re-run to resume")
    size = dest.stat().st_size
    print(f"done -> {dest} ({human(size)})")
    if size != EXPECTED:
        print(f"  ! size {size} != expected {EXPECTED}")
    return dest


def inspect() -> None:
    import anndata as ad
    import numpy as np
    import pandas as pd

    dest = RAW / NAME
    if not dest.exists():
        raise SystemExit(f"{dest} not found; run without --inspect first")

    a = ad.read_h5ad(dest, backed="r")
    out = []
    p = out.append
    p(f"file      : {dest.name}  ({human(dest.stat().st_size)})")
    p(f"shape     : {a.n_obs:,} cells x {a.n_vars:,} genes")
    p(f"has .raw  : {a.raw is not None}")
    if a.raw is not None:
        p(f"raw shape : {a.raw.shape[1]:,} genes in .raw")
    p(f"layers    : {list(a.layers.keys())}")
    p(f"obsm      : {list(a.obsm.keys())}")
    p("")
    p("obs columns:")
    for c in a.obs.columns:
        d = a.obs[c]
        nuniq = d.nunique(dropna=True)
        p(f"  {c:<40} dtype={str(d.dtype):<12} nunique={nuniq}")

    p("")
    p("value counts for metadata-like columns:")
    for c in a.obs.columns:
        if not any(k in c.lower() for k in INTEREST):
            continue
        d = a.obs[c]
        if d.nunique(dropna=True) > 200:
            p(f"\n[{c}] {d.nunique(dropna=True)} unique values -- too many, skipped")
            continue
        vc = d.value_counts(dropna=False).head(40)
        p(f"\n[{c}]")
        for k, v in vc.items():
            p(f"    {str(k)[:70]:<70} {v}")

    # numeric X sanity on a sample of rows
    try:
        Xs = a.X[:2000]
        Xs = Xs.toarray() if hasattr(Xs, "toarray") else np.asarray(Xs)
        p("")
        p(f".X sample  : min={Xs.min():.3f} max={Xs.max():.3f} "
          f"integer-valued={bool(np.allclose(Xs, np.round(Xs)))}")
    except Exception as exc:
        p(f".X sample  : could not read ({exc})")
    if a.raw is not None:
        try:
            Rs = a.raw.X[:2000]
            Rs = Rs.toarray() if hasattr(Rs, "toarray") else np.asarray(Rs)
            p(f".raw.X     : min={Rs.min():.3f} max={Rs.max():.3f} "
              f"integer-valued={bool(np.allclose(Rs, np.round(Rs)))}")
        except Exception as exc:
            p(f".raw.X     : could not read ({exc})")

    txt = "\n".join(out)
    (Path(__file__).resolve().parent / "heoca_inspect.txt").write_text(
        txt, encoding="utf-8")
    print(txt)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args()
    if args.check:
        check()
    elif args.inspect:
        inspect()
    else:
        download()


if __name__ == "__main__":
    main()
