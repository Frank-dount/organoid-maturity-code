"""Composition-confounder check for the signature score.

The signature score in signature_maturity.py is computed on whole-epithelial
pseudobulk per sample, so a rise with days could in principle reflect a shift
in epithelial subtype composition rather than maturation of the cells. This
script scores pseudobulk of each (sample x epithelial level_2 subtype) group
with the same ASC/FSC signature and repeats the trend tests inside individual
subtypes.

Read:   atlas/heoca_intestine.h5ad, atlas_sample_meta.csv
Write:  results/subtype_signature.csv, results/subtype_summary.txt

Run:  python subtype_signature.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from signature_maturity import build_signature

ROOT = Path(__file__).resolve().parent
H5AD = ROOT / "atlas" / "heoca_intestine.h5ad"
RES = ROOT / "results"
MIN_CELLS = 100


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    import anndata as ad

    log("loading atlas ...")
    a = ad.read_h5ad(H5AD)
    obs = a.obs
    X = sparse.csr_matrix(a.raw.X)
    if X.dtype != np.float32:
        X = X.astype(np.float32)

    epi = obs["level_1"].astype(str).eq("epithelial").to_numpy()
    sid = obs["sample_id"].astype(str).to_numpy()
    sub = obs["level_2"].astype(str).to_numpy()
    log(f"  epithelial cells: {epi.sum():,}")

    samples = np.array(sorted(pd.unique(sid[epi])))
    subtypes = np.array(sorted(t for t in pd.unique(sub[epi]) if t not in ("nan", "")))
    log(f"  samples {len(samples)}, level_2 subtypes {len(subtypes)}")

    cell_sample = pd.Categorical(sid, categories=samples).codes
    cell_sub = pd.Categorical(sub, categories=subtypes).codes

    rows = []
    for i, s in enumerate(samples):
        in_s = epi & (cell_sample == i)
        for j in range(len(subtypes)):
            idx = np.where(in_s & (cell_sub == j))[0]
            if len(idx) < MIN_CELLS:
                continue
            rows.append((s, subtypes[j], len(idx),
                         np.asarray(X[idx].sum(axis=0)).ravel()))
    del X
    log(f"  pseudobulk groups (>= {MIN_CELLS} cells): {len(rows)}")
    if not rows:
        raise SystemExit("no group passed the cell threshold")

    P = np.vstack([r[3] for r in rows]).astype(np.float64)
    keys = pd.DataFrame([{"sample_id": r[0], "subtype": r[1], "n_cells": r[2]}
                         for r in rows])
    meta = pd.read_csv(ROOT / "atlas_sample_meta.csv").set_index("sample_id")
    keys["derive"] = meta.loc[keys["sample_id"], "derive"].to_numpy()
    keys["publication"] = meta.loc[keys["sample_id"], "publication"].to_numpy()
    keys["days"] = meta.loc[keys["sample_id"], "days"].to_numpy()

    L = np.log1p(P / P.sum(axis=1, keepdims=True) * 1e6)

    # sample-level anchor pseudobulk = sum of group count vectors per sample
    pos = {s: i for i, s in enumerate(samples)}
    S = np.zeros((len(samples), P.shape[1]), dtype=np.float64)
    for (s, _t, _n, vec) in rows:
        S[pos[s]] += vec
    SL = np.log1p(S / S.sum(axis=1, keepdims=True) * 1e6)

    asc_mask = np.array([meta.loc[s, "derive"] == "ASC" for s in samples])
    fsc_mask = np.array([meta.loc[s, "derive"] == "FSC" for s in samples])
    adult, fetal = build_signature(SL, asc_mask, fsc_mask)
    log(f"  signature: adult-up {len(adult)}, fetal-up {len(fetal)} genes")
    if not len(adult) or not len(fetal):
        raise SystemExit("signature empty")

    mu = SL[asc_mask | fsc_mask].mean(axis=0)
    sd = SL[asc_mask | fsc_mask].std(axis=0)
    sd[sd == 0] = 1.0
    Z = (L - mu) / sd
    keys["score"] = Z[:, adult].mean(axis=1) - Z[:, fetal].mean(axis=1)

    keys.to_csv(RES / "subtype_signature.csv", index=False)

    # ---- tests -----------------------------------------------------------
    ps = keys[keys["derive"].eq("PSC")].dropna(subset=["days"]).copy()
    cov = (ps.groupby("subtype")
           .agg(n_samples=("sample_id", "nunique"),
                n_pubs=("publication", "nunique"),
                n_cells=("n_cells", "sum"))
           .sort_values("n_samples", ascending=False))
    lines = ["[coverage] level_2 subtypes in PSC samples (groups >= 100 cells)",
             cov.to_string()]

    lines.append("\n[per-subtype, per-publication spearman(score ~ days)]")
    trend_rows = []
    for t, g in ps.groupby("subtype"):
        for pub, gg in g.groupby("publication"):
            if gg["days"].nunique() < 2 or len(gg) < 2:
                continue
            rho, p = stats.spearmanr(gg["days"], gg["score"])
            trend_rows.append({"subtype": t, "publication": pub, "n": len(gg),
                               "days": f"{gg['days'].min():.0f}-{gg['days'].max():.0f}",
                               "spearman": rho, "p": p})
    trend = pd.DataFrame(trend_rows)
    if len(trend):
        lines.append(trend.sort_values(["subtype", "publication"]).to_string(
            index=False, float_format=lambda x: f"{x:+.3f}"))
        sig = trend[trend["p"] < 0.05]
        lines.append(f"\nsignificant (p<0.05): {len(sig)}/{len(trend)}; "
                     f"positive among significant: {int((sig['spearman'] > 0).sum())}/{len(sig)}")

    lines.append("\n[per-subtype early (<=14d) vs late (>=28d)]")
    el_rows = []
    for t, g in ps.groupby("subtype"):
        for pub, gg in g.groupby("publication"):
            e = gg[gg["days"] <= 14]
            l = gg[gg["days"] >= 28]
            if len(e) and len(l):
                el_rows.append({"subtype": t, "publication": pub,
                                "early": e["score"].mean(), "late": l["score"].mean(),
                                "delta": l["score"].mean() - e["score"].mean()})
    el = pd.DataFrame(el_rows)
    if len(el):
        lines.append(el.sort_values(["subtype", "publication"]).to_string(
            index=False, float_format=lambda x: f"{x:+.3f}"))
        pos = int((el["delta"] > 0).sum())
        lines.append(f"\nlate > early in {pos}/{len(el)} subtype x dataset cells")

    text = "\n".join(lines)
    print("\n" + text)
    (RES / "subtype_summary.txt").write_text(text, encoding="utf-8")
    log("wrote results/subtype_signature.csv, results/subtype_summary.txt")


if __name__ == "__main__":
    main()
