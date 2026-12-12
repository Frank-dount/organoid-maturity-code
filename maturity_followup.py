"""Follow-up analyses on the Harmony-corrected maturity result.

Sections
  0  Anchor separation control. Recompute the gap for ASC and FSC epithelial
     cells themselves (leave-one-sample-out) to measure how well the metric
     separates the two anchor derivations. If ASC/FSC cells overlap, the
     +-0.7 gaps seen in PSC samples are near the noise floor.
  1  Per-publication day trend: Spearman, Theil-Sen slope, Fisher-z
     combination, sign test, plus a pooled within-publication slope with
     cluster-robust SE.
  2  Early (<=14 d) vs late (>=28 d) contrast inside datasets that contain
     both. The trajectory looks step-shaped rather than monotone.
  3  Binned trajectory with within-publication centring.
  4  Inside Yu_Cell_2021: in-vitro >=28 d vs transplanted WK4/WK8.

Reads   work/atlas_emb_publication.h5ad, results/atlas_maturity*.csv
Writes  results/anchor_separation.csv, results/within_dataset_trends.csv

Run:  python maturity_followup.py [--table results/atlas_maturity.csv]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
WORK = ROOT / "work"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------
# 0. anchor separation control
# --------------------------------------------------------------------------
def anchor_separation(n_per_sample: int = 1000, k: int = 30,
                      kq: int = 600, chunk: int = 10000) -> None:
    import anndata as ad
    from sklearn.neighbors import NearestNeighbors

    a = ad.read_h5ad(WORK / "atlas_emb_publication.h5ad")
    emb = np.asarray(a.obsm["X_emb"], dtype=np.float32)
    obs = a.obs
    epi = obs["level_1"].astype(str).eq("epithelial").to_numpy()
    der = obs["derive"].astype(str).to_numpy()
    sid = obs["sample_id"].astype(str).to_numpy()
    is_asc = epi & (der == "ASC")
    is_fsc = epi & (der == "FSC")
    log(f"[0] epithelial anchors: ASC={is_asc.sum():,}  FSC={is_fsc.sum():,}")

    rng = np.random.default_rng(0)

    def sample_queries(mask: np.ndarray) -> np.ndarray:
        q_all = np.where(mask)[0]
        picks = []
        for s in np.unique(sid[q_all]):
            idx = q_all[sid[q_all] == s]
            picks.append(rng.choice(idx, size=min(n_per_sample, len(idx)), replace=False))
        return np.sort(np.concatenate(picks))

    def dist_excl_same_sample(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
        kq_eff = min(kq, len(ref) - 1)
        nn = NearestNeighbors(n_neighbors=kq_eff, algorithm="auto", n_jobs=-1).fit(emb[ref])
        ref_sid = sid[ref]
        out = np.full(len(q), np.nan, dtype=np.float32)
        for s in range(0, len(q), chunk):
            qq = q[s:s + chunk]
            d, j = nn.kneighbors(emb[qq])
            for i_local, gi in enumerate(qq):
                keep = ref_sid[j[i_local]] != sid[gi]
                dd = d[i_local][keep][:k]
                if len(dd) == k:
                    out[s + i_local] = float(np.mean(dd))
        return out

    qa = sample_queries(is_asc)
    qf = sample_queries(is_fsc)
    log(f"    query cells: ASC={len(qa):,}  FSC={len(qf):,}")

    # gap = d_fetal - d_adult; ASC cells should be positive, FSC negative.
    # Same-sample neighbours are removed from the same-derivation distance so
    # a sample cannot "anchor itself"; cross-derivation samples never share
    # an id, so the exclusion is a no-op on that side.
    ga = dist_excl_same_sample(qa, np.where(is_fsc)[0]) \
        - dist_excl_same_sample(qa, np.where(is_asc)[0])
    gf = dist_excl_same_sample(qf, np.where(is_fsc)[0]) \
        - dist_excl_same_sample(qf, np.where(is_asc)[0])

    ok_a, ok_f = np.isfinite(ga), np.isfinite(gf)
    log(f"    valid cells: ASC {ok_a.mean():.1%}  FSC {ok_f.mean():.1%}")
    if ok_a.sum() < 50 or ok_f.sum() < 50:
        log("    ! too few valid control cells; anchor separation not interpreted")
        return

    u = stats.mannwhitneyu(ga[ok_a], gf[ok_f], alternative="greater")
    auc = u.statistic / (ok_a.sum() * ok_f.sum())
    log(f"    gap ASC: median {np.median(ga[ok_a]):+.3f} "
        f"(IQR {np.percentile(ga[ok_a], 25):+.3f} to {np.percentile(ga[ok_a], 75):+.3f})")
    log(f"    gap FSC: median {np.median(gf[ok_f]):+.3f} "
        f"(IQR {np.percentile(gf[ok_f], 25):+.3f} to {np.percentile(gf[ok_f], 75):+.3f})")
    log(f"    separation AUC (P[gap_ASC > gap_FSC]) = {auc:.3f}")

    ctrl = pd.DataFrame({
        "sample_id": np.concatenate([sid[qa], sid[qf]]),
        "derive": np.concatenate([np.full(len(qa), "ASC"), np.full(len(qf), "FSC")]),
        "gap": np.concatenate([ga, gf]),
    })
    ctrl.to_csv(RES / "anchor_separation.csv", index=False)
    log("    wrote results/anchor_separation.csv")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def stouffer(rhos: np.ndarray, ns: np.ndarray) -> tuple[float, float]:
    zs, ws = [], []
    for r, n in zip(rhos, ns):
        if not np.isfinite(r) or n < 4:
            continue
        zs.append(np.arctanh(np.clip(r, -0.999, 0.999)))
        ws.append(np.sqrt(n - 3))
    if len(zs) < 2:
        return np.nan, np.nan
    z = float(np.sum(np.array(ws) * np.array(zs)) / np.sqrt(np.sum(np.square(ws))))
    return z, float(2 * stats.norm.sf(abs(z)))


def fe_cluster_slope(d: pd.DataFrame, ycol: str, xcol: str,
                     gcol: str) -> tuple[float, float, float]:
    """Within-group OLS slope with cluster-robust (CR1) SE."""
    g = d.groupby(gcol)[[ycol, xcol]].transform("mean")
    y = (d[ycol] - g[ycol]).to_numpy(float)
    x = (d[xcol] - g[xcol]).to_numpy(float)
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    XtXi = np.linalg.pinv(X.T @ X)
    cl = d[gcol].to_numpy()
    meat = np.zeros((2, 2))
    for c in np.unique(cl):
        sc = X[cl == c].T @ resid[cl == c]
        meat += np.outer(sc, sc)
    G, n = len(np.unique(cl)), len(y)
    V = XtXi @ meat @ XtXi * (G / (G - 1)) * ((n - 1) / (n - 2))
    se = float(np.sqrt(V[1, 1]))
    t = float(beta[1] / se)
    p = float(2 * stats.t.sf(abs(t), df=G - 1))
    return float(beta[1]), se, p


# --------------------------------------------------------------------------
# 1. per-publication trend
# --------------------------------------------------------------------------
def trends(per: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pub, g in per.groupby("publication"):
        g = g.sort_values("days")
        if g["days"].nunique() < 2:
            continue
        rho, p = stats.spearmanr(g["days"], g["gap"])
        slope = stats.theilslopes(g["gap"].to_numpy(), g["days"].to_numpy())[0]
        rows.append({"publication": pub, "n_samples": len(g),
                     "n_distinct_days": g["days"].nunique(),
                     "day_min": g["days"].min(), "day_max": g["days"].max(),
                     "spearman": rho, "p": p, "slope_per_week": slope * 7,
                     "gap_first": g["gap"].iloc[0], "gap_last": g["gap"].iloc[-1]})
    tr = pd.DataFrame(rows).sort_values("day_max").reset_index(drop=True)
    log("[1] per-publication day trend (gap vs days)")
    log(tr.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    keep = tr[(tr["n_samples"] >= 3) & ((tr["day_max"] - tr["day_min"]) >= 14)]
    if len(keep):
        z, pz = stouffer(keep["spearman"].to_numpy(), keep["n_samples"].to_numpy())
        k_pos = int((keep["slope_per_week"] > 0).sum())
        p_sign = stats.binomtest(k_pos, len(keep), 0.5).pvalue
        log(f"    datasets with day span >=14 d: {len(keep)}; positive slopes "
            f"{k_pos}/{len(keep)} (sign test p={p_sign:.3f})")
        log(f"    Fisher-z Stouffer over those datasets: z={z:+.2f}  p={pz:.4f}")

    d = per.copy()
    d["weeks"] = d["days"] / 7.0
    b, se, p = fe_cluster_slope(d, "gap", "weeks", "publication")
    log(f"    pooled within-publication slope: {b:+.3f} gap/week  "
        f"se {se:.3f}  p {p:.4f}  (cluster-robust, G={d['publication'].nunique()})")
    return tr


# --------------------------------------------------------------------------
# 2. early vs late step contrast
# --------------------------------------------------------------------------
def early_late(per: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pub, g in per.groupby("publication"):
        e = g[g["days"] <= 14]
        l = g[g["days"] >= 28]
        if len(e) and len(l):
            rows.append({"publication": pub,
                         "early_days": f"{e['days'].min():.0f}-{e['days'].max():.0f}",
                         "late_days": f"{l['days'].min():.0f}-{l['days'].max():.0f}",
                         "n_early": len(e), "n_late": len(l),
                         "gap_early": e["gap"].mean(), "gap_late": l["gap"].mean(),
                         "delta": l["gap"].mean() - e["gap"].mean()})
    el = pd.DataFrame(rows).sort_values("delta", ascending=False).reset_index(drop=True)
    if not len(el):
        log("[2] no dataset has both <=14 d and >=28 d samples")
        return el
    log("[2] early (<=14 d) vs late (>=28 d) inside datasets")
    log(el.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    k_pos = int((el["delta"] > 0).sum())
    p_sign = stats.binomtest(k_pos, len(el), 0.5).pvalue
    log(f"    late > early in {k_pos}/{len(el)} datasets (sign test p={p_sign:.3f})")
    if len(el) >= 3:
        w = stats.wilcoxon(el["delta"].to_numpy())
        log(f"    paired Wilcoxon on delta: W={w.statistic:.1f}  p={w.pvalue:.4f}")
    return el


# --------------------------------------------------------------------------
# 3. binned trajectory
# --------------------------------------------------------------------------
def binned(per: pd.DataFrame) -> None:
    d = per.copy()
    d["bin"] = pd.cut(d["days"], bins=[-1, 14, 28, 56, 400],
                      labels=["<=14d", "15-28d", "29-56d", ">56d"])
    d["gap_c"] = d["gap"] - d.groupby("publication")["gap"].transform("mean")
    s = (d.groupby("bin", observed=False)
         .agg(n=("gap", "size"), gap_raw=("gap", "mean"), gap_centred=("gap_c", "mean"),
              sem=("gap_c", lambda v: v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan)))
    log("[3] binned trajectory (raw / within-publication centred)")
    log(s.to_string(float_format=lambda x: f"{x:+.3f}"))


# --------------------------------------------------------------------------
# 4. transplant contrast inside one publication
# --------------------------------------------------------------------------
def yu_transplant(per: pd.DataFrame) -> None:
    y = per[per["publication"] == "Yu_Cell_2021"]
    inv = y[(y["transplant"] == "N") & (y["days"] >= 28)]
    tr = y[y["transplant"] == "Y"]
    log("[4] Yu_Cell_2021: in-vitro >=28 d vs transplanted")
    log(f"    in-vitro >=28 d: n={len(inv)}  median gap={inv['gap'].median():+.3f}")
    log(f"    transplant      : n={len(tr)}  median gap={tr['gap'].median():+.3f}")
    if len(inv) >= 3 and len(tr) >= 2:
        u = stats.mannwhitneyu(tr["gap"], inv["gap"], alternative="two-sided")
        log(f"    Mann-Whitney p={u.pvalue:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(RES / "atlas_maturity.csv"))
    ap.add_argument("--skip-anchors", action="store_true")
    args = ap.parse_args()

    per = pd.read_csv(args.table)
    per = per[per["cell_type"] == "epithelial"].dropna(subset=["days"]).copy()
    per["gap"] = per["maturity_gap"]
    log(f"loaded {len(per)} epithelial PSC samples, "
        f"{per['publication'].nunique()} publications from {Path(args.table).name}")

    if not args.skip_anchors:
        anchor_separation()

    tr = trends(per)
    tr.to_csv(RES / "within_dataset_trends.csv", index=False)
    early_late(per)
    binned(per)
    yu_transplant(per)
    log("done")


if __name__ == "__main__":
    main()
