"""Atlas-based maturity analysis: do PSC organoids shift fetal -> adult with days?

Works entirely inside the public HIOCA atlas (353,140 cells, 98 samples).

Design
------
* Space   : raw counts -> CP10K -> log1p -> 3000 HVG -> PCA(50) -> Harmony on
            sample_id (98 batches). scPoli's latent is not in the public file,
            so we rebuild a comparable space ourselves.
* Anchors : ASC cells  = adult-like anchor   (paper: ASC organoids resemble adult)
            FSC cells  = fetal-like anchor   (paper: FSC organoids are intermediate)
* Metric  : for every PSC cell, mean Euclidean distance to its k nearest
            anchor cells in the harmonised space. Aggregated per sample.
* Sign    : maturity_gap = d_fetal - d_adult.
            negative -> closer to the fetal anchor (fetal-like)
            positive -> closer to the adult anchor (adult-like)
            Maturation therefore means the gap RISING toward 0 / positive.

Caveat to carry into the manuscript: anchors live in the same atlas, so this
is an internal comparison, not an independent validation (PROJECT_STATE 8.3).

Run:  python atlas_maturity.py [--n-hvg 3000 --n-pcs 50 --k 30]
Writes: work/atlas_emb.h5ad, results/atlas_maturity.csv,
        results/atlas_maturity_tests.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
H5AD = ROOT / "atlas" / "heoca_intestine.h5ad"
WORK = ROOT / "work"
RES = ROOT / "results"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_embedding(n_hvg: int, n_pcs: int, batch_key: str) -> ad.AnnData:
    import scanpy as sc

    cache = WORK / f"atlas_emb_{batch_key}.h5ad"
    if cache.exists():
        log(f"loading cached embedding: {cache.name}")
        return ad.read_h5ad(cache)

    log("loading atlas ...")
    a = ad.read_h5ad(H5AD)
    log(f"  {a.n_obs:,} cells x {a.n_vars:,} genes")

    # raw counts live in .raw; wrap them WITHOUT copying so peak memory stays
    # near the size of the input file (a .copy() here doubles it to ~20 GB).
    log("switching to raw counts")
    raw = a.raw
    a = ad.AnnData(X=raw.X, obs=a.obs, var=pd.DataFrame(index=raw.var_names))
    a.obs_names = a.obs_names.astype(str)
    a.var_names = a.var_names.astype(str)
    a.var_names_make_unique()
    if hasattr(a.X, "data"):
        a.X.data = a.X.data.astype(np.float32)   # halve memory before PCA
    log("normalising")
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    if hasattr(a.X, "data"):
        a.X.data = a.X.data.astype(np.float32)

    log(f"selecting {n_hvg} HVGs (batch_key={batch_key})")
    sc.pp.highly_variable_genes(a, n_top_genes=n_hvg, batch_key=batch_key)
    a = a[:, a.var["highly_variable"]].copy()
    log(f"  {a.n_vars} genes kept")

    log(f"PCA -> {n_pcs} comps")
    sc.pp.pca(a, n_comps=n_pcs, svd_solver="arpack", zero_center=True)

    try:
        import harmonypy  # noqa: F401
        import scanpy.external as sce
        log(f"Harmony on {batch_key} ({a.obs[batch_key].nunique()} batches)")
        sce.pp.harmony_integrate(a, batch_key, max_iter_harmony=20)
        a.obsm["X_emb"] = a.obsm["X_pca_harmony"]
    except Exception as exc:
        log(f"  ! Harmony unavailable ({exc}); using uncorrected PCA")
        a.obsm["X_emb"] = a.obsm["X_pca"]

    WORK.mkdir(exist_ok=True)
    keep = ["sample_id", "publication", "derive", "time", "level_1", "level_2",
            "protocol", "molecular", "gel", "tissue"]
    out = ad.AnnData(X=np.zeros((a.n_obs, 1), dtype=np.float32),
                     obs=a.obs[keep].copy())
    out.obsm["X_emb"] = a.obsm["X_emb"]
    out.write_h5ad(cache)
    log(f"cached -> {cache}")
    return out


def knn_mean_distance(query: np.ndarray, anchor: np.ndarray, k: int) -> np.ndarray:
    """Mean Euclidean distance from each query row to its k nearest anchor rows."""
    from sklearn.neighbors import NearestNeighbors

    k = min(k, len(anchor))
    nn = NearestNeighbors(n_neighbors=k, algorithm="auto", n_jobs=-1).fit(anchor)
    dist, _ = nn.kneighbors(query, return_distance=True)
    return dist.mean(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-hvg", type=int, default=3000)
    ap.add_argument("--n-pcs", type=int, default=50)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--batch-key", default="publication",
                    help="Harmony batch column. publication (23) keeps within-paper "
                         "time variation; sample_id (98) would also remove it.")
    ap.add_argument("--exclude-colon", action="store_true",
                    help="drop colon samples (Sarvestani etc.) to remove region confounding")
    args = ap.parse_args()

    # suffix outputs so the sensitivity run never overwrites the main run
    tag = "_exclude_colon" if args.exclude_colon else ""

    RES.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)

    a = build_embedding(args.n_hvg, args.n_pcs, args.batch_key)
    emb = np.asarray(a.obsm["X_emb"], dtype=np.float32)
    obs = a.obs
    log(f"embedding: {emb.shape}")

    is_asc = obs["derive"].astype(str).eq("ASC").values
    is_fsc = obs["derive"].astype(str).eq("FSC").values
    is_psc = obs["derive"].astype(str).eq("PSC").values
    log(f"cells  ASC={is_asc.sum():,}  FSC={is_fsc.sum():,}  PSC={is_psc.sum():,}")

    if args.exclude_colon:
        # Colon-derived PSC samples confound region with maturation.
        # Drop them from the query; keep all anchors.
        meta_all = pd.read_csv(ROOT / "atlas_sample_meta.csv")
        colon_ids = meta_all.loc[
            meta_all["derive"].eq("PSC")
            & meta_all["publication"].isin(["Sarvestani_NatCommun_2021", "Han_Nat_2021"]),
            "sample_id",
        ]
        is_psc = is_psc & ~obs["sample_id"].astype(str).isin(colon_ids).values
        log(f"  --exclude-colon: dropped {len(colon_ids)} samples; "
            f"PSC query cells now {is_psc.sum():,}")

    # ---- per cell type, per PSC cell, distance to each anchor ------------
    rows = []
    lvl = "level_1"
    types = obs[lvl].astype(str).unique()
    for ctype in types:
        cmask = obs[lvl].astype(str).eq(ctype).values
        if cmask.sum() < 50:
            continue
        a_anchor = emb[cmask & is_asc]
        f_anchor = emb[cmask & is_fsc]
        q_mask = cmask & is_psc
        if len(a_anchor) < args.k or len(f_anchor) < args.k or q_mask.sum() == 0:
            log(f"  skip {ctype}: anchors too small "
                f"(ASC={len(a_anchor)}, FSC={len(f_anchor)})")
            continue
        q = emb[q_mask]
        d_adult = knn_mean_distance(q, a_anchor, args.k)
        d_fetal = knn_mean_distance(q, f_anchor, args.k)
        sub = obs.loc[q_mask, ["sample_id", "time", "protocol"]].copy()
        sub["cell_type"] = ctype
        sub["d_adult"] = d_adult
        sub["d_fetal"] = d_fetal
        sub["maturity_gap"] = sub["d_fetal"] - sub["d_adult"]
        rows.append(sub)
        log(f"  {ctype:<24} anchors ASC={len(a_anchor):>6} FSC={len(f_anchor):>6} "
            f"query={int(q_mask.sum()):>6}")

    if not rows:
        raise SystemExit("no cell type had usable anchors")

    cell = pd.concat(rows, ignore_index=True)
    cell.to_csv(WORK / f"psc_cell_distances{tag}.csv", index=False)

    # ---- aggregate per sample -------------------------------------------
    meta = pd.read_csv(ROOT / "atlas_sample_meta.csv")[
        ["sample_id", "days", "transplant", "publication"]]
    per = (cell.groupby(["sample_id", "cell_type"], observed=True)
           .agg(n_cells=("d_adult", "size"),
                d_adult=("d_adult", "median"),
                d_fetal=("d_fetal", "median"),
                maturity_gap=("maturity_gap", "median"))
           .reset_index())
    per = per.join(meta.set_index("sample_id"), on="sample_id")
    per.to_csv(RES / f"atlas_maturity{tag}.csv", index=False)
    log(f"wrote atlas_maturity.csv ({len(per)} sample x cell_type rows)")

    # ---- the question: gap vs days --------------------------------------
    tests = []
    for ctype, g in per.groupby("cell_type", observed=True):
        g = g.dropna(subset=["days"])
        if len(g) < 5:
            continue
        # Within-dataset centring removes the dataset-level offset so the
        # slope reflects time, not "which paper". Keep only datasets that
        # contribute >= 2 samples, otherwise every residual is 0 and the
        # correlation is driven by artefacts.
        g = g.copy()
        counts = g.groupby("publication")["maturity_gap"].transform("size")
        g_multi = g[counts >= 2].copy()
        if len(g_multi) >= 5:
            g_multi["gap_resid"] = (g_multi["maturity_gap"]
                                    - g_multi.groupby("publication")["maturity_gap"].transform("mean"))
            rho, p = stats.spearmanr(g_multi["days"], g_multi["gap_resid"])
        else:
            rho, p = np.nan, np.nan
        rho_raw, p_raw = stats.spearmanr(g["days"], g["maturity_gap"])
        tests.append({"cell_type": ctype, "n_samples": len(g),
                      "n_datasets": g["publication"].nunique(),
                      "n_multi_sample": len(g_multi),
                      "spearman_resid": rho, "p_resid": p,
                      "spearman_raw": rho_raw, "p_raw": p_raw})
    tests = pd.DataFrame(tests).sort_values("spearman_resid")
    tests.to_csv(RES / f"atlas_maturity_tests{tag}.csv", index=False)
    log("\n=== maturity_gap (d_fetal - d_adult) vs days ===")
    log(tests.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    # ---- transplant vs in-vitro at comparable age -----------------------
    log("\n=== transplant samples ===")
    tr = per[per["transplant"].eq("Y")]
    if len(tr):
        log(tr[["sample_id", "cell_type", "days", "maturity_gap", "d_adult", "d_fetal"]]
            .to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    log("done -> results/")


if __name__ == "__main__":
    main()
