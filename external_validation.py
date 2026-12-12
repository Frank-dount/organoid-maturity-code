"""External validation: build the maturity signature from adult/fetal TISSUE
atlases, then score the HIOCA PSC organoid samples with it.

Why: the internal readout (signature_maturity.py) derives its gene set from
HIOCA's own ASC/FSC organoid anchors, so "the signature separates ASC from FSC"
is circular. Here the gene set comes from outside HIOCA:

  adult pole : Tabula Sapiens small + large intestine (10x only, 5+5 donors)
  fetal pole : Fetal Human Gut 6-11 PCW (9 donors)
               Spatiotemporal intestinal development, all cells (17 donors)

Neither pole re-uses Yu et al. Cell 2021, the fetal reference the atlas used.

Readouts, a 2x2 of (which data define the genes) x (which data define the z)
  R1  external genes, external z      fully out-of-sample
  R2  external genes, HIOCA z
  R3  HIOCA genes,    external z
  R4  HIOCA genes,    HIOCA z          reproduces the published readout

Controls
  * external genes on external poles: fitted here, sanity only
  * external genes on HIOCA ASC/FSC organoids: out-of-sample; want clearly
    >0.5 and clearly <1.0 (a 1.0 would mean it memorised them)
  * reciprocal: external fetal/adult scored by the organoid-derived gene set

Gene alignment is by SYMBOL (CELLxGENE h5ad keeps the symbol in
var['feature_name']). All matrices end on ONE axis: the external gene set
restricted to genes the atlas also carries.

Run:  python external_validation.py
Writes: results/signature_external.csv, results/external_validation.txt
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

ROOT = Path(__file__).resolve().parent
ATLAS = ROOT / "atlas" / "heoca_intestine.h5ad"
EXT = ROOT / "atlas_ext"
RES = ROOT / "results"
META = ROOT / "atlas_sample_meta.csv"

MIN_LOGFC = 1.0
MAX_GENES = 500
ALPHA = 0.05

EPI_TYPES = {
    "epithelial cell", "endo-epithelial cell", "ciliated epithelial cell",
    "stem cell", "enterocyte", "goblet cell", "enteroendocrine cell",
    "intestinal tuft cell", "paneth cell", "colon epithelial cell",
    "basal cell", "M cell of gut", "transit amplifying cell",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty_like(p)
    q[order] = np.clip(ranked, 0, 1)
    return q


def symbols_of(a) -> np.ndarray:
    """Symbols if stored, else var_names as-is."""
    for col in ("feature_name", "gene_symbols", "symbol", "gene_symbol"):
        if col in a.var.columns:
            s = a.var[col].astype(str).to_numpy()
            if (s != "nan").mean() > 0.9:
                return s
    return np.asarray(a.var_names.astype(str))


def unique_index(genes: np.ndarray) -> dict[str, int]:
    seen: dict[str, int] = {}
    for i, g in enumerate(genes):
        seen.setdefault(g, i)
    return seen


def to_csr(x) -> sparse.csr_matrix:
    X = sparse.csr_matrix(x) if sparse.issparse(x) else sparse.csr_matrix(np.asarray(x))
    return X.astype(np.float32) if X.dtype != np.float32 else X


def pseudobulk(X: sparse.csr_matrix, groups: np.ndarray,
               names: np.ndarray) -> np.ndarray:
    P = np.zeros((len(names), X.shape[1]), dtype=np.float64)
    for i, g in enumerate(names):
        P[i] = np.asarray(X[groups == g].sum(axis=0)).ravel()
    return P


def logcpm(P: np.ndarray) -> np.ndarray:
    lib = P.sum(axis=1)
    lib[lib == 0] = 1.0
    return np.log1p(P / lib[:, None] * 1e6)


# ------------------------------------------------------------------ external
def load_external(axis: np.ndarray | None = None):
    """Pseudobulk the four external files; return (meta, logCPM, genes).

    Read once: the per-file pseudobulk matrices are tiny (<=17 x ~25k), so the
    joint gene axis is formed afterwards by column selection, not by re-reading
    the h5ad files.
    """
    import anndata as ad

    specs = [("ts_small_intestine", "adult"), ("ts_large_intestine", "adult"),
             ("fc_fetal_gut", "fetal"), ("spatial_fetal_gut", "fetal")]
    blocks, metas, gene_sets = [], [], []

    for key, pole in specs:
        p = EXT / f"{key}.h5ad"
        if not p.exists():
            sys.exit(f"missing {p}; run fetch_atlas_ext.py")
        log(f"loading {key} ...")
        a = ad.read_h5ad(p)
        obs = a.obs
        src = a.raw if a.raw is not None else a
        genes = symbols_of(src)
        X = to_csr(src.X)
        log(f"  {a.n_obs:,} cells x {a.n_vars:,} genes")

        epi = pd.Series(False, index=obs.index)
        if "cell_type" in obs:
            epi |= obs["cell_type"].astype(str).isin(EPI_TYPES)
        for col, val in (("cell_type_group", "epithelium"),
                         ("Cluster", "Epithelium")):
            if col in obs:
                epi |= obs[col].astype(str).str.lower().eq(val.lower())
        if "broad_cell_class" in obs:
            epi |= obs["broad_cell_class"].astype(str).str.contains(
                "epithelial", case=False, na=False)
        keep = epi.to_numpy()
        log(f"  epithelial: {int(keep.sum()):,}")

        if key.startswith("ts_") and "assay" in obs:
            tenx = obs["assay"].astype(str).str.startswith("10x").to_numpy()
            dropped = int((keep & ~tenx).sum())
            keep &= tenx
            log(f"  10x filter drops {dropped:,} epithelial cells")
        if keep.sum() < 500:
            sys.exit(f"{key}: only {int(keep.sum())} epithelial cells")

        donor = obs["donor_id"].astype(str).to_numpy() if "donor_id" in obs \
            else np.asarray(obs.index.astype(str))
        groups = np.array([f"{key}:{d}" for d in donor])
        names = np.unique(groups[keep])
        sub = X[keep]
        del X
        P = pseudobulk(sub, groups[keep], names)
        del sub
        blocks.append(logcpm(P))
        metas.append(pd.DataFrame({
            "unit": names, "key": key, "pole": pole,
            "donor": [n.split(":", 1)[1] for n in names],
            "n_cells": [int((groups[keep] == n).sum()) for n in names]}))
        gene_sets.append(genes)
        log(f"  pseudobulk {blocks[-1].shape} from {len(names)} units, "
            f"median cells/unit {np.median(metas[-1]['n_cells']):,.0f}")

    # joint gene axis, one pass, no re-read
    common = set(gene_sets[0])
    for g in gene_sets[1:]:
        common &= set(g)
    common = np.array(sorted(common))
    log(f"common genes across the four external files: {len(common)}")
    if len(common) < 5000:
        sys.exit("too few common genes; check symbol alignment")

    aligned = []
    for L, g in zip(blocks, gene_sets):
        pos = unique_index(g)
        cols = np.array([pos[x] for x in common])
        aligned.append(L[:, cols])

    meta = pd.concat(metas, ignore_index=True)
    meta["adult"] = meta["pole"].eq("adult").to_numpy()
    return meta, np.vstack(aligned), common


# --------------------------------------------------------------------- atlas
def load_atlas(axis: np.ndarray):
    """Pseudobulk HIOCA epithelial cells onto `axis`; return axis present."""
    import anndata as ad

    log("loading HIOCA atlas ...")
    a = ad.read_h5ad(ATLAS)
    obs = a.obs.copy()
    genes = symbols_of(a.raw if a.raw is not None else a)
    pos = unique_index(genes)
    cols = np.array([pos.get(g, -1) for g in axis])
    ok = cols >= 0
    log(f"  {a.n_obs:,} cells; carries {int(ok.sum())}/{len(axis)} axis genes")
    if ok.sum() < 5000:
        sys.exit("atlas covers too few genes; check symbol alignment")

    epi = obs["level_1"].astype(str).eq("epithelial").to_numpy()
    sid = obs["sample_id"].astype(str).to_numpy()
    samples = np.array(sorted(pd.unique(sid[epi])))
    Xe = to_csr(a.raw.X[epi])[:, cols[ok]]
    P = pseudobulk(Xe, sid[epi], samples)
    del Xe

    meta = (pd.read_csv(META).set_index("sample_id").reindex(samples)
            .rename_axis("sample_id").reset_index())
    meta = meta[[c for c in ("sample_id", "derive", "publication", "days")
                 if c in meta.columns]]
    return meta, logcpm(P), axis[ok], samples


# ---------------------------------------------------------------- signature
def build_signature(L: np.ndarray, adult: np.ndarray):
    if adult.sum() < 3 or (~adult).sum() < 3:
        sys.exit(f"need >=3 units per pole, have {adult.sum()}/{(~adult).sum()}")
    mu_a, mu_f = L[adult].mean(0), L[~adult].mean(0)
    logfc = mu_a - mu_f
    _, p = stats.ttest_ind(L[adult], L[~adult], axis=0, equal_var=False)
    q = bh_fdr(np.nan_to_num(p, nan=1.0))
    expressed = np.expm1(L).mean(0) > 1.0

    def top(sign: int) -> np.ndarray:
        cand = np.where((q < ALPHA) & (np.sign(logfc) == sign)
                        & (np.abs(logfc) > MIN_LOGFC) & expressed)[0]
        return cand[np.argsort(-np.abs(logfc[cand]))][:MAX_GENES]

    return top(+1), top(-1)


def moments(L: np.ndarray, rows: np.ndarray):
    mu = L[rows].mean(0)
    sd = L[rows].std(0)
    sd[sd == 0] = 1.0
    return mu, sd


def score_with(L: np.ndarray, adult: np.ndarray, fetal: np.ndarray,
               z) -> np.ndarray:
    if not len(adult) or not len(fetal):
        return np.full(L.shape[0], np.nan)
    Z = (L - z[0]) / z[1]
    return Z[:, adult].mean(1) - Z[:, fetal].mean(1)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if not len(pos) or not len(neg):
        return float("nan")
    u = stats.mannwhitneyu(pos, neg, alternative="greater")
    return u.statistic / (len(pos) * len(neg))


def report(meta: pd.DataFrame, scores: dict[str, np.ndarray]) -> list[str]:
    out = []
    for name, v in scores.items():
        m = meta.copy()
        m["_s"] = v
        a = m["derive"].eq("ASC").to_numpy()
        f = m["derive"].eq("FSC").to_numpy()
        out.append(f"\n{name}\n  ASC median {np.median(v[a]):+.3f}  "
                   f"FSC median {np.median(v[f]):+.3f}  AUC {auc(v[a], v[f]):.3f}")

        p = m[m["derive"].eq("PSC")].dropna(subset=["days"])
        rows = []
        for pub, g in p.groupby("publication"):
            if g["days"].nunique() < 2:
                continue
            rho, pv = stats.spearmanr(g["days"], g["_s"])
            rows.append({"publication": pub, "n": len(g), "rho": rho, "p": pv})
        tr = pd.DataFrame(rows)
        if len(tr):
            k = int((tr["rho"] > 0).sum())
            out.append(f"  per-publication rho~days: positive in {k}/{len(tr)}\n"
                       + tr.to_string(index=False,
                                      float_format=lambda x: f"{x:+.3f}"))

        rows = []
        for pub, g in p.groupby("publication"):
            e, l = g[g["days"] <= 14]["_s"], g[g["days"] >= 28]["_s"]
            if len(e) and len(l):
                rows.append({"publication": pub, "early": e.mean(),
                             "late": l.mean(), "delta": l.mean() - e.mean()})
        el = pd.DataFrame(rows)
        if len(el):
            out.append(f"  late>early in {int((el['delta'] > 0).sum())}/{len(el)}\n"
                       + el.to_string(index=False,
                                      float_format=lambda x: f"{x:+.3f}"))

        b = p.copy()
        b["bin"] = pd.cut(b["days"], [-1, 14, 28, 56, 400],
                          labels=["<=14d", "15-28d", "29-56d", ">56d"])
        b["c"] = b["_s"] - b.groupby("publication")["_s"].transform("mean")
        gb = b.groupby("bin", observed=False).agg(
            n=("c", "size"), centred=("c", "mean"),
            sem=("c", lambda v: v.std(ddof=1) / np.sqrt(len(v))
                 if len(v) > 1 else np.nan))
        out.append("  binned centred score\n"
                   + gb.to_string(float_format=lambda x: f"{x:+.3f}"))
    return out


def main() -> None:
    # Pseudobulking 5.4 GB of atlas + 4.7 GB of external data takes ~7 min.
    # Cache the two small matrices so later fixes cost seconds, not a re-read.
    cache = ROOT / "work" / "ext_bulk.npz"
    work = ROOT / "work"

    if cache.exists() and "--force" not in sys.argv:
        d = np.load(cache)
        ext_L, atlas_L, genes = d["ext_L"], d["atlas_L"], d["genes"]
        ext_meta = pd.read_csv(work / "ext_meta.csv")
        atlas_meta = pd.read_csv(work / "atlas_meta.csv")
        log(f"cache hit {cache.name}: ext {ext_L.shape}, atlas {atlas_L.shape}")
    else:
        ext_meta, ext_L, ext_genes = load_external()
        atlas_meta, atlas_L, genes, _ = load_atlas(ext_genes)
        pos = unique_index(ext_genes)
        ext_L = ext_L[:, np.array([pos[g] for g in genes])]
        work.mkdir(exist_ok=True)
        np.savez_compressed(cache, ext_L=ext_L, atlas_L=atlas_L, genes=genes)
        ext_meta.to_csv(work / "ext_meta.csv", index=False)
        atlas_meta.to_csv(work / "atlas_meta.csv", index=False)
        log(f"cached pseudobulk -> {cache.name}")

    log(f"shared gene axis: {len(genes)}; atlas matrix {atlas_L.shape}")

    ext_adult = ext_meta["adult"].to_numpy()
    asc = atlas_meta["derive"].eq("ASC").to_numpy()
    fsc = atlas_meta["derive"].eq("FSC").to_numpy()

    sig_e_a, sig_e_f = build_signature(ext_L, ext_adult)
    # the stacked anchor matrix has n_asc + n_fsc rows, so it needs its own
    # pole vector -- passing `asc` (length 98) was the 2026-12-02 crash
    n_asc = int(asc.sum())
    anchor_L = np.vstack([atlas_L[asc], atlas_L[fsc]])
    anchor_pole = np.zeros(anchor_L.shape[0], dtype=bool)
    anchor_pole[:n_asc] = True
    sig_h_a, sig_h_f = build_signature(anchor_L, anchor_pole)
    log(f"external signature {len(sig_e_a)}/{len(sig_e_f)} genes; "
        f"HIOCA signature {len(sig_h_a)}/{len(sig_h_f)}")

    z_ext = moments(ext_L, np.ones(len(ext_L), bool))
    z_hio = moments(atlas_L, asc | fsc)

    r1 = score_with(atlas_L, sig_e_a, sig_e_f, z_ext)
    r2 = score_with(atlas_L, sig_e_a, sig_e_f, z_hio)
    r3 = score_with(atlas_L, sig_h_a, sig_h_f, z_ext)
    r4 = score_with(atlas_L, sig_h_a, sig_h_f, z_hio)
    e_ext = score_with(ext_L, sig_e_a, sig_e_f, z_ext)
    e_hio = score_with(ext_L, sig_h_a, sig_h_f, z_hio)

    lines = ["EXTERNAL VALIDATION OF THE PSC MATURITY SIGNATURE", "",
             f"external units {len(ext_meta)} "
             f"({int(ext_adult.sum())} adult / {int((~ext_adult).sum())} fetal); "
             f"shared genes {len(genes)}", "",
             f"CONTROL external genes on external poles: "
             f"AUC {auc(e_ext[ext_adult], e_ext[~ext_adult]):.3f} (fitted here)",
             f"CONTROL external genes on HIOCA ASC/FSC: "
             f"AUC {auc(r1[asc], r1[fsc]):.3f} (out-of-sample; want >0.5, <<1.0)",
             f"RECIPROCAL HIOCA genes on external adult/fetal: "
             f"AUC {auc(e_hio[ext_adult], e_hio[~ext_adult]):.3f}"]

    lines += report(atlas_meta, {
        "R1 external genes / external z": r1,
        "R2 external genes / HIOCA z": r2,
        "R3 HIOCA genes / external z": r3,
        "R4 HIOCA genes / HIOCA z": r4})

    out = atlas_meta.copy()
    out[["R1", "R2", "R3", "R4"]] = np.vstack([r1, r2, r3, r4]).T
    out.to_csv(RES / "signature_external.csv", index=False)

    prev = pd.read_csv(RES / "signature_scores.csv")
    m = out.merge(prev[["sample_id", "score_all"]], on="sample_id", how="left")
    for col in ("R1", "R2", "R3", "R4"):
        mm = m.dropna(subset=[col, "score_all"])
        r, p = stats.spearmanr(mm[col], mm["score_all"])
        lines.append(f"agreement {col} vs published internal score: "
                     f"rho {r:+.3f} (p={p:.3g}, n={len(mm)})")

    text = "\n".join(lines)
    print("\n" + text)
    (RES / "external_validation.txt").write_text(text, encoding="utf-8")
    log("wrote results/signature_external.csv, results/external_validation.txt")


if __name__ == "__main__":
    main()
