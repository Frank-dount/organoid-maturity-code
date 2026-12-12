"""Orthogonal maturity readout: ASC-vs-FSC pseudobulk signature score.

Why: the distance metric (atlas_maturity.py) can in principle be driven by
dataset structure even after Harmony. This script scores every sample with a
gene-expression signature built from the two anchor derivations themselves,
independent of the embedding and of the batch correction.

Steps
 1  pseudobulk epithelial counts per sample (raw counts, CPM, log1p)
 2  ASC vs FSC differential expression (Welch t on logCPM, BH FDR)
 3  score = mean z(adult-up genes) - mean z(fetal-up genes), z from anchors
 4  control: ASC vs FSC score separation (AUC)
 5  agreement with the distance gap; per-dataset trend; early vs late; bins

Signature variants
  all -- all ASC samples vs all FSC samples (matches the distance anchors)
  si  -- ASC samples without obvious colon names (region sensitivity)

Run:  python signature_maturity.py
Writes: results/signature_scores.csv, results/signature_summary.txt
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
H5AD = ROOT / "atlas" / "heoca_intestine.h5ad"
RES = ROOT / "results"
META = ROOT / "atlas_sample_meta.csv"

MIN_LOGFC = 1.0
MAX_GENES = 500
ALPHA = 0.05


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


def pseudobulk() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return (per-sample meta, samples x genes logCPM matrix, gene names)."""
    import anndata as ad

    log("loading atlas ...")
    a = ad.read_h5ad(H5AD)
    obs = a.obs.copy()
    raw = a.raw
    log(f"  {a.n_obs:,} cells x {a.n_vars:,} genes (raw)")

    X = sparse.csr_matrix(raw.X)
    if X.dtype != np.float32:
        X = X.astype(np.float32)
    genes = np.asarray(raw.var_names.astype(str))

    epi = obs["level_1"].astype(str).eq("epithelial").to_numpy()
    sid = obs["sample_id"].astype(str).to_numpy()
    samples = np.array(sorted(pd.unique(sid[epi])))
    log(f"  epithelial samples: {len(samples)}")

    P = np.zeros((len(samples), X.shape[1]), dtype=np.float64)
    n_epi = np.zeros(len(samples), dtype=int)
    for i, s in enumerate(samples):
        idx = np.where(epi & (sid == s))[0]
        P[i] = np.asarray(X[idx].sum(axis=0)).ravel()
        n_epi[i] = len(idx)
    del X

    meta = (pd.read_csv(META).set_index("sample_id").reindex(samples)
            .rename_axis("sample_id").reset_index())
    meta["n_epi_cells"] = n_epi

    lib = P.sum(axis=1)
    Pcpm = P / lib[:, None] * 1e6
    L = np.log1p(Pcpm)
    log(f"  pseudobulk: {P.shape}  median library {np.median(lib):,.0f}")
    return meta, L, genes


def build_signature(L: np.ndarray, asc_mask: np.ndarray, fsc_mask: np.ndarray,
                    min_logfc: float = MIN_LOGFC,
                    max_genes: int = MAX_GENES) -> tuple[np.ndarray, np.ndarray]:
    """Top adult-up and fetal-up genes (|logFC| > min_logfc, BH FDR < 0.05)."""
    mu_a = L[asc_mask].mean(axis=0)
    mu_f = L[fsc_mask].mean(axis=0)
    logfc = mu_a - mu_f
    _, p = stats.ttest_ind(L[asc_mask], L[fsc_mask], axis=0, equal_var=False)
    q = bh_fdr(np.nan_to_num(p, nan=1.0))
    expressed = np.expm1(L)[asc_mask].mean(axis=0) > 1.0

    def top(sign: int) -> np.ndarray:
        cand = np.where((q < ALPHA) & (np.sign(logfc) == sign)
                        & (np.abs(logfc) > min_logfc) & expressed)[0]
        if not len(cand):
            return cand
        return np.sort(cand[np.argsort(-np.abs(logfc[cand]))][:max_genes])

    return top(+1), top(-1)


def score_samples(L: np.ndarray, adult: np.ndarray, fetal: np.ndarray,
                  anchor_rows: np.ndarray) -> np.ndarray:
    if not len(adult) or not len(fetal):
        return np.full(L.shape[0], np.nan)
    mu = L[anchor_rows].mean(axis=0)
    sd = L[anchor_rows].std(axis=0)
    sd[sd == 0] = 1.0
    Z = (L - mu) / sd
    return Z[:, adult].mean(axis=1) - Z[:, fetal].mean(axis=1)


def tests(meta: pd.DataFrame, score: np.ndarray, tag: str) -> list[str]:
    out = []
    a = meta["derive"].eq("ASC").to_numpy()
    f = meta["derive"].eq("FSC").to_numpy()
    p = meta["derive"].eq("PSC").to_numpy()

    u = stats.mannwhitneyu(score[a], score[f], alternative="greater")
    auc = u.statistic / (a.sum() * f.sum())
    out.append(f"[{tag}] anchor control  ASC median {np.median(score[a]):+.3f}"
               f"  FSC median {np.median(score[f]):+.3f}  AUC {auc:.3f}")

    ps = meta[p].copy()
    ps["score"] = score[p]
    ps = ps.dropna(subset=["days", "score"])

    rows = []
    for pub, g in ps.groupby("publication"):
        if g["days"].nunique() < 2:
            continue
        rho, pv = stats.spearmanr(g["days"], g["score"])
        rows.append({"publication": pub, "n": len(g),
                     "days": f"{g['days'].min():.0f}-{g['days'].max():.0f}",
                     "spearman": rho, "p": pv})
    tr = pd.DataFrame(rows).sort_values("days")
    out.append(f"[{tag}] per-publication score ~ days\n"
               + tr.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))

    rows = []
    for pub, g in ps.groupby("publication"):
        e = g[g["days"] <= 14]
        l = g[g["days"] >= 28]
        if len(e) and len(l):
            rows.append({"publication": pub, "early": e["score"].mean(),
                         "late": l["score"].mean(),
                         "delta": l["score"].mean() - e["score"].mean()})
    el = pd.DataFrame(rows).sort_values("delta", ascending=False)
    if len(el):
        out.append(f"[{tag}] early vs late score delta\n"
                   + el.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
        k = int((el["delta"] > 0).sum())
        out.append(f"[{tag}] late > early in {k}/{len(el)} datasets")

    d = ps.copy()
    d["bin"] = pd.cut(d["days"], bins=[-1, 14, 28, 56, 400],
                      labels=["<=14d", "15-28d", "29-56d", ">56d"])
    d["s_c"] = d["score"] - d.groupby("publication")["score"].transform("mean")
    b = d.groupby("bin", observed=False).agg(
        n=("s_c", "size"), centred=("s_c", "mean"),
        sem=("s_c", lambda v: v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan))
    out.append(f"[{tag}] binned score (within-publication centred)\n"
               + b.to_string(float_format=lambda x: f"{x:+.3f}"))
    return out


def main() -> None:
    meta, L, genes = pseudobulk()

    all_asc = meta["derive"].eq("ASC").to_numpy()
    fsc = meta["derive"].eq("FSC").to_numpy()
    colon = meta["sample_id"].astype(str).str.contains("Colon|_Col", case=False).to_numpy()
    si_asc = all_asc & ~colon
    log(f"  ASC samples: all {all_asc.sum()}, SI-only {si_asc.sum()} "
        f"(dropped {int((all_asc & colon).sum())}: "
        f"{list(meta.loc[all_asc & colon, 'sample_id'])})")

    scores_out = meta[["sample_id", "derive", "publication", "days"]].copy()
    lines = []
    for tag, asc_mask in [("all", all_asc), ("si", si_asc)]:
        adult, fetal = build_signature(L, asc_mask, fsc)
        log(f"  [{tag}] adult-up {len(adult)} genes, fetal-up {len(fetal)} genes")
        score = score_samples(L, adult, fetal, asc_mask | fsc)
        scores_out[f"score_{tag}"] = score
        lines.extend(tests(meta, score, tag))

    scores_out.to_csv(RES / "signature_scores.csv", index=False)

    # agreement with the distance gap (main run, publication-corrected)
    gap = pd.read_csv(RES / "atlas_maturity.csv")
    gap = gap[gap["cell_type"] == "epithelial"][["sample_id", "maturity_gap"]]
    m = scores_out.merge(gap, on="sample_id")
    for tag in ("all", "si"):
        r, p = stats.spearmanr(m[f"score_{tag}"], m["maturity_gap"])
        m["g"] = m["maturity_gap"] - m.groupby("publication")["maturity_gap"].transform("mean")
        m["s"] = m[f"score_{tag}"] - m.groupby("publication")[f"score_{tag}"].transform("mean")
        rr, pp = stats.spearmanr(m["s"], m["g"])
        lines.append(f"[{tag}] score vs distance gap: raw spearman {r:+.3f} "
                     f"(p={p:.4f}); within-publication {rr:+.3f} (p={pp:.4f})")

    text = "\n\n".join(lines)
    print("\n" + text)
    (RES / "signature_summary.txt").write_text(text, encoding="utf-8")
    log("wrote results/signature_scores.csv, results/signature_summary.txt")


if __name__ == "__main__":
    main()
