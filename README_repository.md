# Analysis code for "Human intestinal organoids mature early and plateau far below adult tissue"

This repository contains the code that produces every quantitative result, figure and
supplementary table in the manuscript. All analyses run on public single-cell data; no
new experimental data are included.

The study places human pluripotent stem cell (PSC)-derived intestinal organoids on a
maturation timeline using the public HIOCA atlas, with two internal readouts that share
neither a gene set nor an embedding, and one readout built entirely from external adult
and fetal tissue.

## Contents

| File | Role |
|---|---|
| `atlas_maturity.py` | Rebuilds the latent space (3,000 HVGs, 50 PCs, Harmony on sample), defines ASC/FSC anchors, and computes the per-cell distance-to-anchor maturity gap. Writes `work/atlas_emb_publication.h5ad` and `results/atlas_maturity.csv`. |
| `maturity_followup.py` | Anchor-separation control, per-publication day trends, within-publication pooled slope, and the early-versus-late contrast. Writes `results/anchor_separation.csv`, `results/within_dataset_trends.csv`. |
| `signature_maturity.py` | ASC-versus-FSC pseudobulk signature (Welch t-test, BH FDR < 0.05, \|log2FC\| > 1), scored as mean z of adult-up minus fetal-up genes. Exposes `build_signature()`. Writes `results/signature_scores.csv`. |
| `subtype_signature.py` | Repeats the signature analysis within epithelial subtypes to test for a composition confounder. Imports `build_signature` from `signature_maturity.py`. Writes `results/subtype_signature.csv`, `results/subtype_summary.txt`. |
| `external_validation.py` | Builds the signature from four external adult and fetal tissue datasets and scores the organoid samples out of sample (readouts R1–R4, 2 × 2 design). Writes `results/signature_external.csv`, and caches `work/ext_bulk.npz`. |
| `external_sensitivity.py` | Recomputes the external readout after dropping colonic PSC publications. Imports `external_validation.py`. |
| `fetch_heoca.py` | Downloads the HIOCA atlas from CELLxGENE. |
| `fetch_atlas_ext.py` | Downloads the four external tissue datasets from CELLxGENE. |
| `atlas_sample_meta.csv` | Sample metadata for the 98 HIOCA samples (publication, culture day, derivation). Required input, not generated. |

## Environment

Python 3.12, the version used for all analyses. Dependencies are pinned in
`requirements.txt` to the versions reported in the manuscript:

```
pip install -r requirements.txt
```

`scanpy` and `harmonypy` are imported only by `atlas_maturity.py`, which is the only
memory-intensive step (the atlas contains 353,140 cells). Expect several GB of RAM and
tens of minutes of runtime on a laptop; the remaining scripts run on the derived
matrices and are fast.

## Data

All datasets are public and obtainable from CELLxGENE. Accessions are listed in the
manuscript's Data and code availability statement. The scripts expect this layout:

```
atlas/heoca_intestine.h5ad
atlas_ext/ts_small_intestine.h5ad
atlas_ext/ts_large_intestine.h5ad
atlas_ext/fc_fetal_gut.h5ad
atlas_ext/spatial_fetal_gut.h5ad
```

Running `fetch_heoca.py` and `fetch_atlas_ext.py` creates these files. Total download
size is approximately 4 GB.

## Reproduction

Run from the repository root, in this order:

```
python fetch_heoca.py
python fetch_atlas_ext.py
python atlas_maturity.py
python maturity_followup.py
python signature_maturity.py
python subtype_signature.py
python external_validation.py
python external_sensitivity.py
```

Each script creates its own `results/` outputs and prints a short log. All paths are
resolved relative to the script location, so the working directory does not matter.

## Caches for exact reproduction

Two intermediate files are provided so that the external analysis can be reproduced
without re-running the download and pseudobulk steps:

| File | Size | Contents |
|---|---|---|
| `work/atlas_emb_publication.h5ad` | ~81 MB | Harmony-corrected atlas embedding (353,140 cells × 50 dimensions, stored as float32), the input to `maturity_followup.py` |
| `work/ext_bulk.npz` | ~11 MB | Donor-level pseudobulk matrices for the four external datasets |

Place them under `work/` before running. Only `atlas_maturity.py` regenerates the first
one, and only `external_validation.py` regenerates the second.

The embedding is stored as float32 to keep the download small. Rounding changes the
coordinates by at most 1 × 10⁻⁶; on 300 randomly drawn cells the 600-nearest-neighbour
sets are identical to those from the original float64 values, so every downstream
statistic is unchanged.

## Licence

CC BY 4.0.

## Contact

Jixuan Dong, Department of Oncology, Xuyi People's Hospital, Huai'an, Jiangsu 211700,
China. d18816266750@163.com
