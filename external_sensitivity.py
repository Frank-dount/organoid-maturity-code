"""Sensitivity of the external readout (R1) to colonic PSC samples.

Why: the external adult pole includes colon, and the Sarvestani colonic PSC
samples score unusually high under R1 (PROJECT_STATE 6.15). This script
recomputes the R1 trajectory statistics after dropping colon-derived PSC
samples from the query set, to show the conclusion does not depend on them.

Variants
  main                          all PSC samples (reproduces external_validation.py)
  exclude Sarvestani            colonic iHNO samples dropped
  exclude Sarvestani + Han      both colon publications dropped

Reuses work/ext_bulk.npz; runs in seconds.

Run:  python external_sensitivity.py
Writes: results/external_sensitivity.txt
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import external_validation as ev

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
RES = ROOT / "results"

VARIANTS = [
    ("main (all PSC samples)", []),
    ("exclude Sarvestani (colon)", ["Sarvestani_NatCommun_2021"]),
    ("exclude Sarvestani + Han (colon)",
     ["Sarvestani_NatCommun_2021", "Han_Nat_2021"]),
]


def main() -> None:
    d = np.load(WORK / "ext_bulk.npz")
    ext_L, atlas_L = d["ext_L"], d["atlas_L"]
    ext_meta = pd.read_csv(WORK / "ext_meta.csv")
    atlas_meta = pd.read_csv(WORK / "atlas_meta.csv")

    ext_adult = ext_meta["adult"].to_numpy()
    sig_a, sig_f = ev.build_signature(ext_L, ext_adult)
    z_ext = ev.moments(ext_L, np.ones(len(ext_L), bool))
    r1 = ev.score_with(atlas_L, sig_a, sig_f, z_ext)
    ev.log(f"R1 recomputed: external signature {len(sig_a)}/{len(sig_f)} genes")

    prev = pd.read_csv(RES / "signature_scores.csv")[["sample_id", "score_all"]]
    m = atlas_meta.copy()
    m["R1"] = r1
    m = m.merge(prev, on="sample_id", how="left")

    parts = ["R1 SENSITIVITY TO COLON-DERIVED PSC SAMPLES", ""]
    for label, drop in VARIANTS:
        keep = ~m["publication"].isin(drop).to_numpy()
        meta = atlas_meta[keep].reset_index(drop=True)
        parts.append(f"\n===== {label} =====")
        parts.extend(ev.report(meta, {"R1 external genes / external z": r1[keep]}))
        mm = m[keep].dropna(subset=["R1", "score_all"])
        r, p = stats.spearmanr(mm["R1"], mm["score_all"])
        parts.append(f"  agreement R1 vs internal score: "
                     f"rho {r:+.3f} (p={p:.3g}, n={len(mm)})")

    text = "\n".join(parts)
    print("\n" + text)
    (RES / "external_sensitivity.txt").write_text(text, encoding="utf-8")
    ev.log("wrote results/external_sensitivity.txt")


if __name__ == "__main__":
    main()
