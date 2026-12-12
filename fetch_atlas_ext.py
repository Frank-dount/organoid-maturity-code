"""Download the external reference atlases chosen for validation.

URLs are resolved from the cached per-collection records in logs/cxg_coll/,
matched by EXACT dataset title. Do not hand-copy URLs out of the raw JSON text:
in the CELLxGENE dataset object, `title` is the last field, so the assets that
follow a title in the file belong to the NEXT dataset. That off-by-one produced
a uterus file under a large-intestine name on 2026-12-01.

Chosen 2026-12-01 (rationale in PROJECT_STATE.md 2.3)

  adult  ts_small_intestine   Tabula Sapiens - Small_Intestine
  adult  ts_large_intestine   Tabula Sapiens - Large_Intestine
  fetal  fc_fetal_gut         Fetal Human Gut (6-11 PCW)
  fetal  spatial_fetal_gut    Spatiotemporal analysis of human intestinal
                              development at single-cell resolution

Both fetal picks avoid Yu et al. Cell 2021, the reference HIOCA itself used.

Usage
  python fetch_atlas_ext.py --resolve        # print what would be downloaded
  python fetch_atlas_ext.py                  # download what is missing/wrong
  python fetch_atlas_ext.py --only fetal
  python fetch_atlas_ext.py --check          # sizes only

Files whose on-disk size disagrees with the record are moved to
atlas_ext/_stale/ rather than deleted.

Writes: atlas_ext/<key>.h5ad, logs/fetch_atlas_ext.log
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "atlas_ext"
STALE = DEST / "_stale"
COLL = ROOT / "logs" / "cxg_coll"
UA = "Mozilla/5.0 (organoid-state/0.4)"

DATASETS = [
    dict(key="ts_small_intestine", pole="adult",
         coll="e5f58829-1a66-40b5-a624-9046778e74f5",
         title="Tabula Sapiens - Small_Intestine"),
    dict(key="ts_large_intestine", pole="adult",
         coll="e5f58829-1a66-40b5-a624-9046778e74f5",
         title="Tabula Sapiens - Large_Intestine"),
    dict(key="fc_fetal_gut", pole="fetal",
         coll="17481d16-ee44-49e5-bcf0-28c0780d8c4a",
         title="Fetal Human Gut (6-11 PCW)", cells=62849),
    dict(key="spatial_fetal_gut", pole="fetal",
         coll="60358420-6055-411d-ba4f-e8ac80682a2e",
         title="Spatiotemporal analysis of human intestinal development at "
               "single-cell resolution: All cells", cells=76592),
]


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    with open(ROOT / "logs" / "fetch_atlas_ext.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def h5ad_asset(ds: dict):
    for a in ds.get("assets", []) or []:
        if str(a.get("filetype", "")).upper() == "H5AD":
            return a
    return None


def resolve(d: dict) -> dict:
    p = COLL / f"{d['coll']}.json"
    if not p.exists():
        sys.exit(f"missing collection cache {p.name}; run cxg_pick_datasets.py")
    rec = json.loads(p.read_text(encoding="utf-8"))
    pool = rec.get("datasets", []) or []
    hit = [ds for ds in pool
           if (ds.get("title") or "").strip() == d["title"]]
    how = "exact title"
    if not hit and d.get("cells") is not None:
        hit = [ds for ds in pool if ds.get("cell_count") == d["cells"]]
        how = f"cell_count={d['cells']}"
    if len(hit) != 1:
        cand = "\n".join(f"    {ds.get('cell_count')} | {ds.get('title')}"
                         for ds in pool
                         if "Spatiotemporal" in (ds.get("title") or ""))
        sys.exit(f"match {len(hit)}x for {d['title']!r} in {p.name}\n{cand}")
    ds = hit[0]
    a = h5ad_asset(ds)
    if not a:
        sys.exit(f"no H5AD asset for {d['title']!r}")
    donors = ds.get("donor_id") or []
    if isinstance(donors, str):
        donors = [donors]
    tissues = [x.get("label", "") for x in (ds.get("tissue") or [])
               if isinstance(x, dict)]
    out = dict(d, url=a["url"], bytes=int(a["filesize"]),
               cells=ds.get("cell_count"), donors=len(donors),
               tissues=", ".join(tissues), how=how,
               title=ds.get("title"))
    return out


def main() -> None:
    args = sys.argv[1:]
    only = "all"
    if "--only" in args:
        only = args[args.index("--only") + 1]
    resolve_only = "--resolve" in args
    check = "--check" in args

    DEST.mkdir(exist_ok=True)
    todo = [resolve(d) for d in DATASETS if only in ("all", d["pole"])]

    total = 0
    for d in todo:
        out = DEST / f"{d['key']}.h5ad"
        have = out.stat().st_size if out.exists() else 0
        ok = have == d["bytes"]
        state = "ok" if ok else ("partial" if have < d["bytes"] else "WRONG")
        log(f"{d['key']:<20} {d['pole']:<5} cells {str(d['cells']):>7} "
            f"don {d['donors']:>3} {human(d['bytes']):>9} {state:<8} "
            f"| {d['tissues'][:44]}")
        if resolve_only:
            print(f"    {d['url']}")
        if not ok:
            total += max(d["bytes"] - have, 0)
    if resolve_only:
        return
    if check:
        log(f"remaining: {human(total)}")
        return

    curl = shutil.which("curl")
    if not curl:
        sys.exit("curl not on PATH")

    for d in todo:
        out = DEST / f"{d['key']}.h5ad"
        side = DEST / f"{d['key']}.url"       # what the partial file belongs to
        want = d["bytes"]
        have = out.stat().st_size if out.exists() else 0
        if have == want:
            continue
        same_source = side.exists() and \
            side.read_text(encoding="utf-8").strip() == d["url"]
        if have and not same_source:
            # Could be a different dataset under the same name (happened
            # 2026-12-01: a uterus file named ts_large_intestine.h5ad).
            # Never resume onto it; keep it aside and start clean.
            STALE.mkdir(exist_ok=True)
            log(f"{d['key']}: {human(have)} on disk is not a partial of this "
                f"URL; moving to atlas_ext/_stale/")
            out.replace(STALE / f"{d['key']}.stale.h5ad")
            have = 0
        side.write_text(d["url"], encoding="utf-8")
        log(f"downloading {d['key']}  {human(want - have)} to go ...")
        cmd = [curl, "-L", "--fail", "--retry", "5", "--retry-delay", "5",
               "-C", "-", "-A", UA, d["url"], "-o", str(out)]
        rc = subprocess.run(cmd).returncode
        got = out.stat().st_size if out.exists() else 0
        if rc != 0:
            log(f"  ! curl exit {rc}; {human(got)} on disk (rerun to resume)")
        elif got != want:
            log(f"  ! size {got} != record {want} for {d['key']}; "
                f"deleting the marker so the next run starts clean")
            side.unlink(missing_ok=True)
        else:
            log(f"  done: {human(got)}")
            side.unlink(missing_ok=True)
    log("finished")


if __name__ == "__main__":
    main()
