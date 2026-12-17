"""The original crossmodal feature mapping (CFM) under FactoryLens-C faults.

Reads the per-part scores of the Kaggle run (results/crossmodal/scores_<category>.csv)
and checks the expectations E1 to E4 of docs/prereg_crossmodal.md, with the rules of
its amendment of 2026-12-16:

- E1: mean clean image AUROC within 0.02 of the published 0.954.
- E2: under most corruptions, mean AUROC below the healthy sensor alone (the FPFH
  detector under RGB faults, the RGB detector under 3D faults, both clean).
- E3: on most corruptions, max(u_d2d, u_d3d) > 0 on most corrupted parts.
- E4: among those parts, the map named after the broken sensor has the larger u on
  at most 60% of parts, on at least one of the two sides.

    uv run python scripts/crossmodal_check.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from factorylens import corruptions

PUBLISHED_CLEAN = 0.954
MAPS = ("d2d", "d3d")


def sensor(condition: str) -> str:
    if condition == "clean":
        return "none"
    return "rgb" if corruptions.CORRUPTIONS[condition].sensor == "rgb" else "3d"


def healthy_reference(folder: Path) -> dict[str, pd.Series]:
    """Clean AUROC per category of the single-sensor detectors in the paper."""
    out = {}
    for which, model in (("rgb", "fpfh"), ("3d", "rgb")):
        rows = []
        for f in (folder / model).glob("*.json"):
            j = json.loads(f.read_text())
            if j["config"]["corruption"] == "clean" or j["config"]["corruption"] is None:
                rows.append((j["config"]["category"], j["metrics"]["image_auroc"]))
        out[which] = (
            pd.DataFrame(rows, columns=["category", "auroc"]).groupby("category")["auroc"].mean()
        )
    return out


def health(scores: pd.DataFrame) -> pd.DataFrame:
    """u per part and map: SDs beyond the worst clean validation part of its category."""
    out = []
    for _cat, g in scores.groupby("category"):
        val = g[(g["split"] == "validation") & (g["condition"] == "clean")]
        g = g[g["split"] == "test"].copy()
        for m in MAPS:
            v = val[f"q25_{m}"]
            mean, std = v.mean(), v.std(ddof=0) + 1e-12
            worst = ((v - mean) / std).max()
            g[f"u_{m}"] = (g[f"q25_{m}"] - mean) / std - worst
        out.append(g)
    return pd.concat(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scores", type=Path, default=Path("results/crossmodal"))
    ap.add_argument("--robustness", type=Path, default=Path("results/robustness"))
    ap.add_argument("--out", type=Path, default=Path("results/analysis/crossmodal_check.csv"))
    args = ap.parse_args()

    scores = pd.concat(
        pd.read_csv(f, dtype={"stem": str}) for f in sorted(args.scores.glob("scores_*.csv"))
    )
    cats = sorted(scores["category"].unique())
    test = health(scores)
    test["sensor"] = test["condition"].map(sensor)

    rows = []
    for (cat, cond), g in test.groupby(["category", "condition"]):
        ran = g["score"].notna().all()
        rows.append(
            {
                "category": cat,
                "condition": cond,
                "sensor": sensor(cond),
                "ran": bool(ran),
                "auroc": roc_auc_score(g["defect"] != "good", g["score"]) if ran else np.nan,
                "noticed": float((g[["u_d2d", "u_d3d"]].max(axis=1) > 0).mean()) if ran else np.nan,
            }
        )
    per = pd.DataFrame(rows)
    per.round(4).to_csv(args.out.with_name("crossmodal_per_condition.csv"), index=False)

    out: dict[str, float] = {"categories": len(cats)}
    clean = per[per["condition"] == "clean"].set_index("category")["auroc"]
    out["clean auroc"] = clean.mean()
    out["E1 holds"] = float(abs(clean.mean() - PUBLISHED_CLEAN) <= 0.02)
    out["clean false flags"] = per[per["condition"] == "clean"]["noticed"].mean()

    ref = healthy_reference(args.robustness)
    faults = per[(per["condition"] != "clean") & per["ran"]]
    below = total = 0
    for cond, g in faults.groupby("condition"):
        m = g.set_index("category")["auroc"]
        h = ref[sensor(cond)].reindex(m.index)
        out[f"auroc {cond}"] = m.mean()
        out[f"healthy {cond}"] = h.mean()
        total += 1
        below += int(m.mean() < h.mean())
    out["not run"] = ",".join(sorted(per.loc[~per["ran"], "condition"].unique())) or "none"
    out["E2 below healthy"] = below
    out["E2 corruptions"] = total
    out["E2 holds"] = float(below > total / 2)

    noticed_most = 0
    for cond, _g in faults.groupby("condition"):
        share = test[(test["condition"] == cond) & test["score"].notna()]
        share = float((share[["u_d2d", "u_d3d"]].max(axis=1) > 0).mean())
        out[f"noticed {cond}"] = share
        noticed_most += int(share > 0.5)
    out["E3 corruptions noticed on most parts"] = noticed_most
    out["E3 holds"] = float(noticed_most > total / 2)

    picks = {}
    for which, named, other in (("rgb", "u_d2d", "u_d3d"), ("3d", "u_d3d", "u_d2d")):
        g = test[(test["sensor"] == which) & test["score"].notna()]
        g = g[g[["u_d2d", "u_d3d"]].max(axis=1) > 0]
        picks[which] = float((g[named] > g[other]).mean()) if len(g) else np.nan
        out[f"E4 named map lifts more, {which} faults"] = picks[which]
        out[f"E4 noticed parts, {which} faults"] = len(g)
    out["E4 holds"] = float(any(p <= 0.6 for p in picks.values() if not np.isnan(p)))

    table = pd.Series(out, name="value")
    table.index.name = "quantity"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out)
    print(table.to_string())


if __name__ == "__main__":
    main()
