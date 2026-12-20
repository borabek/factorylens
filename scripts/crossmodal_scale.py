"""Does CFM say which sensor broke once its two maps are put on the same scale?

Checks S1 to S3 of docs/prereg_crossmodal_scale.md on the scores of the original CFM
code at severities 1, 2, 4 and 5 (results/crossmodal/scores_sev_<category>.csv). With
--severity3 it applies the same rules to the severity-3 scores that motivated the
check (exploratory).

    uv run python scripts/crossmodal_scale.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from crossmodal_check import MAPS, health, sensor

SIDES = (("rgb", "d2d", "d3d"), ("3d", "d3d", "d2d"))


def with_ratio(scores: pd.DataFrame, tested: pd.DataFrame) -> pd.DataFrame:
    """Add r_<map>: a part's 25% quantile over the clean validation mean of its category."""
    out = []
    for cat, g in tested.groupby("category"):
        val = scores[
            (scores["category"] == cat)
            & (scores["split"] == "validation")
            & (scores["condition"] == "clean")
        ]
        g = g.copy()
        for m in MAPS:
            g[f"r_{m}"] = g[f"q25_{m}"] / val[f"q25_{m}"].mean()
        out.append(g)
    return pd.concat(out)


def shares(parts: pd.DataFrame, prefix: str) -> dict[str, float]:
    """Share of noticed parts where the larger map names the broken sensor, per side."""
    res = {}
    for side, named, other in SIDES:
        g = parts[parts["sensor"] == side]
        res[side] = float((g[f"{prefix}_{named}"] > g[f"{prefix}_{other}"]).mean())
        res[f"n {side}"] = len(g)
    res["balanced"] = (res["rgb"] + res["3d"]) / 2
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scores", type=Path, default=Path("results/crossmodal"))
    ap.add_argument("--severity3", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("results/analysis"))
    args = ap.parse_args()

    pattern = "scores_[!s]*.csv" if args.severity3 else "scores_sev_*.csv"
    scores = pd.concat(
        pd.read_csv(f, dtype={"stem": str}) for f in sorted(args.scores.glob(pattern))
    )
    scores = scores[scores["score"].notna()]
    tested = with_ratio(scores, health(scores))
    tested["sensor"] = tested["condition"].map(sensor)
    tested = tested[tested["sensor"] != "none"]
    noticed = tested[tested[["u_d2d", "u_d3d"]].max(axis=1) > 0]

    sd, ratio = shares(noticed, "u"), shares(noticed, "r")
    per_cat = pd.DataFrame(
        {
            cat: {"sd": shares(g, "u")["balanced"], "ratio": shares(g, "r")["balanced"]}
            for cat, g in noticed.groupby("category")
        }
    ).T
    by_sev = pd.DataFrame(
        {
            sev: {
                **{f"sd {k}": v for k, v in shares(g, "u").items()},
                **{f"ratio {k}": v for k, v in shares(g, "r").items()},
            }
            for sev, g in noticed.groupby("severity" if "severity" in noticed else "category")
        }
    ).T

    out = pd.Series(dtype=object)
    out["categories"] = tested["category"].nunique()
    for k, v in sd.items():
        out[f"SD rule {k}"] = v
    for k, v in ratio.items():
        out[f"ratio rule {k}"] = v
    out["S1 holds"] = float(min(sd["rgb"], sd["3d"]) <= 0.60)
    out["S2 holds"] = float(min(ratio["rgb"], ratio["3d"]) > 0.50 and ratio["balanced"] >= 0.65)
    out["S3 categories ratio > SD"] = int((per_cat["ratio"] > per_cat["sd"]).sum())
    out["S3 holds"] = float(out["S3 categories ratio > SD"] >= 7)

    tag = "_sev3" if args.severity3 else ""
    args.out.mkdir(parents=True, exist_ok=True)
    out.rename("value").to_csv(args.out / f"crossmodal_scale{tag}.csv", index_label="quantity")
    per_cat.to_csv(args.out / f"crossmodal_scale_categories{tag}.csv", index_label="category")
    if not args.severity3:
        by_sev.to_csv(args.out / "crossmodal_scale_severities.csv", index_label="severity")
    pd.set_option("display.width", 200)
    print(out.to_string())
    print(per_cat.round(3).to_string())
    if not args.severity3:
        print(by_sev.round(3).to_string())


if __name__ == "__main__":
    main()
