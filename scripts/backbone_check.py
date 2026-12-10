"""Do the robustness conclusions depend on the ImageNet WideResNet backbone?

Runs the same comparisons on two result folders, one per RGB backbone, over the
conditions both have: clean data, every corruption at the severities that were run
with the DINO backbone, and both missing sensors. The 3D detector (FPFH) does not
depend on the RGB backbone, so the healthy sensor under an RGB fault is the same in
both columns.

    uv run python scripts/backbone_check.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

from factorylens import corruptions

MODELS = ("rgb", "early", "late", "reliable", "reliable_window")


def load(folder: Path, models: tuple[str, ...]) -> pd.DataFrame:
    rows = []
    for model in models:
        for f in (folder / model).glob("*.json"):
            j = json.loads(f.read_text())
            c = j["config"]
            rows.append(
                {
                    "model": model,
                    "category": c["category"],
                    "corruption": c["corruption"],
                    "severity": c["severity"],
                    "auroc": j["metrics"]["image_auroc"],
                }
            )
    return pd.DataFrame(rows)


def sensor(corruption: str) -> str:
    if corruption == "clean":
        return "none"
    return "rgb" if corruptions.CORRUPTIONS[corruption].sensor == "rgb" else "3d"


def per_category(df: pd.DataFrame, model: str, which: str) -> pd.Series:
    d = df[(df["model"] == model) & (df["sensor"] == which)]
    # mean over severities per corruption, then over the sensor's corruptions
    return d.groupby(["category", "corruption"])["auroc"].mean().groupby("category").mean()


def compare(df: pd.DataFrame, a: str, b: str, which: str) -> dict[str, float]:
    x, y = per_category(df, a, which), per_category(df, b, which)
    d = (x - y).dropna()
    p = float(wilcoxon(d).pvalue) if len(d) and (d != 0).any() else float("nan")
    return {"diff": float(d.mean()), "p": p, "wins": int((d > 0).sum()), "n": len(d)}


def analyse(df: pd.DataFrame, fpfh: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    for which in ("none", "rgb", "3d"):
        for model in MODELS:
            out[f"{model} {which}"] = float(per_category(df, model, which).mean())
    for model in ("reliable_window", "reliable"):
        for which in ("rgb", "3d"):
            r = compare(df, model, "late", which)
            out |= {f"{model}-late {which} {k}": v for k, v in r.items()}
        out[f"{model}-late clean diff"] = compare(df, model, "late", "none")["diff"]
    # early fusion against the healthy sensor alone, per corruption
    healthy = {
        "rgb": fpfh[fpfh["sensor"] == "none"].groupby("category")["auroc"].mean(),
        "3d": df[(df["model"] == "rgb") & (df["sensor"] == "none")]
        .groupby("category")["auroc"]
        .mean(),
    }
    below = total = 0
    early = df[(df["model"] == "early") & (df["sensor"] != "none")]
    for (_corruption, which), g in early.groupby(["corruption", "sensor"]):
        mean = g.groupby("category")["auroc"].mean()
        total += 1
        below += int(mean.mean() < healthy[which].reindex(mean.index).mean())
    out["early below healthy"] = below
    out["corruptions"] = total
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--wrn", type=Path, default=Path("results/robustness"))
    ap.add_argument("--dino", type=Path, default=Path("results/robustness-dino"))
    ap.add_argument("--out", type=Path, default=Path("results/analysis/backbone_check.csv"))
    args = ap.parse_args()

    dino = load(args.dino, MODELS)
    keep = set(zip(dino["corruption"], dino["severity"], strict=True))
    wrn = load(args.wrn, MODELS)
    wrn = wrn[[k in keep for k in zip(wrn["corruption"], wrn["severity"], strict=True)]]
    fpfh = load(args.wrn, ("fpfh",))
    for df in (dino, wrn, fpfh):
        df["sensor"] = df["corruption"].map(sensor)
    cats = sorted(set(dino["category"]))
    wrn, fpfh = wrn[wrn["category"].isin(cats)], fpfh[fpfh["category"].isin(cats)]

    table = pd.DataFrame({"wide_resnet50_2": analyse(wrn, fpfh), "dino_vits8": analyse(dino, fpfh)})
    table.index.name = "quantity"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(args.out)
    print(f"{len(cats)} categories, {len(keep)} conditions")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
