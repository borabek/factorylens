"""The Eyecandies check (docs/prereg_eyecandies.md): expectations Y1-Y5, judged as registered.

Reads the result files and saved scores that `factorylens.robustness.run_category`
wrote on Kaggle for the ten Eyecandies classes (clean, ten corruptions at severity 3,
two missing sensors) and judges each expectation on the ten classes.

usage: uv run python scripts/eyecandies.py
Writes results/analysis/eyecandies_{conditions,classes,verdicts}.csv.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from factorylens import conformal, corruptions
from factorylens.guarantees import exceed_probability

CLASSES = (
    "candy_cane",
    "chocolate_cookie",
    "chocolate_praline",
    "confetto",
    "gummy_bear",
    "hazelnut_truffle",
    "licorice_sandwich",
    "lollipop",
    "marshmallow",
    "peppermint_candy",
)
CAMERA = ("gaussian_noise", "defocus_blur", "brightness", "jpeg", "occlusion")
GEOMETRY = ("depth_noise", "holes", "quantise", "tilt", "misregister")
CONDITIONS = [(c, 3) for c in CAMERA + GEOMETRY] + [("rgb_missing", 1), ("xyz_missing", 1)]
ALPHA = 0.1


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    adj = np.empty_like(p, dtype=float)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, (len(p) - i) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def load_aurocs(results: Path) -> pd.DataFrame:
    rows = []
    for path in results.glob("*/*.json"):
        with open(path) as f:
            r = json.load(f)
        c = r["config"]
        rows.append(
            {
                "model": c["model"].removeprefix("robust_"),
                "category": c["category"],
                "corruption": c["corruption"],
                "severity": c["severity"],
                "auroc": r["metrics"]["image_auroc"],
            }
        )
    return pd.DataFrame(rows)


def false_alarms(d: dict, model: str) -> float:
    """False alarm rate on good test parts, threshold from the clean validation parts."""
    rv, gv = d["rgb_val"], d["fpfh_val"]
    zr, zg = (rv - rv.mean()) / rv.std(), (gv - gv.mean()) / gv.std()
    cal = {"late": zr + zg, "reliable_window": (zr + zg) / np.sqrt(2)}[model]
    t = conformal.threshold(cal, ALPHA)
    good = d["labels"] == 0
    return float((d[model][good] > t).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, default=Path("results/eyecandies"))
    parser.add_argument("--scores", type=Path, default=Path("outputs/scores/eyecandies"))
    parser.add_argument("--out", type=Path, default=Path("results/analysis"))
    args = parser.parse_args()
    assert set(dict(CONDITIONS)) <= set(corruptions.CORRUPTIONS)

    a = load_aurocs(args.results)
    missing = sorted(set(CLASSES) - set(a["category"]))
    if missing:
        print(f"WARNING: no results for {missing}; judged on {10 - len(missing)} classes")
    pivot = a.pivot_table(index=["category", "corruption"], columns="model", values="auroc")
    clean = pivot.xs("clean", level="corruption")

    # Y1: early fusion against the healthy sensor alone, per condition (mean over classes)
    rows = []
    for name, _ in CONDITIONS:
        sensor = corruptions.CORRUPTIONS[name].sensor
        healthy = clean["fpfh"] if sensor == "rgb" else clean["rgb"]
        cond = pivot.xs(name, level="corruption")
        diff = cond["early"] - healthy.loc[cond.index]
        rows.append(
            {
                "corruption": name,
                "sensor": sensor,
                "early": cond["early"].mean(),
                "late": cond["late"].mean(),
                "reliable_window": cond["reliable_window"].mean(),
                "healthy": healthy.loc[cond.index].mean(),
                "early_below_healthy": bool(diff.mean() < 0),
                "early_below_classes": int((diff < 0).sum()),
            }
        )
    conds = pd.DataFrame(rows)
    y1_count = int(conds["early_below_healthy"].sum())

    # Y2: reliability (window) against late, pooled over the five camera corruptions
    cam = pivot[pivot.index.get_level_values("corruption").isin(CAMERA)]
    gain = (cam["reliable_window"] - cam["late"]).groupby(level="category").mean()
    rng = np.random.default_rng(0)
    boot = [rng.choice(gain.to_numpy(), len(gain)).mean() for _ in range(10000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    y2_p = stats.wilcoxon(gain).pvalue if (gain != 0).any() else 1.0

    # Y3: clean cost
    y3_gap = float(clean["reliable_window"].mean() - clean["late"].mean())

    # Y4 and Y5 from the saved scores
    class_rows, y5_rows = [], []
    for cat in sorted(set(a["category"])):
        fa = {"late": [], "reliable_window": []}
        for name in CAMERA:
            d = dict(np.load(args.scores / f"{cat}_{name}3_s0.npz"))
            for m in fa:
                fa[m].append(false_alarms(d, m))
        d = dict(np.load(args.scores / f"{cat}_clean0_s0.npz"))
        good = d["labels"] == 0
        class_rows.append(
            {
                "category": cat,
                "n_validation": len(d["rgb_val"]),
                "n_good": int(good.sum()),
                "n_bad": int((~good).sum()),
                "gain_camera": float(gain.get(cat, np.nan)),
                "false_late_camera": float(np.mean(fa["late"])),
                "false_reliable_camera": float(np.mean(fa["reliable_window"])),
                "false_late_clean": false_alarms(d, "late"),
                "false_reliable_clean": false_alarms(d, "reliable_window"),
            }
        )
        for sensor, key, signals in (("rgb", "u_rgb", 1), ("fpfh", "u_fpfh", 2)):
            u = d[key][good]
            n, k = len(d["rgb_val"]), int((u > 0).sum())
            y5_rows.append(
                {
                    "category": cat,
                    "sensor": sensor,
                    "n_validation": n,
                    "m": len(u),
                    "k_beyond": k,
                    "part_rate": k / len(u),
                    "bound": signals / (n + 1),
                    "p": exceed_probability(n, len(u), k, signals),
                }
            )
    classes = pd.DataFrame(class_rows)
    y5 = pd.DataFrame(y5_rows)
    y5["p_holm"] = holm(y5["p"].to_numpy())
    y4_count = int((classes["false_reliable_camera"] < classes["false_late_camera"]).sum())
    y5_count = int((y5["p_holm"] < 0.05).sum())
    n_cls = len(classes)

    verdicts = pd.DataFrame(
        [
            ("Y1", f"early below healthy on {y1_count}/12 conditions", y1_count >= 7),
            (
                "Y2",
                f"camera gain {gain.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], better on "
                f"{int((gain > 0).sum())}/{n_cls}, Wilcoxon p={y2_p:.3f}",
                bool(gain.mean() > 0 and (gain > 0).sum() >= 7),
            ),
            ("Y3", f"clean reliable - late {y3_gap:+.4f}", abs(y3_gap) <= 0.005),
            (
                "Y4",
                f"fewer false alarms under camera faults on {y4_count}/{n_cls} classes "
                f"(late {classes.false_late_camera.mean():.3f}, "
                f"reliable {classes.false_reliable_camera.mean():.3f})",
                y4_count >= 7,
            ),
            ("Y5", f"exchangeability rejected (Holm) in {y5_count}/{len(y5)}", y5_count <= 2),
        ],
        columns=["expectation", "observed", "held"],
    )
    args.out.mkdir(parents=True, exist_ok=True)
    conds.to_csv(args.out / "eyecandies_conditions.csv", index=False, float_format="%.4f")
    classes.merge(
        y5.pivot(index="category", columns="sensor", values=["k_beyond", "p"]).pipe(
            lambda t: t.set_axis([f"{a}_{b}" for a, b in t.columns], axis=1)
        ),
        on="category",
    ).to_csv(args.out / "eyecandies_classes.csv", index=False, float_format="%.4f")
    verdicts.to_csv(args.out / "eyecandies_verdicts.csv", index=False)

    pd.set_option("display.width", 200)
    print(clean.round(3).to_string())
    print(f"clean mean: {clean.mean().round(3).to_dict()}")
    print(conds.round(3).to_string(index=False))
    print(classes.round(3).to_string(index=False))
    print(y5.round(4).to_string(index=False))
    print(verdicts.to_string(index=False))


if __name__ == "__main__":
    main()
