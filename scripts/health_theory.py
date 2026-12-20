"""Check the three statements about the health signal in the report's theory section.

1. On a part exchangeable with the validation parts, a sensor's health lies beyond
   every validation part with probability 1/(n+1) for one signal, at most 2/(n+1)
   for the 3D sensor (two signals).
2. The median over a full window of m such parts lies beyond them with probability
   at most C(m, k)/C(n+m, k), k = m/2 for one signal; at most 2 C(m, k/2)/C(n+m, k/2)
   for two signals.
3. u = (r - 1)/cv - worst, where r is the background level over its clean validation
   mean and cv the validation coefficient of variation: an identity, used here to
   read off the lift each crossmodal map needs before it is noticed.

Uses the saved WideResNet scores (outputs/scores/robustness-reliable, clean runs,
good test parts only) and the CFM scores in results/crossmodal. Nothing is fitted.

    uv run python scripts/health_theory.py
Writes results/analysis/health_theory*.csv.
"""

from __future__ import annotations

import argparse
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from crossmodal_check import MAPS, health

WINDOW = 16


def part_bound(n: int, signals: int) -> float:
    return min(1.0, signals / (n + 1))


def window_bound(n: int, m: int, signals: int) -> float:
    k = m // 2 if signals == 1 else (m // 2 + 1) // 2
    return min(1.0, signals * comb(m, k) / comb(n + m, k))


def exceed_p(n: int, m: int, k: int, signals: int) -> float:
    """P(at least k of m exchangeable parts lie beyond all n validation parts), bounded."""
    if k == 0:
        return 1.0
    j = k if signals == 1 else (k + 1) // 2
    return min(1.0, signals * comb(m, j) / comb(n + m, j))


def window_rate(u: np.ndarray, m: int, orders: int, rng: np.random.Generator) -> float:
    """Share of full windows, over random orders, whose median u is above 0."""
    hits = total = 0
    for _ in range(orders):
        seq = rng.permutation(u)
        for i in range(m - 1, len(seq)):
            hits += np.median(seq[i - m + 1 : i + 1]) > 0
            total += 1
    return hits / total if total else np.nan


def wideresnet(scores: Path, orders: int) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for path in sorted(scores.glob("*_clean0_s0.npz")):
        d = dict(np.load(path))
        cat = path.name.split("_clean0")[0]
        good = d["labels"] == 0
        n = len(d["rgb_val"])
        for sensor, key, signals in (("rgb", "u_rgb", 1), ("3d", "u_fpfh", 2)):
            u = d[key][good]
            rows.append(
                {
                    "category": cat,
                    "sensor": sensor,
                    "n_validation": n,
                    "n_good": int(good.sum()),
                    "part_rate": float((u > 0).mean()),
                    "part_bound": part_bound(n, signals),
                    "exchangeable_p": exceed_p(n, len(u), int((u > 0).sum()), signals),
                    "window_rate": window_rate(u, WINDOW, orders, rng),
                    "window_bound": window_bound(n, WINDOW, signals),
                }
            )
    return pd.DataFrame(rows)


def crossmodal(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores = pd.concat(pd.read_csv(p) for p in sorted(folder.glob("scores_[!s]*.csv")))
    scores = scores[scores["error"].isna()] if "error" in scores else scores
    tested = health(scores)
    clean_rows, scale_rows = [], []
    for cat, g in scores.groupby("category"):
        val = g[(g["split"] == "validation") & (g["condition"] == "clean")]
        t = tested[tested["category"] == cat]
        test = t[(t["condition"] == "clean") & (t["defect"] == "good")]
        n = len(val)
        clean_rows.append(
            {
                "category": cat,
                "n_validation": n,
                "n_good": len(test),
                "part_rate": float((test[["u_d2d", "u_d3d"]].max(axis=1) > 0).mean()),
                "part_bound": part_bound(n, 2),
                "exchangeable_p": exceed_p(
                    n, len(test), int((test[["u_d2d", "u_d3d"]].max(axis=1) > 0).sum()), 2
                ),
            }
        )
        for m in MAPS:
            v = val[f"q25_{m}"]
            cv = v.std(ddof=0) / v.mean()
            worst = ((v - v.mean()) / v.std(ddof=0)).max()
            scale_rows.append(
                {
                    "category": cat,
                    "map": m,
                    "cv": cv,
                    "worst_z": worst,
                    "lift_needed": cv * worst,  # r - 1 at which u reaches 0
                }
            )
    return pd.DataFrame(clean_rows), pd.DataFrame(scale_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scores", type=Path, default=Path("outputs/scores/robustness-reliable"))
    parser.add_argument("--crossmodal", type=Path, default=Path("results/crossmodal"))
    parser.add_argument("--orders", type=int, default=200)
    parser.add_argument("--out", type=Path, default=Path("results/analysis"))
    args = parser.parse_args()

    wrn = wideresnet(args.scores, args.orders)
    cfm_clean, cfm_scale = crossmodal(args.crossmodal)
    wrn.to_csv(args.out / "health_theory_wideresnet.csv", index=False, float_format="%.4f")
    cfm_clean.to_csv(args.out / "health_theory_cfm_clean.csv", index=False, float_format="%.4f")
    cfm_scale.to_csv(args.out / "health_theory_cfm_scale.csv", index=False, float_format="%.4f")

    pd.set_option("display.width", 200)
    print(wrn.round(4).to_string(index=False))
    for s, g in wrn.groupby("sensor"):
        print(
            f"{s}: part rate {g.part_rate.mean():.4f} (bound {g.part_bound.mean():.4f}, "
            f"above bound in {(g.part_rate > g.part_bound).sum()}/10), "
            f"window rate {g.window_rate.mean():.4f} (bound {g.window_bound.mean():.4f}, "
            f"above in {(g.window_rate > g.window_bound).sum()}/10), "
            f"exchangeability rejected (p<0.05) in {list(g.category[g.exchangeable_p < 0.05])}"
        )
    print(cfm_clean.round(4).to_string(index=False))
    print(
        f"CFM clean: part rate {cfm_clean.part_rate.mean():.4f} "
        f"(bound {cfm_clean.part_bound.mean():.4f}, above in "
        f"{(cfm_clean.part_rate > cfm_clean.part_bound).sum()}/10), rejected in "
        f"{list(cfm_clean.category[cfm_clean.exchangeable_p < 0.05])}"
    )
    print(cfm_scale.round(4).to_string(index=False))
    print(cfm_scale.groupby("map")[["cv", "worst_z", "lift_needed"]].median().round(3))


if __name__ == "__main__":
    main()
