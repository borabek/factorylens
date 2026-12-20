"""Where the validation and healthy test parts stop being exchangeable, and what it costs.

For each category and sensor, compares the health signal of the validation parts
(results/analysis/health_validation.csv) with that of the good test parts (saved
WideResNet clean runs), next to the same comparison for the image scores
(results/analysis/conformal_checks.csv). Then checks Proposition 4 of the report:
with healthy parts drawn from Q instead of the validation distribution P, a part lies
beyond the validation range with probability at most 1/(n+1) + D+, where D+ is the
one-sided Kolmogorov distance sup_x (F_P(x) - F_Q(x)), so only a shift upwards costs.
The empirical D+ is computed between the two samples; with about 25 parts on each side
it is itself noisy, so this is a consistency check, not a sharp prediction.

Exploratory: nothing here was stated in advance, and nothing is fitted.

    uv run python scripts/exchangeability_shift.py
Writes results/analysis/exchangeability_shift.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SENSORS = (("rgb", "u_rgb", "rgb", 1), ("xyz", "u_fpfh", "fpfh", 2))


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    out, running = np.empty(len(p)), 0.0
    for i, j in enumerate(order):
        running = max(running, (len(p) - i) * p[j])
        out[j] = min(1.0, running)
    return out


def d_plus(p_sample: np.ndarray, q_sample: np.ndarray) -> float:
    """One-sided Kolmogorov distance sup_x (F_P(x) - F_Q(x)) between two samples."""
    p_sorted, q_sorted = np.sort(p_sample), np.sort(q_sample)
    xs = np.concatenate([p_sorted, q_sorted])
    fp = np.searchsorted(p_sorted, xs, side="right") / len(p_sorted)
    fq = np.searchsorted(q_sorted, xs, side="right") / len(q_sorted)
    return float(max(0.0, (fp - fq).max()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scores", type=Path, default=Path("outputs/scores/robustness-reliable"))
    parser.add_argument("--analysis", type=Path, default=Path("results/analysis"))
    args = parser.parse_args()

    health = pd.read_csv(args.analysis / "health_validation.csv")
    checks = pd.read_csv(args.analysis / "conformal_checks.csv")
    checks = checks[checks["check"] == "exchangeability"].set_index(["category", "sensor"])

    rows = []
    for category in sorted(health["category"].unique()):
        d = dict(np.load(args.scores / f"{category}_clean0_s0.npz"))
        good = d["labels"] == 0
        for sensor, key, name, signals in SENSORS:
            val = health[(health["category"] == category) & (health["sensor"] == sensor)]
            v, t = val["u"].to_numpy(), d[key][good]
            u_stat, p = stats.mannwhitneyu(t, v, alternative="two-sided")
            base = signals / (len(v) + 1)
            rows.append(
                {
                    "category": category,
                    "sensor": name,
                    "n_validation": len(v),
                    "n_good": len(t),
                    "health_auc": u_stat / (len(t) * len(v)),  # P(test > validation)
                    "health_p": p,
                    "score_auc": checks.loc[(category, name), "shift_auc"],
                    "score_p": checks.loc[(category, name), "shift_p"],
                    "part_rate": float((t > 0).mean()),
                    "exchangeable_bound": base,
                    "d_plus": d_plus(v, t),
                }
            )
    out = pd.DataFrame(rows)
    out["health_p_holm"] = holm(out["health_p"].to_numpy())
    out["score_p_holm"] = holm(out["score_p"].to_numpy())
    out["within_shift_bound"] = out["part_rate"] <= out["exchangeable_bound"] + out["d_plus"]
    out.to_csv(args.analysis / "exchangeability_shift.csv", index=False, float_format="%.4f")

    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))
    shifted = out[out["health_p_holm"] < 0.05]
    rho, rho_p = stats.spearmanr(out["health_auc"], out["score_auc"])
    print(
        f"health shifted (Holm) in {len(shifted)}/20: "
        f"{list(zip(shifted.category, shifted.sensor, shifted.health_auc.round(2), strict=True))}; "
        f"scores shifted (Holm) in {(out.score_p_holm < 0.05).sum()}/20; "
        f"health vs score shift rho {rho:.2f} (p={rho_p:.3f}); "
        f"within 1/(n+1)+D+ in {out.within_shift_bound.sum()}/20"
    )


if __name__ == "__main__":
    main()
