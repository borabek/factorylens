"""Letting a repaired sensor back in: the recovery test on replayed streams.

Pre-registered in docs/prereg_recovery.md, including the amendment that sets the
recovery test's epsilon to 0.3. Nothing here may change those settings.

Each category's test parts are replayed in a random order in three equal segments:
clean, corrupted, clean again (the sensor is repaired). Corrupted parts come from the
corrupted run of the same parts. Detectors:

  late          plain late fusion
  window 16     the median-window reliability fusion from the report
  latching      FaultTest per sensor, weight 0 once flagged (the report's sequential test)
  recovery      SensorGate per sensor: FaultTest, then RecoveryTest once flagged

The same orders replayed as clean then corrupted (no repair) give the false recovery
rate: a broken sensor let back in while it is still broken.

usage: uv run python scripts/recovery_streams.py
Writes results/analysis/recovery_*.csv.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from fault_stream import fuse
from scipy import stats

from factorylens import conformal, corruptions
from factorylens.data.mvtec3d import CATEGORIES
from factorylens.eval.metrics import image_auroc

EPSILON, RECOVERY_EPSILON, LEVEL = 0.1, 0.3, 1000.0
SEEN = {"gaussian_noise", "defocus_blur", "jpeg", "depth_noise", "quantise"}
ALPHA = 0.1
KEYS = ("rgb", "fpfh", "u_rgb", "u_fpfh", "labels")


def segments(clean: dict, bad: dict, seed: int, repair: bool) -> tuple[dict, int, int]:
    """Arrays along a random order: clean, corrupted from `onset`, clean again from `fix`."""
    n = len(clean["labels"])
    order = np.random.default_rng(seed).permutation(n)
    onset, fix = (n // 3, 2 * n // 3) if repair else (n // 2, n)
    out = {}
    for key in KEYS:
        a = clean[key][order].astype(float)
        a[onset:fix] = bad[key][order][onset:fix]
        out[key] = a
    return out, onset, fix


def gated(s: dict, cal: dict, recover: bool, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-part weights (1 on, 0 off) for both sensors."""
    weights = []
    for i, (key, sensor) in enumerate((("u_rgb", "rgb"), ("u_fpfh", "xyz"))):
        if recover:
            gate = conformal.SensorGate(
                cal[sensor], EPSILON, LEVEL, seed=seed * 2 + i, recovery_epsilon=RECOVERY_EPSILON
            )
            weights.append(np.array([1.0 if gate.update(u) else 0.0 for u in s[key]]))
        else:
            test = conformal.FaultTest(cal[sensor], EPSILON, LEVEL, seed=seed * 2 + i)
            weights.append(np.array([0.0 if test.update(u) else 1.0 for u in s[key]]))
    return weights[0], weights[1]


def combine(wr: np.ndarray, wg: np.ndarray, zr: np.ndarray, zg: np.ndarray) -> np.ndarray:
    wr, wg = wr.copy(), wg.copy()
    off = (wr == 0) & (wg == 0)
    wr[off], wg[off] = 1.0, 1.0  # both look broken: trust both, as in the report
    return (wr * zr + wg * zg) / np.sqrt(wr**2 + wg**2)


def segment_metrics(name: str, y: np.ndarray, fused: np.ndarray, threshold: float) -> dict:
    alarm = fused > threshold
    return {
        f"auroc_{name}": image_auroc(y, fused) if 0 < y.sum() < len(y) else np.nan,
        f"false_alarm_{name}": float(alarm[~y].mean()) if (~y).any() else np.nan,
        f"caught_{name}": float(alarm[y].mean()) if y.any() else np.nan,
    }


def detectors(s: dict, cal: dict, z: tuple, limits: dict, seed: int) -> dict:
    zr, zg = z
    out = {"late": (*fuse(s, zr, zg, None), limits["late"])}
    out["window 16"] = (*fuse(s, zr, zg, 16), limits["stouffer"])
    for name, recover in (("latching", False), ("recovery", True)):
        wr, wg = gated(s, cal, recover, seed)
        out[name] = (combine(wr, wg, zr, zg), wr, wg, limits["stouffer"])
    return out


def repaired_row(s: dict, onset: int, fix: int, sensor: str, result: tuple) -> dict:
    fused, wr, wg, threshold = result
    y = s["labels"].astype(bool)
    broken, healthy = (wr, wg) if sensor == "rgb" else (wg, wr)
    row: dict = {}
    for seg, sl in (
        ("before", slice(0, onset)),
        ("fault", slice(onset, fix)),
        ("repaired", slice(fix, None)),
    ):
        row |= segment_metrics(seg, y[sl], fused[sl], threshold)
    off_at_fix = broken[fix - 1] < 0.5
    back = np.flatnonzero(broken[fix:] > 0.5)
    row |= {
        "off_at_repair": bool(off_at_fix),
        "recovered": bool(off_at_fix and len(back) > 0),
        "recovery_delay": float(back[0]) if off_at_fix and len(back) else np.nan,
        "broken_off_at_end": bool(broken[-1] < 0.5),
        "healthy_off_at_end": bool(healthy[-1] < 0.5),
        "false_flag_before": bool((wr[:onset] < 0.5).any() or (wg[:onset] < 0.5).any()),
    }
    return row


def unrepaired_row(s: dict, onset: int, sensor: str, result: tuple) -> dict:
    _, wr, wg, _ = result
    broken = (wr if sensor == "rgb" else wg)[onset:]
    off = np.flatnonzero(broken < 0.5)
    if not len(off):
        return {"flagged": False, "false_recovery": False, "parts_after_flag": 0}
    after = broken[off[0] :]
    return {
        "flagged": True,
        "false_recovery": bool((after > 0.5).any()),
        "parts_after_flag": len(after),
    }


def run(
    scores: Path, health: pd.DataFrame, seeds: int, severity: int | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    repaired, unrepaired = [], []
    for category in CATEGORIES:
        clean = dict(np.load(scores / f"{category}_clean0_s0.npz"))
        cal = {
            k: g["u"].to_numpy()
            for k, g in health[health["category"] == category].groupby("sensor")
        }
        rv, gv = clean["rgb_val"], clean["fpfh_val"]
        zr_v, zg_v = (rv - rv.mean()) / rv.std(), (gv - gv.mean()) / gv.std()
        limits = {
            "stouffer": conformal.threshold((zr_v + zg_v) / np.sqrt(2), ALPHA),
            "late": conformal.threshold(zr_v + zg_v, ALPHA),
        }
        for name, c in corruptions.CORRUPTIONS.items():
            levels = (
                range(1, c.severities + 1) if severity is None else [min(severity, c.severities)]
            )
            for level in levels:
                bad = dict(np.load(scores / f"{category}_{name}{level}_s0.npz"))
                key = {
                    "category": category,
                    "corruption": name,
                    "severity": level,
                    "sensor": c.sensor,
                    "seen": name in SEEN and level == 3,
                }
                for seed in range(seeds):
                    for repair, rows in ((True, repaired), (False, unrepaired)):
                        s, onset, fix = segments(clean, bad, seed, repair)
                        z = ((s["rgb"] - rv.mean()) / rv.std(), (s["fpfh"] - gv.mean()) / gv.std())
                        for detector, result in detectors(s, cal, z, limits, seed).items():
                            row = {**key, "seed": seed, "detector": detector}
                            if repair:
                                row |= repaired_row(s, onset, fix, c.sensor, result)
                            elif detector in ("latching", "recovery"):
                                row |= unrepaired_row(s, onset, c.sensor, result)
                            else:
                                continue
                            rows.append(row)
        print(category, "streams done", flush=True)
    return pd.DataFrame(repaired), pd.DataFrame(unrepaired)


def wilcoxon(table: pd.DataFrame, a: str, b: str, metric: str) -> tuple[float, float]:
    """Mean difference and two-sided Wilcoxon p over category means."""
    means = table[table["detector"].isin([a, b])].groupby(["category", "detector"])[metric].mean()
    wide = means.unstack("detector")
    diff = wide[a] - wide[b]
    p = float(stats.wilcoxon(diff).pvalue) if (diff != 0).any() else 1.0
    return float(diff.mean()), p


def criteria(rep: pd.DataFrame, unrep: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subset, mask_r, mask_u in (
        ("all", rep["seen"] | ~rep["seen"], unrep["seen"] | ~unrep["seen"]),
        ("unseen", ~rep["seen"], ~unrep["seen"]),
    ):
        r, u = rep[mask_r], unrep[mask_u]
        d1, p1 = wilcoxon(r, "recovery", "latching", "auroc_repaired")
        rec = r[(r["detector"] == "recovery") & r["off_at_repair"]]
        delay = float(rec["recovery_delay"].median())
        uu = u[(u["detector"] == "recovery") & u["flagged"]]
        false_rate = float(uu["false_recovery"].mean())
        bound = float((uu["parts_after_flag"] / LEVEL).mean())
        d4, p4 = wilcoxon(r, "recovery", "latching", "auroc_fault")
        rows += [
            {
                "subset": subset,
                "criterion": "R1 AUROC repaired, recovery - latching",
                "value": d1,
                "p": p1,
                "pass": d1 > 0 and p1 < 0.05,
            },
            {
                "subset": subset,
                "criterion": "R2 median recovery delay (parts)",
                "value": delay,
                "p": np.nan,
                "pass": delay <= 10,
            },
            {
                "subset": subset,
                "criterion": "R3 false recovery rate vs bound",
                "value": false_rate,
                "p": bound,
                "pass": false_rate <= bound,
            },
            {
                "subset": subset,
                "criterion": "R4 AUROC fault, recovery - latching",
                "value": d4,
                "p": p4,
                "pass": d4 >= -0.005,
            },
        ]
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scores", type=Path, default=Path("outputs/scores/robustness-reliable"))
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("results/analysis"))
    parser.add_argument(
        "--health", type=Path, default=Path("results/analysis/health_validation.csv")
    )
    parser.add_argument("--severity", type=int, help="one severity only (missing sensors keep 1)")
    parser.add_argument("--tag", default="", help="suffix for the output files")
    args = parser.parse_args()

    health = pd.read_csv(args.health)
    rep, unrep = run(args.scores, health, args.seeds, args.severity)
    metrics = [c for c in rep.columns if c.startswith(("auroc_", "false_alarm_", "caught_"))]
    metrics += ["recovered", "broken_off_at_end", "healthy_off_at_end", "false_flag_before"]
    summary = rep.groupby(["seen", "detector"])[metrics].mean()
    summary["recovery_delay"] = rep.groupby(["seen", "detector"])["recovery_delay"].median()
    summary.reset_index().round(4).to_csv(args.out / f"recovery_summary{args.tag}.csv", index=False)
    by = rep.groupby(["corruption", "sensor", "detector"])[metrics].mean().reset_index()
    by.round(4).to_csv(args.out / f"recovery_corruptions{args.tag}.csv", index=False)
    unrep.groupby(["seen", "detector"])[
        ["flagged", "false_recovery", "parts_after_flag"]
    ].mean().reset_index().round(4).to_csv(
        args.out / f"recovery_unrepaired{args.tag}.csv", index=False
    )
    table = criteria(rep, unrep)
    table.round(4).to_csv(args.out / f"recovery_criteria{args.tag}.csv", index=False)

    pd.set_option("display.width", 220)
    print(summary.round(3).to_string())
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
