"""Faults that creep in: streams whose corruption grows step by step.

Exploratory, not pre-registered. Every other stream in this project switches from
clean to corrupted at once. Here the first half of a category's test parts (random
order) is clean, and the second half is split into five equal blocks at severities
1, 2, 3, 4 and 5 of the same corruption, so the fault starts barely visible and
gets worse. Missing sensors have one severity and are left out.

Rules compared, all with the settings used elsewhere (none tuned here):
  late            plain late fusion
  window 16       median-window reliability fusion
  test pair       conformal.SensorGate, epsilon 0.1 / 0.3, A = 1000
  hysteresis k=4  the classical rule of scripts/recovery_sensitivity.py

Per stream: whether and at which severity the broken sensor is first switched off,
false flags before the drift, and AUROC, false alarms and defects caught over the
drift half and over its last two blocks (severity 4-5).

usage: uv run python scripts/drift_streams.py
Writes results/analysis/drift_streams.csv and drift_summary.csv.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from fault_stream import fuse
from recovery_sensitivity import hysteresis_weights
from recovery_streams import ALPHA, KEYS, combine, wilcoxon

from factorylens import conformal, corruptions
from factorylens.data.mvtec3d import CATEGORIES
from factorylens.eval.metrics import image_auroc

EPSILON, RECOVERY_EPSILON, LEVEL = 0.1, 0.3, 1000.0
LEVELS = 5


def drift(clean: dict, bad: list[dict], seed: int) -> tuple[dict, int, np.ndarray]:
    """Clean first half; then severities 1..5 in equal blocks. Returns severity per part."""
    n = len(clean["labels"])
    order = np.random.default_rng(seed).permutation(n)
    onset = n // 2
    edges = np.linspace(onset, n, LEVELS + 1).round().astype(int)
    severity = np.zeros(n, dtype=int)
    out = {k: clean[k][order].astype(float) for k in KEYS}
    for level, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True), start=1):
        severity[a:b] = level
        for k in KEYS:
            out[k][a:b] = bad[level - 1][k][order][a:b]
    return out, onset, severity


def metrics(y: np.ndarray, fused: np.ndarray, threshold: float, tag: str) -> dict:
    alarm = fused > threshold
    return {
        f"auroc_{tag}": image_auroc(y, fused) if 0 < y.sum() < len(y) else np.nan,
        f"false_alarm_{tag}": float(alarm[~y].mean()) if (~y).any() else np.nan,
        f"caught_{tag}": float(alarm[y].mean()) if y.any() else np.nan,
    }


def run(scores: Path, health: pd.DataFrame, seeds: int) -> pd.DataFrame:
    rows = []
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
            if c.severities < LEVELS:
                continue
            bad = [
                dict(np.load(scores / f"{category}_{name}{lv}_s0.npz"))
                for lv in range(1, LEVELS + 1)
            ]
            for seed in range(seeds):
                s, onset, severity = drift(clean, bad, seed)
                zr, zg = (s["rgb"] - rv.mean()) / rv.std(), (s["fpfh"] - gv.mean()) / gv.std()
                found = {"late": (*fuse(s, zr, zg, None), limits["late"])}
                found["window 16"] = (*fuse(s, zr, zg, 16), limits["stouffer"])
                ws = []
                for i, (key, sensor) in enumerate((("u_rgb", "rgb"), ("u_fpfh", "xyz"))):
                    gate = conformal.SensorGate(
                        cal[sensor],
                        EPSILON,
                        LEVEL,
                        seed=seed * 2 + i,
                        recovery_epsilon=RECOVERY_EPSILON,
                    )
                    ws.append(np.array([1.0 if gate.update(u) else 0.0 for u in s[key]]))
                found["test pair"] = (combine(ws[0], ws[1], zr, zg), *ws, limits["stouffer"])
                hr, hg = hysteresis_weights(s["u_rgb"]), hysteresis_weights(s["u_fpfh"])
                found["hysteresis k=4"] = (combine(hr, hg, zr, zg), hr, hg, limits["stouffer"])
                y = s["labels"].astype(bool)
                late_blocks = severity >= 4
                for det, (fused, wr, wg, threshold) in found.items():
                    broken = wr if c.sensor == "rgb" else wg
                    off = np.flatnonzero(broken[onset:] < 0.5)
                    row = {
                        "category": category,
                        "corruption": name,
                        "sensor": c.sensor,
                        "seed": seed,
                        "detector": det,
                        "noticed": bool(len(off)),
                        "delay": float(off[0]) if len(off) else np.nan,
                        "severity_noticed": float(severity[onset + off[0]]) if len(off) else np.nan,
                        "false_flag_before": bool(
                            (wr[:onset] < 0.5).any() or (wg[:onset] < 0.5).any()
                        ),
                    }
                    row |= metrics(y[onset:], fused[onset:], threshold, "drift")
                    row |= metrics(y[late_blocks], fused[late_blocks], threshold, "severe")
                    rows.append(row)
        print(category, "done", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scores", type=Path, default=Path("outputs/scores/robustness-reliable"))
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("results/analysis"))
    parser.add_argument(
        "--health", type=Path, default=Path("results/analysis/health_validation.csv")
    )
    args = parser.parse_args()
    table = run(args.scores, pd.read_csv(args.health), args.seeds)
    table.round(5).to_csv(args.out / "drift_streams.csv", index=False)
    cols = [c for c in table.columns if c.startswith(("auroc_", "false_alarm_", "caught_"))]
    summary = table.groupby(["sensor", "detector"])[[*cols, "noticed", "false_flag_before"]].mean()
    summary["delay"] = table.groupby(["sensor", "detector"])["delay"].median()
    summary["severity_noticed"] = table.groupby(["sensor", "detector"])["severity_noticed"].median()
    pooled = table.groupby("detector")[[*cols, "noticed", "false_flag_before"]].mean()
    pooled["delay"] = table.groupby("detector")["delay"].median()
    pooled["severity_noticed"] = table.groupby("detector")["severity_noticed"].median()
    pooled.index = pd.MultiIndex.from_product([["all"], pooled.index], names=["sensor", "detector"])
    summary = pd.concat([summary, pooled]).reset_index()
    tests = []
    for other in ("late", "window 16", "hysteresis k=4"):
        for metric in ("auroc_drift", "false_alarm_drift", "auroc_severe"):
            d, p = wilcoxon(table, "test pair", other, metric)
            tests.append({"versus": other, "metric": metric, "difference": d, "p": p})
    summary.round(4).to_csv(args.out / "drift_summary.csv", index=False)
    pd.DataFrame(tests).round(4).to_csv(args.out / "drift_tests.csv", index=False)
    pd.set_option("display.width", 250)
    print(summary.round(3).to_string())
    print(pd.DataFrame(tests).round(4).to_string())


if __name__ == "__main__":
    main()
