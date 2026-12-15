"""Exploratory follow-up to the recovery test: settings and classical baselines.

Not pre-registered. The pre-registered run (scripts/recovery_streams.py) fixed
epsilon = 0.1 / 0.3 and A = 1000; this script asks how much the results depend on
those values, and how the test pair compares with two classical switching rules that
come with no bound:

  hysteresis k=4   off after 4 parts in a row beyond the validation range (u > 0),
                   on after 4 parts in a row within it
  cusum            off when a one-sided CUSUM on the health signal, standardised on
                   the validation parts, passes h = 5 with drift 0.5 (textbook defaults);
                   on when a CUSUM for a 1 sd drop below the mean since the flag passes h

The streams and metrics are the ones of the pre-registered run, with fewer orders per
condition. Only the 47 conditions not used to set the fault test are summarised.

usage: uv run python scripts/recovery_sensitivity.py
Writes results/analysis/recovery_sensitivity*.csv.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from recovery_streams import ALPHA, SEEN, combine, repaired_row, segments, unrepaired_row, wilcoxon

from factorylens import conformal, corruptions
from factorylens.data.mvtec3d import CATEGORIES

GRID = [(e, r, a) for a in (100.0, 1000.0, 10000.0) for e in (0.1,) for r in (0.1, 0.2, 0.3, 0.5)]
GRID += [(0.05, 0.3, 1000.0), (0.2, 0.3, 1000.0)]
DRIFT, H = 0.5, 5.0


def gate_weights(u: np.ndarray, cal: np.ndarray, eps: float, rec: float, a: float, seed: int):
    gate = conformal.SensorGate(cal, eps, a, seed=seed, recovery_epsilon=rec)
    return np.array([1.0 if gate.update(v) else 0.0 for v in u])


def hysteresis_weights(u: np.ndarray, k: int = 4) -> np.ndarray:
    on, run, out = True, 0, []
    for v in u:
        bad = v > 0
        run = run + 1 if bad == on else 0  # counts parts that argue for switching
        if run >= k:
            on, run = not on, 0
        out.append(1.0 if on else 0.0)
    return np.array(out)


def cusum_weights(u: np.ndarray, cal: np.ndarray) -> np.ndarray:
    mu, sd = float(np.mean(cal)), float(np.std(cal)) or 1.0
    on, s, since, out = True, 0.0, [], []
    for v in u:
        x = (v - mu) / sd
        if on:
            s = max(0.0, s + x - DRIFT)
            if s > H:
                on, s, since = False, 0.0, []
        else:
            ref = np.mean(since) if since else x
            since.append(x)
            s = max(0.0, s + (ref - x) - 1.0 - DRIFT)  # evidence for a drop of more than 1 sd
            if s > H:
                on, s = True, 0.0
        out.append(1.0 if on else 0.0)
    return np.array(out)


def weights(s: dict, cal: dict, rule, seed: int) -> tuple[np.ndarray, np.ndarray]:
    out = []
    for i, (key, sensor) in enumerate((("u_rgb", "rgb"), ("u_fpfh", "xyz"))):
        if rule == "hysteresis k=4":
            out.append(hysteresis_weights(s[key]))
        elif rule == "cusum":
            out.append(cusum_weights(s[key], cal[sensor]))
        else:
            eps, rec, a = rule
            out.append(gate_weights(s[key], cal[sensor], eps, rec, a, seed * 2 + i))
    return out[0], out[1]


def name(rule) -> str:
    return rule if isinstance(rule, str) else f"pair e={rule[0]} r={rule[1]} A={rule[2]:.0f}"


def run(scores: Path, health: pd.DataFrame, seeds: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rules = [*GRID, "hysteresis k=4", "cusum"]
    rep, unrep = [], []
    for category in CATEGORIES:
        clean = dict(np.load(scores / f"{category}_clean0_s0.npz"))
        cal = {
            k: g["u"].to_numpy()
            for k, g in health[health["category"] == category].groupby("sensor")
        }
        rv, gv = clean["rgb_val"], clean["fpfh_val"]
        zr_v, zg_v = (rv - rv.mean()) / rv.std(), (gv - gv.mean()) / gv.std()
        limit = conformal.threshold((zr_v + zg_v) / np.sqrt(2), ALPHA)
        for cname, c in corruptions.CORRUPTIONS.items():
            for severity in range(1, c.severities + 1):
                if cname in SEEN and severity == 3:
                    continue
                bad = dict(np.load(scores / f"{category}_{cname}{severity}_s0.npz"))
                key = {"category": category, "corruption": cname, "severity": severity}
                for seed in range(seeds):
                    for repair in (True, False):
                        s, onset, fix = segments(clean, bad, seed, repair)
                        zr = (s["rgb"] - rv.mean()) / rv.std()
                        zg = (s["fpfh"] - gv.mean()) / gv.std()
                        for rule in rules:
                            wr, wg = weights(s, cal, rule, seed)
                            result = (combine(wr, wg, zr, zg), wr, wg, limit)
                            row = {**key, "seed": seed, "detector": name(rule)}
                            if repair:
                                rep.append(row | repaired_row(s, onset, fix, c.sensor, result))
                            else:
                                unrep.append(row | unrepaired_row(s, onset, c.sensor, result))
        print(category, "done", flush=True)
    return pd.DataFrame(rep), pd.DataFrame(unrep)


def summarise(rep: pd.DataFrame, unrep: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for det, r in rep.groupby("detector"):
        u = unrep[(unrep["detector"] == det) & unrep["flagged"]]
        flagged = r[r["off_at_repair"]]
        row = {
            "detector": det,
            "auroc_fault": r["auroc_fault"].mean(),
            "auroc_repaired": r["auroc_repaired"].mean(),
            "false_alarm_fault": r["false_alarm_fault"].mean(),
            "false_flag_before": r["false_flag_before"].mean(),
            "healthy_off_at_end": r["healthy_off_at_end"].mean(),
            "recovered": flagged["recovered"].mean(),
            "recovery_delay": flagged["recovery_delay"].median(),
            "false_recovery": u["false_recovery"].mean(),
            "bound": (u["parts_after_flag"] / float(det.split("A=")[1])).mean()
            if "A=" in det
            else np.nan,
        }
        if det != "pair e=0.1 r=0.3 A=1000":
            d, p = wilcoxon(rep, det, "pair e=0.1 r=0.3 A=1000", "auroc_repaired")
            row |= {"repaired_vs_main": d, "repaired_vs_main_p": p}
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scores", type=Path, default=Path("outputs/scores/robustness-reliable"))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("results/analysis"))
    parser.add_argument(
        "--health", type=Path, default=Path("results/analysis/health_validation.csv")
    )
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    rep, unrep = run(args.scores, pd.read_csv(args.health), args.seeds)
    table = summarise(rep, unrep)
    table.round(4).to_csv(args.out / f"recovery_sensitivity{args.tag}.csv", index=False)
    pd.set_option("display.width", 250)
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
