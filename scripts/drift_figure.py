"""One growing-fault stream, to show what the switching rules do along the way.

The example is bagel with Gaussian noise on the camera. The first order (seed 0) was
drawn first, but in it the camera was falsely switched off before the fault, one of the
6% of streams with a false flag, so the figure uses the first order without one (seed
1). scripts/drift_streams.py gives the averages over all streams.

usage: uv run python scripts/drift_figure.py
Writes docs/figures/drift_stream.png.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from drift_streams import EPSILON, LEVEL, LEVELS, RECOVERY_EPSILON, drift  # noqa: E402
from fault_stream import fuse  # noqa: E402
from recovery_streams import ALPHA, combine  # noqa: E402

from factorylens import conformal  # noqa: E402

SURFACE, INK, INK_2, MUTED, BLUE = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#2a78d4"
CATEGORY, CORRUPTION, SEED = "bagel", "gaussian_noise", 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scores", type=Path, default=Path("outputs/scores/robustness-reliable"))
    parser.add_argument(
        "--health", type=Path, default=Path("results/analysis/health_validation.csv")
    )
    parser.add_argument("--out", type=Path, default=Path("docs/figures/drift_stream.png"))
    args = parser.parse_args()

    clean = dict(np.load(args.scores / f"{CATEGORY}_clean0_s0.npz"))
    bad = [
        dict(np.load(args.scores / f"{CATEGORY}_{CORRUPTION}{lv}_s0.npz"))
        for lv in range(1, LEVELS + 1)
    ]
    health = pd.read_csv(args.health)
    cal = {
        k: g["u"].to_numpy() for k, g in health[health["category"] == CATEGORY].groupby("sensor")
    }
    s, onset, severity = drift(clean, bad, SEED)
    rv, gv = clean["rgb_val"], clean["fpfh_val"]
    zr, zg = (s["rgb"] - rv.mean()) / rv.std(), (s["fpfh"] - gv.mean()) / gv.std()
    zr_v, zg_v = (rv - rv.mean()) / rv.std(), (gv - gv.mean()) / gv.std()
    late_t = conformal.threshold(zr_v + zg_v, ALPHA)
    pair_t = conformal.threshold((zr_v + zg_v) / np.sqrt(2), ALPHA)
    late = fuse(s, zr, zg, None)[0]
    ws = []
    for i, (key, sensor) in enumerate((("u_rgb", "rgb"), ("u_fpfh", "xyz"))):
        gate = conformal.SensorGate(
            cal[sensor], EPSILON, LEVEL, seed=SEED * 2 + i, recovery_epsilon=RECOVERY_EPSILON
        )
        ws.append(np.array([1.0 if gate.update(u) else 0.0 for u in s[key]]))
    pair = combine(ws[0], ws[1], zr, zg)
    y = s["labels"].astype(bool)
    t = np.arange(len(y))

    fig, (a, b) = plt.subplots(2, 1, figsize=(9.0, 4.2), sharex=True, height_ratios=[1, 1.6])
    fig.patch.set_facecolor(SURFACE)
    for ax in (a, b):
        ax.set_facecolor(SURFACE)
        ax.spines[["top", "right"]].set_visible(False)
        for lv in range(1, LEVELS + 1):
            idx = np.flatnonzero(severity == lv)
            ax.axvspan(idx[0] - 0.5, idx[-1] + 0.5, color=INK, alpha=0.03 + 0.03 * lv, lw=0)
    for lv in range(1, LEVELS + 1):
        idx = np.flatnonzero(severity == lv)
        a.text(
            idx.mean(),
            1.02,
            f"severity {lv}",
            ha="center",
            va="bottom",
            fontsize=7,
            color=INK_2,
            transform=a.get_xaxis_transform(),
        )
    a.step(t, ws[0], where="mid", color=INK, lw=1.4, label="camera weight, test pair")
    a.set_ylim(-0.1, 1.1)
    a.set_yticks([0, 1], ["off", "on"])
    a.legend(frameon=False, fontsize=8, loc="lower left")

    def plot(scores: np.ndarray, thr: float, color: str, label: str) -> None:
        z = (scores - thr) / np.std(scores[:onset])  # distance to each rule's own threshold
        b.plot(t, z, color=color, lw=0.8, alpha=0.8, label=label)
        b.scatter(t[y], z[y], s=10, color=color, marker="x", lw=0.8)

    plot(late, late_t, MUTED, "late fusion")
    plot(pair, pair_t, BLUE, "test pair")
    b.axhline(0, color=INK, lw=0.8, ls="--")
    b.set_ylabel("score above threshold\n(clean-half SDs)", color=INK_2, fontsize=8)
    b.set_xlabel("part in arrival order (x: defective)", color=INK_2, fontsize=8)
    b.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, facecolor=SURFACE)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
