"""Figure for the recovery test, from the summary that recovery_streams.py writes.

uv run python scripts/recovery_figure.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
STYLES = {
    "latching": ("latching test", MUTED, "--"),
    "window 16": ("16-part window", "#2a78d4", ":"),
    "recovery": ("fault + recovery test", INK, "-"),
}


def figure(summary: pd.DataFrame, out: Path) -> None:
    t = summary[~summary["seen"]].set_index("detector")
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.4))
    fig.patch.set_facecolor(SURFACE)
    segments = ["before", "fault", "repaired"]
    for name, (label, color, ls) in STYLES.items():
        y = [t.loc[name, f"auroc_{s}"] for s in segments]
        a.plot(range(3), y, ls, marker="o", color=color, label=label, lw=1.6)
    a.set_xticks(range(3), ["clean", "sensor broken", "sensor repaired"])
    a.set_ylabel("image AUROC, fused", color=INK_2)
    a.set_title("AUROC in each third of the stream", loc="left", fontsize=9, color=INK)
    a.legend(frameon=False, fontsize=8, loc="lower left")

    names = list(STYLES)
    x = np.arange(len(names))
    flags = [100 * t.loc[n, "false_flag_before"] for n in names]
    off = [100 * t.loc[n, "broken_off_at_end"] for n in names]
    b.bar(x - 0.18, flags, 0.36, color=MUTED, label="healthy sensor flagged before the fault")
    b.bar(x + 0.18, off, 0.36, color=INK, label="repaired sensor still off at the end")
    for xi, v in zip(x + 0.18, off, strict=True):
        b.annotate(
            f"{v:.0f}%",
            (xi, v),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=INK_2,
        )
    for xi, v in zip(x - 0.18, flags, strict=True):
        b.annotate(
            f"{v:.0f}%",
            (xi, v),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=INK_2,
        )
    b.set_xticks(x, ["latching\ntest", "16-part\nwindow", "fault +\nrecovery test"])
    b.set_ylabel("% of streams", color=INK_2)
    b.set_title("the two ways a switch can be wrong", loc="left", fontsize=9, color=INK)
    b.legend(frameon=False, fontsize=8, loc="upper right")
    b.set_ylim(0, 100)
    for ax in (a, b):
        ax.set_facecolor(SURFACE)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e1e0d9", lw=0.5)
    fig.text(
        0.01,
        0.01,
        "clean, corrupted and repaired thirds; 47 conditions not used to set the tests;"
        " 10 categories x 20 orders",
        fontsize=7.5,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--summary", type=Path, default=Path("results/analysis/recovery_summary.csv"))
    ap.add_argument("--out", type=Path, default=Path("docs/figures/recovery.png"))
    args = ap.parse_args()
    figure(pd.read_csv(args.summary), args.out)


if __name__ == "__main__":
    main()
