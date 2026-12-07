"""Extra statistics for the technical report, from the saved robustness results.

The paper tested each corruption on its own and did not correct for running twelve
tests per comparison. This script pools the corruptions of one sensor into a single
number per category, gives a bootstrap interval over categories and an exact
Wilcoxon test, and Holm-corrects the per-corruption tests in robustness_tests.csv.
Nothing is re-run; it only reads results/.

    uv run python scripts/report_stats.py > results/analysis/report_stats.txt
"""

import csv
import json
import random
import statistics
from itertools import product
from pathlib import Path

RESULTS = Path("results")
RGB_CORRUPTIONS = {
    "gaussian_noise",
    "defocus_blur",
    "brightness",
    "jpeg",
    "occlusion",
    "rgb_missing",
}


def load(model: str) -> dict[tuple[str, str], list[float]]:
    runs: dict[tuple[str, str], list[float]] = {}
    for f in (RESULTS / "robustness" / model).glob("*.json"):
        j = json.loads(f.read_text())
        key = (j["config"]["category"], j["config"]["corruption"])
        runs.setdefault(key, []).append(j["metrics"]["image_auroc"])
    return runs


def per_category(model: str, sensor: str) -> dict[str, float]:
    """Mean over severities per corruption, then over the sensor's corruptions."""
    out: dict[str, list[float]] = {}
    for (cat, corruption), aurocs in load(model).items():
        if corruption == "clean" or (corruption in RGB_CORRUPTIONS) != (sensor == "rgb"):
            continue
        out.setdefault(cat, []).append(statistics.mean(aurocs))
    return {cat: statistics.mean(v) for cat, v in out.items()}


def clean(model: str) -> dict[str, float]:
    return {cat: statistics.mean(v) for (cat, c), v in load(model).items() if c == "clean"}


def bootstrap(x: list[float], n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rnd = random.Random(seed)
    means = sorted(statistics.mean(rnd.choices(x, k=len(x))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def wilcoxon_exact(d: list[float]) -> float:
    """Two-sided exact signed-rank p; fine for ten categories (1024 sign patterns)."""
    d = [x for x in d if abs(x) > 1e-12]
    order = sorted(range(len(d)), key=lambda i: abs(d[i]))
    ranks = [0] * len(d)
    for r, i in enumerate(order, start=1):
        ranks[i] = r
    total = len(d) * (len(d) + 1) / 2
    w = sum(r for r, x in zip(ranks, d, strict=True) if x > 0)
    stat = min(w, total - w)
    hits = 0
    for signs in product((0, 1), repeat=len(d)):
        s = sum(r for r, on in zip(ranks, signs, strict=True) if on)
        hits += min(s, total - s) <= stat
    return hits / 2 ** len(d)


def pooled() -> None:
    print("Pooled over corruptions, mean of ten categories, 95% bootstrap interval")
    for sensor in ("rgb", "xyz"):
        healthy = clean("fpfh" if sensor == "rgb" else "rgb")
        models = {m: per_category(m, sensor) for m in ("early", "late", "reliable_window")}
        models["healthy"] = healthy
        cats = sorted(models["late"])
        for name, scores in models.items():
            x = [scores[c] for c in cats]
            lo, hi = bootstrap(x)
            print(f"  {sensor} corrupted, {name}: {statistics.mean(x):.3f} [{lo:.3f}, {hi:.3f}]")
        for a, b in [
            ("reliable_window", "late"),
            ("reliable_window", "healthy"),
            ("late", "healthy"),
            ("early", "healthy"),
        ]:
            d = [models[a][c] - models[b][c] for c in cats]
            lo, hi = bootstrap(d)
            better = sum(x > 0 for x in d)
            print(
                f"  {sensor} corrupted, {a} - {b}: {statistics.mean(d):+.3f} "
                f"[{lo:+.3f}, {hi:+.3f}], better on {better}/10, "
                f"Wilcoxon p = {wilcoxon_exact(d):.3f}"
            )


def holm() -> None:
    print("\nPer-corruption Wilcoxon tests with raw p < 0.05, Holm-adjusted over 12")
    with open(RESULTS / "analysis" / "robustness_tests.csv") as f:
        rows = list(csv.DictReader(f))
    families: dict[tuple[str, str], list[dict[str, str]]] = {}
    for r in rows:
        families.setdefault((r["model"], r["versus"]), []).append(r)
    for key in [
        ("reliable_window", "late"),
        ("reliable_window", "healthy sensor"),
        ("late", "healthy sensor"),
        ("early", "healthy sensor"),
    ]:
        family = sorted(families[key], key=lambda r: float(r["wilcoxon_p"]))
        print(f"  {key[0]} vs {key[1]}:")
        adjusted = 0.0
        for i, r in enumerate(family):
            p = float(r["wilcoxon_p"])
            adjusted = min(1.0, max(adjusted, (len(family) - i) * p))
            if p < 0.05:
                print(
                    f"    {r['corruption']}: diff {float(r['mean_diff']):+.3f}, "
                    f"p = {p:.4f}, Holm p = {adjusted:.3f}"
                )


if __name__ == "__main__":
    pooled()
    holm()
