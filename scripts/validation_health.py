"""Health signal of the validation parts for any RGB backbone.

The sequential tests calibrate on the validation parts' health, which the saved
scores do not contain. scripts/sequential_faults.py computed it from saved WideResNet
models; this fits the inspector in memory instead, so the same values can be made for
the DINO backbone. With --arch wide_resnet50_2 it should reproduce
results/analysis/health_validation.csv.

usage: OMP_NUM_THREADS=4 uv run python scripts/validation_health.py --arch dino_vits8 \\
           --out results/analysis/health_validation_dino.csv
"""

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from factorylens.data import cache
from factorylens.data.mvtec3d import CATEGORIES, valid_points
from factorylens.inspector import Inspector, InspectorConfig
from factorylens.models import fpfh
from factorylens.models.backbone import default_layers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default="data/raw/mvtec3d")
    parser.add_argument("--cache", default="data/processed")
    parser.add_argument("--features", default="outputs/features/fpfh")
    parser.add_argument("--arch", default="wide_resnet50_2")
    parser.add_argument("--categories", nargs="*", default=list(CATEGORIES))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    config = InspectorConfig()
    rgb = replace(config.sweep.rgb, arch=args.arch, layers=default_layers(args.arch))
    config = replace(config, sweep=replace(config.sweep, rgb=rgb))
    rows = []
    for category in args.categories:
        s = config.sweep
        train = cache.get(args.root, args.cache, category, "train", s.settings)
        v = cache.get(args.root, args.cache, category, "validation", s.settings)
        m = Inspector(config).fit(train, v)
        rgb_scored = m.rgb_bank.score(m.rgb_model.embed(v.rgb), m.size)
        geo_scored = m.geo_bank.score(
            fpfh.patches_for(v, s.fpfh, args.features).to(m.rgb_model.device), m.size
        )
        u_rgb, u_geo = m.fusion.signals(
            rgb_scored, geo_scored, v.foreground, valid_points(v.xyz).sum(axis=(1, 2))
        )
        rows += [{"category": category, "sensor": "rgb", "u": u} for u in u_rgb]
        rows += [{"category": category, "sensor": "xyz", "u": u} for u in u_geo]
        print(category, "validation health done", flush=True)
    pd.DataFrame(rows).round(5).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
