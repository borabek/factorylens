# FactoryLens

[![ci](https://github.com/borabek/factorylens/actions/workflows/ci.yml/badge.svg)](https://github.com/borabek/factorylens/actions/workflows/ci.yml) [![demo](https://img.shields.io/badge/demo-Hugging%20Face-yellow)](https://huggingface.co/spaces/bora2005/factorylens) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23764784.svg)](https://doi.org/10.5281/zenodo.23764784) [![paper](https://img.shields.io/badge/paper-10.5281%2Fzenodo.25547664-blue)](https://doi.org/10.5281/zenodo.25547664)

Anomaly detection for industrial inspection using an RGB camera and a 3D sensor together, with a focus on what happens when one of the two sensors gets noisy or fails.

Project page: [borabek.github.io/factorylens](https://borabek.github.io/factorylens/). The write-up is a short paper: [PDF](https://github.com/borabek/factorylens/releases/latest/download/factorylens_paper.pdf), source in [paper/](paper/) (`make paper` builds it), with a longer [technical report](https://github.com/borabek/factorylens/releases/latest/download/factorylens_technical_report.pdf) (`make report`). The research question, the dataset decision and the hypotheses are in [docs/research_plan.md](docs/research_plan.md). How the inspector would sit on a real production line, and what is missing for that, is in [docs/architecture.md](docs/architecture.md).

## Results

**Reproducing Back to the Feature** (full tables in [docs/results.md](docs/results.md)), image AUROC averaged over the 10 categories:

| | this repo | published (Back to the Feature) |
|---|---|---|
| RGB only, PatchCore (5 seeds) | 0.799 ± 0.005 | 0.785 |
| 3D only, FPFH | 0.793 | 0.753 |
| RGB + FPFH concatenated, as in BTF (their preprocessing) | 0.801 | 0.873 |
| RGB + FPFH, halves balanced on the training data (their preprocessing) | **0.923** | |

- The two sensors fail in different places. RGB is near chance on potato (0.56), where 3D gets 0.95. 3D struggles on cable_gland and tire, where RGB is fine.
- Both single-sensor baselines reproduce. The published fusion does not: concatenating the two feature sets as BTF does lands *below* the better single sensor on 8 of 10 categories.
- The FPFH half of the joint features is 12–47 times wider than the RGB half, so the distances are almost entirely 3D. Rescaling it on the training data alone lifts the same fusion to 0.923, above both sensors on 9 of 10 categories and above the published number.

**How much normal data fusion needs** (990 runs: 4 detectors × 10 categories, 5 draws each at k = 1, 5, 10, 50 and one run on the full set, plus RGB with augmentation at k ≤ 10; this repo's preprocessing):

![image AUROC and AUPRO against the number of training images](docs/figures/data_efficiency.png)

- On the full training set, balanced early fusion scores 0.909 and late fusion 0.876, against 0.800 for RGB and 0.793 for 3D. In 40 paired comparisons with a single sensor, fusion is never significantly worse.
- From 5 training images up, both fusions beat either sensor used everywhere. Against the harder baseline of picking the better sensor per category after the fact, late fusion matches it with all the data (0.876 vs 0.877) and early fusion beats it once there are 50 or more images (9 of 10 categories, Wilcoxon p = 0.04). Late fusion localises defects best (AUPRO 0.970).
- Early fusion is fragile with little data. At k ≤ 10 it drops more than 0.05 below the better sensor in a quarter of runs, sometimes below chance. On bagel this is because a few images don't hold the combinations of appearance and geometry a joint nearest neighbour needs. But that doesn't generalise: on cookie and peach, joint matching is clearly better than matching the two sensors separately, so a label-free coverage check can't pick the fusion in advance.

**When one sensor breaks** (FactoryLens-C: 10 corruptions × 5 severities and a missing sensor for each, 10 categories, details in [docs/corruptions.md](docs/corruptions.md)):

![image AUROC against corruption severity](docs/figures/robustness.png)

- Early fusion, the best model on clean data (0.909), is the most fragile. Averaged over severities it falls below the uncorrupted sensor on its own for 9 of 12 corruptions, and below chance (0.466) when the 3D sensor is missing.
- Late fusion survives a dead sensor at no cost, because a constant score doesn't change the ranking. A *noisy* sensor still drags it down: 0.764 when the RGB image is corrupted, against 0.793 for FPFH alone.
- **Reliability fusion** ([src/factorylens/fusion.py](src/factorylens/fusion.py)) reads each sensor's health without labels, from the background level of its anomaly map against the validation normals over the last 16 parts, and down-weights the one that looks off. It keeps the clean score (0.876, same as late fusion), reaches 0.788 with the RGB image corrupted and 0.832 with the point cloud corrupted, and has the best localisation under 3D corruption (AUPRO 0.930). Pooled over camera corruptions it beats late fusion by +0.025 (p = 0.014, better on 9 of 10 categories) and it is significantly worse on no corruption; no single corruption's gain survives Holm's correction. Occlusion is the one corruption it doesn't fix, because a local occluder looks like a defect. An optional second signal (how much of the object lights up) fixes that too (0.794, the healthy sensor's score) at a cost of 0.007 on clean data. It also matters when the fault starts: on a mid-run failure, a 4-part window reacts within a part, while the default 16 needs 7 (`scripts/fault_stream.py`). A sequential test (`fit --fault-test`, conformal martingales applied to the health signal) replaces the hand-set window: on 47 conditions it did not see while its settings were chosen, it notices in 3 parts, lifts the AUROC after the fault from 0.788 to 0.801 and bounds false switch-offs on exchangeable streams. It catches fewer defects at the same threshold (58% against 62%).

**Letting a repaired sensor back in** ([docs/prereg_recovery.md](docs/prereg_recovery.md), `scripts/recovery_streams.py`): a flag from the sequential test used to stay up until a person reset it. A second conformal martingale with the null hypothesis reversed (*the sensor is still broken*) now lets a repaired sensor back in, with its own bound on false recoveries (`conformal.RecoveryTest`, `conformal.SensorGate`; `factorylens fit --fault-test` uses both). The method and four pass/fail criteria were committed before the test saw any MVTec 3D-AD data, and all four are met on the 47 conditions not used to set it: AUROC after a repair rises from 0.815 to 0.862 against the latching test (p = 0.002), the median recovery delay is 4 parts, false recoveries stay at 1.4% against a bound of 5.7%, and AUROC during the fault is unchanged. A 16-part window recovers as well, but flags a healthy sensor more than twice as often.

![AUROC in the clean, broken and repaired thirds of a stream, and how often each switching rule is wrong](docs/figures/recovery.png)

**Does it depend on the backbone?** (`scripts/backbone_check.py`, severity 3, not pre-registered): with a self-supervised DINO ViT-S/8 in place of the WideResNet (`--arch dino_vits8`), early fusion is just as fragile (below the healthy sensor on 8 of 12 corruptions). But DINO's features degrade less under RGB faults, late fusion already reaches 0.792 instead of 0.751, and the gain of reliability fusion over it shrinks from +0.035 (p = 0.049) to +0.009 (p = 0.23). Reliability fusion is still the best model under RGB faults with either backbone; how much it adds is backbone-specific.

**Follow-up checks** (v1.4.0, not pre-registered):
- **Other backbone.** With DINO, the recovery test passes all four pre-registered criteria again: +0.028 AUROC after a repair (p = 0.002), and 1.4% false recoveries against a bound of 5.6%.
- **Settings.** Results hold for recovery bets from 0.2 to 0.5 and for A = 1000 or 10000 (`scripts/recovery_sensitivity.py`).
- **Hysteresis.** A rule that switches after four parts in a row matches the AUROC. But it makes about twice the false switch-offs and four times the false recoveries, with no bound.
- **Faults that grow.** When a fault grows step by step (`scripts/drift_streams.py`), late fusion's AUROC drops to 0.733 while the test pair keeps 0.795 (p = 0.002), with 17% false alarms instead of 69%.
- **Faults the test misses.** Tilt and misregistration go unnoticed, but they are also the two faults that leave late fusion unharmed.

**A learned detector** (v1.5.0, [docs/prereg_crossmodal.md](docs/prereg_crossmodal.md), `scripts/cfm_kaggle/`): the original crossmodal feature mapping code (CFM), whose maps each depend on both sensors, was run on all ten categories under the same faults, with expectations stated in advance. Clean image AUROC is 0.940 against the published 0.954, and with no point cloud it cannot run. All four expectations held: it falls below the healthy sensor for 9 of 11 corruptions, and the health signal notices most faults. As registered it could not say which sensor broke: under 3D faults the camera-side map lifts more on 95% of noticed parts. A follow-up, stated in advance and run on severities that had not been scored ([docs/prereg_crossmodal_scale.md](docs/prereg_crossmodal_scale.md), `scripts/crossmodal_scale.py`), found the cause: the 3D-side map varies far more between clean parts, so standard deviations hide its lift. Compared by their ratio to the clean mean, the maps name the broken sensor on 84% of parts under camera faults and 75% under 3D faults (89% at severity 5, 35% at severity 1).

**What the health signal guarantees** (v1.6.0, report Section 4.5, `scripts/health_theory.py`, functions in `factorylens.guarantees`, checked by simulation in `tests/test_guarantees.py`): if healthy parts are exchangeable with the validation parts, a single part looks broken with probability 1/(n+1), and a 16-part median window with a combinatorially smaller probability (about 3 in 10,000 for the camera). The same argument tests exchangeability per category, and shows the lift a map needs before a fault is visible: 16% for CFM's camera-side map, 134% for its 3D-side map, which is why weak 3D faults hide there. When healthy test parts drift from the validation parts, only an upward drift costs, by at most the one-sided Kolmogorov distance between the two (`scripts/exchangeability_shift.py`).

**A second dataset** (v2.0.0, [docs/prereg_eyecandies.md](docs/prereg_eyecandies.md), `scripts/eyecandies.py`, report Section 4.9): the benchmark ran unchanged on Eyecandies, ten synthetic candy classes, at severity 3 with 50 test parts per class, after five expectations were committed. Four held, one did not. Early fusion falls below the healthy sensor on 8 of 12 conditions; reliability fusion is within 0.0002 of late fusion on clean data; under camera faults it alarms on 26% of good parts against 95% for late fusion, fewer on all ten classes; the exchangeability test rejects in 1 of 20 channels. Its ranking gain over late fusion did not replicate (+0.001, p = 0.695): there late fusion already stays within 0.004 of the healthy sensor under camera faults, so only the threshold is left to fix. Eyecandies' licence is not stated, so only scores and result files are shared.

![A growing camera fault: the test pair switches the camera off at once, late fusion's scores climb with the severity](docs/figures/drift_stream.png)

**From scores to alarms** ([src/factorylens/conformal.py](src/factorylens/conformal.py), split-conformal thresholds from the validation normals): on clean data the false alarm rate matches the target (9% for a 10% target). But with about 30 normal parts per category, a single calibration set can land anywhere between 3% and 20%. And with thresholds set on clean parts, a corrupted RGB camera makes late fusion alarm on 94% of normal parts, while reliability fusion stays at 19% and still catches as many defects as the healthy sensor.

**Cost on a CPU** ([docs/latency.md](docs/latency.md)): about 150 ms per part on a laptop CPU, peak 1.5 GB, with the 3D features (FPFH) the largest stage. Threads and the GPU change little. Keeping 1% of the training patches in the memory banks instead of 10% cuts the search from 38 to 5 ms with the same mean AUROC (0.878 vs 0.876), and `factorylens fit --coreset-ratio` exposes it. Laptop numbers, not edge hardware.

Findings from the data itself, each with the script that produces it:

- **The obvious multimodal dataset is confounded with time.** In Future Factories, almost every anomalous cycle in the camera period comes before every normal one, and elapsed time alone gives an AUROC of 0.986 (`scripts/ff/confound_check.py`). That is why the main study uses MVTec 3D-AD.
- **The 3D sensor is often blind exactly at the defect.** On bagel, cookie and peach, 12–13% of defect pixels have no 3D point (`scripts/eda_mvtec3d.py`). Only the camera can see those.
- **Normal and defective test images differ in lighting.** On cable_gland, the brightness of the *background* alone separates normal from defective test images perfectly; on cookie the whole image does so at 0.98 (`scripts/check_acquisition_confound.py`). It turned up because JPEG compression made single categories swing between AUROC 0 and 1. Equalising every image's brightness barely changes the detectors' scores (RGB 0.800 → 0.803), so they are not using it; on cookie it was costing RGB 0.08 (`scripts/lighting_control.py`).
- **A standard preprocessing threshold deletes defects on thin objects.** BTF's 5 mm background cut removes 38% of the annotated defect pixels on dowel. This repo uses 2 mm (`scripts/check_background_removal.py`).
- **A sensor shortcut that flips sign across days.** In the FF robot data, R01's gripper load separates normal and missing-part cycles on day 1, but only because it drifts, and on day 2 the relationship reverses. R03 shows the real signature of a missing nose cone on both days (`scripts/ff/figures.py`).
- **A detector on every robot signal is worse than guessing.** Trained on day-1 normal cycles and tested on day 2, a forecast-residual detector over all four robots scores 0.33, because the drift outweighs the fault. The same detector on R03 alone scores 0.85, and 0.81 with the days swapped. Time of day scores 1.0 on both test days, so every result is checked against it (`scripts/ff/detectors.py`).
- **A perfect score from the clock, and the explanation that exposes it.** A classifier that only sees the time of day scores 1.000 on the test day, because both days ran the missing-part block in the afternoon. For a sensor-only classifier, impurity importance and SHAP both point at the drifting R01. Only permutation importance of held-out AUROC points at R03, the robot that handles the nose cone (`scripts/ff/explain.py`).
- **A logging gap that looked like drift.** R01's joint angles read exactly 0 for the whole day-1 normal block. Left in, they made a perfect label leak and a fake joint drift, which an earlier version of the data card reported. They are now masked when the data is loaded.

![label blocks over time and the period with camera images](docs/figures/ff_timeline.png)

## Usage

```bash
uv run factorylens data check data/raw/mvtec3d --deep   # counts, file pairing, sizes
uv run factorylens data prepare data/raw/mvtec3d        # cached 224 px samples, ~1 min
uv run factorylens data kshot                           # rewrite configs/kshot.json
uv run factorylens ff blocks                            # FF label blocks and day split
uv run factorylens rgb run --category bagel             # PatchCore on one category
uv run factorylens results table results/rgb            # mean metrics over result files
uv run python scripts/make_results_tables.py            # regenerate docs/results.md
uv run factorylens sweep                                # 4 detectors x k-shot x seeds
uv run factorylens robustness                           # every model on FactoryLens-C
```

To use a fitted model on new parts, see [docs/inference.md](docs/inference.md) and the [model card](docs/model_card.md):

```bash
uv run factorylens fit --category bagel                 # -> models/bagel.pt (with alarm threshold)
uv run factorylens inspect models/bagel.pt part.png part.tiff
uv run factorylens serve models/bagel.pt                # HTTP API, needs: uv sync --extra 3d --extra serve
uv run factorylens demo                                 # Gradio demo, needs: uv sync --extra 3d --extra demo
```

The demo ([docs/demo.md](docs/demo.md)) breaks a sensor halfway through a simulated run and shows the weights and alarms part by part. A precomputed version runs on Hugging Face: [huggingface.co/spaces/bora2005/factorylens](https://huggingface.co/spaces/bora2005/factorylens) (MVTec 3D-AD derivatives, CC BY-NC-SA 4.0, non-commercial).

## Setup

Needs [uv](https://docs.astral.sh/uv/) and Python 3.11+.

```bash
make install   # creates .venv with the 3D features, installs pre-commit hooks
make check     # lint, type check, tests with coverage
make tables    # regenerate every table and number in the paper and report from results/
make numbers   # list numbers in the README, project page and paper that the report lacks
```

`uv sync` replaces what is installed, so name all the extras you need in one command. open3d needs a system library first: `brew install libusb` on macOS, `sudo apt-get install libegl1 libgl1 libgomp1` on Debian or Ubuntu.

## Data

Download instructions are in [docs/data.md](docs/data.md). The code downloads public datasets; nothing is redistributed here. The same page has counts, a data card and the figures.

- [MVTec 3D-AD](https://www.mvtec.com/company/research/datasets/mvtec-3d-ad) (CC BY-NC-SA 4.0), the main benchmark
- [Eyecandies](https://eyecan-ai.github.io/eyecandies/) (licence not stated), a synthetic second benchmark, downloaded only on Kaggle; only scores and result files are shared here
- [Future Factories analog dataset](https://www.kaggle.com/datasets/ramyharik/ff-2023-12-12-analog-dataset) (CC BY-SA 4.0), used for a smaller sensor-only study

## Citing

For the paper, cite the preprint: B. I. Bayrakci, *When One Sensor Breaks: Reliability-Aware RGB + 3D Anomaly Detection, a Corruption Benchmark and Calibrated Alarms*, 2026, [doi:10.5281/zenodo.25547664](https://doi.org/10.5281/zenodo.25547664). If you use the code or FactoryLens-C, please cite the release; GitHub's "Cite this repository" button gives the entry from [CITATION.cff](CITATION.cff). Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## License

Code is MIT. The datasets keep their own licences. Figures in the paper and in docs/figures that show MVTec 3D-AD images are derived from it and stay under CC BY-NC-SA 4.0.
