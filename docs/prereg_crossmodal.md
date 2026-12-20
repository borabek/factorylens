# Prediction before running: the health signal on a crossmodal detector

Written 2026-12-16, before any crossmodal detector has been fitted or scored on this
machine. This is a stated expectation, not a full pre-registration. The settings are
fixed below, and the result is reported whether it matches or not.

## Why

Every detector in the paper keeps a separate memory bank, and so a separate anomaly
map, for each sensor. The health signal reads each map's background level, so it can
say which sensor broke. A reviewer will ask whether this carries over to learned
detectors. The report's conclusion already predicts that it does not, fully, for
detectors that predict one sensor from the other (crossmodal feature mapping,
Costanzino et al., CVPR 2024): every map depends on both sensors.

## Detector

A reimplementation in the spirit of crossmodal feature mapping, on this project's
own features (WideResNet-50 layers 2+3 and FPFH, 28 x 28 patches). It does not use
the original's DINO and Point-MAE features, so its absolute numbers are not the
paper's.

- Two MLPs, fitted on the foreground patches of the clean training parts:
  - RGB -> 3D, with 2 hidden layers of 512 units and GELU.
  - 3D -> RGB, with the same shape.
  - Loss: 1 - cosine similarity. Adam, learning rate 1e-3, 30 epochs, batch 4096,
    seed 0.
- Maps:
  - `d3d`: the cosine distance between the 3D features predicted from RGB and the
    real 3D features.
  - `d2d`: the same distance for RGB features predicted from 3D.
  - The fused map is d3d x d2d.
  - All three maps are 0 off the object, upsampled and blurred as in PatchCore.
- Image score: the maximum of a map.
- Conditions: clean, every corruption at severity 3, and both missing sensors.
  These are the 13 conditions of the backbone check.

## Expectations

- **E1:** clean image AUROC of the fused map lies between the 3D detector alone
  (0.793) and early fusion (0.909).
- **E2:** under faults, the crossmodal detector is fragile like early fusion. Its
  mean AUROC under RGB corruptions and under 3D corruptions is below the healthy
  sensor alone for most corruptions.
- **E3, main:** the health signal (25% quantile of a map over the object, in SDs
  beyond the worst validation part) still says *that* a sensor broke. Over corrupted
  parts, max(u_d2d, u_d3d) > 0 on most parts for most corruptions.
- **E4:** it cannot say *which* sensor broke. Under RGB faults and under 3D faults,
  the same map lifts more, or both lift alike. So "the map named after the target
  sensor lifts more" picks the broken sensor at no better than chance on at least
  one of the two sides.

If E3 fails, the health signal does not carry over to crossmodal detectors at all.
If E4 fails, the detector does say which sensor broke, and the conclusion in the
report is wrong. Either result is reported.

## Outcome, 2026-12-16: stopped before the main check

The reimplementation was fitted and scored on the first category only (bagel).
- Its clean image AUROC was 0.700 (d3d 0.609, d2d 0.337, below chance).
- On the same category, the FPFH memory bank alone reaches 0.845, the RGB one 0.894
  and late fusion 0.925.
- A probe that standardised both feature sets on the training patches gave 0.715.

A detector weaker than either single sensor is not a credible stand-in for crossmodal
feature mapping, so E1 already fails. E2 to E4 would then say something about this
implementation, not about the method. Tuning it further on test parts would turn the
check into a fit to the data, so it was stopped here, and no further category was
scored.

Correction, same day: the original code had already been run on this laptop for
criterion C3 of the report. It reached 0.962 on bagel against a pre-set bar of 0.964,
at about 2.5 hours of training per category, and that working copy was later deleted.
A fair test of E3 and E4 therefore needs the original code downloaded again and run
on all ten categories, roughly a day of laptop time, with the user's approval. Until
then the paper keeps the claim as a stated, untested expectation.

## Amendment, 2026-12-16: the original code, before it is run

Written before the original code has been run on this project's faults. The
expectations E2 to E4 stay as stated above; only the detector, the first check and the
rule for E4 change.

**Detector.** The authors' code (CVLAB-Unibo/crossmodal-feature-mapping, commit
63288af), with its DINO ViT-B/8 and Point-MAE features and its own preprocessing. Each
category is trained by the original `cfm_training.py` (50 epochs, batch 4), unchanged
except that logging is switched off. It runs on a Kaggle GPU, not on the laptop.

**Scoring.** A small driver computes exactly the maps of the original
`cfm_inference.py`: `d3d` and `d2d` are the per-patch distances between predicted and
real features, zero off the object; the fused map is their product, blurred by the
original box filters; the image score is the original one. The driver adds:
- the faults, applied to the detector's 224-pixel input with the FactoryLens-C
  functions (severity 3, seed 0, the same random draw per part as in the paper);
- the health signal, the 25% quantile of `d2d` and of `d3d` over the object, in SDs
  beyond the worst validation part, fitted on the clean validation split.

**Conditions.** Clean, the ten corruptions at severity 3, and both missing sensors. If
the detector cannot run at all without a point cloud, that is recorded as a result,
not worked around.

**E1 (replaces the first check).** Mean clean image AUROC over the ten categories
within 0.02 of the published 0.954. If it misses, the reproduction is reported and the
fault results are reported with that caveat.

**E4, rule.** Over corrupted parts where max(u_d2d, u_d3d) > 0, the map named after
the broken sensor (`d2d` for RGB faults, `d3d` for 3D faults) has the larger u on at
most 60% of parts, on at least one of the two sides. Then E4 holds.

**Deviations, added before any result.** Neither changes what is computed.
- *Memory.* The original training step does not fit a 16 GB T4 at batch 4: it ran out
  of memory on the first batch, with and without PyTorch's expandable memory setting.
  The step now runs the two MLPs one part at a time, only on patches with 3D features,
  and back-propagates each part's summed cosine similarity divided by the valid patches
  in the whole batch. This gives the same gradient as the original. On random inputs
  the gradients agreed to 1.5e-8 and the losses to 6e-8. The optimiser still steps
  once per batch of 4.
- *Preprocessing.* The original preprocessing (plane removal and clustering with
  Open3D) took 87 minutes for one category on Kaggle, so it runs first in separate
  CPU sessions, unchanged. They save each cloud as the original loader resizes it
  (224 x 224, nearest neighbour), and the GPU run reads those clouds back. A nearest
  resize from 224 to 224 is the identity, so the detector sees the same input.

## Outcome (original code, ten categories)

Run on Kaggle (2x T4), 17 December 2026. Scores are in `results/crossmodal/`, and
`scripts/crossmodal_check.py` writes `results/analysis/crossmodal_check.csv` and
`crossmodal_per_condition.csv`.

*Run note.* All eight categories of the second run trained for the full 50 epochs, but
in each GPU worker a second call to the scoring function in the same process stopped
with a CUDA illegal-memory-access error. The saved checkpoints were therefore scored
again, each category in its own process, with the same code. Peach and potato, which
had been scored in the first run, came out identical (largest difference 0).

- **E1 holds.** Mean clean image AUROC 0.940 over the ten categories, 0.014 below the
  published 0.954 (range 0.856 cable gland to 0.994 bagel).
- **xyz_missing could not run.** The detector needs a point cloud for every patch, so
  with no cloud every part fails. This is recorded as a result, not worked around.
- **E2 holds.** Mean AUROC falls below the healthy sensor alone for 9 of 11 corruptions.
  The two exceptions are brightness (0.936) and tilt (0.938). Occlusion (0.485) and
  rgb_missing (0.523) are near chance.
- **E3 holds.** max(u_d2d, u_d3d) > 0 on most corrupted parts for 8 of 11 corruptions.
  Brightness (30%), holes (31%) and tilt (15%) are noticed on fewer than half. On clean
  test parts the signal is above 0 on 13% of parts, mostly from bagel (53%).
- **E4 holds.** On noticed parts, the map named after the broken sensor lifts more for
  RGB faults on 99.8% of 6231 parts, but for 3D faults on only 4.6% of 2997 parts. Under
  3D faults the RGB-side map lifts more, so "the larger map names the broken sensor"
  blames the camera for nearly every 3D fault.

*Later (2026-12-20):* a check on unseen severities (`docs/prereg_crossmodal_scale.md`) shows that the last point comes from how the health signal is scaled. Compared by their ratio to the clean validation mean, the two maps name the broken sensor on 84% of parts under RGB faults and 75% under 3D faults.
