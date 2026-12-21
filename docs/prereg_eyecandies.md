# A second benchmark: Eyecandies

Written on 2026-12-20, before any detector has scored any Eyecandies part. Only a smoke
test has run, which downloads one class and reports its file layout and whether the
background removal finds an object; it computes no anomaly score and reads no label.

## Why

Every result so far is on MVTec 3D-AD, ten categories from one sensor setup. Eyecandies
(Bonfiglioli et al., ACCV 2022) is a second paired RGB + depth benchmark: ten classes of
synthetic sweets rendered with controlled lighting, with defects in colour, bumps, dents
and normals. It is synthetic, so it does not test real sensor faults; it tests whether the
conclusions survive a different set of objects, a different renderer and different
statistics. The dataset's licence is not stated by its authors; only scores derived from
it are published here, not images.

## Data (fixed now)

- All ten classes. The global-lighting image (`image_5`) as RGB; depth de-normalised
  with each sample's `info_depth` file and back-projected with the authors' focal length
  (711.11 px, principal point at the image centre) to an organised xyz map in metres.
- Training: the first 300 training samples per class by file name (MVTec 3D-AD has 265
  on average). Validation: all 100. Test: the 50 public test samples (25 good, 25 bad),
  the only ones with labels. The private test set is not used.
- Preprocessing, detectors, corruptions and all settings exactly as for MVTec 3D-AD in
  FactoryLens v1.6.0. If the plane-based background removal fails on this data (the smoke
  test decides, from foreground shares alone), the change and its reason are recorded in
  an amendment below before any detector runs.
- Conditions: clean, the ten FactoryLens-C corruptions at severity 3, and a missing
  camera and a missing point cloud: 13 conditions, seed 0, as in the crossmodal check.
- Models: RGB, FPFH, balanced early fusion, late fusion, reliability fusion (per part and
  with the 16-part window), as in `factorylens.robustness`.

## Expectations

Each is judged on the ten classes. "Healthy sensor alone" is the clean AUROC of the
sensor that is not corrupted.

- **Y1 (fragility).** Early fusion falls below the healthy sensor alone on at least 7
  of the 12 corruption conditions (MVTec 3D-AD: 9 of 12).
- **Y2 (the health signal helps).** Pooled over the five camera corruptions, reliability
  fusion with the 16-part window beats late fusion on mean AUROC and on at least 7 of
  10 classes.
- **Y3 (no cost when nothing is wrong).** On clean data, reliability fusion with the
  window is within 0.005 of late fusion's mean AUROC.
- **Y4 (decisions).** With split-conformal thresholds at alpha = 0.1 from the clean
  validation parts, pooled over the five camera corruptions, reliability fusion with the
  window raises fewer false alarms on good parts than late fusion on at least 7 of 10
  classes.
- **Y5 (the guarantee).** On clean good test parts, the exact exchangeability test of
  report Section 4.5 (at least k of m parts beyond all validation parts) rejects, after
  Holm's correction over the 20 sensor channels, in at most 2 channels.

## Limits known in advance

Fifty test parts per class make each class's AUROC coarse (25 good parts give false
alarm rates in steps of 4%). Results are reported per class and pooled, and a failed
expectation is reported as failed.

## Amendments

1. 2026-12-20, from the smoke test, before any detector ran. Depth is stored as 16-bit
   PNG with its range under `normalization` (`min`, `max`, metres) in `info_depth.yaml`;
   the test masks are `NNN_mask.png`, and a test part counts as defective when its mask is
   not empty. On twelve validation parts of Confetto the plane-based background removal
   keeps the whole candy every time, with a stable foreground share (0.43 to 0.47), but
   also keeps the side rails and back wall of the rendered conveyor. Keeping only the
   largest connected component does not separate them (it is one component in 9 of 12
   parts, and cuts the candy off in the other 3), so preprocessing stays exactly as for
   MVTec 3D-AD. The extra foreground is static scene structure, the same in every part;
   it dilutes the background level that the health signal uses, which if anything
   makes faults harder to notice. Decided from foreground shares and masks of
   validation parts alone, with no score or label.
2. 2026-12-21, before the remaining classes ran. Google Drive refused the public
   archives of seven classes for a day ("too many accesses"), so only Candy Cane,
   Chocolate Cookie and Hazelnut Truffle came from the authors' links. The other seven
   are taken from a public copy of the same archives on Hugging Face
   (`myzhaozzz/Eyecandies`). To check that the copy is unaltered, Hazelnut Truffle is run
   a second time from it, and its results must match the run from Drive exactly; if they
   do not, the copied classes are reported separately. Nothing else changes, and no
   score of the three finished classes was looked at before this was decided.
