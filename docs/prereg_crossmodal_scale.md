# Why the health signal blames the camera under CFM: a check on unseen severities

Written on 2026-12-19, after the crossmodal check (`docs/prereg_crossmodal.md`) and
before any score at severities other than 3 exists. The CFM checkpoints are the ones
trained for that check; nothing is retrained.

## What was seen first (exploratory, severity 3)

The registered check found that under 3D faults the camera-side map (`d2d`) has the
larger health value u on 95% of noticed parts. Looking at the same scores afterwards:

- In raw terms the 3D-side map moves at least as much under 3D faults. The median part's
  25% quantile, divided by the mean over clean validation parts, is 2.25 for `d3d`
  against 1.43 for `d2d` under depth noise, and 1.54 against 1.22 under quantisation.
- But on clean validation parts the 25% quantile of `d3d` varies far more: its
  coefficient of variation is 0.27 to 0.46 per category, against 0.04 to 0.14 for
  `d2d`. u counts standard deviations, so the same relative lift is worth far fewer
  for `d3d`.
- Comparing the two maps by their ratio to the clean validation mean instead of in
  standard deviations, the map named after the broken sensor is larger on 70.9% of
  noticed parts under RGB faults and 76.6% under 3D faults.

So the conclusion "the signal says that a sensor broke but not which" may come from
how the signal is scaled, not from CFM. That reading was chosen after seeing the data,
so it is tested here on data it has not seen.

## Data

The same ten categories, checkpoints and code, scored at severities 1, 2, 4 and 5 of
the ten graded corruptions (rgb_missing and xyz_missing have one level and are left
out), with seed 0. Clean validation parts are scored again for the reference.

## Rules (fixed now)

- u per part and map exactly as in `scripts/crossmodal_check.py`. A part is *noticed*
  if max(u_d2d, u_d3d) > 0, as before.
- *SD rule*: the broken sensor is the one whose map has the larger u.
- *Ratio rule*: the broken sensor is the one whose map has the larger ratio of the
  part's 25% quantile to the mean over clean validation parts of that category.
- For each rule, the share of noticed parts where it names the broken sensor, per
  side (RGB faults, 3D faults), pooled over the four severities and ten categories.
  Balanced accuracy is the mean of the two shares.

## Expectations

- **S1 (the registered result replicates):** the SD rule names the broken sensor on at
  most 60% of noticed parts on at least one side.
- **S2, main:** the ratio rule names the broken sensor on more than 50% of noticed
  parts on both sides, with balanced accuracy at least 0.65.
- **S3:** the ratio rule's balanced accuracy is higher than the SD rule's on at least 7
  of the 10 categories.

If S2 fails, the severity-3 observation does not carry over, and the conclusion of
the crossmodal check stands as written. If S2 holds, the report says that CFM's maps
do carry which sensor broke, and that the health signal as scaled hides it. Either
result is reported.
