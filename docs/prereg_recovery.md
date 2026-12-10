# Pre-registration: letting a repaired sensor back in

Written 2026-12-10, before the recovery test has seen any MVTec 3D-AD data. The data
was being re-downloaded while this was written, and the saved scores the experiment
needs did not exist on this machine. Settings, streams and pass/fail criteria below
are fixed; if a result misses them it is reported as a miss.

## The problem

`conformal.FaultTest` flags a sensor once its health signal stops looking like the
validation parts, and a flagged sensor gets weight 0 until a person resets it. In the
report this latch is the main cost of the sequential test: a healthy sensor ends up
switched off in 3.7% of streams, and a sensor that is repaired (a lens cleaned, a
cable re-seated) never comes back on its own.

## The method

After a flag, a second conformal test martingale watches the same health signal, with
the null hypothesis reversed: *the sensor is still broken*. Its reference bag is the
health values seen since the flag, and only values that are small compared with them
count as evidence. Under that null the values after the flag are exchangeable, the
p-values are uniform, and the Shiryaev-Roberts statistic with the same power bet gives
the same guarantee as the fault test: a false recovery within t parts has probability
at most t / A.

When the recovery test crosses A, the sensor gets weight 1 again and a fresh fault
test starts from the original validation values. So the sensor alternates between two
tests, each with its own bound.

Settings: epsilon = 0.1 and A = 1000, the values already fixed for the fault test. The
recovery test adds no new setting.

## Streams

Test parts of each category in a random order, split into three equal segments:
clean, then corrupted, then clean again (a fault that is repaired). Corrupted parts
come from the corrupted run of the same parts, so labels and part mix match on all
sides. Every corruption at every severity, 20 random orders per condition, 10
categories. The same orders are also run as clean then corrupted (no repair) to measure
false recoveries.

Detectors compared: late fusion, the 16-part window, the latching sequential test, and
the sequential test with recovery, all with the thresholds used in the report.

## Hypotheses and pass/fail criteria

Category means first, then a two-sided Wilcoxon signed-rank test over the ten
categories, as everywhere in this project.

- **R1, main.** On the final clean segment, image AUROC with recovery is higher than
  with the latching test. Pass: mean difference > 0 and p < 0.05.
- **R2.** Among streams where the fault was flagged, the median number of parts from
  the repair to the sensor's weight returning to 1 is at most 10.
- **R3.** In clean-then-corrupted streams (no repair), the share of streams where the
  broken sensor is let back in while still broken is at most the bound t / A, with t the
  number of corrupted parts after the flag, averaged over streams.
- **R4, no harm.** On the corrupted segment, image AUROC with recovery is not lower
  than with the latching test by more than 0.005 (mean over categories).

Secondary, no pass/fail: share of streams that end with a healthy sensor switched off,
false alarms and defects caught on each segment, and the same numbers per corruption.

The five conditions the fault test's settings were prototyped on are marked, and the
results are reported with and without them.

## Amendment, 2026-12-10, still before any MVTec data

The first unit tests, on synthetic streams (normal values, a fault that shifts them,
then a repair), showed that the recovery test with epsilon = 0.1 often never fires.
Repaired values join its reference bag, so only the first few are far below it; after
that their p-values look ordinary again, and a bet as sharp as epsilon = 0.1 cannot add
up the short run of evidence. Over 200 synthetic repairs after 37 broken values, with
A = 1000:

| fault size (sd) | epsilon 0.1 recovered | epsilon 0.3 recovered | epsilon 0.3 median delay |
|---|---|---|---|
| 2 | 32% | 100% | 6 |
| 3 | 56% | 100% | 4 |
| 5 | 68% | 100% | 3 |

False recoveries on still-broken synthetic streams with epsilon 0.3 were 2%, under the
3.7% bound. The recovery test therefore uses **epsilon = 0.3**; the fault test keeps
0.1, and A = 1000 for both. This is the only change; streams, detectors and criteria
R1-R4 are as above. The choice was made on synthetic data only, which is why it is
allowed here, and it is reported in the results.
