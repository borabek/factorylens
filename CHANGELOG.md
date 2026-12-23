# Changelog

## 2.0.4 (2026-12-23)

Wording only. The paper, the experiments and the result files are unchanged.

- The report's threats to validity still called the health signal on learned detectors an open question; it now says what the crossmodal test showed and what was not tested. One cross-reference is fixed.
- The README describes the 990 data-efficiency runs exactly, and `docs/results.md` states the 0.01 margin behind its counts of corruptions below the healthy sensor.

## 2.0.3 (2026-12-23)

- The paper has its own archive record as a preprint, doi:10.5281/zenodo.25547664. The paper, README, project page and `CITATION.cff` link to it; 10.5281/zenodo.23764784 stays the DOI of the software.
- Author details: contact email and ORCID iD, and the family name is given as Bayrakci everywhere.

## 2.0.2 (2026-12-22)

Corrections to the paper and report. No experiment or result file changes.

- Keeping a 5% false alarm target within two points on either side, nine times out of ten, takes 305 normal parts, not 32. `conformal.min_calibration` only checked the upper side, and stopped at a calibration size where the threshold happens to be strict; it now checks both sides, and the test simulates calibration sets.
- The 3% to 20% range of the false alarm rate is for the median category (29 validation parts), not for all sizes from 22 to 42.
- The paper's abstract states the condition for the 1/(n+1) guarantee, equalising the lighting changes mean AUROC by less than 0.01 (early fusion by 0.0065, so "at most 0.006" was wrong), and arXiv references print their identifiers.

## 2.0.1 (2026-12-22)

Corrections from a check of every document before submission, and the recovery test in the inspector.

- `factorylens fit --fault-test` now uses the recovery test as well (`conformal.SensorGate`): a flagged sensor comes back once it looks repaired, with its own bound on false recoveries. `--latch` keeps the old behaviour, and model files fitted before 2.0.1 keep latching. `GET /status` says which test is running for each sensor.
- The README said reliability fusion beats late fusion significantly on blur and JPEG; those were uncorrected tests, and after Holm's correction no single corruption's difference survives. The evidence is the pooled comparison (+0.025, p = 0.014), as the report says. `docs/results.md` now gives the Holm-corrected result next to the raw one.
- The report's conclusion said two hypotheses were refuted; one was (H2), and three pre-set bars were missed. A stale sentence about uncorrected tests in an earlier paper is reworded.
- Early fusion on clean data is 0.909 everywhere (it was 0.910 in some places; both are 0.9095 before rounding).
- The paper's abstract mentions the Eyecandies replication, the guarantee check says that the excess over the bound is not significant, and a missing space ("0.873and") is fixed.
- README lists Eyecandies under data; the inference notes, architecture notes and model card describe the recovery test.

## 2.0.0 (2026-12-22)

- The guarantees of report Section 4.5 are in the package (`factorylens.guarantees`) and checked by simulation in `tests/test_guarantees.py`; `scripts/health_theory.py` and `scripts/exchangeability_shift.py` use them, with unchanged outputs.
- `scripts/check_numbers.py` (`make numbers`) lists numbers in the README, project page and paper that the report does not contain; `make tables` regenerates every generated table and number.
- The report gives crossmodal feature mapping its own subsection and ties the balanced early fusion of the reproduction to the robustness benchmark; the paper and project page add the guarantees and the crossmodal result.
- A second benchmark, Eyecandies (report Section 4.9, `docs/prereg_eyecandies.md`, `scripts/eyecandies.py`, results in `results/eyecandies` and `results/analysis/eyecandies_*.csv`). Five expectations were committed before any detector ran, with two amendments recorded before any score was looked at. Four held: early fusion falls below the healthy sensor on 8 of 12 conditions; reliability fusion is within 0.0002 of late fusion on clean data; under camera faults it alarms on 26.3% of good parts against 95.4% for late fusion, fewer on all ten classes; the exchangeability test rejects in 1 of 20 channels. One failed: the ranking gain over late fusion under camera faults is +0.001 [-0.020, +0.020], better on 6 of 10 classes (p = 0.695), because late fusion there stays within 0.004 of the healthy sensor.

## 1.6.0 (2026-12-20)

- Where exchangeability fails and what it costs (report Section 4.5, `scripts/exchangeability_shift.py`, exploratory). Between validation and healthy test parts the health signal is shifted in 4 of 20 sensor channels after Holm's correction, the image scores in 1 of 20, mostly in different places. A new proposition bounds the cost: an upward shift loosens the 1/(n+1) guarantee by at most the one-sided Kolmogorov distance, a downward shift not at all, so carrot and cookie cost nothing and rope does. A rule using one sensor as a witness for the other was considered and not pursued, with the reasons in the report.
- What the health signal guarantees (report Section 4.5, `scripts/health_theory.py`). Under exchangeability a healthy sensor's single part lies beyond the validation range with probability exactly 1/(n+1) (at most 2/(n+1) for the 3D sensor), and a 16-part median window with at most C(16,8)/C(n+16,8), about 3e-4 for the camera with 22 validation parts. The same argument gives an exact test of exchangeability per category; it rejects the potato camera and the rope point cloud before correction, neither after. The signal written relative to its validation mean shows the lift a map needs before a fault is noticed: 16% for CFM's camera-side map, 134% for its 3D-side map.
- Why the health signal blamed the camera under CFM (`docs/prereg_crossmodal_scale.md`, `scripts/crossmodal_scale.py`). The 3D-side map lifts at least as much under 3D faults but varies about seven times more between clean parts relative to its level, so a signal in standard deviations hides it. Stated in advance and tested on severities 1, 2, 4 and 5, which had not been scored: compared by their ratio to the clean validation mean, the two maps name the broken sensor on 84.4% of noticed parts under RGB faults and 75.3% under 3D faults (balanced accuracy 0.798 against 0.537), better on all ten categories. Weak 3D faults and tilt are still not told apart.

## 1.5.0 (2026-12-19)

- The original crossmodal feature mapping code (CFM) was run on all ten categories under FactoryLens-C faults, with expectations stated in advance (`docs/prereg_crossmodal.md`). Clean image AUROC is 0.940 against the published 0.954, and it cannot run with no point cloud. All four expectations held: below the healthy sensor for 9 of 11 corruptions; the health signal lifts on most parts for 8 of 11; and it cannot say which sensor broke, since under 3D faults the 3D-side map lifts more on only 4.6% of noticed parts. Kaggle code in `scripts/cfm_kaggle/`, scores in `results/crossmodal/`, evaluation in `scripts/crossmodal_check.py`.
- The project page shows the follow-up checks of 1.4.0 and the growing-fault figure.
- Correction: the report and `docs/prereg_crossmodal.md` now say that the original crossmodal feature mapping code had already been run for criterion C3 (0.962 on bagel against a bar of 0.964), so a fair test means running it again on all categories, not that it cannot run.

## 1.4.0 (2026-12-16)

- Follow-up checks of the recovery test, not pre-registered (`scripts/recovery_sensitivity.py`). Results hold for recovery bets 0.2-0.5 and A of 1000 or 10000; the bet ruled out by the amendment (0.1) recovers on only half of flagged streams. A hysteresis rule matches the AUROC after a repair but makes twice the false flags and more than four times the false recoveries, with no bound; a textbook CUSUM flags a healthy sensor in most streams. During a fault, late fusion ranks parts as well, but alarms on 65% of good parts against 20%.
- The recovery test with the DINO ViT-S/8 backbone (severity 3, `scripts/validation_health.py` for its validation health) meets all four pre-registered criteria again. `recovery_streams.py` gains `--severity` and `--tag`.
- Growing faults (`scripts/drift_streams.py`, exploratory): a clean half, then severities 1 to 5 in equal blocks. Late fusion's AUROC drops to 0.733 because its scores shift by different amounts within the fault; the test pair keeps 0.795 (p = 0.002) with 17% false alarms against 69%. Hysteresis matches the AUROC with 16% false flags against 6%. `scripts/drift_figure.py` draws one such stream.
- The faults the sequential test misses, tilt and misregistration, are also the two that leave late fusion's AUROC and false alarm rate at their clean values; across corruptions, detection rate and damage go together (Spearman -0.68, p = 0.014, exploratory).
- A crossmodal feature-mapping check was planned with stated expectations (`docs/prereg_crossmodal.md`) and stopped after one category: the reimplementation was weaker than either sensor alone, so it could not stand in for the method.
- A generated table of switching rules on streams (`paper/generated/streams.tex`), used in the report.

## 1.3.0 (2026-12-10)

- A sensor switched off by the fault test can come back on its own. `conformal.RecoveryTest` runs a second conformal martingale after a flag, with the null hypothesis reversed (the sensor is still broken), so a false recovery within t parts has probability at most t/A. `conformal.SensorGate` alternates between the two tests. The method and four pass/fail criteria were committed before the test saw any MVTec 3D-AD data (`docs/prereg_recovery.md`), with one recorded amendment made on synthetic data (epsilon 0.3). On streams of clean, corrupted and repaired parts all four criteria are met: AUROC after a repair rises from 0.815 to 0.862 against the latching test (p = 0.002, unseen conditions), the median recovery delay is 4 parts, false recoveries stay at 1.4% against a bound of 5.7%, and AUROC during the fault is unchanged. A 16-part window matches the AUROC after a repair; the tests add stated bounds and fewer false flags. `scripts/recovery_streams.py` reproduces the numbers.
- DINO ViT backbones for the RGB detector (`--arch dino_vits8` or `dino_vitb8`, with the `dino` extra), and `robustness --severity` to run a subset of FactoryLens-C. With DINO ViT-S/8 at severity 3, early fusion is as fragile as with the WideResNet (below the healthy sensor on 8 of 12 corruptions), but late fusion degrades less under RGB faults and the gain of reliability fusion over it shrinks from +0.035 (p = 0.049) to +0.009 (p = 0.23). The paper and report now say that the size of this gain depends on the backbone. `scripts/backbone_check.py` reproduces the comparison.
- All 530 robustness conditions were rescored from freshly downloaded data and match the committed results exactly.
- A PatchCore embedding narrower than `embed_dim` is no longer pooled up to it.
- The report and paper describe both results, and the report adds a criterion (C4) to its table of pre-set criteria.

## 1.2.2 (2026-11-02)

- The paper's conclusion said the reliability signal "can sit on top of learned fusion models". That is untested, and for detectors that predict one sensor from the other it probably can't say which sensor broke, because every map depends on both. The paper now says so.

## 1.2.1 (2026-11-02)

- A negative result in the paper and on the results page: with the camera corrupted, five confirmed-good parts bring false alarms from 18.5% to 13.2% and defects caught from 57.8% to 52.4%, which misses the bar set in advance (at most 12%, at least 55%). The paper's conclusion said confirmed parts "repaired the alarm rate"; that holds for a shift between validation and test parts, not for a broken sensor, and it now says so.
- CI: pull requests run on Linux with all extras, so the FPFH tests run there too, and a broken open3d install fails loudly. macOS has its own workflow after merges and weekly, because GitHub sometimes assigns no runner and cancels the job, which blocked merges.

## 1.2.0 (2026-11-02)

- `fit --fault-test`: an optional sequential test for sensor faults instead of the median window (`conformal.FaultTest`, conformal martingales on the health signal). On 47 conditions it did not see while its settings were fixed, it notices a fault in 3 parts instead of 7 and lifts the AUROC after the fault from 0.788 to 0.801 (p = 0.002). It catches fewer defects at the same threshold, and a flag stays up until a reset. The window stays the default, so published numbers don't move.

Found by testing the installed service end to end, with real scans and with what a broken sensor could send:

- A dead 3D sensor on a raw scan (zeros, NaN or infinite everywhere) made every request fail with a 500, so the window never filled and `sensor_alert` never fired. It now goes through as a part with no points. With one sensor dead throughout, the fused AUROC on raw bagel and tire scans equals the other sensor's alone. The benchmark corrupts preprocessed data, which is why it never hit this; its numbers don't change.
- NaN and infinite values count as missing points, as zeros do.
- `uv sync --extra serve` gave a service whose `/health` said ok and whose `/inspect` always failed, and `--extra demo` gave a demo that couldn't start. The demo extra now brings matplotlib, the docs name the extras needed together, `make install` includes the 3D features, and `serve` and `demo` say what is missing before starting.
- `alpha` outside 0-1 gave a wrong threshold without a word (1.5 alarmed above the median), and `--coreset-ratio 0` was ignored. Both are refused now. `fit` warns when there are too few validation parts for `alpha`, so the model would never alarm.
- Refused instead of answered wrongly: integer depth, parts of the wrong size, a non-uint8 image. A file that isn't a model gets a clear error, and the CLI reports bad files without a traceback.
- `/health` calls the version that fitted the model `fitted_with`.

## 1.1.0 (2026-10-29)

The inspector watches its own reliability on a line.

- `sensor_alert` is `"rgb+3d"` when both sensors look off. Both are still kept at full weight, but the alert no longer stays empty in exactly the case where neither sensor can be trusted.
- `GET /status` checks the alarm rate over the last 100 parts against the range expected from the calibration set (beta-binomial, 99%), so drift in normal parts shows up on a line monitor.
- `Inspector.confirm_good` and `POST /confirm` add a part an operator found good to the calibration set. Every decision now carries a `part` number for this.

## 1.0.0 (2026-10-29)

First release. Everything below was built and evaluated on MVTec 3D-AD, with the Future Factories analog data as a smaller sensor-only study.

**Detectors and fusion**
- PatchCore on RGB, FPFH on point clouds, early fusion (concatenated, with the two halves balanced on the training data) and late fusion.
- Reliability-aware late fusion: a label-free health signal per sensor, judged over the last 16 parts, and a weighted Stouffer combination. Optional extent signal for local corruptions.
- Split-conformal alarm thresholds with a stated false alarm rate.

**Benchmarks**
- A reproduction of Back to the Feature: both single-sensor halves reproduce, the fusion does not, and feature scale explains why.
- A k-shot sweep (1 to all training images, 5 draws) for all four detectors.
- FactoryLens-C: 10 one-sensor corruptions at 5 severities and a missing sensor for each, seeded and shared as code.
- Mid-run sensor failure replay, conformal checks, a lighting control and per-defect modality importance.
- CPU latency and memory: per stage, against coreset size and thread count, plus an ONNX export of the backbone.

**Using a model**
- `factorylens fit / inspect / serve`: one file per product with banks, fusion statistics and the alarm threshold, loaded with `weights_only=True`; optional float16 banks.
- FastAPI service (`/inspect`, `/status`, `/reset`, `/health`) and a Gradio demo. A precomputed version runs as a static Hugging Face Space.
- Model card and a write-up of how the inspector would sit on a production line.

**Paper**
- A workshop-style paper in `paper/`. Every table and every number quoted in the text is generated from the result files, and CI fails if they drift.
