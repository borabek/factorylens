# Original CFM code under FactoryLens-C faults (Kaggle)

Code for the check in `docs/prereg_crossmodal.md`. It runs the original
crossmodal feature mapping code (CVLAB-Unibo/crossmodal-feature-mapping at commit
63288af) on Kaggle with two T4 GPUs.

- `prep_cfm.py`: CPU kernel. Runs the original preprocessing on two categories and
  saves the 224 x 224 clouds as `pc224_<category>.npz`.
- `lowmem_patch.py`: rewrites the original training step to run one part at a time,
  with the same gradient, so batch 4 fits on a 16 GB T4.
- `run_cfm.py`: GPU kernel. Trains on each category (50 epochs, batch 4) and scores
  clean validation parts and test parts under the 13 conditions. The kernel file is
  `lowmem_patch.py` followed by this script with `__CATS__` replaced by a list of
  categories.
- `run_score.py`: the same scoring, from saved checkpoints, one process per category.
- `run_sev.py`: the same, at severities 1, 2, 4 and 5 (`docs/prereg_crossmodal_scale.md`).

The scores are in `results/crossmodal/`; `scripts/crossmodal_check.py` evaluates them.
