# Explainable MoE for PUMA 560 IK — Project Summary

## Current status (honest evaluation)

This project was built as an Explainable Mixture-of-Experts network mapping 3D
end-effector positions (x, y, z) → 6 joint angles for the PUMA 560 arm, with
interpretable gating. The gating visualization works.

**It does not solve inverse kinematics.** On a fresh held-out set of 2000
targets (seed 12345, 0 exact overlap with training data), evaluated with MuJoCo
forward kinematics at the `tip` site:

| Solver | Pos err median / p95 (mm) | Ori err median / p95 (°) | Success ≤5 mm & 5° | Success ≤10 mm & 10° | Joint RMSE (rad) |
|---|---:|---:|---:|---:|---:|
| MoE (`models/best_model.pt`) | 249.6 / 559.5 | 120.9 / 174.9 | 0.00% | 0.00% | 1.39 |
| MLP (`models/baseline.pt`) | 246.0 / 562.6 | 120.1 / 174.8 | 0.00% | 0.00% | 1.39 |
| DLS (8 restarts, 100 iters, damping 0.05) | 0.006 / 6.83 | 0.000 / 4.87 | 93.60% | 94.75% | 1.74 |

Full output: `results/ee_eval.json`. Reproduce with `src/evaluate_ee.py` after
generating `data/ik_heldout_seed12345.npz` (see README). Note `data/` and
`models/*.pt` are gitignored, so checkpoints are not in the repository.

## Why the original 1.39 rad headline was wrong

The 1.39 rad figure was the RMS error of the predicted **joint angles** on a
random 20% validation split of `data/ik_dataset.npz`, computed in `validate()`
in `src/train.py`. It is not an end-effector error. Because IK is one-to-many,
averaging joint angles over incompatible solutions yields a low joint RMSE
while missing the target completely (~250 mm median). DLS reaches 94.75% of
targets despite a *worse* joint RMSE (1.74 rad).

`data/ik_dataset_test.npz` was never a test set: all 500 rows appear verbatim
in `data/ik_dataset.npz`.

## The metric bug (real, but only half the story)

Validation MSE divided a sum over 6 joints by `batch_size` instead of
`batch_size × 6`, inflating RMSE by √6 ≈ 2.45× (reported ~3.41 rad). Fixing it
gave the joint-space 1.39 rad — but the metric itself was still the wrong one;
no baseline check could reveal that because both MoE and MLP share the same
L2-averaging failure mode.

## Architecture (as trained)

- 4 experts, each a 3→256→256→6 MLP (`hidden_dim=256` in the checkpoint;
  `model.py` default is 128), hard top-1 routing.
- Gating network 3→32→4, k-means geometric initialization, ST estimator,
  oracle auxiliary KL loss.
- Total ~273K parameters.

## Deliverables

| File | Description |
|---|---|
| `src/model.py` | ExplainableMoE with hard routing, ST estimator, geometric init |
| `src/train.py` | Phased training pipeline with oracle aux loss |
| `src/evaluate_ee.py` | Held-out EE position/orientation evaluation + DLS baseline |
| `src/fk.py` | MuJoCo FK: position, orientation (`site_xmat`), 6×6 Jacobian |
| `src/explain.py` | Gating heatmaps, utilization charts, per-joint RMSE |
| `src/export_dashboard_data.py` | Binary gating surface + robot poses export |
| `src/data_gen.py` | Synthetic IK dataset generator (MuJoCo FK) |
| `results/ee_eval.json` | Saved held-out evaluation results (2000 samples) |
| `portfolio/index.html` | Portfolio page, updated with honest results |
| `models/robot/puma560.xml` | Bundled MuJoCo model |

## Lessons

1. Report task metrics (end-effector error, success rate), not proxy metrics.
2. Validate against a solver from a different family (DLS), not only a same-family MLP.
3. Check dataset leakage: the old "test" set was a subset of training.
4. For one-to-many regression, an L2 loss on one solution is fundamentally mismatched.

## Next Ideas

- Train directly on pose loss (FK position + orientation) or predict a mixture of solutions.
- Learn a warm start / residual for DLS instead of direct regression.
- Use the verified iterative solver in `ik-arm-inverse-kinematics-ros2-node` for real IK.
