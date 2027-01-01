# Explainable MoE for PUMA 560 IK


A **Mixture-of-Experts** inverse-kinematics experiment for the PUMA 560 robot arm.

> **Status: negative result, kept as a lesson in metric design.**
> The earlier headline “RMSE 1.39 rad” was the RMS error of the six predicted
> **joint angles** on a random validation split. On a fresh held-out set, measured
> properly with forward kinematics, the model reaches **0% of targets within
> 10 mm and 10°** (median position error ≈ 250 mm). A damped-least-squares
> solver solves **94.75%** of the same targets. The model learns a useful
> explainability surface (which expert owns which region), but it is not a
> usable IK solver.

## Held-out end-effector evaluation

Protocol (all code in [`src/evaluate_ee.py`](src/evaluate_ee.py), raw output in
[`results/ee_eval.json`](results/ee_eval.json)):

- **Held-out set**: 2000 samples from the same synthetic generator
  (`src/data_gen.py`) with `--seed 12345`, distinct from the training seed.
  Exact-match check against `data/ik_dataset.npz`: **0 / 2000** held-out
  positions appear in training. (`data/ik_dataset_test.npz` is *not* held out:
  all 500 of its rows also occur in `data/ik_dataset.npz`.)
- **Metric**: MuJoCo forward kinematics at the `tip` site.
  *Position error* = Euclidean distance between predicted and true tip positions
  (mm). *Orientation error* = geodesic angle between predicted and true tip
  rotation matrices (deg). *Success* = position ≤ 10 mm **and** orientation
  ≤ 10°; a strict 5 mm / 5° threshold is also reported.
- **Models on the identical 2000 samples**:
  - **MoE**: `models/best_model.pt` (4 experts, `hidden_dim=256`, hard top-1
    routing, normalized input).
  - **MLP**: `models/baseline.pt` (3→256→256→6, normalized input and output).
  - **DLS**: multi-start damped least squares on the full 6-DOF pose
    (8 restarts, 100 iterations each, damping 0.05, max step 0.5 rad).

| Solver | Pos error median (mm) | Pos p95 (mm) | Ori error median (°) | Ori p95 (°) | Success ≤5 mm & 5° | Success ≤10 mm & 10° | Success ≤25 mm & 15° | Joint RMSE (rad) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MoE (4 experts) | 249.6 | 559.5 | 120.9 | 174.9 | 0.00% | 0.00% | 0.00% | **1.39** |
| Single MLP | 246.0 | 562.6 | 120.1 | 174.8 | 0.00% | 0.00% | 0.00% | **1.39** |
| DLS (full pose) | **0.006** | **6.83** | **0.000** | **4.87** | **93.60%** | **94.75%** | **96.25%** | 1.74 |

**Why the old 1.39 rad number was misleading.** IK is one-to-many: many joint
configurations reach the same pose. A network trained with L2 loss on joint
angles learns an average of incompatible solutions, which corresponds to no
reachable pose. Joint-space RMSE rewards it anyway. DLS has *worse* joint RMSE
(1.74 rad) than the MoE (1.39 rad) while actually reaching the target, because
any of several equivalent joint configurations is fine. A same-family baseline
(a single MLP, 1.40 rad) shares the exact same failure mode and cannot detect it.

Reproduce (requires Python 3.12 with `numpy`, `torch`, `mujoco`; tested with
numpy 1.26.4, torch 2.12.1, mujoco 3.10.0):

```bash
# 1. Generate a fresh held-out set (seed differs from training seed 42)
/usr/bin/python3.12 src/data_gen.py --num-samples 2000 --seed 12345 \
    --output data/ik_heldout_seed12345.npz

# 2. Evaluate MoE, MLP baseline and DLS on the identical set
/usr/bin/python3.12 src/evaluate_ee.py \
    --test-data data/ik_heldout_seed12345.npz --out results/ee_eval.json
```

**Reproducibility caveat.** `data/` and `models/*.pt` are gitignored, so the
checkpoints and training data used above are not part of this repository.
`src/data_gen.py` regenerates the synthetic data, but no committed script
reproduces `models/baseline.pt`, and the exact training command for
`models/best_model.pt` is not recorded beyond the checkpoint metadata
(4 experts, `hidden_dim=256`, epoch 48; 100-epoch history in
`models/training_history.csv`).

## Architecture

- **4 expert networks**: each a 3→256→256→6 MLP in the released checkpoint
  (`hidden_dim=256`; `src/model.py` defaults to 128).
- **Hard top-1 routing**: only the winning expert's output is used.
- **Geometric initialization**: k-means clustering of the workspace → gating weights.
- **Straight-through estimator**: gradients flow through the discrete argmax.
- **Oracle auxiliary loss**: KL divergence supervises the gating network.
- **Explainability**: gating heatmaps show which expert owns each workspace
  region. They are a faithful visualization of the model's routing, not evidence
  of task accuracy.

## The Metric Bug (still a real bug)

For three weeks every experiment reported RMSE ~3.41 rad. The training loop
computed MSE with `reduction="sum"` then divided by `batch_size` instead of
`batch_size × 6` (6 joints), inflating the loss by 6×. Fixing it produced the
“true” **joint-space** RMSE of 1.39 rad. That fix was correct — but it made me
trust a proxy metric that did not measure whether the arm reaches the target.
The end-effector evaluation above is the result of checking that.

## What I learned

1. **Measure the task, not the proxy.** Joint RMSE is not IK accuracy; report
   end-effector position/orientation error and success rate.
2. **Compare against a different family of solver.** A single MLP shares the
   MoE's L2-averaging failure, so matching it proves nothing. DLS exposed it
   immediately.
3. **Never call a subset of training data a test set.** The old
   `data/ik_dataset_test.npz` has 500 / 500 rows in training.
4. **For one-to-many problems, pick a metric that accepts all valid solutions.**
   DLS is a better reference than joint-angle regression.

Possible next steps: train directly on a FK-derived pose loss (position +
orientation) or predict a mixture of solutions and select one; use the iterative
solver in [`ik-arm-inverse-kinematics-ros2-node`](https://github.com/ZJoker10/ik-arm-inverse-kinematics-ros2-node)
for real IK; use the MoE gating visualization only as an explainability demo.

## Portfolio

The [`portfolio/`](portfolio/) directory contains a showcase page (now updated
with the held-out end-effector results):
- 7-section storytelling with scroll animations
- 2D gating heatmap slice viewer (works without WebGL)
- Robot arm side-view diagrams
- Held-out end-effector results table and the metric-bug story

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Train the MoE
python src/train.py --dataset data/ik_dataset.npz --num-experts 4

# Honest held-out end-effector evaluation (see above for data generation)
python src/evaluate_ee.py --test-data data/ik_heldout_seed12345.npz --out results/ee_eval.json

# Generate visualizations
python src/explain.py

# Export gating surface for dashboards
python src/export_dashboard_data.py

# Extract z-level slice PNGs for portfolio
python portfolio/extract_slices.py

# View portfolio locally
cd portfolio && python -m http.server 8080
# → http://localhost:8080/
```

## Requirements

- Python 3.10+
- PyTorch 2.0+
- MuJoCo 3.0+
- See [`requirements.txt`](requirements.txt)

## Project Structure

```
├── src/                  # Model, training, evaluation, explainability
│   ├── model.py          # ExplainableMoE with hard routing
│   ├── train.py          # Phased training pipeline
│   ├── evaluate_ee.py    # Held-out EE position/orientation eval + DLS baseline
│   ├── explain.py        # Gating heatmaps, utilization
│   ├── export_dashboard_data.py  # Binary mesh export
│   ├── data_gen.py       # Synthetic IK dataset
│   ├── dataset.py        # PyTorch Dataset
│   └── fk.py             # MuJoCo FK wrapper (position, orientation, Jacobian)
├── results/
│   └── ee_eval.json      # Saved evaluation output (2000 held-out samples)
├── portfolio/            # GitHub Pages portfolio
│   ├── index.html        # Main showcase page
│   └── extract_slices.py # Slice PNG generation
├── visualizations/       # Heatmaps, meshes, robot poses
└── requirements.txt
```
