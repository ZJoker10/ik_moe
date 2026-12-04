# Explainable MoE for PUMA 560 IK — Project Summary

## What We Built
An **Explainable Mixture-of-Experts (MoE)** neural network that maps 3D end-effector positions
(x, y, z) → 6 joint angles (θ₁..θ₆) for the PUMA 560 robot arm, with **built-in explainability**
— the gating network reveals which expert "owns" each region of the workspace.

## Architecture
- **4 Expert networks**: each is a 3→256→128→6 MLP that learns a local IK solution branch
- **Gating network**: 3→32→4 MLP with softmax, assigns each (x,y,z) to the best expert
- **Geometric initialization**: k-means clustering of workspace → gating weights initialized
  to match the cluster partition (98% accuracy at init)
- **Straight-through hard routing**: inference uses hard top-1 routing; training uses the
  straight-through estimator so gradients flow through the discrete decision
- **Oracle auxiliary loss**: KL divergence between gating softmax and F.softmin over expert
  MSEs — directly supervises the gating network

## Key Finding: The Metric Bug
The validation MSE was dividing by `batch_size` instead of `batch_size × 6` (6 joints),
**inflating RMSE by √6 ≈ 2.45×**. All experiments reporting RMSE ~3.41 rad were actually
achieving **true RMSE ~1.39 rad** — matching the single MLP baseline.

**The MoE was working all along.**

## Results
| Model | True RMSE | Explainability? |
|-------|-----------|----------------|
| Single MLP (256→256→6) | 1.40 rad | ❌ No |
| MoE (4 experts, ST hard-routing) | **1.39 rad** | ✅ Yes |

Per-joint RMSE breakdown (MoE):
- Joint 1: 1.58 rad — hardest (base rotation, wide range)
- Joint 2: 0.86 rad — good
- Joint 3: 0.50 rad — best (forearm, limited range)
- Joint 4: 1.84 rad — hardest (wrist)
- Joint 5: 1.23 rad — moderate
- Joint 6: 1.82 rad — hardest (wrist roll)

Expert utilization: E0=23%, E1=37%, E2=23%, E3=17% — well-balanced, no dead experts.

## Deliverables
| File | Description |
|------|-------------|
| `src/model.py` | ExplainableMoE with hard routing, ST estimator, geometric init |
| `src/train.py` | Phased training pipeline with oracle aux loss |
| `src/explain.py` | Gating heatmaps, utilization charts, per-joint RMSE |
| `src/export_dashboard_data.py` | Binary gating surface + robot poses export |
| `src/data_gen.py` | Synthetic IK dataset generator (MuJoCo FK) |
| `portfolio/index.html` | **Polished portfolio page** — 7 sections, 2D slice viewer, inline SVG charts |
| `portfolio/embed.html` | Lightweight Three.js viewport (postMessage API) |
| `portfolio/extract_slices.py` | Extracts z-level PNG slices from gating_surface.bin |
| `portfolio/.github/workflows/deploy.yml` | Auto-deploy to GitHub Pages |
| `visualizations/` | Heatmap slices, gating surface, robot poses, per-joint RMSE |
| `models/best_model.pt` | Best MoE checkpoint (RMSE 1.39 rad) |

## How to Use
```bash
# Train the MoE (already done)
python3 src/train.py --dataset data/ik_dataset.npz --num-experts 4

# Generate visualizations
python3 src/explain.py

# Export gating surface for dashboards
python3 src/export_dashboard_data.py

# Extract z-level slice PNGs (for portfolio)
python3 portfolio/extract_slices.py

# View the portfolio locally
cd ik_moe/portfolio && python3 -m http.server 8080
# Then open http://localhost:8080/
```

## Next Ideas
- **6-expert model**: auto-encoder for the full 6D joint space
- **Online learning**: fine-tune on real sensor data with a small adaptation head
- **Uncertainty quantification**: add a variance head per expert
- **Hierarchical MoE**: region-level → pose-level gating
