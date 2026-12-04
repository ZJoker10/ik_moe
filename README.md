# Explainable MoE for PUMA 560 IK


A **Mixture-of-Experts** neural network for inverse kinematics on the PUMA 560 robot arm that achieves **RMSE 1.39 rad** while providing **100% interpretable gating heatmaps** — so you know exactly how every joint angle is chosen.

## Architecture

- **4 Expert networks**: each a 3→128→128→6 MLP learning a local IK solution branch
- **Hard top-1 routing**: only the winning expert's output is used (no averaging)
- **Geometric initialization**: k-means clustering of workspace → gating weights
- **Straight-through estimator**: gradients flow through the discrete argmax
- **Oracle auxiliary loss**: KL divergence supervises the gating network directly

## Results

| Model | RMSE | Explainability? |
|-------|------|-----------------|
| Single MLP (256→256→6) | 1.40 rad | ❌ |
| MoE (4 experts, ST hard-routing) | **1.39 rad** | ✅ Gating heatmaps |

Expert utilization: E0=23%, E1=37%, E2=23%, E3=17% — no dead experts.

## Portfolio

The [`portfolio/`](portfolio/) directory contains a complete showcase page:
- 7-section storytelling with scroll animations
- 2D gating heatmap slice viewer (works without WebGL)
- Robot arm side-view diagrams
- RMSE bar chart, gating confidence, per-joint breakdown
- Auto-deployed to GitHub Pages on push to `master`

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Train the MoE
python src/train.py --dataset data/ik_dataset.npz --num-experts 4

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

## The Metric Bug

For three weeks every experiment reported RMSE ~3.41 rad. The training loop was computing MSE with `reduction="sum"` then dividing by `batch_size` instead of `batch_size × 6` (6 joints). The **true RMSE was 1.39 rad all along** — the MoE was working perfectly. [Full story](portfolio/index.html).

## Project Structure

```
├── src/                  # Model, training, explainability
│   ├── model.py          # ExplainableMoE with hard routing
│   ├── train.py          # Phased training pipeline
│   ├── explain.py        # Gating heatmaps, utilization
│   ├── export_dashboard_data.py  # Binary mesh export
│   ├── data_gen.py       # Synthetic IK dataset
│   ├── dataset.py        # PyTorch Dataset
│   └── fk.py             # MuJoCo FK wrapper
├── portfolio/            # GitHub Pages portfolio
│   ├── index.html        # Main showcase page
│   └── extract_slices.py # Slice PNG generation
├── visualizations/       # Heatmaps, meshes, robot poses
└── requirements.txt
```
