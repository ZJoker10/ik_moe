# Explainable IK Visualizer

**Interactive 3D visualization dashboard for Mixture-of-Experts Inverse Kinematics.**

Explore the PUMA 560 robot workspace, see which expert handles each region, and get explainable IK solutions — with a live Gradio dashboard.

![Architecture](https://img.shields.io/badge/MoE-Explainable-blue)
![Python](https://img.shields.io/badge/python-3.14-blue)

## What It Does

This project visualizes a **Mixture of Experts (MoE)** model that solves the inverse kinematics (IK) problem for the **PUMA 560** robot arm. The model maps 3D end-effector positions (x, y, z) to 6 joint angles (θ₁..θ₆).

Key features:
- **8 expert networks**, each specializing in a different region of the workspace
- **Gating network** that routes each target to the best expert
- **Explainable decisions**: heatmaps show which expert "owns" each region
- **Interactive dashboard** with 3D workspace, gating analysis, and IK solver

## Quick Start

```bash
# 1. Analyze or create synthetic MoE model
python analyze_ik_moe.py

# 2. Generate 3D workspace visualization (standalone HTML)
python workspace_3d.py

# 3. Generate gating heatmaps (standalone HTML)
python gating_heatmap.py

# 4. Launch the interactive dashboard
python app.py
# → http://localhost:7863
```

To test the IK solver from the command line:
```bash
python ik_solver_demo.py --target 2.0 1.0 1.5
python ik_solver_demo.py --target 2.0 1.0 1.5 --explain
```

## Dashboard Tabs

| Tab | Description |
|-----|-------------|
| **3D Workspace** | Interactive 3D plot of the PUMA 560 workspace, color-coded by expert region |
| **Gating Analysis** | Heatmaps of gating decisions at multiple z-levels, + animated sweep |
| **IK Solver** | Set target (x,y,z) → see gating probabilities, IK solution, error metrics |
| **Explainability** | Detailed explanation of gating decisions + optional LLM commentary (Ollama) |
| **Training** | Loss curves, expert utilization, and architecture details |

## MoE Architecture

```
                    ┌──────────────┐
                    │  Gating Net  │
                    │  (3 → 32 → E)│
                    └──────┬───────┘
                           │ softmax
              ┌────────────┼────────────┐
              │            │            │
         ┌────▼───┐  ┌────▼───┐  ┌────▼───┐
         │Expert 0│  │Expert 1│  │Expert E│
         │3→128→6│  │3→128→6│  │3→128→6│
         └────────┘  └────────┘  └────────┘
              │            │            │
              └────────────┼────────────┘
                           │
                    ┌──────▼──────┐
                    │  Hard top-1 │
                    │  selector   │
                    └─────────────┘
```

- **Gating network**: 2-layer MLP with softmax — learns to partition the workspace
- **Expert networks**: 3-layer MLPs, each specializing in one region
- **Hard routing**: each target is handled by exactly one expert
- **Explainability**: gating weights directly reveal which region each expert owns

## Forward Kinematics

The PUMA 560 geometry uses:
```
p_x = (a₂·cos(θ₂) + a₃·cos(θ₂+θ₃)) · cos(θ₁)
p_y = (a₂·cos(θ₂) + a₃·cos(θ₂+θ₃)) · sin(θ₁)
p_z = d₁ + a₂·sin(θ₂) + a₃·sin(θ₂+θ₃)
```

With DH parameters: `a₂ = 3`, `a₃ = 2`, `d₁ = 1`

## Files

| File | Purpose |
|------|---------|
| `analyze_ik_moe.py` | Analyze trained model or create synthetic MoE |
| `workspace_3d.py` | 3D Plotly scatter plot of workspace (expert-colored) |
| `gating_heatmap.py` | 2D gating heatmaps + animation |
| `ik_solver_demo.py` | CLI IK solver with explanation |
| `app.py` | Gradio interactive dashboard |
| `models/synthetic_moe.pt` | Generated synthetic MoE model |
| `moe_analysis.json` | Analysis output (expert stats, workspace bounds) |

## Related

- **ik_moe** project: [PUMA 560 MoE IK](https://github.com/ZJoker10/ik_moe) — the original trained model with 4 experts, achieving RMSE 1.39 rad
- Built with [PyTorch](https://pytorch.org/), [Plotly](https://plotly.com/), [Gradio](https://gradio.app/), [scikit-learn](https://scikit-learn.org/)

## Requirements

- Python 3.14+
- PyTorch, Plotly, Gradio, NumPy, scikit-learn
- Ollama (optional, for LLM commentary in Explainability tab)

```bash
pip install -r requirements.txt
```
