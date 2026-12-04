"""
explain.py — Explainability module for ExplainableMoE IK model.

Generates visualizations of gating network decision boundaries and
expert specialization regions across the PUMA 560 workspace.

Outputs:
  - 2D gating heatmaps (saved as PNG for dashboard embedding)
  - Expert utilization bar charts
  - Per-joint RMSE breakdown
"""

import argparse
import os
import sys

import numpy as np
import torch
from matplotlib import colormaps

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model import ExplainableMoE
from src.dataset import IKDataset

# Colour palette for 4 experts (distinct, colourblind-friendly)
EXPERT_COLORS = [
    (0.118, 0.565, 0.941),  # blue
    (0.957, 0.439, 0.188),  # orange
    (0.392, 0.729, 0.220),  # green
    (0.812, 0.235, 0.384),  # red/pink
    (0.584, 0.373, 0.906),  # purple
    (0.945, 0.702, 0.169),  # yellow
]


def load_model(ckpt_path: str) -> tuple:
    """Load a trained ExplainableMoE from checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = ExplainableMoE(
        num_experts=ckpt["config"]["num_experts"],
        hidden_dim=ckpt["config"]["hidden_dim"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def compute_gating_grid(
    model: ExplainableMoE,
    z_levels: list[float] = None,
    grid_dims: tuple = (100, 100),
    workspace_bounds: dict = None,
    device: str = "cpu",
) -> dict:
    """Compute gating weights on a 2D grid at each z-level.

    Returns dict mapping z_level → {
        'x': 1D array of x positions,
        'y': 1D array of y positions,
        'weights': (H, W, E) gating probabilities,
        'dominant': (H, W) argmax expert index,
        'confidence': (H, W) max gating probability,
    }
    """
    if z_levels is None:
        z_levels = [0.2, 0.4, 0.6, 0.8, 1.0]

    if workspace_bounds is None:
        workspace_bounds = {"x": (-0.75, 0.75), "y": (-0.75, 0.75)}

    device = torch.device(device)
    model = model.to(device)
    model.eval()
    model.temperature = 0.5

    # Load dataset (if available) for normalization stats
    try:
        ds = IKDataset(normalize=True)
        norm = ds.get_normalization_stats()
        pos_mean = torch.tensor(norm["mean"], device=device)
        pos_std = torch.tensor(norm["std"], device=device)
    except Exception as exc:
        print(f"  Warning: could not load normalization stats ({exc})")
        pos_mean = None
        pos_std = None

    results = {}
    x_vals = torch.linspace(
        workspace_bounds["x"][0], workspace_bounds["x"][1], grid_dims[0]
    )
    y_vals = torch.linspace(
        workspace_bounds["y"][0], workspace_bounds["y"][1], grid_dims[1]
    )

    for z in z_levels:
        # Build grid (H, W, 3) in workspace coordinates
        xx, yy = torch.meshgrid(x_vals, y_vals, indexing="xy")
        zz = torch.full_like(xx, z)
        positions = torch.stack([xx, yy, zz], dim=-1)  # (H, W, 3)
        positions = positions.to(device)

        # Normalize if needed
        if pos_mean is not None:
            positions_norm = (positions - pos_mean) / pos_std
        else:
            positions_norm = positions

        # Flatten and get gating weights
        flat = positions_norm.reshape(-1, 3)
        gate_logits = model.gate(flat)
        weights = torch.softmax(gate_logits / model.temperature, dim=-1)

        # Reshape to grid
        weights = weights.reshape(grid_dims[0], grid_dims[1], -1).cpu()
        dominant = weights.argmax(dim=-1)  # (H, W)
        confidence = weights.max(dim=-1).values  # (H, W)

        results[z] = {
            "x": x_vals.numpy(),
            "y": y_vals.numpy(),
            "weights": weights.numpy(),
            "dominant": dominant.numpy(),
            "confidence": confidence.numpy(),
        }

    return results


def render_heatmap(
    grid_data: dict,
    output_path: str,
    title: str = "Expert Gating Regions",
    show_confidence: bool = False,
):
    """Render gating heatmap as a PNG image."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    z_levels = list(grid_data.keys())
    n_levels = len(z_levels)

    if show_confidence:
        fig, axes = plt.subplots(2, n_levels, figsize=(5 * n_levels, 9))
        fig.suptitle(title, fontsize=14, y=1.02)
    else:
        fig, axes = plt.subplots(1, n_levels, figsize=(5 * n_levels, 4))
        fig.suptitle(title, fontsize=14, y=1.02)
        axes = [axes] if n_levels == 1 else axes

    for i, z in enumerate(z_levels):
        data = grid_data[z]
        dominant = data["dominant"]
        confidence = data["confidence"]

        # Build RGBA image: colour = expert hue, alpha = confidence
        h, w = dominant.shape
        rgba = np.zeros((h, w, 4))
        for e_idx in range(dominant.max() + 1):
            mask = dominant == e_idx
            for c in range(3):
                rgba[mask, c] = EXPERT_COLORS[e_idx][c]
        if show_confidence:
            rgba[:, :, 3] = confidence / confidence.max()  # alpha = confidence
        else:
            rgba[:, :, 3] = 1.0

        # Plot main heatmap
        ax = axes[i] if not show_confidence else axes[0, i]
        ax.imshow(
            rgba,
            extent=[
                data["x"].min(), data["x"].max(),
                data["y"].min(), data["y"].max(),
            ],
            origin="lower",
            aspect="equal",
        )
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(f"z = {z:.1f} m")
        ax.grid(False)

        if show_confidence:
            ax2 = axes[1, i]
            im = ax2.imshow(
                confidence,
                extent=[
                    data["x"].min(), data["x"].max(),
                    data["y"].min(), data["y"].max(),
                ],
                origin="lower",
                aspect="equal",
                cmap="viridis",
                vmin=0, vmax=1,
            )
            ax2.set_xlabel("x (m)")
            ax2.set_ylabel("y (m)")
            ax2.set_title(f"Confidence (z={z:.1f})")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


def render_utilization(
    model: ExplainableMoE,
    loader: torch.utils.data.DataLoader,
    output_path: str,
    device: str = "cpu",
):
    """Render expert utilization bar chart."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    model.eval()
    device = torch.device(device)
    model = model.to(device)

    all_dominant = []
    with torch.no_grad():
        for Xb, _ in loader:
            Xb = Xb.to(device)
            _, weights = model(Xb, routing="hard")
            all_dominant.append(weights.argmax(dim=-1).cpu())

    all_dominant = torch.cat(all_dominant)
    counts = torch.bincount(all_dominant, minlength=model.num_experts)
    pct = (counts / counts.sum() * 100).numpy()

    fig, ax = plt.subplots(figsize=(6, 4))
    colors = [EXPERT_COLORS[i][:3] for i in range(model.num_experts)]
    bars = ax.bar(range(model.num_experts), pct, color=colors, edgecolor="black")
    ax.set_xlabel("Expert")
    ax.set_ylabel("Utilization (%)")
    ax.set_title("Expert Utilization on Validation Data")
    ax.set_xticks(range(model.num_experts))
    ax.set_xticklabels([f"E{i}" for i in range(model.num_experts)])

    for bar, p in zip(bars, pct):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{p:.1f}%", ha="center", va="bottom")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")


def render_per_joint_rmse(
    model: ExplainableMoE,
    loader: torch.utils.data.DataLoader,
    output_path: str,
    device: str = "cpu",
):
    """Render per-joint RMSE bar chart."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    model.eval()
    device = torch.device(device)
    model = model.to(device)

    all_preds = []
    all_targets = []
    with torch.no_grad():
        for Xb, yb in loader:
            Xb = Xb.to(device)
            pred, _ = model(Xb, routing="hard")
            all_preds.append(pred.cpu())
            all_targets.append(yb.cpu())

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    joint_rmse = (all_preds - all_targets).pow(2).mean(dim=0).sqrt().numpy()

    joint_names = ["Joint 1", "Joint 2", "Joint 3", "Joint 4", "Joint 5", "Joint 6"]
    colors_6 = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6", "#f39c12", "#1abc9c"]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(joint_names, joint_rmse, color=colors_6, edgecolor="black")
    ax.set_ylabel("RMSE (rad)")
    ax.set_title("Per-Joint RMSE on Validation Data")
    ax.set_ylim(0, max(joint_rmse) * 1.3)

    for bar, val in zip(bars, joint_rmse):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {output_path}")

    return joint_rmse


def main():
    parser = argparse.ArgumentParser(
        description="Generate explainability visualizations for MoE IK model"
    )
    parser.add_argument("--checkpoint", default="models/best_model.pt")
    parser.add_argument("--dataset", default="data/ik_dataset.npz")
    parser.add_argument("--output-dir", default="visualizations")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    print("Loading model...")
    model, ckpt = load_model(args.checkpoint)
    print(f"  Experts: {model.num_experts}, Hidden: {ckpt['config']['hidden_dim']}")
    print(f"  Val MSE: {ckpt.get('val_mse', 'N/A'):.4f} (from checkpoint)")

    # 1. Gating heatmaps
    print("\nRendering gating heatmaps...")
    grid = compute_gating_grid(
        model,
        z_levels=[0.2, 0.4, 0.6, 0.8],
        grid_dims=(150, 150),
        device=device,
    )
    render_heatmap(
        grid,
        os.path.join(args.output_dir, "gating_heatmap.png"),
        title="Expert Gating Regions (PUMA 560 Workspace)",
    )
    render_heatmap(
        grid,
        os.path.join(args.output_dir, "gating_heatmap_confidence.png"),
        title="Expert Gating Regions (with confidence)",
        show_confidence=True,
    )

    # 2. Utilization & RMSE charts (require data loader)
    try:
        ds = IKDataset(args.dataset, normalize=True)
        val_size = int(0.2 * len(ds))
        _, val_ds = torch.utils.data.random_split(
            ds, [len(ds) - val_size, val_size],
            generator=torch.Generator().manual_seed(42),
        )
        val_loader = torch.utils.data.DataLoader(val_ds, batch_size=256)

        print("\nRendering utilization chart...")
        render_utilization(model, val_loader, os.path.join(args.output_dir, "utilization.png"), device)

        print("\nRendering per-joint RMSE...")
        joint_rmse = render_per_joint_rmse(
            model, val_loader,
            os.path.join(args.output_dir, "per_joint_rmse.png"),
            device,
        )

        # Save RMSE data as JSON for dashboard
        import json
        rmse_data = {
            "joints": [f"Joint {i+1}" for i in range(6)],
            "rmse": joint_rmse.tolist(),
        }
        with open(os.path.join(args.output_dir, "rmse_data.json"), "w") as f:
            json.dump(rmse_data, f)
        print(f"  Saved: {os.path.join(args.output_dir, 'rmse_data.json')}")

    except Exception as e:
        print(f"  Warning: could not render charts ({e})")

    print(f"\nAll visualizations saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
