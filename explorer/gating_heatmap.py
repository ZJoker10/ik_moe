"""gating_heatmap.py — 2D gating heatmap and animation across workspace slices."""

import json
import os
import sys
import warnings

import numpy as np
import plotly.graph_objects as go
from plotly.offline import plot
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PATH = os.path.join(BASE_DIR, "gating_heatmap.html")
ANALYSIS_PATH = os.path.join(BASE_DIR, "moe_analysis.json")

PUMA_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    "#bcbd22", "#17becf",
]


def _load_model():
    import torch
    sys.path.insert(0, BASE_DIR)
    from analyze_ik_moe import ExplainableMoE

    MODELS_DIR = os.path.join(BASE_DIR, "models")
    model_path = os.path.join(MODELS_DIR, "synthetic_moe.pt")
    if not os.path.isfile(model_path):
        print("No synthetic model found. Run analyze_ik_moe.py first.")
        return None

    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    model = ExplainableMoE(
        num_experts=cfg.get("num_experts", 8),
        hidden_dim=cfg.get("hidden_dim", 128),
        gate_hidden=cfg.get("gate_hidden", 48),
        temperature=cfg.get("temperature", 0.5),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def _gating_grid(model, z_level, bounds, grid_dims):
    import torch
    x_min, x_max = bounds["x"]
    y_min, y_max = bounds["y"]
    x_vals = torch.linspace(x_min, x_max, grid_dims[0])
    y_vals = torch.linspace(y_min, y_max, grid_dims[1])
    xx, yy = torch.meshgrid(x_vals, y_vals, indexing="xy")
    zz = torch.full_like(xx, z_level)
    positions = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)

    with torch.no_grad():
        weights = model.get_gating_weights(positions)
        dom = weights.argmax(dim=1).reshape(grid_dims[0], grid_dims[1])
        conf = weights.max(dim=1).values.reshape(grid_dims[0], grid_dims[1])
        prob = weights.reshape(grid_dims[0], grid_dims[1], -1)

    return {
        "x": x_vals.numpy(),
        "y": y_vals.numpy(),
        "dominant": dom.numpy(),
        "confidence": conf.numpy(),
        "probabilities": prob.numpy(),
    }


def generate_heatmap_fig(model=None):
    if model is None:
        model = _load_model()
    if model is None:
        return None

    num_experts = model.num_experts
    z_levels = [0.2, 0.5, 0.8, 1.2, 1.6, 2.0]
    bounds = {"x": (-4.5, 4.5), "y": (-4.5, 4.5)}
    grid_dims = (120, 120)

    print(f"  Computing gating grid at {len(z_levels)} z-levels...")
    grids = {}
    for z in z_levels:
        grids[z] = _gating_grid(model, z, bounds, grid_dims)

    # Row per z-level: dominant expert + confidence
    fig = make_subplots(
        rows=len(z_levels), cols=2,
        subplot_titles=[f"z = {z:.1f} m" for z in z_levels for _ in range(2)],
        horizontal_spacing=0.08,
        vertical_spacing=0.04,
        column_widths=[0.55, 0.45],
    )

    for i, z in enumerate(z_levels):
        d = grids[z]
        dom = d["dominant"]
        conf = d["confidence"]

        # Dominant expert heatmap (colored)
        z_dom = np.full(dom.shape, -1, dtype=float)
        z_conf = np.zeros(dom.shape, dtype=float)
        for e in range(num_experts):
            mask = dom == e
            z_dom[mask] = e
            z_conf[mask] = conf[mask]

        # Custom colorscale based on expert colors
        custom_colors = []
        for e in range(num_experts):
            c = PUMA_COLORS[e % len(PUMA_COLORS)]
            custom_colors.append((e / max(num_experts - 1, 1), c))

        row = i + 1

        fig.add_trace(
            go.Heatmap(
                z=z_dom,
                x=d["x"],
                y=d["y"],
                colorscale=custom_colors,
                zmin=0,
                zmax=num_experts - 1,
                showscale=False,
                hovertemplate=(
                    f"z = {z:.1f} m<br>"
                    "x: %{x:.2f}<br>y: %{y:.2f}<br>"
                    "Expert: %{z:.0f}<br>"
                    "<extra></extra>"
                ),
            ),
            row=row, col=1,
        )

        # Confidence heatmap
        fig.add_trace(
            go.Heatmap(
                z=z_conf,
                x=d["x"],
                y=d["y"],
                colorscale="Viridis",
                zmin=0,
                zmax=1,
                colorbar=dict(
                    title="Confidence",
                    len=0.7 / len(z_levels),
                    y=1 - (i + 0.5) / len(z_levels),
                    yanchor="middle",
                    thickness=12,
                ),
                hovertemplate=(
                    f"z = {z:.1f} m<br>"
                    "x: %{x:.2f}<br>y: %{y:.2f}<br>"
                    "Confidence: %{z:.2f}<br>"
                    "<extra></extra>"
                ),
            ),
            row=row, col=2,
        )

        # Update axes
        for col in [1, 2]:
            fig.update_xaxes(
                title_text="X (m)" if i == len(z_levels) - 1 else "",
                range=bounds["x"],
                row=row, col=col,
            )
            fig.update_yaxes(
                title_text="Y (m)",
                range=bounds["y"],
                row=row, col=col,
                scaleanchor="x" if col == 1 else None,
                scaleratio=1 if col == 1 else None,
            )

    # Legend for experts
    for e in range(num_experts):
        fig.add_trace(
            go.Scatter(
                x=[None], y=[None],
                mode="markers",
                marker=dict(size=10, color=PUMA_COLORS[e % len(PUMA_COLORS)]),
                name=f"Expert {e}",
                showlegend=True,
            ),
        )

    fig.update_layout(
        title=dict(
            text="<b>Gating Network Decision Regions</b> — Dominant Expert & Confidence",
            font=dict(size=16),
        ),
        height=220 * len(z_levels) + 80,
        paper_bgcolor="#0d0d1a",
        font=dict(color="#e0e0e0"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
            bgcolor="rgba(0,0,0,0.5)",
        ),
        margin=dict(l=40, r=40, t=60, b=20),
    )

    return fig


def generate_animation(model=None):
    """Generate an animated HTML sweeping through z-levels."""
    if model is None:
        model = _load_model()
    if model is None:
        return None

    num_experts = model.num_experts
    bounds = {"x": (-4.5, 4.5), "y": (-4.5, 4.5)}
    grid_dims = (100, 100)
    z_frames = np.linspace(0.1, 2.2, 30)

    print(f"  Computing {len(z_frames)} animation frames...")
    frames = []
    for z in z_frames:
        d = _gating_grid(model, float(z), bounds, grid_dims)
        frames.append(d)

    # Generate custom colorscale
    custom_colors = []
    for e in range(num_experts):
        c = PUMA_COLORS[e % len(PUMA_COLORS)]
        custom_colors.append((e / max(num_experts - 1, 1), c))

    fig = go.Figure(
        data=[
            go.Heatmap(
                z=frames[0]["dominant"],
                x=frames[0]["x"],
                y=frames[0]["y"],
                colorscale=custom_colors,
                zmin=0,
                zmax=num_experts - 1,
                showscale=True,
                colorbar=dict(title="Expert", tickvals=list(range(num_experts))),
                hovertemplate=(
                    "x: %{x:.2f}<br>y: %{y:.2f}<br>"
                    "Expert: %{z:.0f}<br>"
                    "<extra></extra>"
                ),
            )
        ],
        frames=[
            go.Frame(
                data=[
                    go.Heatmap(
                        z=f["dominant"],
                        x=f["x"],
                        y=f["y"],
                    )
                ],
                name=f"z={z:.2f}",
            )
            for f, z in zip(frames, z_frames)
        ],
    )

    fig.update_layout(
        title=dict(
            text="<b>Gating Regions Across Z</b> (click play to animate)",
            font=dict(size=16),
        ),
        xaxis=dict(title="X (m)", range=bounds["x"]),
        yaxis=dict(title="Y (m)", range=bounds["y"], scaleanchor="x", scaleratio=1),
        paper_bgcolor="#0d0d1a",
        font=dict(color="#e0e0e0"),
        updatemenus=[{
            "type": "buttons",
            "showactive": False,
            "buttons": [
                {
                    "label": "▶ Play",
                    "method": "animate",
                    "args": [None, {
                        "frame": {"duration": 150, "redraw": True},
                        "fromcurrent": True,
                        "transition": {"duration": 50},
                    }],
                },
                {
                    "label": "⏸ Pause",
                    "method": "animate",
                    "args": [[None], {
                        "frame": {"duration": 0, "redraw": False},
                        "mode": "immediate",
                        "transition": {"duration": 0},
                    }],
                },
            ],
        }],
        sliders=[{
            "currentvalue": {"prefix": "z = ", "suffix": " m"},
            "steps": [
                {
                    "args": [[f"z={z:.2f}"], {
                        "frame": {"duration": 0, "redraw": True},
                        "mode": "immediate",
                        "transition": {"duration": 0},
                    }],
                    "label": f"{z:.1f}",
                }
                for f, z in zip(frames, z_frames)
            ],
        }],
        height=600,
        margin=dict(l=40, r=40, t=60, b=40),
    )

    return fig


def main():
    print("=" * 60)
    print("  Gating Network Heatmap Visualization")
    print("=" * 60)

    model = _load_model()
    if model is None:
        print("No model available. Run analyze_ik_moe.py first.")
        return

    print(f"\nModel: {model.num_experts} experts")

    print("\nGenerating heatmap grid...")
    fig = generate_heatmap_fig(model)

    if fig is not None:
        plot(fig, filename=OUTPUT_PATH, auto_open=False, config={
            "responsive": True,
            "displayModeBar": True,
            "scrollZoom": True,
        })
        size_kb = os.path.getsize(OUTPUT_PATH) / 1024
        print(f"  Saved: {OUTPUT_PATH} ({size_kb:.0f} KB)")

    # Also save animation
    anim_path = os.path.join(BASE_DIR, "gating_animation.html")
    print("\nGenerating animated heatmap...")
    fig_anim = generate_animation(model)
    if fig_anim is not None:
        plot(fig_anim, filename=anim_path, auto_open=False, config={
            "responsive": True,
            "displayModeBar": True,
            "scrollZoom": True,
        })
        size_kb = os.path.getsize(anim_path) / 1024
        print(f"  Saved: {anim_path} ({size_kb:.0f} KB)")

    print("Done.")


if __name__ == "__main__":
    main()
