"""workspace_3d.py — 3D PUMA 560 workspace with expert-colored point cloud."""

import json
import os
import sys
import warnings

import numpy as np
import plotly.graph_objects as go
from plotly.offline import plot

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ANALYSIS_PATH = os.path.join(BASE_DIR, "moe_analysis.json")
OUTPUT_PATH = os.path.join(BASE_DIR, "workspace_3d.html")

PUMA_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    "#bcbd22", "#17becf",
]

A2, A3, D1 = 3.0, 2.0, 1.0


def forward_kinematics(q):
    c1, s1 = np.cos(q[0]), np.sin(q[0])
    c2, s2 = np.cos(q[1]), np.sin(q[1])
    c23 = np.cos(q[1] + q[2])
    s23 = np.sin(q[1] + q[2])
    px = (A2 * c2 + A3 * c23) * c1
    py = (A2 * c2 + A3 * c23) * s1
    pz = D1 + A2 * s2 + A3 * s23
    return np.array([px, py, pz])


def sample_workspace(n_points=8000, seed=42):
    rng = np.random.RandomState(seed)
    joint_ranges = [
        (-2.79, 2.79), (-3.14, 0.79), (-0.79, 3.14),
        (-1.57, 1.57), (-1.57, 1.57), (-1.57, 1.57),
    ]
    positions = []
    for _ in range(n_points * 2):
        q = np.array([rng.uniform(low, high) for low, high in joint_ranges])
        pos = forward_kinematics(q)
        # Filter to reasonable workspace
        if np.linalg.norm(pos[:2]) > 4.8 or pos[2] < 0.05 or pos[2] > 3.2:
            continue
        positions.append(pos)
        if len(positions) >= n_points:
            break
    return np.array(positions)


def _compute_gating(model, points):
    import torch
    try:
        with torch.no_grad():
            X_t = torch.from_numpy(points.astype(np.float32))
            weights = model.get_gating_weights(X_t)
            dom = weights.argmax(dim=1).numpy()
            conf = weights.max(dim=1).values.numpy()
    except Exception:
        dom = np.zeros(len(points), dtype=int)
        conf = np.ones(len(points))
    return dom, conf


def generate_workspace_fig(analysis=None, use_synthetic=True):
    """Generate 3D workspace figure.

    Args:
        analysis: analysis dict from analyze_ik_moe (optional).
        use_synthetic: if True, generate synthetic expert-labeled points.

    Returns:
        plotly.Figure
    """
    import torch

    sys.path.insert(0, BASE_DIR)
    from analyze_ik_moe import ExplainableMoE

    MODELS_DIR = os.path.join(BASE_DIR, "models")
    model_path = os.path.join(MODELS_DIR, "synthetic_moe.pt")

    model = None
    if os.path.isfile(model_path):
        try:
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
            print(f"  Loaded synthetic model ({model.num_experts} experts)")
        except Exception as e:
            print(f"  Warning: could not load model: {e}")

    print("  Sampling workspace point cloud...")
    points = sample_workspace(n_points=8000)

    if model is not None:
        print("  Computing expert assignments...")
        dom, conf = _compute_gating(model, points)
    else:
        # Fallback: color by position quadrant
        dom = ((points[:, 0] > 0).astype(int) * 2 + (points[:, 1] > 0).astype(int))
        conf = np.ones(len(points))

    num_experts = model.num_experts if model is not None else 4

    fig = go.Figure()

    # Add point cloud colored by expert
    for e in range(num_experts):
        mask = dom == e
        if mask.sum() == 0:
            continue
        fig.add_trace(go.Scatter3d(
            x=points[mask, 0], y=points[mask, 1], z=points[mask, 2],
            mode="markers",
            marker=dict(
                size=2.5,
                color=PUMA_COLORS[e % len(PUMA_COLORS)],
                opacity=0.7,
                line=dict(width=0),
            ),
            name=f"Expert {e}",
            hovertemplate=(
                f"<b>Expert {e}</b><br>"
                "x: %{x:.2f}<br>y: %{y:.2f}<br>z: %{z:.2f}<br>"
                "<extra></extra>"
            ),
        ))

    # Spherical shells showing reach boundaries
    theta = np.linspace(0, 2 * np.pi, 40)
    phi = np.linspace(0, np.pi, 20)
    theta_grid, phi_grid = np.meshgrid(theta, phi)

    r_inner = 1.2
    r_outer = 4.2
    center = np.array([0, 0, 1.2])

    for r, label, opacity in [(r_inner, "Inner boundary", 0.08),
                              (r_outer, "Outer boundary", 0.08)]:
        xs = center[0] + r * np.sin(phi_grid) * np.cos(theta_grid)
        ys = center[1] + r * np.sin(phi_grid) * np.sin(theta_grid)
        zs = center[2] + r * np.cos(phi_grid)

        fig.add_trace(go.Surface(
            x=xs, y=ys, z=zs,
            opacity=opacity,
            surfacecolor=np.zeros_like(xs),
            colorscale=[[0, "gray"], [1, "gray"]],
            showscale=False,
            name=label,
            hoverinfo="skip",
        ))

    # Base plane hint
    base_xy = np.linspace(-4.5, 4.5, 10)
    bx, by = np.meshgrid(base_xy, base_xy)
    bz = np.zeros_like(bx)
    fig.add_trace(go.Surface(
        x=bx, y=by, z=bz,
        opacity=0.03,
        surfacecolor=np.zeros_like(bx),
        colorscale=[[0, "gray"], [1, "gray"]],
        showscale=False,
        name="Ground",
        hoverinfo="skip",
    ))

    # Camera
    camera = dict(
        eye=dict(x=6, y=-5, z=3.5),
        up=dict(x=0, y=0, z=1),
    )

    fig.update_layout(
        title=dict(
            text="<b>PUMA 560 Workspace</b> — Expert Regions (MoE)",
            font=dict(size=18),
        ),
        scene=dict(
            xaxis=dict(title="X (m)", range=[-5, 5], showbackground=True,
                       backgroundcolor="#1a1a2e", gridcolor="#333355"),
            yaxis=dict(title="Y (m)", range=[-5, 5], showbackground=True,
                       backgroundcolor="#1a1a2e", gridcolor="#333355"),
            zaxis=dict(title="Z (m)", range=[-0.5, 3.5], showbackground=True,
                       backgroundcolor="#1a1a2e", gridcolor="#333355"),
            aspectmode="manual",
            aspectratio=dict(x=1.4, y=1.4, z=1),
            camera=camera,
        ),
        paper_bgcolor="#0d0d1a",
        font=dict(color="#e0e0e0"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            font=dict(size=12),
            bgcolor="rgba(0,0,0,0.5)",
        ),
        margin=dict(l=0, r=0, t=50, b=0),
        hovermode="closest",
    )

    return fig


def main():
    print("=" * 60)
    print("  PUMA 560 3D Workspace Visualization")
    print("=" * 60)

    # Load or generate model
    if not os.path.isfile(os.path.join(BASE_DIR, "moe_analysis.json")):
        print("No analysis found. Running analyze_ik_moe first...")
        from analyze_ik_moe import main as analyze_main
        analyze_main()

    with open(ANALYSIS_PATH) as f:
        analysis = json.load(f)

    print("\nBuilding 3D workspace...")
    fig = generate_workspace_fig(analysis)
    plot(fig, filename=OUTPUT_PATH, auto_open=False, config={
        "responsive": True,
        "displayModeBar": True,
        "scrollZoom": True,
    })
    size_kb = os.path.getsize(OUTPUT_PATH) / 1024
    print(f"  Saved: {OUTPUT_PATH} ({size_kb:.0f} KB)")
    print("Done.")


if __name__ == "__main__":
    main()
