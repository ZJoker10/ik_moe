"""app.py — Gradio interactive dashboard for Explainable IK Visualizer."""

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from analyze_ik_moe import ExplainableMoE, forward_kinematics as fk

ANALYSIS_PATH = os.path.join(BASE_DIR, "moe_analysis.json")
MODELS_DIR = os.path.join(BASE_DIR, "models")

PUMA_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    "#bcbd22", "#17becf",
]

A2, A3, D1 = 3.0, 2.0, 1.0

_model = None
_analysis = None


def load_model():
    global _model
    if _model is not None:
        return _model
    model_path = os.path.join(MODELS_DIR, "synthetic_moe.pt")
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
    _model = model
    return model


def load_analysis():
    global _analysis
    if _analysis is not None:
        return _analysis
    if os.path.isfile(ANALYSIS_PATH):
        with open(ANALYSIS_PATH) as f:
            _analysis = json.load(f)
        return _analysis
    return None


def solve_ik_raw(model, target):
    X_t = torch.from_numpy(np.array(target, dtype=np.float32).reshape(1, 3))
    with torch.no_grad():
        gate_logits = model.gate(X_t)
        weights = F.softmax(gate_logits / model.temperature, dim=1)
        weights_np = weights.numpy()[0]
        expert_outputs = []
        for i in range(model.num_experts):
            out = model.experts[i](X_t)
            expert_outputs.append(out.numpy()[0])
        expert_outputs = np.array(expert_outputs)
        dominant_idx = int(weights.argmax(dim=1).item())
        dominant_conf = float(weights.max(dim=1).values.item())
        fk_positions = np.array([fk(q) for q in expert_outputs])
        pos_errors = np.linalg.norm(fk_positions - target, axis=1)
        joint_angles = expert_outputs[dominant_idx]
    return {
        "gating_weights": weights_np,
        "dominant_expert": dominant_idx,
        "dominant_confidence": dominant_conf,
        "expert_outputs": expert_outputs,
        "fk_positions": fk_positions,
        "position_errors": pos_errors,
        "selected_joint_angles": joint_angles,
    }


# ─── Tab 1: 3D Workspace ─────────────────────────────────────────────
def build_workspace_html():
    """Return standalone Plotly HTML as string."""
    html_path = os.path.join(BASE_DIR, "workspace_3d.html")
    if os.path.isfile(html_path):
        with open(html_path) as f:
            return f.read()
    return "<p>Run <code>python workspace_3d.py</code> first.</p>"


def workspace_tab():
    import gradio as gr
    html = build_workspace_html()
    return gr.HTML(html)


# ─── Tab 2: Gating Analysis ──────────────────────────────────────────
def gating_analysis_tab():
    import gradio as gr

    def load_heatmap_html():
        path = os.path.join(BASE_DIR, "gating_heatmap.html")
        if os.path.isfile(path):
            with open(path) as f:
                return f.read()
        return "<p>Run <code>python gating_heatmap.py</code> first.</p>"

    def load_animation_html():
        path = os.path.join(BASE_DIR, "gating_animation.html")
        if os.path.isfile(path):
            with open(path) as f:
                return f.read()
        return None

    def show_expert_details(evt: str):
        analysis = load_analysis()
        if not analysis:
            return "No analysis data available."
        stats = analysis.get("expert_stats", [])
        lines = ["### Expert Specialization Summary\n"]
        for s in stats:
            lines.append(
                f"- **Expert {s['expert_id']}**: {s['percentage']:.1f}% of workspace, "
                f"center=({s['center'][0]:.2f}, {s['center'][1]:.2f}, {s['center'][2]:.2f}), "
                f"confidence={s['mean_confidence']:.2f}"
            )
        return "\n".join(lines)

    with gr.Tab("Heatmap"):
        heatmap_html = load_heatmap_html()
        gr.HTML(heatmap_html)

    with gr.Tab("Animation"):
        anim_html = load_animation_html()
        if anim_html:
            gr.HTML(anim_html)
        else:
            gr.Markdown("Animation not available. Run `python gating_heatmap.py` first.")

    with gr.Tab("Expert Details"):
        gr.Markdown("### Expert Specialization")
        detail_btn = gr.Button("Show Expert Details")
        detail_out = gr.Markdown()
        detail_btn.click(fn=show_expert_details, inputs=[], outputs=detail_out)


# ─── Tab 3: IK Solver ────────────────────────────────────────────────
def ik_solver_tab():
    import gradio as gr

    model = load_model()
    num_experts = model.num_experts
    ws_bounds = load_analysis()
    if ws_bounds:
        b = ws_bounds.get("bounds", {})
        default_max = max(
            abs(b.get("x", [-4, 4])[0]), abs(b.get("x", [-4, 4])[1]),
            abs(b.get("y", [-4, 4])[0]), abs(b.get("y", [-4, 4])[1]),
        )
    else:
        default_max = 4.5

    def solve_ik_ui(x, y, z):
        model = load_model()
        target = np.array([x, y, z], dtype=np.float32)
        result = solve_ik_raw(model, target)

        # Gating probabilities bar chart
        import plotly.graph_objects as go
        fig_gating = go.Figure()
        colors = [PUMA_COLORS[i % len(PUMA_COLORS)] for i in range(num_experts)]
        fig_gating.add_trace(go.Bar(
            x=[f"E{i}" for i in range(num_experts)],
            y=result["gating_weights"],
            marker_color=colors,
            hovertemplate="Expert %{x}: %{y:.1%}<extra></extra>",
        ))
        fig_gating.update_layout(
            title="Gating Probabilities",
            xaxis_title="Expert",
            yaxis_title="Probability",
            yaxis_range=[0, 1],
            paper_bgcolor="#0d0d1a",
            font=dict(color="#e0e0e0"),
            plot_bgcolor="#1a1a2e",
            height=300,
            margin=dict(l=20, r=20, t=40, b=20),
            showlegend=False,
        )

        # IK solution table
        q = result["selected_joint_angles"]
        joint_names = ["θ₁ (Shoulder pan)", "θ₂ (Shoulder lift)", "θ₃ (Elbow)",
                       "θ₄ (Wrist roll)", "θ₅ (Wrist pitch)", "θ₆ (Wrist yaw)"]
        solution_rows = [[joint_names[i], f"{q[i]:.4f} rad"] for i in range(6)]

        # Expert comparison
        comp_rows = []
        for i in range(num_experts):
            comp_rows.append([
                f"E{i}", f"{result['gating_weights'][i]:.3f}",
                f"{result['position_errors'][i]:.4f} m",
                f"({result['fk_positions'][i][0]:.2f}, "
                f"{result['fk_positions'][i][1]:.2f}, "
                f"{result['fk_positions'][i][2]:.2f})",
                "✓ ACTIVE" if i == result["dominant_expert"] else "",
            ])

        best_idx = int(result["position_errors"].argmin())
        best_err = result["position_errors"][best_idx]
        chosen_idx = result["dominant_expert"]
        chosen_err = result["position_errors"][chosen_idx]
        is_optimal = best_idx == chosen_idx

        # FK verification
        fk_pos = result["fk_positions"][chosen_idx]
        target_str = f"({x:.3f}, {y:.3f}, {z:.3f})"
        fk_str = f"({fk_pos[0]:.3f}, {fk_pos[1]:.3f}, {fk_pos[2]:.3f})"

        # Build summary
        summary = (
            f"**Target**: {target_str}  \n"
            f"**Selected Expert**: E{chosen_idx} (confidence: {result['dominant_confidence']:.3f})  \n"
            f"**FK Result**: {fk_str}  \n"
            f"**Position Error**: {chosen_err:.4f} m  \n"
            f"**Best Expert**: E{best_idx} (err={best_err:.4f}m) — "
            f"{'✅ Optimal' if is_optimal else '⚠️ Not optimal'}"
        )

        return fig_gating, summary, solution_rows, comp_rows

    with gr.Row():
        x_slider = gr.Slider(-default_max, default_max, value=2.0, label="X (m)")
        y_slider = gr.Slider(-default_max, default_max, value=1.0, label="Y (m)")
        z_slider = gr.Slider(0.1, 3.0, value=1.5, label="Z (m)")

    solve_btn = gr.Button("Solve IK", variant="primary")

    summary = gr.Markdown("Adjust target position and click **Solve IK**.")

    with gr.Row():
        with gr.Column(scale=1):
            gating_plot = gr.Plot(label="Gating Probabilities")
        with gr.Column(scale=1):
            gr.Markdown("### IK Solution")
            solution_table = gr.Dataframe(
                headers=["Joint", "Angle"],
                label="Joint Angles",
                row_count=6,
            )

    gr.Markdown("### Expert Comparison")
    comp_table = gr.Dataframe(
        headers=["Expert", "Gate Weight", "Position Error", "FK Position", "Status"],
        label="Expert Comparison",
        row_count=num_experts,
    )

    solve_btn.click(
        fn=solve_ik_ui,
        inputs=[x_slider, y_slider, z_slider],
        outputs=[gating_plot, summary, solution_table, comp_table],
    )

    # Auto-solve on slider change with debounce
    for slider in [x_slider, y_slider, z_slider]:
        slider.change(
            fn=solve_ik_ui,
            inputs=[x_slider, y_slider, z_slider],
            outputs=[gating_plot, summary, solution_table, comp_table],
        )


# ─── Tab 4: Explainability ──────────────────────────────────────────
def explainability_tab():
    import gradio as gr
    model = load_model()
    num_experts = model.num_experts

    def explain_ik(x, y, z, use_llm):
        model = load_model()
        target = np.array([x, y, z], dtype=np.float32)
        result = solve_ik_raw(model, target)
        e = result["dominant_expert"]
        weights = result["gating_weights"]
        top3 = np.argsort(weights)[::-1][:3]

        lines = [f"## Why Expert {e} Was Selected"]
        lines.append("")
        lines.append(f"The gating network predicts that Expert {e} is best suited for "
                     f"target ({x:.2f}, {y:.2f}, {z:.2f}) with "
                     f"{result['dominant_confidence']:.1%} confidence.")
        lines.append("")
        lines.append("### Decision Weights")
        for i in top3:
            lines.append(f"- **Expert {i}**: {weights[i] * 100:.1f}%")

        lines.append("")
        lines.append("### What If Another Expert?")
        q_chosen = result["selected_joint_angles"]
        for i in top3:
            if i == e:
                continue
            other_err = result["position_errors"][i]
            diff = np.abs(q_chosen - result["expert_outputs"][i]).mean()
            lines.append(f"- Expert {i}: error={other_err:.4f}m, "
                         f"mean joint diff={diff:.3f} rad")

        lines.append("")
        lines.append("### Joint Solution")
        joint_names = ["Shoulder pan", "Shoulder lift", "Elbow",
                       "Wrist roll", "Wrist pitch", "Wrist yaw"]
        for i in range(6):
            lines.append(f"- **{joint_names[i]}**: {q_chosen[i]:.3f} rad")

        lines.append("")
        lines.append("### Expert Contribution Breakdown")
        fk_pos = result["fk_positions"][e]
        lines.append(f"- Chosen expert E{e} places EE at "
                     f"({fk_pos[0]:.3f}, {fk_pos[1]:.3f}, {fk_pos[2]:.3f})")
        lines.append(f"- Position error: {result['position_errors'][e]:.4f} m")
        best = result["position_errors"].argmin()
        if best != e:
            lines.append(f"- Note: Expert E{best} achieves lower error "
                         f"({result['position_errors'][best]:.4f}m) but has lower "
                         f"gating weight ({weights[best]:.2f})")

        base_explanation = "\n".join(lines)

        if use_llm:
            try:
                import requests
                prompt = (
                    f"A Mixture-of-Experts IK model for PUMA 560 selected Expert {e} "
                    f"for target ({x:.2f}, {y:.2f}, {z:.2f}). "
                    f"Gating: " + ", ".join(
                        f"E{i}={weights[i]:.2f}" for i in range(num_experts)
                    ) + f". Error={result['position_errors'][e]:.4f}m. "
                    f"Explain the gating decision and what this reveals about "
                    f"the workspace partitioning in 3-4 sentences."
                )
                resp = requests.post(
                    "http://localhost:11434/api/generate",
                    json={"model": "llama3", "prompt": prompt, "stream": False},
                    timeout=30,
                )
                if resp.ok:
                    llm_text = resp.json()["response"]
                    base_explanation += f"\n\n### LLM Commentary\n{llm_text}"
            except Exception:
                base_explanation += "\n\n*LLM commentary unavailable (Ollama not reachable)*"

        return base_explanation

    with gr.Row():
        x_e = gr.Slider(-4.5, 4.5, value=2.0, label="X (m)")
        y_e = gr.Slider(-4.5, 4.5, value=1.0, label="Y (m)")
        z_e = gr.Slider(0.1, 3.0, value=1.5, label="Z (m)")

    with gr.Row():
        use_llm = gr.Checkbox(label="Use LLM commentary (Ollama)", value=False)
        explain_btn = gr.Button("Explain Solution", variant="primary")

    explanation_out = gr.Markdown("Set target position and click **Explain Solution**.")

    explain_btn.click(
        fn=explain_ik,
        inputs=[x_e, y_e, z_e, use_llm],
        outputs=[explanation_out],
    )


# ─── Tab 5: Training ─────────────────────────────────────────────────
def training_tab():
    import gradio as gr
    import plotly.graph_objects as go

    analysis = load_analysis()
    history = analysis.get("training_history") if analysis else None

    with gr.Tab("Loss Curves"):
        if history and "epoch" in history:
            epochs = history["epoch"]
            train_loss = history.get("train_loss", history.get("train_mse", []))
            val_mse = history.get("val_mse", [])

            fig_loss = go.Figure()
            if train_loss:
                fig_loss.add_trace(go.Scatter(
                    x=epochs[:len(train_loss)],
                    y=train_loss,
                    mode="lines",
                    name="Training Loss",
                    line=dict(color="#ff7f0e", width=2),
                ))
            if val_mse:
                fig_loss.add_trace(go.Scatter(
                    x=epochs[:len(val_mse)],
                    y=val_mse,
                    mode="lines",
                    name="Validation MSE",
                    line=dict(color="#1f77b4", width=2),
                ))
            fig_loss.update_layout(
                title="Training History",
                xaxis_title="Epoch",
                yaxis_title="Loss / MSE",
                paper_bgcolor="#0d0d1a",
                font=dict(color="#e0e0e0"),
                plot_bgcolor="#1a1a2e",
                height=400,
                margin=dict(l=40, r=20, t=40, b=40),
            )
            gr.Plot(fig_loss)

            # RMSE if available
            val_rmse = history.get("val_rmse", [])
            if val_rmse:
                fig_rmse = go.Figure()
                fig_rmse.add_trace(go.Scatter(
                    x=epochs[:len(val_rmse)],
                    y=val_rmse,
                    mode="lines",
                    name="Validation RMSE",
                    line=dict(color="#2ca02c", width=2),
                ))
                fig_rmse.update_layout(
                    title="Validation RMSE",
                    xaxis_title="Epoch",
                    yaxis_title="RMSE (rad)",
                    paper_bgcolor="#0d0d1a",
                    font=dict(color="#e0e0e0"),
                    plot_bgcolor="#1a1a2e",
                    height=300,
                    margin=dict(l=40, r=20, t=40, b=20),
                )
                gr.Plot(fig_rmse)
        else:
            gr.Markdown(
                "No training history available. The synthetic model was "
                "generated with direct expert training. Run the actual "
                "ik_moe training pipeline for full training curves."
            )

    with gr.Tab("Expert Utilization"):
        stats = analysis.get("expert_stats", []) if analysis else []
        if stats:
            experts = [s["expert_id"] for s in stats]
            util = [s["percentage"] for s in stats]
            colors = [PUMA_COLORS[i % len(PUMA_COLORS)] for i in experts]

            fig_util = go.Figure()
            fig_util.add_trace(go.Bar(
                x=[f"E{e}" for e in experts],
                y=util,
                marker_color=colors,
                hovertemplate="Expert %{x}: %{y:.1f}%<extra></extra>",
            ))
            fig_util.update_layout(
                title="Expert Utilization (% of workspace)",
                xaxis_title="Expert",
                yaxis_title="Coverage (%)",
                paper_bgcolor="#0d0d1a",
                font=dict(color="#e0e0e0"),
                plot_bgcolor="#1a1a2e",
                height=400,
                margin=dict(l=40, r=20, t=40, b=40),
            )
            gr.Plot(fig_util)

            # Confidence by expert
            confs = [s["mean_confidence"] for s in stats]
            fig_conf = go.Figure()
            fig_conf.add_trace(go.Bar(
                x=[f"E{e}" for e in experts],
                y=confs,
                marker_color=colors,
                hovertemplate="Expert %{x}: confidence=%{y:.2f}<extra></extra>",
            ))
            fig_conf.update_layout(
                title="Mean Gating Confidence by Expert",
                xaxis_title="Expert",
                yaxis_title="Confidence",
                paper_bgcolor="#0d0d1a",
                font=dict(color="#e0e0e0"),
                plot_bgcolor="#1a1a2e",
                height=300,
                margin=dict(l=40, r=20, t=40, b=20),
            )
            gr.Plot(fig_conf)
        else:
            gr.Markdown("No expert utilization data available.")

    with gr.Tab("Architecture"):
        arch = analysis.get("model_architecture", {}) if analysis else {}
        if arch:
            lines = ["## Model Architecture\n"]
            lines.append(f"- **Number of experts**: {arch.get('num_experts', '?')}")
            lines.append(f"- **Expert hidden dim**: {arch.get('hidden_dim', '?')}")
            lines.append(f"- **Gating hidden dim**: {arch.get('gate_hidden', '?')}")
            lines.append(f"- **Total parameters**: {arch.get('total_params', '?'):,}")
            lines.append(f"- **Input dimension**: {arch.get('input_dim', '?')} (x, y, z)")
            lines.append(f"- **Output dimension**: {arch.get('output_dim', '?')} "
                         f"(θ₁..θ₆)")
            lines.append(f"- **Gating temperature**: {arch.get('temperature', '?')}")
            lines.append("")
            lines.append("### Gating Network")
            lines.append("2-layer MLP: 3 → 32 → num_experts, with softmax")
            lines.append("")
            lines.append("### Expert Networks")
            lines.append("3-layer MLP: 3 → 128 → 128 → 6, with ReLU activations")
            lines.append("")
            lines.append("### Routing")
            lines.append("**Hard top-1 routing** during inference — each input is handled "
                         "by exactly one expert. This avoids averaging incompatible "
                         "joint angle solutions and makes the system inherently "
                         "explainable: you can see which region of the workspace "
                         "each expert specializes in.")
            gr.Markdown("\n".join(lines))
        else:
            gr.Markdown("No architecture data available.")


# ─── Main App ────────────────────────────────────────────────────────
def create_app():
    import gradio as gr

    # Ensure model exists
    model_path = os.path.join(MODELS_DIR, "synthetic_moe.pt")
    if not os.path.isfile(model_path):
        print("No synthetic model found. Running analyze_ik_moe.py...")
        from analyze_ik_moe import main as analyze_main
        analyze_main()

    # Ensure HTML files exist
    for script, outfile in [
        ("workspace_3d.py", "workspace_3d.html"),
        ("gating_heatmap.py", "gating_heatmap.html"),
    ]:
        path = os.path.join(BASE_DIR, outfile)
        if not os.path.isfile(path):
            print(f"Generating {outfile}...")
            import subprocess
            subprocess.run(
                [sys.executable, os.path.join(BASE_DIR, script)],
                cwd=BASE_DIR, capture_output=True,
            )

    with gr.Blocks(
        title="Explainable IK Visualizer",
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="indigo",
            neutral_hue="slate",
        ),
        css="""
        .container { max-width: 1400px; margin: auto; }
        body { background: #0d0d1a; }
        """,
    ) as app:
        gr.Markdown(
            "# 🤖 Explainable IK Visualizer — PUMA 560 MoE",
        )
        gr.Markdown(
            "Interactive dashboard for the Mixture-of-Experts Inverse Kinematics model. "
            "Explore the workspace, gating decisions, and individual expert contributions."
        )

        with gr.Tabs():
            with gr.Tab("3D Workspace"):
                workspace_tab()

            with gr.Tab("Gating Analysis"):
                gating_analysis_tab()

            with gr.Tab("IK Solver"):
                ik_solver_tab()

            with gr.Tab("Explainability"):
                explainability_tab()

            with gr.Tab("Training"):
                training_tab()

    return app


if __name__ == "__main__":
    app = create_app()
    app.launch(server_name="0.0.0.0", server_port=7863, show_error=True,share=True)
