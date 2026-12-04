"""ik_solver_demo.py — Interactive IK solver CLI with explainability."""

import argparse
import json
import os
import sys
import warnings

import numpy as np
import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

A2, A3, D1 = 3.0, 2.0, 1.0

PUMA_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    "#bcbd22", "#17becf",
]


def _load_model():
    sys.path.insert(0, BASE_DIR)
    from analyze_ik_moe import ExplainableMoE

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


def fk(q):
    c1, s1 = np.cos(q[0]), np.sin(q[0])
    c2, s2 = np.cos(q[1]), np.sin(q[1])
    c23 = np.cos(q[1] + q[2])
    s23 = np.sin(q[1] + q[2])
    px = (A2 * c2 + A3 * c23) * c1
    py = (A2 * c2 + A3 * c23) * s1
    pz = D1 + A2 * s2 + A3 * s23
    return np.array([px, py, pz])


def solve_ik(model, target):
    """Solve IK for a target position and return full analysis."""
    X_t = torch.from_numpy(np.array(target, dtype=np.float32).reshape(1, 3))

    with torch.no_grad():
        gate_logits = model.gate(X_t)
        weights = F.softmax(gate_logits / model.temperature, dim=1)
        weights_np = weights.numpy()[0]

        # Get each expert's solution
        expert_outputs = []
        for i in range(model.num_experts):
            out = model.experts[i](X_t)
            expert_outputs.append(out.numpy()[0])
        expert_outputs = np.array(expert_outputs)

        # Top-1 expert
        dominant_idx = int(weights.argmax(dim=1).item())
        dominant_conf = float(weights.max(dim=1).values.item())

        # Forward kinematics for each expert's solution
        fk_positions = []
        for q in expert_outputs:
            fk_positions.append(fk(q))
        fk_positions = np.array(fk_positions)

        # Position errors
        pos_errors = np.linalg.norm(fk_positions - target, axis=1)
        joint_angles = expert_outputs[dominant_idx]

    return {
        "target": np.array(target),
        "gating_weights": weights_np,
        "dominant_expert": dominant_idx,
        "dominant_confidence": dominant_conf,
        "expert_outputs": expert_outputs,
        "fk_positions": fk_positions,
        "position_errors": pos_errors,
        "selected_joint_angles": joint_angles,
    }


def print_analysis(result, verbose=True):
    t = result["target"]
    print("\n" + "=" * 65)
    print("  IK SOLVER — MoE Analysis")
    print("=" * 65)

    print(f"\n  Target position: ({t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f})")

    print(f"\n  Gating Network:")
    for i, w in enumerate(result["gating_weights"]):
        bar = "█" * int(w * 40)
        pct = w * 100
        marker = " ← ACTIVE" if i == result["dominant_expert"] else ""
        print(f"    Expert {i}: {pct:5.1f}% {bar:40s}{marker}")

    print(f"\n  Selected expert: E{result['dominant_expert']} "
          f"(confidence: {result['dominant_confidence']:.3f})")

    q = result["selected_joint_angles"]
    print(f"\n  IK Solution (joint angles in rad):")
    for i in range(6):
        print(f"    θ{i + 1} = {q[i]:.4f}")

    fk_pos = result["fk_positions"][result["dominant_expert"]]
    print(f"\n  Forward Kinematics:")
    print(f"    EE position: ({fk_pos[0]:.3f}, {fk_pos[1]:.3f}, {fk_pos[2]:.3f})")
    pos_err = result["position_errors"][result["dominant_expert"]]
    print(f"    Position error: {pos_err:.4f} m")
    print(f"    Target:          ({t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f})")

    print(f"\n  Expert Comparison (position error in m):")
    for i in range(len(result["gating_weights"])):
        err = result["position_errors"][i]
        w = result["gating_weights"][i]
        fkp = result["fk_positions"][i]
        print(f"    E{i}: err={err:.4f} | gate={w:.2f} | "
              f"solution at ({fkp[0]:.2f}, {fkp[1]:.2f}, {fkp[2]:.2f})")

    print(f"\n  Best expert by position error: "
          f"E{result['position_errors'].argmin()} "
          f"(err={result['position_errors'].min():.4f} m)")
    print(f"  Chosen expert:                  "
          f"E{result['dominant_expert']} "
          f"(err={result['position_errors'][result['dominant_expert']]:.4f} m)")

    return result


def explain_solution(result, use_llm=False):
    """Generate explanation text for the solution."""
    t = result["target"]
    e = result["dominant_expert"]
    q = result["selected_joint_angles"]
    err = result["position_errors"][e]
    weights = result["gating_weights"]

    # Top 3 experts
    top3 = np.argsort(weights)[::-1][:3]

    lines = []
    lines.append(f"## Why Expert {e} Was Selected")
    lines.append("")
    lines.append(f"The target position ({t[0]:.2f}, {t[1]:.2f}, {t[2]:.2f}) falls within "
                 f"the region specialized by Expert {e}.")
    lines.append("")
    lines.append("### Gating Network Decision")
    for i in top3:
        lines.append(f"- **Expert {i}**: {weights[i] * 100:.1f}% probability")
    lines.append("")
    lines.append(f"### Solution Quality")
    lines.append(f"- Position error: {err:.4f} m")
    lines.append(f"- Confidence: {result['dominant_confidence']:.2f}")
    lines.append("")

    # What other experts would give
    lines.append("### What If Another Expert Was Chosen?")
    for i in top3:
        if i == e:
            continue
        other_err = result["position_errors"][i]
        other_q = result["expert_outputs"][i]
        diff = np.abs(q - other_q).mean()
        lines.append(f"- **Expert {i}** would give err={other_err:.4f}m "
                     f"(mean joint diff: {diff:.3f} rad)")
    lines.append("")
    lines.append(f"### Joint Angle Solution")
    joint_names = ["Shoulder pan", "Shoulder lift", "Elbow",
                   "Wrist roll", "Wrist pitch", "Wrist yaw"]
    for i in range(6):
        lines.append(f"- **{joint_names[i]}** (θ{i+1}): {q[i]:.3f} rad")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Interactive IK Solver CLI with MoE Explainability"
    )
    parser.add_argument("--target", type=float, nargs=3,
                        default=[2.0, 1.0, 1.5],
                        metavar=("X", "Y", "Z"),
                        help="Target position (x y z) in meters")
    parser.add_argument("--llm", action="store_true",
                        help="Use Ollama for LLM commentary")
    parser.add_argument("--explain", action="store_true",
                        help="Print detailed explainability report")
    args = parser.parse_args()

    model = _load_model()
    if model is None:
        return

    result = solve_ik(model, args.target)
    print_analysis(result)

    if args.explain:
        print("\n" + "=" * 65)
        explanation = explain_solution(result, use_llm=args.llm)
        print(explanation)

        if args.llm:
            try:
                import requests
                prompt = (
                    f"You are a robotics explainability system. "
                    f"A Mixture-of-Experts IK model selected Expert "
                    f"{result['dominant_expert']} for target position "
                    f"({args.target[0]:.2f}, {args.target[1]:.2f}, {args.target[2]:.2f}). "
                    f"The gating probabilities were: "
                    + ", ".join(f"E{i}={result['gating_weights'][i]:.2f}"
                                for i in range(len(result['gating_weights'])))
                    + f". Position error is {result['position_errors'][result['dominant_expert']]:.4f}m. "
                    f"Explain why this expert was a good choice and what the "
                    f"gating network is doing in 3-4 sentences."
                )
                resp = requests.post(
                    "http://localhost:11434/api/generate",
                    json={"model": "llama3", "prompt": prompt,
                          "stream": False},
                    timeout=30,
                )
                if resp.ok:
                    print("\n  LLM Commentary (Ollama):")
                    print(f"  {resp.json()['response']}")
                else:
                    print(f"\n  Ollama error: {resp.status_code}")
            except Exception as exc:
                print(f"\n  Ollama unavailable: {exc}")

    print("\nDone.")


if __name__ == "__main__":
    main()
