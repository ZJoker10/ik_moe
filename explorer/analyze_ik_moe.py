"""analyze_ik_moe.py — Analyze trained MoE model or create synthetic one."""

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IK_MOE_DIR = os.environ.get("IK_MOE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MODELS_DIR = os.path.join(BASE_DIR, "models")
ANALYSIS_PATH = os.path.join(BASE_DIR, "moe_analysis.json")

# PUMA 560 DH params
A2, A3, D1 = 3.0, 2.0, 1.0


def forward_kinematics(q):
    """Compute EE position from 6 joint angles using PUMA 560 FK."""
    c1, s1 = np.cos(q[0]), np.sin(q[0])
    c2, s2 = np.cos(q[1]), np.sin(q[1])
    c23 = np.cos(q[1] + q[2])
    s23 = np.sin(q[1] + q[2])
    px = (A2 * c2 + A3 * c23) * c1
    py = (A2 * c2 + A3 * c23) * s1
    pz = D1 + A2 * s2 + A3 * s23
    return np.array([px, py, pz])


class Expert(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=128, output_dim=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        return self.net(x)


class ExplainableMoE(nn.Module):
    def __init__(self, input_dim=3, output_dim=6, num_experts=8,
                 hidden_dim=128, gate_hidden=32, temperature=0.5):
        super().__init__()
        self.num_experts = num_experts
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.temperature = temperature
        self.hidden_dim = hidden_dim
        self.gate_hidden = gate_hidden

        self.experts = nn.ModuleList([
            Expert(input_dim, hidden_dim, output_dim) for _ in range(num_experts)
        ])

        self.gate = nn.Sequential(
            nn.Linear(input_dim, gate_hidden),
            nn.ReLU(),
            nn.Linear(gate_hidden, num_experts),
        )

    def forward(self, x, routing="hard"):
        gate_logits = self.gate(x)
        weights = F.softmax(gate_logits / self.temperature, dim=1)

        if routing == "soft":
            expert_outputs = torch.stack(
                [self.experts[i](x) for i in range(self.num_experts)], dim=-1
            )
            joint_angles = (expert_outputs * weights.unsqueeze(1)).sum(dim=-1)
            return joint_angles, weights

        expert_indices = weights.argmax(dim=1)
        one_hot = F.one_hot(expert_indices, self.num_experts).float()
        weights_st = one_hot.detach() + weights - weights.detach()

        outputs = []
        for i in range(self.num_experts):
            mask = expert_indices == i
            if mask.any():
                out = self.experts[i](x[mask])
                if routing == "st":
                    out = out * weights_st[mask, i].unsqueeze(1)
                outputs.append(out)
            else:
                outputs.append(torch.empty(0, self.output_dim, device=x.device))

        joint_angles = torch.zeros(x.shape[0], self.output_dim, device=x.device)
        for i in range(self.num_experts):
            mask = expert_indices == i
            if mask.any():
                joint_angles[mask] = outputs[i]

        return joint_angles, (weights_st if routing == "st" else one_hot)

    def get_gating_weights(self, x):
        gate_logits = self.gate(x)
        return F.softmax(gate_logits / self.temperature, dim=1)

    def dominant_expert(self, x):
        return self.get_gating_weights(x).argmax(dim=1)

    def param_count(self):
        return sum(p.numel() for p in self.parameters())


def make_synthetic_dataset(n_samples=50000, seed=42):
    rng = np.random.RandomState(seed)

    # 8 RBF centers distributed throughout the PUMA 560 workspace
    centers = np.array([
        [3.0, 0.0, 1.0],   # E0: far right
        [0.0, 3.0, 0.8],   # E1: far front
        [-3.0, 0.0, 1.0],  # E2: far left
        [0.0, -3.0, 0.8],  # E3: far back
        [1.5, 1.5, 2.0],   # E4: front-right high
        [-1.5, 1.5, 2.0],  # E5: front-left high
        [1.5, -1.5, 1.5],  # E6: back-right mid
        [-1.5, -1.5, 2.0], # E7: back-left high
    ])

    joint_ranges = [
        (-2.79, 2.79), (-3.14, 0.79), (-0.79, 3.14),
        (-1.57, 1.57), (-1.57, 1.57), (-1.57, 1.57),
    ]

    qs, pos, lbs = [], [], []
    per_expert = int(n_samples / len(centers) * 1.5)

    for e, center in enumerate(centers):
        for _ in range(per_expert):
            q = np.array([rng.uniform(low, high) for low, high in joint_ranges])
            p = forward_kinematics(q)
            # Blend toward expert's center + noise for smooth transitions
            blend = 0.3 + rng.uniform(0, 0.5)
            p = p * (1 - blend) + center * blend + rng.randn(3) * 0.15
            if np.linalg.norm(p[:2]) > 4.8 or p[2] < 0.05 or p[2] > 3.0:
                continue
            qs.append(q)
            pos.append(p)
            lbs.append(e)

    X = np.array(pos, dtype=np.float32)
    y = np.array(qs, dtype=np.float32)
    labels = np.array(lbs, dtype=np.int64)
    return X, y, labels, centers


def build_synthetic_moe(num_experts=8, seed=42):
    print("Creating synthetic MoE model...")
    X, y, labels, centers = make_synthetic_dataset(n_samples=50000, seed=seed)
    print(f"  Dataset: {X.shape[0]} samples, {X.shape[1]}D input, {y.shape[1]}D output")

    model = ExplainableMoE(num_experts=num_experts, hidden_dim=128, gate_hidden=48)

    # Use k-means to get good initial gating labels
    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters=num_experts, random_state=seed, n_init=10)
    kmeans_labels = kmeans.fit_predict(X)

    # Train gating network on k-means labels
    print("  Initializing gating network with k-means...")
    X_t = torch.from_numpy(X)
    opt_g = torch.optim.Adam(model.gate.parameters(), lr=1e-2)
    model.train()
    for epoch in range(150):
        opt_g.zero_grad()
        logits = model.gate(X_t)
        loss = F.cross_entropy(logits, torch.from_numpy(kmeans_labels).long())
        loss.backward()
        opt_g.step()

    with torch.no_grad():
        gate_acc = (model.gate(X_t).argmax(dim=1) == torch.from_numpy(kmeans_labels)).float().mean().item()
    print(f"  Gate init accuracy vs k-means: {gate_acc * 100:.1f}%")

    y_t = torch.from_numpy(y)

    # Train each expert on its assigned partition
    print("  Training experts on partitioned workspace...")
    model.eval()
    with torch.no_grad():
        assignments = model.dominant_expert(X_t)

    for i in range(num_experts):
        mask = assignments == i
        n = mask.sum().item()
        if n < 50:
            print(f"    Expert {i}: only {n} samples — skipping")
            continue
        X_i = X_t[mask]
        y_i = y_t[mask]
        opt = torch.optim.Adam(model.experts[i].parameters(), lr=3e-3)
        model.experts[i].train()
        for epoch in range(200):
            opt.zero_grad()
            pred = model.experts[i](X_i)
            loss = F.mse_loss(pred, y_i)
            loss.backward()
            opt.step()
        model.experts[i].eval()
        with torch.no_grad():
            final = F.mse_loss(model.experts[i](X_i), y_i).item()
        print(f"    Expert {i}: {n} samples, MSE = {final:.6f}")

    # Refine gating network using the true labels
    print("  Refining gating network on ground-truth labels...")
    opt_g = torch.optim.Adam(model.gate.parameters(), lr=1e-3)
    gt_labels = torch.from_numpy(labels).long()
    model.train()
    for epoch in range(200):
        opt_g.zero_grad()
        logits = model.gate(X_t)
        # Use label smoothing for better generalization
        loss = F.cross_entropy(logits, gt_labels, label_smoothing=0.1)
        loss.backward()
        opt_g.step()

    # Final co-training: train gate + experts jointly
    print("  Joint fine-tuning...")
    all_params = list(model.gate.parameters())
    for expert in model.experts:
        all_params.extend(expert.parameters())
    opt_all = torch.optim.Adam(all_params, lr=1e-3)
    model.train()
    for epoch in range(100):
        opt_all.zero_grad()
        pred, weights = model(X_t, routing="st")
        mse_loss = F.mse_loss(pred, y_t)
        # Auxiliary: encourage correct gating
        gate_logits = model.gate(X_t)
        aux_loss = F.cross_entropy(gate_logits, gt_labels, label_smoothing=0.05)
        loss = mse_loss + 0.1 * aux_loss
        loss.backward()
        opt_all.step()

    model.eval()

    # Validate
    with torch.no_grad():
        pred_angles, weights = model(X_t, routing="hard")
        mse = F.mse_loss(pred_angles, y_t).item()
        final_logits = model.gate(X_t)
        acc = (final_logits.argmax(dim=1) == gt_labels).float().mean().item()
        util = torch.bincount(weights.argmax(dim=1), minlength=num_experts).float()
        util = util / util.sum()
    print(f"  Gate accuracy: {acc * 100:.1f}%")
    print(f"  Overall MSE:   {mse:.6f} (RMSE: {np.sqrt(mse):.4f} rad)")
    print(f"  Expert util:   " + ", ".join(f"E{i}: {u*100:.0f}%" for i, u in enumerate(util)))

    # Save
    os.makedirs(MODELS_DIR, exist_ok=True)
    path = os.path.join(MODELS_DIR, "synthetic_moe.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": {
            "num_experts": num_experts,
            "hidden_dim": 128,
            "gate_hidden": 48,
            "input_dim": 3,
            "output_dim": 6,
            "temperature": 0.5,
        },
        "val_mse": mse,
        "dataset": "synthetic",
    }, path)
    print(f"  Saved: {path}")

    return model


def try_load_checkpoints():
    """Try to load trained models from ik_moe project."""
    candidates = [
        os.path.join(IK_MOE_DIR, "models", "best_model.pt"),
        os.path.join(IK_MOE_DIR, "models", "latest_model.pt"),
        os.path.join(IK_MOE_DIR, "models", "baseline.pt"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                ckpt = torch.load(path, map_location="cpu", weights_only=False)
                cfg = ckpt.get("config", {})
                model = ExplainableMoE(
                    num_experts=cfg.get("num_experts", 4),
                    hidden_dim=cfg.get("hidden_dim", 128),
                    gate_hidden=cfg.get("gate_hidden", 32),
                )
                model.load_state_dict(ckpt["model_state_dict"])
                model.eval()
                val_mse = ckpt.get("val_mse", None)
                print(f"  Loaded: {path}")
                print(f"    Experts: {model.num_experts}, Hidden: {model.hidden_dim}")
                if val_mse is not None:
                    print(f"    Val MSE: {val_mse:.6f} (RMSE: {np.sqrt(val_mse):.4f})")
                return model, ckpt
            except Exception as e:
                print(f"  Warning: failed to load {path}: {e}")
    return None, None


def try_load_training_history():
    path = os.path.join(IK_MOE_DIR, "models", "training_history.csv")
    if os.path.isfile(path):
        try:
            data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding=None)
            return {name: data[name].tolist() for name in data.dtype.names}
        except Exception:
            pass
    return None


def analyze_workspace(model, n_points=5000, seed=42):
    rng = np.random.RandomState(seed)
    joint_ranges = [
        (-2.79, 2.79), (-3.14, 0.79), (-0.79, 3.14),
        (-1.57, 1.57), (-1.57, 1.57), (-1.57, 1.57),
    ]
    positions = []
    for _ in range(n_points):
        q = np.array([rng.uniform(low, high) for low, high in joint_ranges])
        pos = forward_kinematics(q)
        positions.append(pos)
    positions = np.array(positions)

    with torch.no_grad():
        X_t = torch.from_numpy(positions.astype(np.float32))
        weights = model.get_gating_weights(X_t)
        dom = weights.argmax(dim=1).numpy()
        conf = weights.max(dim=1).values.numpy()

    expert_stats = []
    for i in range(model.num_experts):
        mask = dom == i
        n = mask.sum()
        if n > 0:
            pts = positions[mask]
            expert_stats.append({
                "expert_id": int(i),
                "num_points": int(n),
                "percentage": float(n / n_points * 100),
                "center": pts.mean(axis=0).tolist(),
                "radius": float(np.max(np.linalg.norm(pts - pts.mean(axis=0), axis=1))),
                "mean_confidence": float(conf[mask].mean()),
            })
        else:
            expert_stats.append({
                "expert_id": int(i), "num_points": 0,
                "percentage": 0.0, "center": [0, 0, 0],
                "radius": 0.0, "mean_confidence": 0.0,
            })

    return {
        "workspace_center": positions.mean(axis=0).tolist(),
        "workspace_radius": float(np.max(np.linalg.norm(positions - positions.mean(axis=0), axis=1))),
        "bounds": {
            "x": [float(positions[:, 0].min()), float(positions[:, 0].max())],
            "y": [float(positions[:, 1].min()), float(positions[:, 1].max())],
            "z": [float(positions[:, 2].min()), float(positions[:, 2].max())],
        },
        "expert_stats": expert_stats,
    }


def main():
    print("=" * 60)
    print("  Explainable IK MoE — Model Analysis")
    print("=" * 60)

    # Always use synthetic model for consistent FK throughout the visualizer.
    # The ik_moe model uses MuJoCo FK (different DH params), and is loaded
    # only for reference metadata.
    model_path = os.path.join(MODELS_DIR, "synthetic_moe.pt")
    if os.path.isfile(model_path):
        print(f"\nLoading existing synthetic model from {model_path}...")
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})
        model = ExplainableMoE(
            num_experts=cfg.get("num_experts", 8),
            hidden_dim=cfg.get("hidden_dim", 128),
            gate_hidden=cfg.get("gate_hidden", 32),
            temperature=cfg.get("temperature", 0.5),
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        print(f"  Loaded synthetic model ({model.num_experts} experts)")
    else:
        print("\nNo synthetic model found. Creating one...\n")
        model = build_synthetic_moe(num_experts=8)

    # Try loading training history from ik_moe for reference
    history = try_load_training_history()

    print("\nAnalyzing workspace coverage...")
    analysis = analyze_workspace(model)

    # Add training history if available
    if history is not None:
        analysis["training_history"] = {
            k: v if isinstance(v, list) else v.tolist()
            for k, v in history.items()
        }
        print(f"  Training history: {len(analysis['training_history'].get('epoch', []))} epochs")

    # Add model architecture
    analysis["model_architecture"] = {
        "num_experts": model.num_experts,
        "hidden_dim": model.hidden_dim,
        "gate_hidden": model.gate_hidden,
        "total_params": model.param_count(),
        "input_dim": model.input_dim,
        "output_dim": model.output_dim,
        "temperature": model.temperature,
    }

    print(f"\n  Workspace center: {analysis['workspace_center']}")
    print(f"  Workspace radius: {analysis['workspace_radius']:.3f}")
    print(f"\n  Expert specialization:")
    for s in analysis["expert_stats"]:
        print(f"    E{s['expert_id']}: {s['percentage']:.1f}% — "
              f"center=({s['center'][0]:.2f}, {s['center'][1]:.2f}, {s['center'][2]:.2f}), "
              f"confidence={s['mean_confidence']:.2f}")

    with open(ANALYSIS_PATH, "w") as f:
        json.dump(analysis, f, indent=2)
    print(f"\nAnalysis saved: {ANALYSIS_PATH}")
    print("Done.")

    return model, analysis


if __name__ == "__main__":
    main()
