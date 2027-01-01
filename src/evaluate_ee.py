"""Held-out end-effector evaluation for ik_moe.

What this measures
------------------
The original README headline (1.39 rad) is the RMS error of the six predicted
joint angles on a random 20% validation split of data/ik_dataset.npz. It is NOT
an end-effector metric, and joint angles are not unique for a given position
(IK is one-to-many), so a low joint-angle error is neither necessary nor
sufficient for a good IK solution.

This script evaluates three solvers on the same *fresh* held-out set:

  1. MoE      : models/best_model.pt (hard top-1 routing)
  2. MLP      : models/baseline.pt (3->256->256->6 MLP, normalised X and y)
  3. DLS      : iterative damped least-squares IK (multi-start, full 6-DOF pose)

For each prediction it runs forward kinematics (MuJoCo) and computes:

  * position error    ||p_pred - p_true|| in millimetres
  * orientation error geodesic angle between R_pred and R_true in degrees
  * joint RMSE        (reported only to connect back to the old 1.39 rad figure)

Success thresholds are stated explicitly:
  * strict : position <= 5 mm  AND orientation <= 5 deg
  * primary: position <= 10 mm AND orientation <= 10 deg

Usage
-----
# generate a fresh held-out set (seed differs from any training seed)
python3.12 src/data_gen.py --num-samples 2000 --seed 12345 \
    --output data/ik_heldout_seed12345.npz

python3.12 src/evaluate_ee.py \
    --test-data data/ik_heldout_seed12345.npz \
    --out results/ee_eval.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.fk import forward_kinematics_pose, get_joint_limits, site_jacobian
from src.model import ExplainableMoE


# ─────────────────────────────────────────────────────────────────────────────
# Rotation helpers
# ─────────────────────────────────────────────────────────────────────────────

def rotation_error_vector(R_target: np.ndarray, R_pred: np.ndarray) -> np.ndarray:
    """Axis-angle vector of R_target @ R_pred^T in world coordinates (radians)."""
    R = R_target @ R_pred.T
    cos_angle = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    angle = float(np.arccos(cos_angle))
    if angle < 1e-7:
        return 0.5 * np.array([
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1],
        ])
    if abs(np.pi - angle) < 1e-5:
        # Near pi: fall back to eigenvector of R with eigenvalue 1
        vals, vecs = np.linalg.eig(R)
        axis = np.real(vecs[:, np.argmin(np.abs(vals - 1.0))])
        axis = axis / (np.linalg.norm(axis) + 1e-12)
        return angle * axis
    axis = np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1],
    ]) / (2.0 * np.sin(angle))
    return angle * axis


def geodesic_angle_deg(R_target: np.ndarray, R_pred: np.ndarray) -> float:
    """Geodesic angle between two rotation matrices in degrees."""
    R = R_target @ R_pred.T
    cos_angle = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))


# ─────────────────────────────────────────────────────────────────────────────
# Learned models
# ─────────────────────────────────────────────────────────────────────────────

def load_moe(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = ExplainableMoE(
        input_dim=3,
        output_dim=6,
        num_experts=cfg["num_experts"],
        hidden_dim=cfg["hidden_dim"],
    )
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    mean = np.asarray(ck["normalization"]["mean"], dtype=np.float32).reshape(1, 3)
    std = np.asarray(ck["normalization"]["std"], dtype=np.float32).reshape(1, 3)
    return model, mean, std, ck.get("epoch"), ck.get("val_mse")


@torch.no_grad()
def predict_moe(model, mean, std, X: np.ndarray) -> np.ndarray:
    Xt = torch.from_numpy(X.astype(np.float32))
    Xn = (Xt - torch.from_numpy(mean)) / torch.from_numpy(std)
    out, _ = model(Xn, routing="hard")
    return out.numpy().astype(np.float64)


def load_mlp(path: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = nn.Sequential(
        nn.Linear(3, 256), nn.ReLU(),
        nn.Linear(256, 256), nn.ReLU(),
        nn.Linear(256, 6),
    )
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    norm = ck["norm"]
    return (
        model,
        np.asarray(norm["X_mean"], dtype=np.float32).reshape(1, 3),
        np.asarray(norm["X_std"], dtype=np.float32).reshape(1, 3),
        np.asarray(norm["y_mean"], dtype=np.float32).reshape(1, 6),
        np.asarray(norm["y_std"], dtype=np.float32).reshape(1, 6),
    )


@torch.no_grad()
def predict_mlp(model, X_mean, X_std, y_mean, y_std, X: np.ndarray) -> np.ndarray:
    Xt = torch.from_numpy(X.astype(np.float32))
    Xn = (Xt - torch.from_numpy(X_mean)) / torch.from_numpy(X_std)
    yn = model(Xn).numpy().astype(np.float64)
    return yn * y_std.astype(np.float64) + y_mean.astype(np.float64)


# ─────────────────────────────────────────────────────────────────────────────
# Damped least-squares IK (multi-start)
# ─────────────────────────────────────────────────────────────────────────────

def solve_dls(
    target_pos: np.ndarray,
    target_rot: np.ndarray,
    rng: np.random.Generator,
    restarts: int = 8,
    max_iters: int = 100,
    damping: float = 0.05,
    max_step: float = 0.5,
    pos_tol: float = 1e-5,
    rot_tol: float = 1e-4,
) -> np.ndarray:
    """Multi-start damped least-squares IK for the full 6-DOF pose.

    Fixed hyperparameters (not tuned on the evaluation set):
      restarts=8 (start 0 = all joints zero, 7 deterministic random starts),
      max_iters=100 per restart, damping=0.05, max step 0.5 rad,
      stop early when position < 1e-5 m and orientation < 1e-4 rad.
    The returned solution is the restart with the smallest error normalised by
    the primary success threshold (10 mm / 10 deg).
    """
    mins, maxs = get_joint_limits()
    mins = np.asarray(mins, dtype=np.float64)
    maxs = np.asarray(maxs, dtype=np.float64)

    best_q = None
    best_cost = float("inf")

    for r in range(restarts):
        if r == 0:
            q = np.zeros(6)
        else:
            q = rng.uniform(mins, maxs)
        q = np.clip(q, mins, maxs)

        for _ in range(max_iters):
            pos, rot = forward_kinematics_pose(q.tolist())
            ep = target_pos - pos
            er = rotation_error_vector(target_rot, rot)
            if np.linalg.norm(ep) < pos_tol and np.linalg.norm(er) < rot_tol:
                break
            J = site_jacobian(q.tolist())
            e = np.concatenate([ep, er])
            # dq = J^T (J J^T + lambda^2 I)^-1 e
            A = J @ J.T + (damping ** 2) * np.eye(6)
            dq = J.T @ np.linalg.solve(A, e)
            step_norm = np.linalg.norm(dq)
            if step_norm > max_step:
                dq *= max_step / step_norm
            q = np.clip(q + dq, mins, maxs)

        pos, rot = forward_kinematics_pose(q.tolist())
        pos_err_mm = 1000.0 * np.linalg.norm(target_pos - pos)
        ori_err_deg = geodesic_angle_deg(target_rot, rot)
        cost = np.hypot(pos_err_mm / 10.0, ori_err_deg / 10.0)
        if cost < best_cost:
            best_cost = cost
            best_q = q.copy()

    return best_q


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(
    q_pred: np.ndarray,
    q_true: np.ndarray,
    pos_err_mm: np.ndarray,
    ori_err_deg: np.ndarray,
    mins: np.ndarray,
    maxs: np.ndarray,
) -> dict:
    joint_rmse = float(np.sqrt(np.mean((q_pred - q_true) ** 2)))
    per_joint_rmse = np.sqrt(np.mean((q_pred - q_true) ** 2, axis=0))
    within_limits = np.all((q_pred >= mins - 1e-6) & (q_pred <= maxs + 1e-6), axis=1)
    return {
        "n_samples": int(len(q_true)),
        "position_mm": {
            "median": float(np.median(pos_err_mm)),
            "p95": float(np.percentile(pos_err_mm, 95)),
            "mean": float(np.mean(pos_err_mm)),
        },
        "orientation_deg": {
            "median": float(np.median(ori_err_deg)),
            "p95": float(np.percentile(ori_err_deg, 95)),
            "mean": float(np.mean(ori_err_deg)),
        },
        "success_rate_pct": {
            "pos<=5mm_and_ori<=5deg": float(100.0 * np.mean((pos_err_mm <= 5.0) & (ori_err_deg <= 5.0))),
            "pos<=10mm_and_ori<=10deg": float(100.0 * np.mean((pos_err_mm <= 10.0) & (ori_err_deg <= 10.0))),
            "pos<=25mm_and_ori<=15deg": float(100.0 * np.mean((pos_err_mm <= 25.0) & (ori_err_deg <= 15.0))),
        },
        "within_joint_limits_pct": float(100.0 * np.mean(within_limits)),
        "joint_rmse_rad": joint_rmse,
        "per_joint_rmse_rad": [float(v) for v in per_joint_rmse],
    }


def evaluate_predictions(q_pred, q_true, mins, maxs):
    n = len(q_true)
    pos_err_mm = np.zeros(n)
    ori_err_deg = np.zeros(n)
    true_pos = np.zeros((n, 3))
    true_rot = []
    for i in range(n):
        p_true, R_true = forward_kinematics_pose(q_true[i].tolist())
        p_pred, R_pred = forward_kinematics_pose(q_pred[i].tolist())
        true_pos[i] = p_true
        true_rot.append(R_true)
        pos_err_mm[i] = 1000.0 * np.linalg.norm(p_true - p_pred)
        ori_err_deg[i] = geodesic_angle_deg(R_true, R_pred)
    return pos_err_mm, ori_err_deg, true_pos, true_rot


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-data", default="data/ik_heldout_seed12345.npz")
    ap.add_argument("--moe-checkpoint", default="models/best_model.pt")
    ap.add_argument("--mlp-checkpoint", default="models/baseline.pt")
    ap.add_argument("--out", default="results/ee_eval.json")
    ap.add_argument("--dls-restarts", type=int, default=8)
    ap.add_argument("--dls-iters", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N samples (0 = all)")
    args = ap.parse_args()

    if not os.path.exists(args.test_data):
        print(f"ERROR: held-out set not found: {args.test_data}", file=sys.stderr)
        print("Generate it first with:", file=sys.stderr)
        print("  python3.12 src/data_gen.py --num-samples 2000 --seed 12345 \\", file=sys.stderr)
        print("      --output data/ik_heldout_seed12345.npz", file=sys.stderr)
        return 2

    data = np.load(args.test_data)
    X = data["X"].astype(np.float64)
    q_true = data["y"].astype(np.float64)
    if args.limit:
        X = X[:args.limit]
        q_true = q_true[:args.limit]
    n = len(q_true)

    mins, maxs = get_joint_limits()
    mins = np.asarray(mins, dtype=np.float64)
    maxs = np.asarray(maxs, dtype=np.float64)

    print(f"Held-out set: {args.test_data} ({n} samples)")

    results = {
        "test_data": args.test_data,
        "n_samples": n,
        "thresholds": {"strict": "pos<=5mm & ori<=5deg", "primary": "pos<=10mm & ori<=10deg"},
        "models": {},
    }

    # Ground-truth forward kinematics once
    true_pos = np.zeros((n, 3))
    true_rot = []
    for i in range(n):
        p, R = forward_kinematics_pose(q_true[i].tolist())
        true_pos[i] = p
        true_rot.append(R)

    def score(name, q_pred, meta):
        t0 = time.time()
        pos_err_mm = np.zeros(n)
        ori_err_deg = np.zeros(n)
        for i in range(n):
            p_pred, R_pred = forward_kinematics_pose(q_pred[i].tolist())
            pos_err_mm[i] = 1000.0 * np.linalg.norm(true_pos[i] - p_pred)
            ori_err_deg[i] = geodesic_angle_deg(true_rot[i], R_pred)
        m = compute_metrics(q_pred, q_true, pos_err_mm, ori_err_deg, mins, maxs)
        m["meta"] = meta
        m["eval_seconds"] = time.time() - t0
        results["models"][name] = m
        print(f"\n[{name}]")
        print(f"  pos err (mm):  median {m['position_mm']['median']:.2f} | p95 {m['position_mm']['p95']:.2f} | mean {m['position_mm']['mean']:.2f}")
        print(f"  ori err (deg): median {m['orientation_deg']['median']:.2f} | p95 {m['orientation_deg']['p95']:.2f} | mean {m['orientation_deg']['mean']:.2f}")
        print(f"  success <=5mm & <=5deg : {m['success_rate_pct']['pos<=5mm_and_ori<=5deg']:.2f}%")
        print(f"  success <=10mm & <=10deg: {m['success_rate_pct']['pos<=10mm_and_ori<=10deg']:.2f}%")
        print(f"  within joint limits    : {m['within_joint_limits_pct']:.2f}%")
        print(f"  joint RMSE (rad)       : {m['joint_rmse_rad']:.4f}")
        return m

    # 1. MoE
    moe, mean, std, epoch, val_mse = load_moe(args.moe_checkpoint)
    q_moe = predict_moe(moe, mean, std, X)
    score("moe", q_moe, {"checkpoint": args.moe_checkpoint, "epoch": epoch, "stored_val_mse": val_mse})

    # 2. Plain MLP
    mlp, x_mean, x_std, y_mean, y_std = load_mlp(args.mlp_checkpoint)
    q_mlp = predict_mlp(mlp, x_mean, x_std, y_mean, y_std, X)
    score("mlp", q_mlp, {"checkpoint": args.mlp_checkpoint})

    # 3. Damped least squares (multi-start, full pose)
    print("\nRunning DLS baseline...")
    rng = np.random.default_rng(0)
    q_dls = np.zeros_like(q_true)
    t0 = time.time()
    for i in range(n):
        q_dls[i] = solve_dls(
            true_pos[i], true_rot[i], rng,
            restarts=args.dls_restarts, max_iters=args.dls_iters,
        )
        if (i + 1) % 200 == 0:
            print(f"  DLS {i+1}/{n} ({time.time()-t0:.1f}s)")
    print(f"  DLS done in {time.time()-t0:.1f}s")
    score("dls", q_dls, {
        "restarts": args.dls_restarts,
        "max_iters": args.dls_iters,
        "damping": 0.05,
        "max_step_rad": 0.5,
    })

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
