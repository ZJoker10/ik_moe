"""
data_gen.py — Synthetic IK dataset generation using MuJoCo FK.

Generates paired (position → joint_angles) data by sampling random
valid joint configurations and computing forward kinematics.

Usage:
    python3.12 src/data_gen.py --num-samples 50000 --output data/ik_dataset.npz
    python3.12 src/data_gen.py --num-samples 100000 --manip-threshold 0.01 --visualize
"""

import argparse
import os
import sys
import time
from typing import Tuple

import numpy as np

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.fk import forward_kinematics, get_joint_limits


def compute_manipulability(jacobian: np.ndarray) -> float:
    """
    Compute the manipulability measure w = sqrt(det(J @ J^T)).

    A low manipulability indicates proximity to a singularity.
    For a 6-DOF arm, J is (3, 6) for position-only Jacobian.
    """
    u, s, vh = np.linalg.svd(jacobian)
    # Product of singular values = sqrt(det(J J^T))
    return np.prod(s[s > 1e-10])


def numerical_jacobian(
    joint_angles: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """
    Compute the position Jacobian (3×6) numerically using finite differences.

    J_ij = ∂p_i / ∂θ_j  where p = (x, y, z) and θ = (θ₁..θ₆)
    """
    jac = np.zeros((3, 6))
    pos0 = np.array(forward_kinematics(joint_angles.tolist()))

    for j in range(6):
        angles_plus = joint_angles.copy()
        angles_plus[j] += eps
        pos_plus = np.array(forward_kinematics(angles_plus.tolist()))
        jac[:, j] = (pos_plus - pos0) / eps

    return jac


def sample_random_configuration() -> np.ndarray:
    """Sample a random valid joint configuration within limits."""
    mins, maxs = get_joint_limits()
    config = np.array([
        np.random.uniform(mins[i], maxs[i])
        for i in range(6)
    ])
    return config


def generate_dataset(
    num_samples: int = 50000,
    manipulability_threshold: float = 0.005,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a paired IK dataset by random FK sampling.

    Strategy:
        1. Sample random joint configurations within limits.
        2. Compute forward kinematics to get (x, y, z) position.
        3. Reject samples near singularities (low manipulability).
        4. Store as X=(N,3) positions, y=(N,6) joint angles.

    Args:
        num_samples: Number of valid samples to generate.
        manipulability_threshold: Minimum manipulability to accept.
                                 Lower = more samples but near-singular.
        verbose: Print progress.

    Returns:
        X: (N, 3) array of end-effector positions.
        y: (N, 6) array of corresponding joint angles.
    """
    X_list = []
    y_list = []
    attempted = 0
    rejected_singular = 0
    rejected_outside = 0

    # Known reachable workspace bounds
    ws_bounds = {
        'x': (-0.75, 0.75),
        'y': (-0.75, 0.75),
        'z': (0.0, 1.2),
    }

    start_time = time.time()
    last_log = time.time()

    while len(X_list) < num_samples:
        # Sample random joint angles
        q = sample_random_configuration()
        attempted += 1

        # Compute FK
        pos = np.array(forward_kinematics(q.tolist()))

        # Basic reachability check: reject if wildly outside workspace
        if not (
            ws_bounds['x'][0] <= pos[0] <= ws_bounds['x'][1]
            and ws_bounds['y'][0] <= pos[1] <= ws_bounds['y'][1]
            and ws_bounds['z'][0] <= pos[2] <= ws_bounds['z'][1]
        ):
            rejected_outside += 1
            continue

        # Compute manipulability and reject near-singular configurations
        # This ensures diverse, well-conditioned training data
        jac = numerical_jacobian(q)
        w = compute_manipulability(jac)

        if w < manipulability_threshold:
            rejected_singular += 1
            continue

        # Accept
        X_list.append(pos)
        y_list.append(q)

        # Log progress
        if verbose and (time.time() - last_log > 2.0):
            elapsed = time.time() - start_time
            rate = attempted / elapsed
            pct = len(X_list) / num_samples * 100
            print(
                f"\r  Generated {len(X_list)}/{num_samples} "
                f"({pct:.0f}%) | "
                f"attempted: {attempted} | "
                f"rejected (singular): {rejected_singular} | "
                f"rejected (bounds): {rejected_outside} | "
                f"rate: {rate:.0f} samples/s",
                end="", flush=True
            )
            last_log = time.time()

    if verbose:
        elapsed = time.time() - start_time
        print(f"\nDone. Generated {num_samples} samples in {elapsed:.1f}s.")
        print(f"  Acceptance rate: {num_samples/attempted*100:.1f}%")
        print(f"  Rejected (singular): {rejected_singular}")
        print(f"  Rejected (bounds):   {rejected_outside}")

    X = np.array(X_list)
    y = np.array(y_list)
    return X, y


def compute_workspace_bounds(X: np.ndarray) -> dict:
    """Compute the bounding box of the generated workspace."""
    return {
        'x_min': float(X[:, 0].min()),
        'x_max': float(X[:, 0].max()),
        'y_min': float(X[:, 1].min()),
        'y_max': float(X[:, 1].max()),
        'z_min': float(X[:, 2].min()),
        'z_max': float(X[:, 2].max()),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic IK dataset using MuJoCo FK"
    )
    parser.add_argument(
        "--num-samples", type=int, default=50000,
        help="Number of valid samples to generate (default: 50000)"
    )
    parser.add_argument(
        "--output", type=str, default="data/ik_dataset.npz",
        help="Output path for the .npz file (default: data/ik_dataset.npz)"
    )
    parser.add_argument(
        "--manip-threshold", type=float, default=0.005,
        help="Minimum manipulability to accept (default: 0.005)"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility"
    )
    parser.add_argument(
        "--visualize", action="store_true",
        help="Generate a quick scatter plot of the workspace"
    )
    args = parser.parse_args()

    np.random.seed(args.seed)

    print(f"Generating {args.num_samples} IK samples...")
    print(f"  Manipulability threshold: {args.manip_threshold}")
    print()

    X, y = generate_dataset(
        num_samples=args.num_samples,
        manipulability_threshold=args.manip_threshold,
    )

    # Get joint limits for metadata
    mins, maxs = get_joint_limits()

    # Compute workspace bounds
    bounds = compute_workspace_bounds(X)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # Save dataset
    np.savez_compressed(
        args.output,
        X=X,
        y=y,
        joint_names=[f"joint{i+1}" for i in range(6)],
        joint_mins=mins,
        joint_maxs=maxs,
        num_samples=args.num_samples,
        manipulability_threshold=args.manip_threshold,
        workspace_bounds_x_min=bounds['x_min'],
        workspace_bounds_x_max=bounds['x_max'],
        workspace_bounds_y_min=bounds['y_min'],
        workspace_bounds_y_max=bounds['y_max'],
        workspace_bounds_z_min=bounds['z_min'],
        workspace_bounds_z_max=bounds['z_max'],
    )

    print(f"\nDataset saved to: {args.output}")
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")
    print(f"  X range: x=[{bounds['x_min']:.3f}, {bounds['x_max']:.3f}], "
          f"y=[{bounds['y_min']:.3f}, {bounds['y_max']:.3f}], "
          f"z=[{bounds['z_min']:.3f}, {bounds['z_max']:.3f}]")
    print(f"  y range: [{y.min():.4f}, {y.max():.4f}]")
    
    # Check for NaN
    assert not np.any(np.isnan(X)), "NaN values in X!"
    assert not np.any(np.isnan(y)), "NaN values in y!"
    print("  No NaN values ✓")

    if args.visualize:
        try:
            import matplotlib
            matplotlib.use("Agg")  # Headless backend
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D

            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection="3d")
            # Subsample for visualization
            idx = np.random.choice(len(X), min(5000, len(X)), replace=False)
            ax.scatter(X[idx, 0], X[idx, 1], X[idx, 2], s=1, alpha=0.5, c=X[idx, 2])
            ax.set_xlabel("X (m)")
            ax.set_ylabel("Y (m)")
            ax.set_zlabel("Z (m)")
            ax.set_title(f"IK Dataset — {len(X)} samples (showing {len(idx)})")

            vis_path = args.output.replace(".npz", "_workspace.png")
            plt.savefig(vis_path, dpi=150, bbox_inches="tight")
            print(f"  Workspace visualization saved to: {vis_path}")
            plt.close()
        except ImportError:
            print("  matplotlib not available, skipping visualization")


if __name__ == "__main__":
    main()
