"""
export_dashboard_data.py — Export FK joint positions and gating mesh data
for the Three.js dashboard, using the actual MuJoCo PUMA 560 model.

Outputs binary (.bin) for gating mesh and JSON for robot poses.
"""

import json
import os
import struct
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.explain import load_model, compute_gating_grid, EXPERT_COLORS
from src.fk import _ensure_model

OUTPUT_DIR = "visualizations"
NUM_GRID = 80  # per z-level — 80×80×5 = 32K verts


def compute_fk_joint_positions(q: list[float]) -> list[dict]:
    """Use MuJoCo to compute joint positions in world frame for a given q."""
    model, data = _ensure_model()
    data.qpos[:] = q
    mujoco.mj_forward(model, data)

    body_names = ["base", "link1", "link2", "link3", "link4", "link5", "link6", "ee"]
    positions = []
    for name in body_names:
        try:
            pos = data.body(name).xpos.copy()
        except Exception:
            pos = data.body("base").xpos.copy() if name == "base" else [0, 0, 0]
        positions.append({
            "name": name,
            "pos": [float(pos[0]), float(pos[1]), float(pos[2])],
        })
    return positions


def compute_poses():
    """Compute joint positions for keyframe + random poses."""
    model, _ = _ensure_model()
    keyframe_names = ["home", "reach", "folded", "stretch"]
    poses = {}

    for kf_name in keyframe_names:
        try:
            kf_id = model.key(kf_name).id
            q = model.key_qpos[kf_id].copy().tolist()
            poses[kf_name] = {"q": q, "joints": compute_fk_joint_positions(q)}
        except Exception:
            pass

    # Additional random reachable poses
    rng = np.random.RandomState(42)
    for i in range(6):
        q = []
        for j in range(6):
            lo, hi = model.joint(f"joint{j+1}").range
            q.append(float(rng.uniform(lo * 0.7, hi * 0.7)))
        poses[f"random_{i}"] = {"q": q, "joints": compute_fk_joint_positions(q)}

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, "robot_poses.json")
    with open(path, "w") as f:
        json.dump(poses, f, indent=2)
    print(f"  Saved {len(poses)} poses → {path}")
    return poses


def export_gating_surface(checkpoint_path="models/best_model.pt", device=None):
    """Export gating grid as binary mesh data (efficient typed arrays)."""
    import torch
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    model, ckpt = load_model(checkpoint_path)
    print(f"  Model: {model.num_experts} experts, hidden={ckpt['config']['hidden_dim']}")

    z_levels = [0.2, 0.4, 0.6, 0.8, 1.0]
    grid = compute_gating_grid(
        model, z_levels=z_levels, grid_dims=(NUM_GRID, NUM_GRID), device=device
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ─── Binary mesh data ──────────────────────────────────────────
    # For each z-level, we store:
    #   - vertices: flat float32 [x,y,z, x,y,z, ...]  (H*W * 3 floats)
    #   - colors:   flat float32 [r,g,b, r,g,b, ...]  (H*W * 3 floats)
    #   - indices:  flat uint32 [i0,i1,i2, i0,i1,i2, ...]  ((H-1)*(W-1)*2*3 ints)
    #
    # File layout:
    #   [header: 6 int32]  num_experts, num_z_levels, H, W, vert_count, tri_count
    #   [z_levels: num_z_levels * float32]
    #   [expert_colors: num_experts * 3 * float32]
    #   For each z-level:
    #     [vertices: vert_count * 3 * float32]
    #     [colors:   vert_count * 3 * float32]
    #     [indices:  tri_count * 3 * uint32]

    H = W = NUM_GRID
    vert_count = H * W
    tri_count = (H - 1) * (W - 1) * 2
    num_z = len(z_levels)
    num_exp = model.num_experts

    header = struct.pack("=iiiiii", num_exp, num_z, H, W, vert_count, tri_count)
    z_arr = struct.pack(f"={num_z}f", *z_levels)
    ec_flat = [v for c in EXPERT_COLORS[:num_exp] for v in c[:3]]
    ec_arr = struct.pack(f"={num_exp * 3}f", *ec_flat)

    all_data = bytearray()
    for z in z_levels:
        d = grid[z]
        dom = d["dominant"]

        # Vertices
        verts = np.zeros((H * W, 3), dtype=np.float32)
        for j in range(H):
            for i in range(W):
                idx = j * W + i
                verts[idx] = [d["x"][i], d["y"][j], z]
        # Colors
        colors = np.zeros((H * W, 3), dtype=np.float32)
        for j in range(H):
            for i in range(W):
                idx = j * W + i
                e = int(dom[j, i])
                colors[idx] = EXPERT_COLORS[e]
        # Indices (2 triangles per quad) — CCW winding for Three.js
        # After coord swap [x, y, z] → [x, z, y], we need normals pointing +Y
        # CCW when viewed from +Y: v00→v01→v10 and v01→v11→v10
        indices = np.zeros((tri_count, 3), dtype=np.uint32)
        ti = 0
        for j in range(H - 1):
            for i in range(W - 1):
                idx0 = j * W + i
                indices[ti] = [idx0, idx0 + W, idx0 + 1]
                ti += 1
                indices[ti] = [idx0 + 1, idx0 + W, idx0 + 1 + W]
                ti += 1

        all_data.extend(verts.tobytes())
        all_data.extend(colors.tobytes())
        all_data.extend(indices.tobytes())

    bin_path = os.path.join(OUTPUT_DIR, "gating_surface.bin")
    with open(bin_path, "wb") as f:
        f.write(header)
        f.write(z_arr)
        f.write(ec_arr)
        f.write(bytes(all_data))

    size_kb = os.path.getsize(bin_path) / 1024
    print(f"  Saved gating surface → {bin_path} ({size_kb:.0f} KB)")
    print(f"    Z-levels: {num_z}, Grid: {H}×{W}, Tris: {tri_count * num_z}")

    # ─── Metadata JSON ─────────────────────────────────────────────
    meta = {
        "num_experts": num_exp,
        "num_z_levels": num_z,
        "grid_hw": [H, W],
        "vert_count": vert_count,
        "tri_count": tri_count,
        "z_levels": z_levels,
        "workspace_bounds": {
            "x": [-0.75, 0.75],
            "y": [-0.75, 0.75],
            "z": [min(z_levels), max(z_levels)],
        },
        "expert_colors_rgb": [
            [int(c[0]*255), int(c[1]*255), int(c[2]*255)]
            for c in EXPERT_COLORS[:num_exp]
        ],
        "joint_names": [
            "base", "link1", "link2", "link3", "link4", "link5", "link6", "ee"
        ],
    }

    # Add RMSE data
    try:
        from src.dataset import IKDataset
        import torch
        from torch.utils.data import DataLoader

        ds = IKDataset(normalize=True)
        val_size = int(0.2 * len(ds))
        _, val_ds = torch.utils.data.random_split(
            ds, [len(ds) - val_size, val_size],
            generator=torch.Generator().manual_seed(42),
        )
        val_loader = DataLoader(val_ds, batch_size=256)

        model = model.to(device)
        model.eval()
        all_preds, all_targets = [], []
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb = Xb.to(device)
                pred, _ = model(Xb, routing="hard")
                all_preds.append(pred.cpu())
                all_targets.append(yb.cpu())
        all_preds = torch.cat(all_preds)
        all_targets = torch.cat(all_targets)
        joint_rmse = (all_preds - all_targets).pow(2).mean(dim=0).sqrt().tolist()
        meta["rmse"] = {
            "joints": [f"Joint {i+1}" for i in range(6)],
            "values": joint_rmse,
            "overall": float(np.mean(joint_rmse)),
        }
    except Exception as e:
        print(f"  Warning: RMSE computation failed ({e})")
        ckpt_rmse = ckpt.get("val_mse", 0)
        meta["rmse"] = {"overall": float(np.sqrt(ckpt_rmse)) if ckpt_rmse else 0}

    meta_path = os.path.join(OUTPUT_DIR, "gating_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  Saved metadata → {meta_path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=== Computing robot poses (MuJoCo FK) ===")
    compute_poses()

    print("\n=== Exporting gating surface mesh ===")
    export_gating_surface()

    print(f"\n✓ All data saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
