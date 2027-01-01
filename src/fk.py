"""
fk.py — Forward Kinematics helper wrapping MuJoCo.

Provides a fast, cached FK lookup for the PUMA 560 robot arm using
the existing MuJoCo model from the ik_sim project.

Usage:
    from src.fk import forward_kinematics, get_joint_limits

    pos = forward_kinematics([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    # Returns (0.4, 0.0, 0.75)

    limits = get_joint_limits()
    # Returns (mins, maxs) each as list of 6 floats
"""

import os
from typing import List, Tuple

import mujoco

# Path to the bundled PUMA 560 MuJoCo model (relative to this file)
_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'robot')
_MODEL_PATH = os.path.join(_MODEL_DIR, 'puma560.xml')

# Module-level cache for MuJoCo model/data (avoids re-parsing XML on every call)
_MUJOCO_CACHE = None


def _ensure_model():
    """Return cached MuJoCo model+data, loading on first call."""
    global _MUJOCO_CACHE
    if _MUJOCO_CACHE is None:
        if not os.path.exists(_MODEL_PATH):
            raise FileNotFoundError(
                f"MuJoCo model not found at {_MODEL_PATH}. "
                "Run: mkdir -p models/robot && cp <path_to>/puma560.xml models/robot/"
            )
        xml = open(_MODEL_PATH).read()
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        _MUJOCO_CACHE = (model, data)
    return _MUJOCO_CACHE


def forward_kinematics(joint_angles: List[float]) -> Tuple[float, float, float]:
    """
    Compute the end-effector position for given joint angles.

    Args:
        joint_angles: List of 6 joint angles in radians [joint1..joint6].

    Returns:
        (x, y, z) position of the end-effector in meters.
    """
    assert len(joint_angles) == 6, f"Expected 6 joint angles, got {len(joint_angles)}"
    model, data = _ensure_model()
    data.qpos[:6] = joint_angles
    mujoco.mj_forward(model, data)
    pos = data.site_xpos[0]  # 'tip' site at index 0
    return (float(pos[0]), float(pos[1]), float(pos[2]))


def forward_kinematics_pose(joint_angles: List[float]):
    """
    Compute the end-effector position and orientation for given joint angles.

    Args:
        joint_angles: List of 6 joint angles in radians [joint1..joint6].

    Returns:
        (pos, rot): pos is (3,) end-effector position in metres; rot is the
        (3, 3) rotation matrix of the 'tip' site in the world frame.
    """
    assert len(joint_angles) == 6, f"Expected 6 joint angles, got {len(joint_angles)}"
    model, data = _ensure_model()
    data.qpos[:6] = joint_angles
    mujoco.mj_forward(model, data)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
    pos = data.site_xpos[site_id].copy()
    rot = data.site_xmat[site_id].reshape(3, 3).copy()
    return pos, rot


def site_jacobian(joint_angles: List[float]) -> "np.ndarray":
    """
    Compute the 6×6 geometric Jacobian of the 'tip' site in the world frame.

    Rows 0:3 are the translational Jacobian (m/rad); rows 3:6 are the
    rotational Jacobian (rad/rad) for angular velocity in world coordinates.
    """
    import numpy as np

    assert len(joint_angles) == 6, f"Expected 6 joint angles, got {len(joint_angles)}"
    model, data = _ensure_model()
    data.qpos[:6] = joint_angles
    mujoco.mj_forward(model, data)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
    return np.vstack([jacp[:, :6], jacr[:, :6]])


def get_joint_limits() -> Tuple[List[float], List[float]]:
    """
    Get the position limits for each joint.

    Returns:
        (mins, maxs): Two lists of 6 floats each, in radians.
    """
    model, _ = _ensure_model()
    mins = [float(model.jnt_range[i][0]) for i in range(model.njnt)]
    maxs = [float(model.jnt_range[i][1]) for i in range(model.njnt)]
    return mins, maxs


def get_ee_name() -> str:
    """Return the name of the end-effector site."""
    return "tip"


def num_joints() -> int:
    """Return the number of joints in the model."""
    model, _ = _ensure_model()
    return model.njnt


# Quick self-test when run directly
if __name__ == "__main__":
    # Home position: all zeros
    pos = forward_kinematics([0.0] * 6)
    print(f"FK at home (q=0): x={pos[0]:.3f}, y={pos[1]:.3f}, z={pos[2]:.3f}")
    assert abs(pos[0] - 0.40) < 0.001, f"Expected x≈0.40, got {pos[0]}"
    assert abs(pos[2] - 0.75) < 0.001, f"Expected z≈0.75, got {pos[2]}"

    # Joint limits
    mins, maxs = get_joint_limits()
    print(f"Joint limits:")
    for i in range(6):
        print(f"  joint{i+1}: [{mins[i]:.4f}, {maxs[i]:.4f}]")

    # Test a non-zero configuration
    pos2 = forward_kinematics([0.5, 0.3, -0.2, 0.1, 0.0, 0.0])
    print(f"FK at random pose: x={pos2[0]:.3f}, y={pos2[1]:.3f}, z={pos2[2]:.3f}")

    print("\nAll FK checks passed.")
