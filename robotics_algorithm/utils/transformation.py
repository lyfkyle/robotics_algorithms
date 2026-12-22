import numpy as np
from scipy.spatial.transform import Rotation as R

import robotics_algorithm.utils.math_utils as math_utils


def get_R(rotvec):
    """Get a 3x3 rotation matrix from a rotation vector."""
    return R.from_rotvec(rotvec).as_matrix()

def get_T(pos, rotvec):
    """Get a 4x4 SE(3) transformation matrix for translation (x, y, z) and rotation given by a rotation vector."""
    T = np.eye(4)
    T[0:3, 0:3] = R.from_rotvec(rotvec).as_matrix()
    T[0:3, 3] = pos
    return T

def get_T_from_pos_quat(pos, quat, scalar_first=True):
    """Get a 4x4 SE(3) transformation matrix from position and quaternion."""
    T = np.eye(4)
    T[0:3, 0:3] = R.from_quat(quat, scalar_first=scalar_first).as_matrix()
    T[0:3, 3] = pos
    return T

def get_T_from_pos_R(pos, R):
    """Get a 4x4 SE(3) transformation matrix from position and rotation matrix."""
    T = np.eye(4)
    T[0:3, 0:3] = R
    T[0:3, 3] = pos
    return T

def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Transform a set of 3D points using a 4x4 SE(3) transformation matrix.
    Args:
        T (np.ndarray): A 4x4 SE(3) transformation matrix.
        points (np.ndarray): An array of 3D points with shape (N, 3).

    Returns:
        np.ndarray: The transformed 3D points with shape (N, 3).
    
    """
    assert T.shape == (4, 4), "Transformation matrix must be 4x4"
    assert points.ndim == 2 and points.shape[1] == 3, "Points array must have shape (N, 3)"

    points_homogeneous = np.column_stack([points, np.ones(len(points))])
    transformed_points_homogeneous = T @ points_homogeneous.T
    return transformed_points_homogeneous[:3, :].T

def se2_to_pos_quat(se2_pose, scalar_first=True):
    """Convert a planar SE(2) pose (x, y, theta) to a position and quaternion representation."""
    x, y, theta = se2_pose
    pos = np.array([x, y, 0.0])
    quat = R.from_euler('z', theta).as_quat(scalar_first=scalar_first)  # Returns [x, y, z, w] by default
    return pos, quat

def T_to_se2_pose(T):
    """Extract a planar SE(2) pose (x, y, theta) from a 4x4 SE(3) matrix, assuming rotation about z only."""
    x, y = T[0, 3], T[1, 3]
    theta = math_utils.normalize_angle(R.from_matrix(T[0:3, 0:3]).as_rotvec()[2])
    return np.array([x, y, theta])


def get_twist_matrix(twist):
    """Get the 4x4 matrix representation of a 6D twist vector."""
    omega = twist[0:3]
    v = twist[3:6]
    twist_matrix = np.zeros((4, 4))
    twist_matrix[0:3, 0:3] = math_utils.skew_symmetric(omega)
    twist_matrix[0:3, 3] = v
    return twist_matrix


def twist_matrix_to_twist(twist_matrix):
    """Extract the 6D twist vector [wx, wy, wz, vx, vy, vz] from its 4x4 se(3) matrix representation."""
    R = twist_matrix[0:3, 0:3]
    omega = np.array([R[2, 1], R[0, 2], R[1, 0]])
    v = twist_matrix[0:3, 3]
    return np.concatenate([omega, v])
