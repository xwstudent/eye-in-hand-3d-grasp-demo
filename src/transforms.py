import numpy as np
from scipy.spatial.transform import Rotation


def validate_rotation_matrix(R: np.ndarray, atol: float = 1e-5) -> None:
    """校验 3x3 矩阵是否属于 SO(3)：满足 R^T @ R = I 且 det(R) = +1"""
    if R.shape != (3, 3):
        raise ValueError(f"Expected (3, 3) rotation matrix, got {R.shape}")
    if not np.allclose(R.T @ R, np.eye(3), atol=atol):
        raise ValueError("Rotation matrix is not orthogonal (R^T @ R != I)")
    if not np.isclose(np.linalg.det(R), 1.0, atol=atol):
        raise ValueError(f"Rotation matrix determinant must be +1, got {np.linalg.det(R):.6f}")


def make_transform(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """由 3x3 旋转矩阵 R 与 3D 平移向量 t 构建 4x4 SE(3) 齐次变换矩阵"""
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(3)
    validate_rotation_matrix(R)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def invert_transform(T: np.ndarray) -> np.ndarray:
    """
    SE(3) 解析求逆：T^-1 = [R^T, -R^T @ t; 0, 1]
    相比直接调用 np.linalg.inv(T)，解析求逆数值更稳、计算更快且保证正交性。
    """
    R = T[:3, :3]
    t = T[:3, 3]
    validate_rotation_matrix(R)

    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def euler_to_rotmat(rpy: np.ndarray, degrees: bool = False) -> np.ndarray:
    """欧拉角 (roll, pitch, yaw) -> 3x3 旋转矩阵，采用外旋 xyz 顺序"""
    return Rotation.from_euler("xyz", rpy, degrees=degrees).as_matrix()


def rotmat_to_euler(R: np.ndarray, degrees: bool = False) -> np.ndarray:
    """3x3 旋转矩阵 -> 欧拉角 (roll, pitch, yaw)"""
    validate_rotation_matrix(R)
    return Rotation.from_matrix(R).as_euler("xyz", degrees=degrees)


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """3x3 旋转矩阵 -> 单位四元数，注意 SciPy 与 ROS 均为标量在后 [x, y, z, w]"""
    validate_rotation_matrix(R)
    return Rotation.from_matrix(R).as_quat()


def quat_to_rotmat(quat_xyzw: np.ndarray) -> np.ndarray:
    """四元数 [x, y, z, w] -> 3x3 旋转矩阵"""
    return Rotation.from_quat(quat_xyzw).as_matrix()


def eye_in_hand_object_to_base(
    T_base_ee: np.ndarray,
    T_ee_cam: np.ndarray,
    T_cam_obj: np.ndarray,
) -> np.ndarray:
    """
    眼在手上 (Eye-in-Hand) 完整坐标变换链路：
    T_base^obj = T_base^ee @ T_ee^cam @ T_cam^obj
    """
    return T_base_ee @ T_ee_cam @ T_cam_obj


def transform_points(points: np.ndarray, T: np.ndarray) -> np.ndarray:
    """用 4x4 齐次矩阵批量变换 (N, 3) 3D 点云"""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected points shape (N, 3), got {pts.shape}")
    R = T[:3, :3]
    t = T[:3, 3]
    return pts @ R.T + t