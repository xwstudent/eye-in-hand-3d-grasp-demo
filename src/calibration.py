from dataclasses import dataclass
from typing import List, Tuple
import cv2
import numpy as np
from src.transforms import make_transform, invert_transform, euler_to_rotmat


@dataclass(frozen=True)
class CameraIntrinsics:
    """RGB-D 相机内参结构体"""
    fx: float
    fy: float
    cx: float
    cy: float
    depth_scale: float = 0.001  # 默认深度图单位为毫米 (uint16 -> m)


def deproject_depth_to_points(
    depth_img: np.ndarray,
    intrinsics: CameraIntrinsics,
    min_depth: float = 0.1,
    max_depth: float = 3.0,
) -> np.ndarray:
    """
    将 2D 深度图按针孔相机模型批量反投影为相机坐标系下的 3D 点云 (N, 3)。
    公式：X = (u - cx) * Z / fx,  Y = (v - cy) * Z / fy
    """
    if depth_img.ndim != 2:
        raise ValueError(f"Expected 2D depth image, got shape {depth_img.shape}")

    h, w = depth_img.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    z = depth_img.astype(np.float64) * intrinsics.depth_scale

    valid = (z >= min_depth) & (z <= max_depth)
    z_valid = z[valid]
    x_valid = (u[valid] - intrinsics.cx) * z_valid / intrinsics.fx
    y_valid = (v[valid] - intrinsics.cy) * z_valid / intrinsics.fy

    return np.stack([x_valid, y_valid, z_valid], axis=-1)


def generate_synthetic_hand_eye_data(
    T_ee_cam_gt: np.ndarray,
    T_base_target_gt: np.ndarray,
    num_poses: int = 15,
    trans_noise_std: float = 0.0,
    rot_noise_deg: float = 0.0,
    seed: int = 42,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    生成眼在手上 (Eye-in-Hand) 手眼标定仿真数据。
    固定标定板闭环约束：T_base^target = T_base^ee @ T_ee^cam @ T_cam^target
    由此反推相机观测到的标定板位姿：T_cam^target = (T_ee^cam)^-1 @ (T_base^ee)^-1 @ T_base^target
    """
    rng = np.random.default_rng(seed)
    T_cam_ee_gt = invert_transform(T_ee_cam_gt)

    T_base_ee_list: List[np.ndarray] = []
    T_cam_target_list: List[np.ndarray] = []

    for _ in range(num_poses):
        # 故意绕三轴施加较大角度随机旋转，避免 AX=XB 出现旋转轴退化奇异
        rpy = rng.uniform(-0.6, 0.6, size=3)
        t = np.array([
            rng.uniform(0.25, 0.65),
            rng.uniform(-0.25, 0.25),
            rng.uniform(0.30, 0.60),
        ])
        T_base_ee = make_transform(euler_to_rotmat(rpy), t)

        T_cam_target = T_cam_ee_gt @ invert_transform(T_base_ee) @ T_base_target_gt

        if trans_noise_std > 0.0 or rot_noise_deg > 0.0:
            noise_rpy = rng.normal(0.0, np.deg2rad(rot_noise_deg), size=3)
            noise_t = rng.normal(0.0, trans_noise_std, size=3)
            T_noise = make_transform(euler_to_rotmat(noise_rpy), noise_t)
            T_cam_target = T_cam_target @ T_noise

        T_base_ee_list.append(T_base_ee)
        T_cam_target_list.append(T_cam_target)

    return T_base_ee_list, T_cam_target_list


def solve_eye_in_hand(
    T_base_ee_list: List[np.ndarray],
    T_cam_target_list: List[np.ndarray],
    method: int = cv2.CALIB_HAND_EYE_TSAI,
) -> np.ndarray:
    """
    调用 OpenCV calibrateHandEye 求解眼在手上外参 T_ee^cam（默认经典 Tsai-Lenz 算法）。
    注意 OpenCV 参数命名与矩阵物理含义的严格对应：
    - R_gripper2base, t_gripper2base  <->  T_base^ee
    - R_target2cam, t_target2cam      <->  T_cam^target
    - 返回 R_cam2gripper, t_cam2gripper <->  T_ee^cam
    """
    if len(T_base_ee_list) != len(T_cam_target_list):
        raise ValueError("T_base_ee_list and T_cam_target_list must have the same length")
    if len(T_base_ee_list) < 3:
        raise ValueError("At least 3 diverse poses are required to solve AX = XB")

    R_g2b = [T[:3, :3] for T in T_base_ee_list]
    t_g2b = [T[:3, 3].reshape(3, 1) for T in T_base_ee_list]
    R_t2c = [T[:3, :3] for T in T_cam_target_list]
    t_t2c = [T[:3, 3].reshape(3, 1) for T in T_cam_target_list]

    R_c2g, t_c2g = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=method)
    return make_transform(R_c2g, t_c2g.reshape(3))


def compute_pose_error(T_est: np.ndarray, T_gt: np.ndarray) -> Tuple[float, float]:
    """计算估计位姿与真值之间的平移误差 (mm) 与旋转角误差 (deg)"""
    trans_err_mm = float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]) * 1000.0)
    R_err = T_est[:3, :3].T @ T_gt[:3, :3]
    cos_theta = np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0)
    rot_err_deg = float(np.rad2deg(np.arccos(cos_theta)))
    return trans_err_mm, rot_err_deg