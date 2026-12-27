import numpy as np
import pytest
from src.transforms import make_transform, euler_to_rotmat
from src.calibration import (
    CameraIntrinsics,
    deproject_depth_to_points,
    generate_synthetic_hand_eye_data,
    solve_eye_in_hand,
    compute_pose_error,
)


def test_deproject_depth_to_points():
    """验证针孔相机反投影公式，并确认 0 值与超距无效像素会被正确过滤"""
    intrinsics = CameraIntrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0, depth_scale=0.001)
    depth = np.zeros((480, 640), dtype=np.uint16)

    # 有效点 1：光心位置 (u=320, v=240)，深度 1000mm -> (0.0, 0.0, 1.0)
    depth[240, 320] = 1000
    # 有效点 2：偏移像素 (u=420, v=240)，深度 2000mm -> x=(420-320)*2.0/500=0.4
    depth[240, 420] = 2000
    # 无效点：超距 5000mm（超出 max_depth=3.0m）以及其余 0 值空洞
    depth[100, 100] = 5000

    pts = deproject_depth_to_points(depth, intrinsics, min_depth=0.1, max_depth=3.0)

    assert pts.shape == (2, 3)
    np.testing.assert_allclose(pts[0], [0.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(pts[1], [0.4, 0.0, 2.0], atol=1e-6)


def test_hand_eye_calibration_noiseless():
    """无噪声仿真：AX=XB 求解出的手眼外参 T_ee^cam 应与真值完全吻合"""
    T_ee_cam_gt = make_transform(
        euler_to_rotmat(np.array([0.1, -0.05, np.pi / 2])),
        np.array([0.05, -0.02, 0.08]),
    )
    T_base_target_gt = make_transform(
        euler_to_rotmat(np.array([np.pi, 0.0, 0.2])),
        np.array([0.55, 0.05, 0.0]),
    )

    T_base_ee_list, T_cam_target_list = generate_synthetic_hand_eye_data(
        T_ee_cam_gt=T_ee_cam_gt,
        T_base_target_gt=T_base_target_gt,
        num_poses=15,
        trans_noise_std=0.0,
        rot_noise_deg=0.0,
        seed=42,
    )

    T_ee_cam_est = solve_eye_in_hand(T_base_ee_list, T_cam_target_list)
    trans_err_mm, rot_err_deg = compute_pose_error(T_ee_cam_est, T_ee_cam_gt)

    assert trans_err_mm < 1e-3
    assert rot_err_deg < 1e-3


def test_hand_eye_calibration_with_realistic_noise():
    """带观测噪声仿真（0.5mm 平移噪 + 0.1° 旋转噪）：验证误差收敛在工业抓取可接受范围内"""
    T_ee_cam_gt = make_transform(
        euler_to_rotmat(np.array([0.05, 0.08, -np.pi / 2])),
        np.array([0.04, 0.03, 0.09]),
    )
    T_base_target_gt = make_transform(
        euler_to_rotmat(np.array([np.pi, 0.0, 0.0])),
        np.array([0.5, 0.0, 0.0]),
    )

    T_base_ee_list, T_cam_target_list = generate_synthetic_hand_eye_data(
        T_ee_cam_gt=T_ee_cam_gt,
        T_base_target_gt=T_base_target_gt,
        num_poses=20,
        trans_noise_std=0.0005,  # 0.5 mm
        rot_noise_deg=0.1,       # 0.1 deg
        seed=42,
    )

    T_ee_cam_est = solve_eye_in_hand(T_base_ee_list, T_cam_target_list)
    trans_err_mm, rot_err_deg = compute_pose_error(T_ee_cam_est, T_ee_cam_gt)

    assert trans_err_mm < 5.0
    assert rot_err_deg < 0.5


def test_hand_eye_insufficient_poses_raises():
    """边界测试：采样姿态少于 3 组时无法构成两对独立相对运动，必须报错"""
    dummy = [np.eye(4), np.eye(4)]
    with pytest.raises(ValueError):
        solve_eye_in_hand(dummy, dummy)