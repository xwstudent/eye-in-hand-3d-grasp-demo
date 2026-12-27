import numpy as np
import pytest
from src.transforms import (
    make_transform,
    invert_transform,
    euler_to_rotmat,
    rotmat_to_euler,
    rotmat_to_quat,
    quat_to_rotmat,
    eye_in_hand_object_to_base,
    transform_points,
)


def test_rotation_representations_consistency():
    """验证欧拉角 <-> 旋转矩阵 <-> 四元数 互转一致性与正交性"""
    rpy = np.array([0.3, -0.5, 1.2])  # roll, pitch, yaw (rad)
    R = euler_to_rotmat(rpy)

    # 旋转矩阵必须满足正交性 R^T @ R = I 且 det(R) = +1
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-6)

    # 欧拉角往返一致
    rpy_back = rotmat_to_euler(R)
    np.testing.assert_allclose(rpy_back, rpy, atol=1e-6)

    # 四元数往返一致 (scipy默认 xyzw)
    q = rotmat_to_quat(R)
    assert np.isclose(np.linalg.norm(q), 1.0, atol=1e-6)
    R_from_q = quat_to_rotmat(q)
    np.testing.assert_allclose(R_from_q, R, atol=1e-6)


def test_homogeneous_inverse():
    """验证 SE(3) 解析求逆满足 T @ T^-1 = I"""
    R = euler_to_rotmat(np.array([0.4, 0.2, -0.8]))
    t = np.array([0.35, -0.12, 0.58])
    T = make_transform(R, t)
    T_inv = invert_transform(T)

    np.testing.assert_allclose(T @ T_inv, np.eye(4), atol=1e-6)
    np.testing.assert_allclose(T_inv @ T, np.eye(4), atol=1e-6)


def test_eye_in_hand_coordinate_chain():
    """
    物理直观验证：眼在手上 (Eye-in-Hand) 坐标变换链路
    假设：
    - 机械臂末端在基座坐标系下位于 (0.5, 0.0, 0.4)，无旋转
    - 相机安装在末端下方偏移 (0.0, 0.0, 0.1)，且绕 X 轴旋转 180°（镜头 Z 轴垂直朝下看桌面）
    - 相机看到杯子在相机坐标系 (0.1, 0.05, 0.3) 处
    手算真值：
    - 转换到末端系: (0.1, -0.05, -0.3) + (0, 0, 0.1) = (0.1, -0.05, -0.2)
    - 转换到基座系: (0.1, -0.05, -0.2) + (0.5, 0.0, 0.4) = (0.6, -0.05, 0.2)
    """
    T_base_ee = make_transform(np.eye(3), np.array([0.5, 0.0, 0.4]))
    R_ee_cam = euler_to_rotmat(np.array([np.pi, 0.0, 0.0]))
    T_ee_cam = make_transform(R_ee_cam, np.array([0.0, 0.0, 0.1]))
    T_cam_obj = make_transform(np.eye(3), np.array([0.1, 0.05, 0.3]))

    T_base_obj = eye_in_hand_object_to_base(T_base_ee, T_ee_cam, T_cam_obj)

    expected_pos = np.array([0.6, -0.05, 0.2])
    np.testing.assert_allclose(T_base_obj[:3, 3], expected_pos, atol=1e-6)

    # 同步验证批量点云坐标变换
    pts_cam = np.array([[0.1, 0.05, 0.3]])
    T_base_cam = T_base_ee @ T_ee_cam
    pts_base = transform_points(pts_cam, T_base_cam)
    np.testing.assert_allclose(pts_base[0], expected_pos, atol=1e-6)


def test_invalid_rotation_matrix_raises():
    """边界测试：传入非正交矩阵必须主动报错，防止错误外参静默导致机械臂撞机"""
    bad_R = np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError):
        make_transform(bad_R, np.zeros(3))