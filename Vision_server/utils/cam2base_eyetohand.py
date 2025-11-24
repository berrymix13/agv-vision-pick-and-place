import numpy as np
import json
from scipy.spatial.transform import Rotation

def wrap_deg(a):
    """[-180, 180) 범위로 정규화"""
    return (a + 180.0) % 360.0 - 180.0

def transform_xyz_cam2base(cam2base_path_or_R, cam_xyz, t_cam2base=None):
    """
    카메라 좌표계의 XYZ를 로봇 베이스 좌표계로 변환합니다.
    
    변환 공식: P_base = R_cam2base @ P_cam + t_cam2base
    
    Args:
        cam2base_path_or_R: cam2base.json 경로(str) 또는 R_cam2base 행렬(np.ndarray)
        cam_xyz (array-like): 카메라 좌표계의 [x, y, z] (미터)
        t_cam2base (array-like, optional): 변환 벡터 (cam2base_path_or_R이 행렬일 때 필수)
        
    Returns:
        np.ndarray: 베이스 좌표계의 [x, y, z] (밀리미터)
    """
    # 파일 경로가 전달된 경우
    if isinstance(cam2base_path_or_R, str):
        with open(cam2base_path_or_R, "r") as f:
            data = json.load(f)
        R_cam2base = np.array(data["R_cam2base"], dtype=float).reshape(3,3)
        t_cam2base = np.array(data["t_cam2base"], dtype=float).reshape(3)
    # 행렬이 직접 전달된 경우
    else:
        R_cam2base = cam2base_path_or_R
        if t_cam2base is None:
            raise ValueError("t_cam2base must be provided when R_cam2base is passed as array")

    # 4x4 동차 변환 행렬 구성
    T_cam2base = np.eye(4)
    T_cam2base[:3,:3] = R_cam2base
    T_cam2base[:3, 3] = np.asarray(t_cam2base).flatten()

    # 동차 좌표로 변환 후 변환 적용
    cam_h = np.r_[np.asarray(cam_xyz, float).reshape(3), 1.0]
    base_h = T_cam2base @ cam_h
    base_xyz = base_h[:3] * 1000  # m → mm
    return base_xyz

def transform_rpy_cam2base(rpy_cam_deg, cam2base_json_or_R):
    """
    카메라 좌표계의 RPY를 로봇 베이스 좌표계로 변환합니다.
    
    변환 공식: R_base = R_cam2base @ R_tool_cam
    
    Args:
        rpy_cam_deg (list or np.array): 카메라 좌표계의 [roll, pitch, yaw] (도)
        cam2base_json_or_R: cam2base.json 경로(str) 또는 R_cam2base 행렬(np.ndarray)
        
    Returns:
        np.ndarray: 베이스 좌표계의 [roll, pitch, yaw] (도)
        
    Notes:
        - XYZ intrinsic rotations (Roll-Pitch-Yaw) 사용
        - MyCobot280 컨벤션과 일치
        - 노트북 Cell 29와 동일한 변환 방식
    """
    # 1. cam2base 외부 파라미터 로드
    if isinstance(cam2base_json_or_R, str):
        with open(cam2base_json_or_R, "r") as f:
            data = json.load(f)
        R_cam2base = np.array(data["R_cam2base"], dtype=np.float32).reshape(3,3)
    else:
        R_cam2base = cam2base_json_or_R

    # 2. 카메라 좌표계 RPY → 회전 행렬
    rpy_cam_rad = np.deg2rad(rpy_cam_deg)
    rot_cam = Rotation.from_euler('xyz', rpy_cam_rad)  # XYZ intrinsic
    R_tool_cam = rot_cam.as_matrix()

    # 3. 회전 결합: R_tool_base = R_cam2base @ R_tool_cam
    R_tool_base = R_cam2base @ R_tool_cam

    # 4. 베이스 좌표계 회전 행렬 → RPY
    rot_base = Rotation.from_matrix(R_tool_base)
    rpy_base = rot_base.as_euler('xyz')  # XYZ intrinsic
    rpy_base_deg = np.rad2deg(rpy_base)
    
    # 5. 각도 정규화 [-180, 180)
    rpy_base_deg = np.array([wrap_deg(angle) for angle in rpy_base_deg])
    
    return rpy_base_deg

def transform_rpy_cam2base_zyx(rpy_cam_deg, R_cam2base):
    """
    ZYX 순서를 사용하는 RPY 변환 함수
    """
    # 카메라 좌표계 RPY → 회전 행렬 (ZYX 순서)
    rpy_cam_rad = np.deg2rad(rpy_cam_deg)
    # rpy_cam는 [roll, pitch, yaw] 순서로 들어옴
    # 하지만 ZYX 회전이므로 역순으로 입력
    rot_cam = Rotation.from_euler('zyx', [rpy_cam_rad[2], rpy_cam_rad[1], rpy_cam_rad[0]])  
    R_tool_cam = rot_cam.as_matrix()

    # 회전 결합
    R_tool_base = R_cam2base @ R_tool_cam

    # 베이스 좌표계 회전 행렬 → ZYX RPY
    rot_base = Rotation.from_matrix(R_tool_base)
    eul_base = rot_base.as_euler('zyx', degrees=True)  # ZYX
    yaw_base_deg = eul_base[0]
    pitch_base_deg = eul_base[1]
    roll_base_deg = eul_base[2]
    
    # 각도 정규화
    roll_base_deg = wrap_deg(roll_base_deg)
    pitch_base_deg = wrap_deg(pitch_base_deg)
    yaw_base_deg = wrap_deg(yaw_base_deg)
    
    # pitch를 0~180도 범위로 변환
    if pitch_base_deg < 0:
        pitch_base_deg = 180 + pitch_base_deg
    
    return np.array([-90, pitch_base_deg, -90])
