import open3d as o3d
import numpy as np
from scipy.spatial.transform import Rotation

def create_roi_pcd_from_depth(depth_raw , yolo_outputs, camera_matrix):
    # depth = np.load(depth_path)
    x1, y1, x2, y2 = yolo_outputs[0]["bbox"]
    roi_depth = depth_raw[y1:y2, x1:x2]
    
    fx = camera_matrix[0][0]    # 수평 초점 거리
    fy = camera_matrix[1][1]    # 수직 초점 거리
    ppx = camera_matrix[0][2]    # center x
    ppy = camera_matrix[1][2]    # center y
    
    roi_ppx = ppx - x1
    roi_ppy = ppy - y1

    roi_intrinsic = o3d.camera.PinholeCameraIntrinsic(
        width=roi_depth.shape[1],
        height=roi_depth.shape[0],
        fx=fx,
        fy=fy,
        cx=roi_ppx,
        cy=roi_ppy
    )

    depth_contig = np.ascontiguousarray(roi_depth)
    depth_o3d = o3d.geometry.Image(depth_contig)

    dummy_gray = np.ones_like(roi_depth, dtype=np.uint8) * 128
    dummy_rgb = np.stack([dummy_gray]*3, axis=2) 
    dummy_color = o3d.geometry.Image(dummy_rgb)

    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        dummy_color,
        depth_o3d,
        depth_scale=1000,
        depth_trunc = 2.0,
        convert_rgb_to_intensity = False    
    )

    roi_pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
        rgbd,
        roi_intrinsic
    )
    _, inliers = roi_pcd.segment_plane(
        distance_threshold=0.002,
        ransac_n=5,
        num_iterations=100
    )

    pcd_plane = roi_pcd.select_by_index(inliers)
    return pcd_plane


def calculate_rpy(pcd_plane):    
    pcd_plane.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
    pcd_plane.normalize_normals()    
        
    normals = np.asarray(pcd_plane.normals)         # (N,3) 배열
    avg_normal = normals.mean(axis=0)         # 평균 법선 벡터
    avg_normal /= np.linalg.norm(avg_normal)  # 단위 벡터로 정규화

    # PCD의 중심점(centroid) 계산
    points = np.asarray(pcd_plane.points)
    if points.shape[0] == 0:
        raise ValueError("No points found after segmentation.")

    centroid = points.mean(axis=0)

    # 로봇 베이스 좌표계의 X축을 목표로 설정. Z축: [0, 0, 1]
    target_axis = np.array([1, 0, 0])  
    
    # 목표: target_axis (로봇 접근 기준축)를 n_avg와 일치시키기 위한 회전
    # 회전축과 회전각 계산
    axis = np.cross(target_axis, avg_normal)
    axis_norm = np.linalg.norm(axis)

    if axis_norm < 1e-6:
        # 두 벡터가 평행/반대일 경우 처리
        if np.dot(target_axis, avg_normal) > 0.999: # 거의 평행
            rot_mat_normal = np.eye(3)
        else: # 거의 반대 방향 (180도 회전)
            # 임의의 축 (Y축)을 중심으로 180도 회전
            rot_mat_normal = Rotation.from_rotvec(np.array([0, 1, 0]) * np.pi).as_matrix()
    else:
        # 일반적인 회전 계산
        axis /= axis_norm
        angle = np.arccos(np.dot(target_axis, avg_normal))
        rot_mat_normal = Rotation.from_rotvec(axis * angle).as_matrix()
        
    # Z-Y-X (Yaw-Pitch-Roll) 오일러 각으로 변환
    rot_mat_eul = Rotation.from_matrix(rot_mat_normal)
    eul = rot_mat_eul.as_euler('zyx', degrees=True) 
    yaw_normal, pitch_normal, roll_normal = eul[0], eul[1], eul[2]

    z_axis = np.array([0, 0, 1])
    # 평균 법선 방향 계산 
    points_centered = points - centroid 
    cov = np.cov(points_centered.T)             # 3×3
    _, vecs = np.linalg.eigh(cov)           # 고유값 오름차순
    # vecs[:, -1] 은 장축, vecs[:, -2] 는 단축(minor axis)
    major_axis = vecs[:, -1]   # 최대 분산을 갖는 축 = 그리퍼 개방 방향
    minor_axis = vecs[:, -2]   # 중간 분산을 갖는 축
    yaw_final = np.degrees(np.arctan2(np.dot(np.cross(z_axis, major_axis), minor_axis), np.dot(z_axis, major_axis)))
    return roll_normal, pitch_normal, yaw_final

def calculate_wall_rpy(pcd_plane):    
    """
    PCD 평면으로부터 로봇 그리퍼의 RPY 각도를 계산합니다.
    
    Tool Frame 컨벤션 (MyCobot280):
    - X_tool: 그리퍼 개폐 방향 (큐브 평면의 단축)
    - Y_tool: 보조축 (Z × X)
    - Z_tool: 그리퍼 접근 방향 (위→아래, 법선의 반대)
    
    Args:
        pcd_plane: 세그멘테이션된 평면 포인트 클라우드
        
    Returns:
        tuple: (roll_cam, pitch_cam, yaw_cam) 카메라 좌표계 기준 RPY 각도 (degrees)
    """
    # 법선 추정
    pcd_plane.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
    pcd_plane.normalize_normals()    
        
    normals = np.asarray(pcd_plane.normals)
    avg_normal = normals.mean(axis=0)
    avg_normal /= np.linalg.norm(avg_normal)

    # 중심점 계산
    points = np.asarray(pcd_plane.points)
    if points.shape[0] == 0:
        raise ValueError("No points found after segmentation.")

    centroid = points.mean(axis=0)

    # PCA로 평면의 주축 찾기
    points_centered = points - centroid
    cov_matrix = np.cov(points_centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    
    sorted_indices = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sorted_indices]
    eigenvectors = eigenvectors[:, sorted_indices]
    
    v_normal = eigenvectors[:, 0]  # 최소 분산 (법선)
    v_in_plane_min = eigenvectors[:, 1]  # 중간 분산 (단축)
    v_in_plane_max = eigenvectors[:, 2]  # 최대 분산 (장축)
    
    # 법선이 카메라 -Z축(위)을 향하도록 조정
    camera_up = np.array([0, 0, -1])
    if np.dot(v_normal, camera_up) < 0:
        v_normal = -v_normal
    
    # Tool Frame 구성 (MyCobot280 컨벤션)
    z_axis_tool = -v_normal  # 접근축 = 법선의 반대 (위→아래)
    x_axis_tool = v_in_plane_min  # 개폐축 = 장축
    y_axis_tool = np.cross(z_axis_tool, x_axis_tool)  # 보조축
    
    # 정규화
    x_axis_tool = x_axis_tool / np.linalg.norm(x_axis_tool)
    y_axis_tool = y_axis_tool / np.linalg.norm(y_axis_tool)
    z_axis_tool = z_axis_tool / np.linalg.norm(z_axis_tool)
    
    # 회전 행렬 생성
    R_tool = np.column_stack([x_axis_tool, y_axis_tool, z_axis_tool])
    
    # 오일러 각 변환 (XYZ intrinsic)
    rot = Rotation.from_matrix(R_tool)
    eul = rot.as_euler('xyz', degrees=True)
    roll_cam, pitch_cam, yaw_cam = eul[0], eul[1], eul[2]
    
    return roll_cam, pitch_cam, yaw_cam

def calculate_wall_rpy_zyx(pcd_plane):    
    """
    PCD 평면으로부터 로봇 그리퍼의 RPY 각도를 계산합니다. (ZYX 버전)
    
    MyCobot280 ZYX 컨벤션:
    - X_tool (Roll): 개폐축 (단축)
    - Y_tool (Pitch): 보조축
    - Z_tool (Yaw): 접근축 (법선 방향)
    
    Args:
        pcd_plane: 세그멘테이션된 평면 포인트 클라우드
        
    Returns:
        tuple: (roll_cam, pitch_cam, yaw_cam) 카메라 좌표계 기준 RPY 각도 (degrees, ZYX 순서)
    """
    # 법선 추정
    pcd_plane.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
    pcd_plane.normalize_normals()    
        
    normals = np.asarray(pcd_plane.normals)
    avg_normal = normals.mean(axis=0)
    avg_normal /= np.linalg.norm(avg_normal)

    # 중심점 계산
    points = np.asarray(pcd_plane.points)
    if points.shape[0] == 0:
        raise ValueError("No points found after segmentation.")

    centroid = points.mean(axis=0)

    # PCA로 평면의 주축 찾기
    points_centered = points - centroid
    cov_matrix = np.cov(points_centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    
    sorted_indices = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[sorted_indices]
    eigenvectors = eigenvectors[:, sorted_indices]
    
    v_normal = eigenvectors[:, 0]  # 최소 분산 (법선)
    v_in_plane_min = eigenvectors[:, 1]  # 중간 분산 (단축)
    v_in_plane_max = eigenvectors[:, 2]  # 최대 분산 (장축)
    
    # ----------------------------------------------------
    # Z축 방향 안정화 (접근 축)
    # ----------------------------------------------------
    camera_z = np.array([0, 0, 1])

    # Z_tool: 접근 축. 카메라 Z축(-법선)을 향하도록 합니다.
    if np.dot(v_normal, camera_z) > 0:
        v_normal = -v_normal
    
    # ----------------------------------------------------
    # TOOL FRAME 구성 (MYCOBOT ZYX 정렬)
    # ----------------------------------------------------
    
    # 1. Z_tool (접근 축): 벽 법선 방향 그대로 사용 (v_normal)
    Z_tool_axis = v_normal 
    
    # 2. X_tool (Roll 축): 단축을 X축으로 사용
    X_tool_axis = v_in_plane_min 

    # 3. Y_tool (Pitch/Yaw 보조 축): 외적으로 정의 (직교성 보장)
    Y_tool_axis = np.cross(Z_tool_axis, X_tool_axis) 
    
    # --- 오른손 좌표계 검사 및 부호 조정 (필수) ---
    R_check = np.column_stack([X_tool_axis, Y_tool_axis, Z_tool_axis])
    if np.linalg.det(R_check) < 0:
        Y_tool_axis = -Y_tool_axis

    # ------------------------------------------------------
    # 정규화 및 회전 행렬 생성 (R_tool = [X_tool, Y_tool, Z_tool])
    # ------------------------------------------------------
    X_tool_axis = X_tool_axis / np.linalg.norm(X_tool_axis)
    Y_tool_axis = Y_tool_axis / np.linalg.norm(Y_tool_axis)
    Z_tool_axis = Z_tool_axis / np.linalg.norm(Z_tool_axis)

    R_tool_fixed = np.column_stack([X_tool_axis, Y_tool_axis, Z_tool_axis])
    
    # ZYX 오일러 각 변환
    rot = Rotation.from_matrix(R_tool_fixed)
    eul = rot.as_euler('zyx', degrees=True)  
    
    # 추출 순서: [Yaw, Pitch, Roll]
    yaw_cam, pitch_cam, roll_cam = eul[0], eul[1], eul[2]
    
    roll_cam_final = 0.0
    yaw_cam_final = 0.0
    pitch_cam_final = yaw_cam
    return roll_cam_final, pitch_cam_final, yaw_cam_final