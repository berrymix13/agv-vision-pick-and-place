# 큐브 감지 정보 (모든 거리/크기는 mm 단위)
geometry_msgs/PoseStamped pose    # 큐브의 3D 위치 (베이스 좌표계 기준, mm 단위)
float32 distance                  # 로봇까지의 거리 (mm)
bool in_work_range               # 작업 범위 내에 있는지 (280mm 기준)
time detection_time              # 감지 시간

# 큐브 특성 정보
float32 cube_size                # 큐브 크기 (mm)
float32 confidence               # 감지 신뢰도 (0.0 ~ 1.0)

# 추가 정보
float32[6] pose_6dof            # 6-DoF 좌표 [x, y, z, roll, pitch, yaw] (mm, mm, mm, deg, deg, deg)
