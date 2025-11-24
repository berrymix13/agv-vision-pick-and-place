#!/usr/bin/env python3

# cube_detection_client.py - ROS 노드로 WebSocket 클라이언트 기능 통합

# RealSense 경고 억제를 위한 환경 변수 설정
import os
os.environ['RS2_LOG_LEVEL'] = 'ERROR'
os.environ['RS2_LOG_TO_STDOUT'] = '0'
os.environ['RS2_LOG_TO_FILE'] = '0'
os.environ['RS2_LOG_SEVERITY'] = 'ERROR'
os.environ['RS2_LOG_TO_CONSOLE'] = '0'
os.environ['RS2_USB_LOG_LEVEL'] = 'ERROR'
os.environ['RS2_LIBUSB_LOG_LEVEL'] = 'ERROR'

import asyncio
import json
import cv2
import numpy as np
import websockets  # pip install websockets
import rospy
import threading
import time
import math
from geometry_msgs.msg import PoseStamped, Pose
from std_msgs.msg import Header, String
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
from tf.transformations import quaternion_from_euler, quaternion_from_matrix
from system_msgs.msg import CubeInfo

class CubeDetectionClient:
    def __init__(self):
        rospy.init_node('cube_detection_client')
        
        # ROS 파라미터 읽기
        self.websocket_url = rospy.get_param('~websocket_url', 'ws://192.168.50.101:8001/ws')
        self.camera_matrix_path = rospy.get_param('~camera_matrix_path', 
            '/home/cobot/camera_calibration/data/camera_intrinsics.json')
        self.cam2base_path = rospy.get_param('~cam2base_path', 
            '/home/cobot/camera_calibration/data/cam2base.json')
        log_level = rospy.get_param('~log_level', 'info')
        
        # 로그 레벨 설정
        if log_level.lower() == 'debug':
            rospy.set_param('/rosout/logger_level', 'DEBUG')
        elif log_level.lower() == 'warn':
            rospy.set_param('/rosout/logger_level', 'WARN')
        elif log_level.lower() == 'error':
            rospy.set_param('/rosout/logger_level', 'ERROR')
        else:  # info
            rospy.set_param('/rosout/logger_level', 'INFO')
        
        # ROS 퍼블리셔 설정
        self.cube_pose_pub = rospy.Publisher('/cube_pose', PoseStamped, queue_size=1)
        self.cube_info_pub = rospy.Publisher('/cube_info', CubeInfo, queue_size=1)
        
        # 상태 변수
        self.detection_enabled = True
        self.latest_cube_pose = None
        
        # 액션 실행 중 소켓 통신 제어
        self.action_in_progress = False
        self.action_status_sub = rospy.Subscriber('/arm_work_status', String, self.action_status_callback)
        
        # 이미지 처리용
        self.bridge = CvBridge()
        self.latest_color_image = None
        self.latest_depth_image = None
        self.latest_camera_info = None
        
        # 변환 매트릭스 초기화
        self.cam2base_matrix = None
        
        # ROS 서브스크라이버 설정 (작은 큐, tcp_nodelay로 지연/백프레셔 완화)
        self.color_sub = rospy.Subscriber('/camera/color/image_raw', Image, self.color_callback, queue_size=3, tcp_nodelay=True)
        self.depth_sub = rospy.Subscriber('/camera/depth/image_rect_raw', Image, self.depth_callback, queue_size=3, tcp_nodelay=True)
        self.camera_info_sub = rospy.Subscriber('/camera/color/camera_info', CameraInfo, self.camera_info_callback, queue_size=5, tcp_nodelay=True)
        
        # 파라미터 로그 출력
        rospy.loginfo(f"WebSocket URL: {self.websocket_url}")
        rospy.loginfo(f"Camera matrix path: {self.camera_matrix_path}")
        rospy.loginfo(f"Cam2base path: {self.cam2base_path}")
        rospy.loginfo(f"Log level: {log_level}")
        rospy.loginfo("Cube Detection Client initialized")
        
    def color_callback(self, msg):
        """컬러 이미지 콜백"""
        try:
            self.latest_color_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            rospy.logwarn(f"Failed to convert color image: {e}")
    
    def depth_callback(self, msg):
        """깊이 이미지 콜백"""
        try:
            # 16비트 깊이 이미지로 변환
            self.latest_depth_image = self.bridge.imgmsg_to_cv2(msg, "16UC1")
        except Exception as e:
            rospy.logwarn(f"Failed to convert depth image: {e}")
    
    def camera_info_callback(self, msg):
        """카메라 정보 콜백"""
        self.latest_camera_info = msg
    
    def action_status_callback(self, msg):
        """로봇팔 작업 상태 콜백"""
        if msg.data == "WORKING":
            self.action_in_progress = True
            rospy.loginfo("Action started - pausing socket communication")
        elif msg.data in ["COMPLETED", "FAILED"]:
            self.action_in_progress = False
            rospy.loginfo("Action finished - resuming socket communication")

    def encode_frames(self, color_bgr, depth_u16):
        ok_c, color_jpg = cv2.imencode(".jpg", color_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        ok_d, depth_png = cv2.imencode(".png", depth_u16)  # 16-bit 유지
        assert ok_c and ok_d
        return color_jpg.tobytes(), depth_png.tobytes()
    
    def load_camera_parameters(self):
        """카메라 매트릭스와 cam2base 변환 행렬 로드"""
        camera_data = {}
        
        # 먼저 카메라 내부 파라미터 로드
        try:
            with open(self.camera_matrix_path, "r") as f:
                cam_matrix = json.load(f)
            camera_data.update(cam_matrix)
            rospy.loginfo("Camera matrix loaded from file successfully")
        except Exception as e:
            rospy.logwarn(f"Failed to load camera matrix from file: {e}")
        
        # 파일 로드 실패 시 ROS 카메라 정보 사용
        if self.latest_camera_info is not None and not camera_data:
            cam_matrix = {
                "camera_matrix": self.latest_camera_info.K,
                "dist_coeffs": self.latest_camera_info.D
            }
            camera_data.update(cam_matrix)
            rospy.loginfo("Using camera matrix from ROS camera info")
        
        # cam2base 변환 행렬 로드 및 구성
        try:
            with open(self.cam2base_path, "r") as f:
                transform_data = json.load(f)
            
            if "R_cam2base" in transform_data and "t_cam2base" in transform_data:
                # R_cam2base와 t_cam2base를 결합하여 4x4 변환 행렬 생성
                R_cam2base = np.array(transform_data["R_cam2base"])
                t_cam2base = np.array(transform_data["t_cam2base"])
                
                # 4x4 변환 행렬 생성
                self.cam2base_matrix = np.eye(4)
                self.cam2base_matrix[:3, :3] = R_cam2base
                self.cam2base_matrix[:3, 3] = t_cam2base
                
                # 서버로 전송할 데이터에도 포함
                camera_data["R_cam2base"] = transform_data["R_cam2base"]
                camera_data["t_cam2base"] = transform_data["t_cam2base"]
                
                rospy.loginfo("✓ Cam2base transformation matrix loaded and configured successfully")
            else:
                rospy.logwarn("✗ Cam2base file missing required transformation data")
                rospy.logwarn(f"  - Available keys: {list(transform_data.keys())}")
                
        except FileNotFoundError:
            rospy.logwarn(f"✗ Cam2base file not found: {self.cam2base_path}")
        except json.JSONDecodeError as e:
            rospy.logwarn(f"✗ Invalid JSON in cam2base file: {e}")
        except Exception as e:
            rospy.logwarn(f"✗ Failed to load cam2base transformation: {e}")
        
        if not camera_data:
            rospy.logerr("No camera data available")
            return None
            
        return camera_data
    
    def create_pose_stamped(self, detection_data):
        """
        WebSocket에서 받은 큐브 위치를 ROS PoseStamped로 변환 (mm 단위 그대로 사용)
        서버에서 이미 베이스 좌표계로 변환된 데이터 사용
        """
        pose_stamped = PoseStamped()
        
        # 헤더 설정
        pose_stamped.header = Header()
        pose_stamped.header.stamp = rospy.Time.now()
        pose_stamped.header.frame_id = "base_link"  # 베이스 좌표계 기준 (MyCobot 호환)
        
        detection = detection_data['detections'][0]
        
        # 서버에서 이미 베이스 좌표계로 변환된 데이터 사용
        if 'base_xyz' in detection and 'base_rpy' in detection:
            base_xyz = detection['base_xyz']  # mm 단위
            base_rpy = detection['base_rpy']  # degrees 단위
            
            # 위치 설정 (mm 단위 그대로 사용)
            pose_stamped.pose.position.x = float(base_xyz[0])
            pose_stamped.pose.position.y = float(base_xyz[1])
            pose_stamped.pose.position.z = float(base_xyz[2])
            
            # 회전 설정 (degrees -> radians 변환 후 쿼터니언으로 변환)
            roll_rad = math.radians(base_rpy[0])
            pitch_rad = math.radians(base_rpy[1])
            yaw_rad = math.radians(base_rpy[2])
            
            quat = quaternion_from_euler(roll_rad, pitch_rad, yaw_rad)
            pose_stamped.pose.orientation.x = float(quat[0])
            pose_stamped.pose.orientation.y = float(quat[1])
            pose_stamped.pose.orientation.z = float(quat[2])
            pose_stamped.pose.orientation.w = float(quat[3])
            
        else:
            # 하위 호환성: 기존 cam_xyz 기반 변환
            rospy.logwarn("Server response doesn't include base_xyz/base_rpy, using legacy conversion")
            cam_xyz = detection['cam_xyz']
            roll = detection['roll_normal']
            pitch = detection['pitch_normal']
            yaw = detection['yaw_pca']
            
            # 카메라 좌표계에서의 위치를 동차 좌표로 변환
            camera_position = np.array([cam_xyz[0], cam_xyz[1], cam_xyz[2], 1.0])
            
            if self.cam2base_matrix is not None:
                # 위치 변환: cam2base 매트릭스 적용 (mm 단위로 변환)
                base_position = self.cam2base_matrix @ camera_position
                pose_stamped.pose.position.x = float(base_position[0] * 1000.0)  # m -> mm
                pose_stamped.pose.position.y = float(base_position[1] * 1000.0)  # m -> mm
                pose_stamped.pose.position.z = float(base_position[2] * 1000.0)  # m -> mm
                
                # 회전 변환: 오일러 각도를 회전 매트릭스로 변환 후 cam2base 적용
                try:
                    # 오일러 각도를 회전 매트릭스로 변환
                    from tf.transformations import euler_matrix
                    R_camera = euler_matrix(roll, pitch, yaw, axes='sxyz')[:3, :3]
                    
                    # 4x4 변환 행렬 생성
                    camera_transform = np.eye(4)
                    camera_transform[:3, :3] = R_camera
                    camera_transform[:3, 3] = camera_position[:3]
                    
                    # base_link 좌표계로 변환
                    base_transform = self.cam2base_matrix @ camera_transform
                    
                    # 회전 부분만 추출하여 쿼터니언으로 변환
                    quat = quaternion_from_matrix(base_transform)
                    
                    pose_stamped.pose.orientation.x = float(quat[0])
                    pose_stamped.pose.orientation.y = float(quat[1])
                    pose_stamped.pose.orientation.z = float(quat[2])
                    pose_stamped.pose.orientation.w = float(quat[3])
                    
                except Exception as e:
                    rospy.logwarn(f"Failed to convert rotation to quaternion: {e}")
                    # 기본값으로 설정
                    pose_stamped.pose.orientation.w = 1.0
            else:
                # cam2base 행렬이 없으면 카메라 좌표를 mm 단위로 변환
                rospy.logwarn("Cam2base matrix not available, using camera coordinates as-is")
                pose_stamped.header.frame_id = "camera_link"
                pose_stamped.pose.position.x = float(camera_position[0] * 1000.0)  # m -> mm
                pose_stamped.pose.position.y = float(camera_position[1] * 1000.0)  # m -> mm
                pose_stamped.pose.position.z = float(camera_position[2] * 1000.0)  # m -> mm
                
                # 오일러 각도를 쿼터니언으로 변환
                quat = quaternion_from_euler(roll, pitch, yaw)
                pose_stamped.pose.orientation.x = float(quat[0])
                pose_stamped.pose.orientation.y = float(quat[1])
                pose_stamped.pose.orientation.z = float(quat[2])
                pose_stamped.pose.orientation.w = float(quat[3])
        
        return pose_stamped
    
    def get_cube_6dof_coords(self, detection_data):
        """
        로봇팔 제어용 6-DoF 좌표 반환 (베이스 좌표계 기준)
        서버에서 이미 베이스 좌표계로 변환된 데이터 사용하지만, 
        서버에서 변환을 제공하지 않을 경우 클라이언트에서 변환. 
        """
        if not detection_data or not detection_data.get('detections'):
            return None
        
        detection = detection_data['detections'][0]  # 첫 번째 감지된 큐브
        
        # 서버에서 이미 베이스 좌표계로 변환된 데이터 사용
        if 'base_xyz' in detection and 'base_rpy' in detection:
            base_xyz = detection['base_xyz']  # 이미 mm 단위
            base_rpy = detection['base_rpy']  # 이미 degrees 단위
            
            # 6-DoF 좌표 반환 [x, y, z, roll, pitch, yaw]
            coords = [
                float(base_xyz[0]),    # x (mm)
                float(base_xyz[1]),    # y (mm)
                float(base_xyz[2]),    # z (mm)
                float(base_rpy[0]),    # roll (deg)
                float(base_rpy[1]),    # pitch (deg)
                float(base_rpy[2])     # yaw (deg)
            ]
            return coords
        
        # 하위 호환성: 기존 cam_xyz 기반 변환 (서버가 아직 base_xyz를 제공하지 않는 경우)
        rospy.logwarn("Server response doesn't include base_xyz/base_rpy, using legacy conversion")
        cam_xyz = detection['cam_xyz']
        roll = detection['roll_normal']
        pitch = detection['pitch_normal']
        yaw = detection['yaw_pca']
        
        # 카메라 좌표를 베이스 좌표로 변환
        camera_position = np.array([cam_xyz[0], cam_xyz[1], cam_xyz[2], 1.0])
        
        if self.cam2base_matrix is not None:
            # 위치 변환
            base_position = self.cam2base_matrix @ camera_position
            base_xyz = base_position[:3]
            
            # 회전 변환
            try:
                from tf.transformations import euler_matrix, euler_from_matrix
                R_camera = euler_matrix(roll, pitch, yaw, axes='sxyz')[:3, :3]
                
                camera_transform = np.eye(4)
                camera_transform[:3, :3] = R_camera
                camera_transform[:3, 3] = camera_position[:3]
                
                base_transform = self.cam2base_matrix @ camera_transform
                base_roll, base_pitch, base_yaw = euler_from_matrix(base_transform, axes='sxyz')
                
            except Exception as e:
                rospy.logwarn(f"Failed to convert rotation: {e}")
                base_roll, base_pitch, base_yaw = roll, pitch, yaw
        else:
            # cam2base 행렬이 없으면 카메라 좌표 그대로 사용
            base_xyz = camera_position[:3]
            base_roll, base_pitch, base_yaw = roll, pitch, yaw
        
        # 단위 변환: 미터 -> mm, 라디안 -> 도
        coords = [
            float(base_xyz[0] * 1000.0),    # x (m -> mm)
            float(base_xyz[1] * 1000.0),    # y (m -> mm)
            float(base_xyz[2] * 1000.0),    # z (m -> mm)
            float(math.degrees(base_roll)),     # roll (rad -> deg)
            float(math.degrees(base_pitch)),    # pitch (rad -> deg)
            float(math.degrees(base_yaw))       # yaw (rad -> deg)
        ]
        
        return coords
    
    def calculate_distance_to_robot(self, cube_position):
        """로봇까지의 거리 계산 (베이스 좌표계 기준) - mm 단위"""
        # 로봇 베이스 위치 (일반적으로 원점)
        robot_position = np.array([0.0, 0.0, 0.0])
        cube_pos = np.array([cube_position[0]-200, cube_position[1], cube_position[2]+20])  # mm 단위로 변환
        distance = np.linalg.norm(cube_pos - robot_position)
        return float(distance)
    
    def is_in_work_range(self, cube_position, max_distance=400):
        """작업 범위 내에 있는지 확인 - mm 단위"""
        distance = self.calculate_distance_to_robot(cube_position)
        return distance <= max_distance
    
    def get_cube_size_from_detection(self, detection_data):
        """감지 데이터에서 큐브 크기 추출 - mm 단위"""
        if not detection_data or not detection_data.get('detections'):
            return 30  # 기본 큐브 크기 (30mm)
        
        detection = detection_data['detections'][0]
        # 실제 구현에서는 detection 데이터에서 크기 정보를 추출
        # 현재는 기본값 반환
        return 30
    
    def get_confidence_from_detection(self, detection_data):
        """감지 데이터에서 신뢰도 추출"""
        if not detection_data or not detection_data.get('detections'):
            return 0.0
        
        detection = detection_data['detections'][0]
        # detection 데이터에서 신뢰도 정보를 추출
        confidence = detection['confidence']
        
        return confidence
    
    def create_cube_info(self, detection_data):
        """CubeInfo 메시지 생성"""
        if not detection_data or not detection_data.get('detections'):
            return None
        
        # PoseStamped 생성 (새로운 함수 시그니처 사용)
        pose_stamped = self.create_pose_stamped(detection_data)
        
        # CubeInfo 메시지 생성
        cube_info = CubeInfo()
        cube_info.pose = pose_stamped
        cube_info.detection_time = rospy.Time.now()
        
        # 거리 계산
        cube_position = [pose_stamped.pose.position.x, pose_stamped.pose.position.y, pose_stamped.pose.position.z]
        cube_info.distance = self.calculate_distance_to_robot(cube_position)
        cube_info.in_work_range = self.is_in_work_range(cube_position)
        
        # 큐브 특성 정보
        cube_info.cube_size = self.get_cube_size_from_detection(detection_data)
        cube_info.confidence = self.get_confidence_from_detection(detection_data)
        
        # 6-DoF 좌표
        coords_6dof = self.get_cube_6dof_coords(detection_data)
        if coords_6dof:
            cube_info.pose_6dof = coords_6dof
        else:
            cube_info.pose_6dof = [0.0] * 6
        
        return cube_info
    
    def publish_cube_pose(self, detection_data):
        """큐브 위치를 ROS 토픽으로 퍼블리시"""
        if not detection_data or not detection_data.get('detections'):
            return
        
        # ROS PoseStamped 생성 (새로운 함수 시그니처 사용)
        pose_stamped = self.create_pose_stamped(detection_data)
        
        # 기존 PoseStamped 토픽 퍼블리시 (하위 호환성 유지)
        self.cube_pose_pub.publish(pose_stamped)
        self.latest_cube_pose = pose_stamped
        
        # 새로운 CubeInfo 토픽 퍼블리시
        cube_info = self.create_cube_info(detection_data)
        if cube_info:
            self.cube_info_pub.publish(cube_info)
        
        # 로그 출력 (너무 자주 출력되지 않도록 제한)
        if not hasattr(self, '_last_log_time'):
            self._last_log_time = 0
        
        current_time = rospy.Time.now().to_sec()
        if current_time - self._last_log_time > 1.0:  # 1초마다 한 번만
            # 6-DoF 좌표 가져오기
            coords_6dof = self.get_cube_6dof_coords(detection_data)
            if coords_6dof:
                detection = detection_data['detections'][0]
                if 'base_xyz' in detection and 'base_rpy' in detection:
                    transform_status = "server-provided"
                else:
                    transform_status = "client-converted"
                    
                rospy.loginfo(f"Cube 6-DoF coords ({transform_status}): [{coords_6dof[0]:.1f}, {coords_6dof[1]:.1f}, {coords_6dof[2]:.1f}, "
                             f"{coords_6dof[3]:.1f}, {coords_6dof[4]:.1f}, {coords_6dof[5]:.1f}] "
                             f"(x,y,z,roll,pitch,yaw) [mm,mm,mm,deg,deg,deg]")
                
                # 베이스 좌표계 좌표 출력 (외부 클라이언트가 사용할 수 있도록) - mm 단위
                cube_x = pose_stamped.pose.position.x
                cube_y = pose_stamped.pose.position.y
                cube_z = pose_stamped.pose.position.z
                rospy.loginfo(f"Cube base coordinates for external client: x={cube_x:.1f}mm, y={cube_y:.1f}mm, z={cube_z:.1f}mm")
                
                # CubeInfo 정보 출력
                if cube_info:
                    rospy.loginfo(f"CubeInfo published: distance={cube_info.distance:.1f}mm, "
                                 f"in_work_range={cube_info.in_work_range}, "
                                 f"confidence={cube_info.confidence:.2f}, "
                                 f"cube_size={cube_info.cube_size:.1f}mm")
                
            self._last_log_time = current_time

    async def websocket_client_task(self):
        """WebSocket 클라이언트 비동기 태스크"""
        frame_id = 0
        depth_scale = 0.001  # RealSense 기본 깊이 스케일 (mm to m)
        
        # 카메라 매트릭스 로드 대기
        rospy.loginfo("Waiting for camera data...")
        while not rospy.is_shutdown() and (self.latest_color_image is None or 
                                          self.latest_depth_image is None):
            await asyncio.sleep(0.1)
        
        # 카메라 매트릭스와 cam2base 변환 행렬 가져오기
        camera_data = self.load_camera_parameters()
        if camera_data is None:
            rospy.logerr("Failed to get camera data, exiting...")
            return
        
        rospy.loginfo("✓ Camera data loaded successfully")
        
        try:
            async with websockets.connect(self.websocket_url, max_size=None) as ws:
                # 1️⃣ 카메라 정보 전송
                camera_info_data = {
                    "camera_matrix": camera_data["camera_matrix"],
                    "dist_coeffs": camera_data["dist_coeffs"]
                }
                await ws.send(json.dumps({
                    "type": "camera_info",
                    "data": camera_info_data
                }))
                rospy.loginfo("Camera matrix sent to server.")
                
                # 2️⃣ cam2base 변환 행렬 전송
                if "R_cam2base" in camera_data and "t_cam2base" in camera_data:
                    cam2base_data = {
                        "R_cam2base": camera_data["R_cam2base"],
                        "t_cam2base": camera_data["t_cam2base"]
                    }
                    await ws.send(json.dumps({
                        "type": "cam2base_info",
                        "data": cam2base_data
                    }))
                    rospy.loginfo("Cam2base transformation matrix sent to server.")
                else:
                    rospy.logwarn("Cam2base transformation data not available, skipping transmission.")
            
                while not rospy.is_shutdown() and self.detection_enabled:
                    
                    # 최신 이미지가 있는지 확인
                    if self.latest_color_image is None or self.latest_depth_image is None:
                        await asyncio.sleep(0.01)
                        continue
                    
                    # 이미지 크기 조정 (848x480으로)
                    color_resized = cv2.resize(self.latest_color_image, (848, 480))
                    depth_resized = cv2.resize(self.latest_depth_image, (848, 480))

                    color_bytes, depth_bytes = self.encode_frames(color_resized, depth_resized)

                    # --- 헤더 JSON ---
                    header = {
                        "type": "frame",           # 서버 구분용
                        "frame_id": frame_id,
                        "depth_scale": float(depth_scale)
                    }
                    await ws.send(json.dumps(header))  # 1) 헤더
                    await ws.send(color_bytes)         # 2) 컬러 이미지
                    await ws.send(depth_bytes)         # 3) 깊이 이미지

                    # 4) 결과 수신(JSON 텍스트)
                    reply_text = await ws.recv()
                    reply = json.loads(reply_text)
                    
                    # ROS 토픽으로 큐브 위치 퍼블리시 (클라이언트에서 베이스 좌표로 변환)
                    self.publish_cube_pose(reply)

                    frame_id += 1
                    await asyncio.sleep(0.05)  # 약 20 FPS 정도로 전송 속도 제한

        except Exception as e:
            rospy.logerr(f"WebSocket client error: {e}")
        finally:
            rospy.loginfo("WebSocket client disconnected.")
    
    def run(self):
        """ROS 노드 실행"""
        rospy.loginfo("Starting cube detection client...")
        
        # 별도 스레드에서 asyncio 이벤트 루프 실행
        def run_async():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(self.websocket_client_task())
            loop.close()
        
        # WebSocket 클라이언트를 별도 스레드에서 실행
        websocket_thread = threading.Thread(target=run_async, daemon=True)
        websocket_thread.start()
        
        # ROS 스핀
        rospy.spin()
        

if __name__ == "__main__":
    try:
        client = CubeDetectionClient()
        client.run()
    except rospy.ROSInterruptException:
        rospy.loginfo("Cube detection client shutdown.")
