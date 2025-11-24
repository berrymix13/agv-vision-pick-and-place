#!/usr/bin/env python3

import rospy
import actionlib
import math
import time
import numpy as np

from geometry_msgs.msg import Pose, PoseStamped
from std_msgs.msg import String
from system_msgs.msg import CubePickAction, CubePickResult, CubePickFeedback

# pymycobot 추가
import pymycobot
from pymycobot import MyCobot280

class PickExecutorNode:
    def __init__(self):
        rospy.init_node('pick_executor_node')
        
        # 상태 변수
        self.is_busy = False
        self.execution_start_time = 0.0
        
        # 큐브 위치 정보 저장 (액션 goal에서 직접 받으므로 주석 처리)
        # self.detected_cubes = {}
        # self.cube_sub = rospy.Subscriber('/cube_pose', PoseStamped, self.cube_callback)
        
        # AGV 통신용 간단한 상태 발행자
        self.work_status_pub = rospy.Publisher('/arm_work_status', String, queue_size=1)
        
        # 오류코드 
        self.ERROR_CODES = {
            'SUCCESS': 0,
            'ROBOT_CONNECTION_FAILED': 2,
            'EXECUTION_FAILED': 4,
            'OBJECT_NOT_FOUND': 5,
            'UNEXPECTED_ERROR': 99
        }
        
        # 초기화 
        self.init_action_servers()
        self.init_robot_connection()
        
        rospy.loginfo("Pick Executor Node initialized")
    
    def init_robot_connection(self):
        """실제 로봇 연결 초기화"""
        try:
            # ROS 파라미터에서 포트와 보드레이트 가져오기
            port = rospy.get_param('~robot_port', '/dev/ttyACM0')
            baud = rospy.get_param('~robot_baud', 115200)
            
            rospy.loginfo(f"Connecting to robot at {port} with baud {baud}...")
            self.mc = MyCobot280(port, baud)
            
            # 로봇 연결 대기 및 초기화
            rospy.loginfo("Waiting for robot to initialize...")
            time.sleep(2.0)  # 로봇 초기화 대기
            
            # 로봇 상태 확인
            try:
                # 간단한 명령으로 연결 확인
                self.mc.get_angles()
                rospy.loginfo("Robot connection verified")
            except Exception as e:
                rospy.logwarn(f"Robot connection check failed: {e}")
                rospy.loginfo("Continuing with basic connection...")
            
            # 로봇 물리적 제약사항 설정 (ROS 파라미터에서 로드) - mm 단위
            self.gripper_length = rospy.get_param('~gripper_length', 150)  # 150mm 그리퍼
            self.base_height = rospy.get_param('~base_height', 140)         # 140mm 베이스 높이
            self.min_safe_height = self.base_height + 50  # 최소 안전 높이 (베이스 + 50mm)
            
            # 초기 위치로 이동 (안전한 홈 포지션)
            rospy.loginfo("Moving to safe home position...")
            try:
                self.mc.send_angles([0.0, -0.2, 0.0, 0.0, 0.0, 0.0], 25)
                time.sleep(1.0)
                rospy.loginfo("Robot moved to home position")
            except Exception as e:
                rospy.logwarn(f"Failed to move to home position: {e}")
            
            rospy.loginfo("Robot connected successfully")
            rospy.loginfo(f"Robot constraints: gripper_length={self.gripper_length}mm, base_height={self.base_height}mm")
            
        except Exception as e:
            rospy.logerr(f"Failed to connect to robot: {e}")
            self.mc = None
    
    def get_current_coords(self):
        """현재 로봇의 좌표를 가져오기 - mm 단위"""
        if self.mc is None:
            rospy.logerr("Robot not connected")
            return None
        
        try:
            coords = self.mc.get_coords()
            if coords:
                # mm 단위 그대로 반환
                return coords[:6]  # [x, y, z, rx, ry, rz] 모두 mm 단위
            return None
        except Exception as e:
            rospy.logerr(f"Error getting current coords: {e}")
            return None
    
    def pose_to_coords(self, pose):
        """Pose를 pymycobot 좌표로 변환 (서버에서 이미 베이스 좌표계로 변환된 데이터 사용)"""
        rospy.loginfo(f"=== POSE TO COORDS DEBUG ===")
        rospy.loginfo(f"Input pose position: x={pose.position.x:.6f}mm, y={pose.position.y:.6f}mm, z={pose.position.z:.6f}mm")
        rospy.loginfo(f"Input pose orientation: x={pose.orientation.x:.6f}, y={pose.orientation.y:.6f}, z={pose.orientation.z:.6f}, w={pose.orientation.w:.6f}")
        
        # 서버에서 이미 베이스 좌표계 및 mm 단위로 변환된 데이터
        # 그리퍼 오프셋 적용
        x = pose.position.x - 170  # 그리퍼 길이 150mm만큼 빼기
        y = pose.position.y      # mm 단위 그대로 사용
        z = pose.position.z      # mm 단위 그대로 사용
        
        # 회전 각도 (서버에서 이미 베이스 좌표계로 변환된 각도 사용)
        # 현재는 고정 각도 사용 (서버에서 그랩 포즈를 제공한다면 그걸 사용)
        rx = pose.orientation.x
        ry = pose.orientation.y
        rz = pose.orientation.z 
        
        rospy.loginfo(f"Converted coords: x={x:.1f}mm, y={y:.1f}mm, z={z:.1f}mm, rx={rx:.1f}°, ry={ry:.1f}°, rz={rz:.1f}°")
        rospy.loginfo(f"=== END POSE TO COORDS DEBUG ===")
        
        # 큐브 집기용 좌표 반환 (mm 단위)
        return [x, y, z, rx, ry, rz]
    
    # def quaternion_to_euler(self, quat):
    #     """쿼터니언을 오일러 각도로 변환"""
    #     import tf.transformations as tf_trans
    #     return tf_trans.euler_from_quaternion(quat)
    
    # def cube_callback(self, msg):
    #     """큐브 위치 정보 콜백 - 액션 goal에서 직접 받으므로 사용하지 않음"""
    #     # 큐브 ID는 기본적으로 0으로 설정 (여러 큐브가 있다면 타임스탬프나 다른 식별자 사용 가능)
    #     cube_id = 0
    #     self.detected_cubes[cube_id] = msg
    #     rospy.logdebug(f"Cube {cube_id} detected at position: ({msg.pose.position.x:.3f}, {msg.pose.position.y:.3f}, {msg.pose.position.z:.3f})")
    
    def init_action_servers(self):
        # Cube Pick 액션 서버 (큐브 집기용)
        self.cube_pick_server = actionlib.SimpleActionServer('/cube_pick', CubePickAction, self.execute_cube_pick, auto_start=False)
        self.cube_pick_server.start()
        
        rospy.loginfo("Action servers initialized successfully")
    
    def execute_cube_pick(self, goal):
        """큐브 집기 액션 실행"""
        rospy.loginfo(f"Starting cube pick operation")
        rospy.loginfo(f"Cube coordinates: x={goal.cube_x:.1f}mm, y={goal.cube_y:.1f}mm, z={goal.cube_z:.1f}mm")
        rospy.loginfo(f"Cube orientation: roll={goal.cube_roll:.1f}°, pitch={goal.cube_pitch:.1f}°, yaw={goal.cube_yaw:.1f}°")
        rospy.loginfo(f"Return to home: {goal.return_to_home}")
        rospy.loginfo(f"Enable gripper: {goal.enable_gripper}")
        
        # AGV에 작업 시작 알림
        self.work_status_pub.publish("WORKING")
        
        # 시작 시간 기록
        self.execution_start_time = rospy.get_time()
        self.is_busy = True
        
        # 초기 상태 검사
        if self.mc is None:
            self.abort_cube_pick_action("Robot not connected", self.ERROR_CODES['ROBOT_CONNECTION_FAILED'])
            return
        
        try:
            success = self.perform_cube_pick_sequence(goal)
            
            if success:
                self.complete_cube_pick_action("Cube pick completed successfully")
            else:
                self.abort_cube_pick_action("Cube pick failed", self.ERROR_CODES['EXECUTION_FAILED'])
            
        except Exception as e:
            rospy.logerr(f"Unexpected error during cube pick: {e}")
            self.abort_cube_pick_action(f"Unexpected error: {str(e)}", self.ERROR_CODES['UNEXPECTED_ERROR'])
        
        finally:
            self.is_busy = False
    
    def perform_cube_pick_sequence(self, goal):
        """큐브 집기 시퀀스 수행"""
        try:
            # 1단계: 홈 포지션으로 이동
            self.publish_cube_pick_feedback("approaching", 0.0, "Moving to home position", Pose())
            
            try:
                self.mc.send_angles([0.0, -0.2, 0.0, 0.0, 0.0, 0.0], 25)
                
                # 로봇이 이동을 완료할 때까지 대기
                rospy.loginfo("Waiting for home position movement to complete...")
                time.sleep(3.0)  # 3초 고정 대기
                
                rospy.loginfo("Home position movement completed")
            except Exception as e:
                rospy.logwarn(f"Failed to move to home position: {e}")

            # 2단계: 액션 goal에서 받은 큐브 좌표 및 회전 각도 사용 (mm 단위)
            cube_x = goal.cube_x
            cube_y = goal.cube_y
            cube_z = goal.cube_z
            cube_roll = goal.cube_roll
            cube_pitch = goal.cube_pitch
            cube_yaw = goal.cube_yaw
            
            rospy.loginfo(f"Using cube coordinates from action goal: x={cube_x:.1f}mm, y={cube_y:.1f}mm, z={cube_z:.1f}mm")
            rospy.loginfo(f"Using cube orientation from action goal: roll={cube_roll:.1f}°, pitch={cube_pitch:.1f}°, yaw={cube_yaw:.1f}°")
            
            # 2-2: gripper open
            self.publish_cube_pick_feedback("approaching", 0.2, "Gripper open", Pose())
            # self.mc.send_angles([13.27, 35.68, -119.44, 89.47, -19.16, 80.06], 30)
            self.mc.set_gripper_value(100, 50)
            time.sleep(1.0)
            
            
            # 3단계: 큐브로 이동 (역기구학 사용)
            # Pose 객체 생성 (goal에서 받은 좌표 및 회전 각도 사용)
            cube_pose = Pose()
            cube_pose.position.x = cube_x
            cube_pose.position.y = cube_y
            cube_pose.position.z = cube_z
            # orientation에 roll, pitch, yaw 저장 (도 단위)
            cube_pose.orientation.x = cube_roll
            cube_pose.orientation.y = cube_pitch
            cube_pose.orientation.z = cube_yaw
            cube_pose.orientation.w = 1.0  # 사용되지 않지만 유효한 값으로 설정
            
            self.publish_cube_pick_feedback("reaching_cube", 0.4, "Moving to cube position (1)", cube_pose)
            
            # Pose를 좌표로 변환
            coords = self.pose_to_coords(cube_pose)
            x, y, z, rx, ry, rz = coords[0], coords[1], coords[2], coords[3], coords[4], coords[5]
            
            rospy.loginfo(f"Target coords: x={x}, y={y}, z={z}, rx={rx}, ry={ry}, rz={rz}")
            
            try:
                # 현재 관절 각도 가져오기
                current_angles = self.mc.get_angles()
                rospy.loginfo(f"Current angles: {current_angles}")
                
                # 목표 좌표로 이동
                rospy.loginfo("Moving to cube position")
                self.mc.send_coords([x-30, y, z, rx, ry, rz], 35, 1)
                time.sleep(5.0)  # 이동 완료 대기
                
                self.mc.send_coords([x+15, y, z, rx, ry, rz], 35, 0)
                time.sleep(1.5)
                
                # self.mc.send_coords([x+15, y, z, rx, ry, rz], 30, 1)
                # time.sleep(1.5)
                
                # 그리퍼 닫기
                self.mc.set_gripper_value(0, 50)
                time.sleep(1.5)
                
                self.mc.send_coords([x-30, y, z, rx, ry, rz], 30, 0)
                time.sleep(1.5)
                # rospy.loginfo("Cube movement completed")
            except Exception as e:
                rospy.logwarn(f"Failed to move to cube position: {e}")
            
            # # 4단계: 큐브 pick&place 수행행
            # #4-1: cube place: go home
            # self.publish_cube_pick_feedback("placing", 0.7, "Placing cube (1)", Pose())
            # self.mc.send_angle(1, 106.0, 30)
            # time.sleep(2.0)
            
            # # 4-4: cube place: go to box
            # self.publish_cube_pick_feedback("placing", 0.8, "Placing cube (2)", Pose())
            # self.mc.send_angles( [112.06, -14.15, -57.83, -16.69, 0.0, 21.18], 30)
            # time.sleep(3.5)
            
            # # 4-5: cube place: open gripper
            # self.publish_cube_pick_feedback("placing", 0.9, "Open gripper", Pose())
            self.mc.set_gripper_value(100, 50)
            time.sleep(1.0)
            self.mc.set_gripper_value(0, 50)
            time.sleep(1.0)
            
            # 5단계: 초기 자세로 복귀 (옵션)
            if goal.return_to_home:
                self.publish_cube_pick_feedback("returning",1.0, "Returning to home position", Pose())
                
                try:
                    self.mc.send_angles([0.0, -0.2, 0.0, 0.0, 0.0, 0.0], 25)
                    
                    # 로봇이 이동을 완료할 때까지 대기
                    rospy.loginfo("Waiting for return home movement to complete...")
                    time.sleep(3.0)  # 3초 고정 대기
                    
                    rospy.loginfo("Return home movement completed")
                except Exception as e:
                    rospy.logwarn(f"Failed to return to home position: {e}")
            else:
                # return_to_home이 False여도 placing 완료를 알림
                self.publish_cube_pick_feedback("completed", 1.0, "Placing completed", Pose())
            
            # 로봇이 완전히 정지할 때까지 대기 (return_to_home 여부와 관계없이)
            rospy.loginfo("Waiting for robot to completely stop...")
            while self.mc.is_moving():
                time.sleep(0.1)
            
            # 추가 안전 대기 시간 (로봇이 완전히 정지했는지 확인)
            rospy.loginfo("Robot stopped, waiting additional safety time...")
            time.sleep(2.0)  # 2초 추가 대기
            
            return True
            
        except Exception as e:
            rospy.logerr(f"Cube pick sequence error: {e}")
            return False
    
    
    
    def publish_cube_pick_feedback(self, phase, progress, message, current_pose):
        """큐브 집기 액션 피드백 발행"""
        if not self.cube_pick_server.is_active():
            return
        
        feedback = CubePickFeedback()
        feedback.current_phase = phase
        feedback.progress = progress
        feedback.status_message = message
        feedback.current_pose = current_pose
        
        self.cube_pick_server.publish_feedback(feedback)
        rospy.loginfo(f"[{phase}] {message} ({progress*100:.1f}%)")
    
    def complete_cube_pick_action(self, message):
        """큐브 집기 액션 성공 처리"""
        execution_time = rospy.get_time() - self.execution_start_time
        
        # 로봇의 현재 좌표를 가져와서 로그로만 표시 (mm 단위)
        try:
            current_coords = self.get_current_coords()
            if current_coords:
                rospy.loginfo(f"Robot current position (robot coordinate system): x={current_coords[0]:.1f}mm, y={current_coords[1]:.1f}mm, z={current_coords[2]:.1f}mm")
                rospy.loginfo(f"Robot current orientation: rx={current_coords[3]:.1f}°, ry={current_coords[4]:.1f}°, rz={current_coords[5]:.1f}°")
        except Exception as e:
            rospy.logwarn(f"Could not get current robot position: {e}")
        
        # 최종 포즈는 빈 포즈로 설정 (좌표계가 다르므로)
        final_pose = Pose()
        
        result = CubePickResult()
        result.success = True
        result.completion_status = "completed"
        result.execution_time = execution_time
        result.error_code = self.ERROR_CODES['SUCCESS']
        result.error_details = message
        result.final_pose = final_pose
        
        self.cube_pick_server.set_succeeded(result, "Cube pick completed successfully")
        rospy.loginfo(f"Cube pick completed successfully in {execution_time:.2f}s")
        
        # 로봇이 완전히 정지했는지 최종 확인
        if self.mc is not None:
            rospy.loginfo("Final check: ensuring robot is completely stopped before sending AGV signal...")
            while self.mc.is_moving():
                rospy.loginfo("Robot still moving, waiting...")
                time.sleep(0.5)
            rospy.loginfo("Robot confirmed stopped, sending AGV completion signal")
        
        # AGV에 작업 완료 알림 (로봇이 완전히 정지한 후)
        self.work_status_pub.publish("COMPLETED")
    
    def abort_cube_pick_action(self, error_message, error_code):
        """큐브 집기 액션 실패 중단"""
        execution_time = rospy.get_time() - self.execution_start_time
        
        result = CubePickResult()
        result.success = False
        result.completion_status = "failed_execution"
        result.execution_time = execution_time
        result.error_details = error_message
        result.error_code = error_code
        result.final_pose = Pose()
        
        self.cube_pick_server.set_aborted(result, error_message)
        rospy.logerr(f"Cube pick aborted: {error_message} (Code: {error_code})")
        
        # AGV에 작업 실패 알림
        self.work_status_pub.publish("FAILED")
    
    def run(self):
        rospy.loginfo("Pick Executor ready for actions")
        rospy.spin()

if __name__ == '__main__':
    try:
        executor = PickExecutorNode()
        executor.run()
    except rospy.ROSInterruptException:
        pass