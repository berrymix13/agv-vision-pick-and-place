#!/usr/bin/env python3
# test_pick_and_place.py

import rospy
import actionlib
import os
from system_msgs.msg import CubePickAction, CubePickGoal, CubePickResult, CubePickFeedback, CubeInfo
from geometry_msgs.msg import PoseStamped, Pose
from std_msgs.msg import String

class CubePickClient:
    def __init__(self):
        rospy.init_node('cube_pick_client')
        
        # 액션 클라이언트 생성
        self.client = actionlib.SimpleActionClient('/cube_pick', CubePickAction)
        
        # cube_info 토픽 구독자
        self.cube_info_sub = rospy.Subscriber('/cube_info', CubeInfo, self.cube_info_callback)
        
        # 파일 저장 경로
        self.place_num = 3
        self.save_file_path = f'/home/cobot/catkin_ws/src/system_coordinator/scripts/PnP/1028/place{self.place_num}.txt'
        self.coords_file_path = f'/home/cobot/catkin_ws/src/system_coordinator/scripts/PnP/1028/place{self.place_num}_getcoords.txt'
        
        # 큐브 정보 저장 변수
        self.cube_data = None
        self.cube_count = self.get_next_cube_count()  # 파일에서 다음 번호 자동 결정
        self.cube_angle = 135
        self.action_executed = False  # 액션 실행 여부 플래그
        
        # 목표 좌표 저장 변수 (오차 계산용)
        self.target_coords = None
        
        # 액션 서버 연결 대기
        rospy.loginfo("Waiting for cube pick action server...")
        if not self.client.wait_for_server(timeout=rospy.Duration(10.0)):
            rospy.logerr("Cube pick action server not available!")
            return
        rospy.loginfo("Cube pick action server connected!")
        
        rospy.loginfo("Cube pick client initialized. Waiting for cube_info...")
    
    def get_next_cube_count(self):
        """파일에서 다음 큐브 번호를 결정"""
        try:
            if os.path.exists(self.save_file_path):
                with open(self.save_file_path, 'r') as f:
                    lines = f.readlines()
                
                # 빈 줄 제거하고 유효한 줄만 카운트
                valid_lines = [line.strip() for line in lines if line.strip()]
                next_count = len(valid_lines) + 1
                rospy.loginfo(f"Found {len(valid_lines)} existing entries. Next cube count: {next_count}")
                return next_count
            else:
                rospy.loginfo("File does not exist. Starting with cube count: 1")
                return 1
        except Exception as e:
            rospy.logwarn(f"Error reading file for cube count: {e}. Starting with count: 1")
            return 1
    
    def cube_info_callback(self, msg):
        """cube_info 토픽 콜백 - 큐브 정보를 받아서 액션 실행"""
        try:
            # 이미 액션을 실행했다면 무시
            if self.action_executed:
                return
                
            # CubeInfo 메시지에서 6-DoF 좌표 추출
            pose_6dof = msg.pose_6dof
            cube_x, cube_y, cube_z, cube_roll, cube_pitch, cube_yaw = pose_6dof
            
            rospy.loginfo(f"Received cube info: x={cube_x:.1f}, y={cube_y:.1f}, z={cube_z:.1f}, roll={cube_roll:.1f}, pitch={cube_pitch:.1f}, yaw={cube_yaw:.1f}")
            rospy.loginfo(f"Confidence: {msg.confidence:.2f}, In work range: {msg.in_work_range}")
            
            # 액션 실행 플래그 설정
            self.action_executed = True
            
            # 액션 실행
            self.execute_cube_pick(cube_x, cube_y, cube_z, cube_roll, cube_pitch, cube_yaw)
            
        except Exception as e:
            rospy.logerr(f"Error processing cube_info: {e}")
    
    def execute_cube_pick(self, cube_x, cube_y, cube_z, cube_roll, cube_pitch, cube_yaw):
        """큐브 집기 액션 실행"""
        try:
            # 액션 목표 설정
            goal = CubePickGoal()
            goal.cube_x = cube_x
            goal.cube_y = cube_y+30
            goal.cube_z = cube_z-20
            goal.cube_roll = cube_roll
            goal.cube_pitch = cube_pitch-10
            goal.cube_yaw = cube_yaw
            goal.return_to_home = True
            goal.enable_gripper = True
            
            # 목표 좌표 저장 (오차 계산용)
            self.target_coords = (cube_x, cube_y, cube_z, cube_roll, cube_pitch, cube_yaw)
            
            rospy.loginfo("Sending cube pick goal...")
            self.client.send_goal(goal, feedback_cb=self.feedback_callback)
            
            # 액션 완료 대기
            rospy.loginfo("Waiting for cube pick to complete...")
            self.client.wait_for_result()
            
            # 결과 확인
            result = self.client.get_result()
            if result:
                if result.success:
                    rospy.loginfo(f"✅ Cube pick successful! Execution time: {result.execution_time:.2f}s")
                    # 성공한 경우 파일에 저장
                    self.save_cube_data(cube_x, cube_y, cube_z, cube_roll, cube_pitch, cube_yaw)
                else:
                    rospy.logerr(f"❌ Cube pick failed: {result.error_details}")
                    rospy.logerr(f"Error code: {result.error_code}")
            else:
                rospy.logerr("No result received")
            
            # 액션 완료 후 프로그램 종료
            rospy.loginfo("Action completed. Shutting down...")
            rospy.signal_shutdown("Action completed")
                
        except Exception as e:
            rospy.logerr(f"Error executing cube pick: {e}")
            # 오류 발생 시에도 프로그램 종료
            rospy.signal_shutdown("Error occurred")
    
    def feedback_callback(self, feedback):
        """액션 피드백 콜백"""
        rospy.loginfo(f"[{feedback.current_phase}] {feedback.status_message} ({feedback.progress*100:.1f}%)")
        
        # 그리퍼 닫기 직전 단계에서 실제 좌표 확인
        if feedback.current_phase == "grasping" and "Actual position before gripper close" in feedback.status_message:
            if self.target_coords is not None:
                # 실제 좌표 추출
                actual_x = feedback.current_pose.position.x
                actual_y = feedback.current_pose.position.y
                actual_z = feedback.current_pose.position.z
                actual_rx = feedback.current_pose.orientation.x
                actual_ry = feedback.current_pose.orientation.y
                actual_rz = feedback.current_pose.orientation.z
                
                # 목표 좌표와 오차 계산
                target_x, target_y, target_z, target_rx, target_ry, target_rz = self.target_coords
                
                error_x = actual_x - target_x
                error_y = actual_y - target_y
                error_z = actual_z - target_z
                error_rx = actual_rx - target_rx
                error_ry = actual_ry - target_ry
                error_rz = actual_rz - target_rz
                
                # 총 오차 계산 (위치)
                total_position_error = (error_x**2 + error_y**2 + error_z**2)**0.5
                
                rospy.loginfo(f"=== COORDINATE ERROR ANALYSIS ===")
                rospy.loginfo(f"Target: x={target_x:.1f}mm, y={target_y:.1f}mm, z={target_z:.1f}mm")
                rospy.loginfo(f"Actual: x={actual_x:.1f}mm, y={actual_y:.1f}mm, z={actual_z:.1f}mm")
                rospy.loginfo(f"Error:  x={error_x:.1f}mm, y={error_y:.1f}mm, z={error_z:.1f}mm")
                rospy.loginfo(f"Total position error: {total_position_error:.1f}mm")
                rospy.loginfo(f"=== END COORDINATE ERROR ANALYSIS ===")
                
                # 오차 데이터를 파일에 저장
                self.save_coords_error(target_x, target_y, target_z, target_rx, target_ry, target_rz,
                                      actual_x, actual_y, actual_z, actual_rx, actual_ry, actual_rz,
                                      error_x, error_y, error_z, error_rx, error_ry, error_rz, total_position_error)
    
    def save_cube_data(self, cube_x, cube_y, cube_z, cube_roll, cube_pitch, cube_yaw):
        """6-DoF 값을 파일에 저장"""
        try:
            # 파일에 추가 모드로 저장 (cube_count는 이미 초기화 시 결정됨)
            with open(self.save_file_path, 'a') as f:
                f.write(f"{self.cube_angle} {self.cube_count} [{cube_x:.1f}, {cube_y:.1f}, {cube_z:.1f}, {cube_roll:.2f}, {cube_pitch:.2f}, {cube_yaw:.2f}]\n")
            
            rospy.loginfo(f"Saved cube data #{self.cube_count} to {self.save_file_path}")
            
        except Exception as e:
            rospy.logerr(f"Error saving cube data: {e}")
    
    def save_coords_error(self, target_x, target_y, target_z, target_rx, target_ry, target_rz,
                         actual_x, actual_y, actual_z, actual_rx, actual_ry, actual_rz,
                         error_x, error_y, error_z, error_rx, error_ry, error_rz, total_position_error):
        """좌표 오차를 파일에 저장"""
        try:
            # 파일에 추가 모드로 저장
            with open(self.coords_file_path, 'a') as f:
                f.write(f"{self.cube_angle} {self.cube_count} [{actual_x:.1f}, {actual_y:.1f}, {actual_z:.1f}, {actual_rx:.2f}, {actual_ry:.2f}, {actual_rz:.2f}]\n")
            
            rospy.loginfo(f"Saved coordinate error analysis #{self.cube_count} to {self.coords_file_path}")
            
        except Exception as e:
            rospy.logerr(f"Error saving coordinate error data: {e}")
    
    def run(self):
        """메인 실행 루프"""
        rospy.spin()

if __name__ == '__main__':
    try:
        client = CubePickClient()
        client.run()
    except rospy.ROSInterruptException:
        pass