#!/usr/bin/env python3

"""
ROS 통신 성능 모니터링 도구
- 통신 지연 (Header Timestamp 기반)
- 주기 안정도 (rostopic hz 표준편차)
- 손실률 (송신-수신 카운트 비교)
"""

import rospy
import time
import statistics
import threading
import argparse
import os
from collections import deque, defaultdict
from std_msgs.msg import Header
from geometry_msgs.msg import PoseStamped
from system_msgs.msg import CubeInfo
from sensor_msgs.msg import Image

class ROSCommunicationMonitor:
    def __init__(self, duration=300.0, output_dir=None):
        rospy.init_node('ros_communication_monitor')
        
        # 측정 설정
        self.monitoring_duration = duration  # 기본 40초
        self.window_size = rospy.get_param('~window_size', 100)  # 이동평균 윈도우 크기
        self.output_dir = output_dir or "/home/cobot/catkin_ws/src/system_coordinator/scripts/ros_records/Latency"
        
        # 측정 데이터 저장
        self.latency_data = defaultdict(list)  # 토픽별 지연 데이터
        self.frequency_data = defaultdict(list)  # 토픽별 주기 데이터
        self.message_counts = defaultdict(int)  # 토픽별 메시지 수
        
        # 모니터링할 토픽들
        self.monitored_topics = [
            '/cube_pose',
            '/cube_info', 
            '/camera/color/image_raw',
            '/camera/depth/image_rect_raw',
            '/arm_work_status'
        ]
        
        # 구독자 설정
        self.subscribers = {}
        self.setup_subscribers()
        
        # 통계 출력 타이머
        self.stats_timer = rospy.Timer(rospy.Duration(5.0), self.print_statistics)
        
        rospy.loginfo("ROS Communication Monitor started")
        rospy.loginfo(f"Monitoring topics: {self.monitored_topics}")
        rospy.loginfo(f"Monitoring duration: {self.monitoring_duration}s")
    
    def setup_subscribers(self):
        """모니터링할 토픽들에 대한 구독자 설정"""
        
        # Cube Pose 토픽
        self.subscribers['/cube_pose'] = rospy.Subscriber(
            '/cube_pose', PoseStamped, 
            lambda msg: self.latency_callback('/cube_pose', msg.header.stamp)
        )
        
        # Cube Info 토픽
        self.subscribers['/cube_info'] = rospy.Subscriber(
            '/cube_info', CubeInfo,
            lambda msg: self.latency_callback('/cube_info', msg.pose.header.stamp)
        )
        
        # 카메라 이미지 토픽들
        self.subscribers['/camera/color/image_raw'] = rospy.Subscriber(
            '/camera/color/image_raw', Image,
            lambda msg: self.latency_callback('/camera/color/image_raw', msg.header.stamp)
        )
        
        self.subscribers['/camera/depth/image_rect_raw'] = rospy.Subscriber(
            '/camera/depth/image_rect_raw', Image,
            lambda msg: self.latency_callback('/camera/depth/image_rect_raw', msg.header.stamp)
        )
        
        # 로봇팔 상태 토픽
        self.subscribers['/arm_work_status'] = rospy.Subscriber(
            '/arm_work_status', rospy.AnyMsg,
            lambda msg: self.frequency_callback('/arm_work_status')
        )
    
    def latency_callback(self, topic_name, header_stamp):
        """지연 측정 콜백"""
        current_time = rospy.Time.now()
        
        # 헤더 타임스탬프와 현재 시간의 차이 계산
        if header_stamp.secs > 0:  # 유효한 타임스탬프인지 확인
            latency = (current_time - header_stamp).to_sec()
            
            # 음수 지연 제거 (시계 동기화 문제)
            if latency >= 0:
                self.latency_data[topic_name].append(latency)
                
                # 윈도우 크기 제한
                if len(self.latency_data[topic_name]) > self.window_size:
                    self.latency_data[topic_name].pop(0)
        
        # 주기 측정도 함께
        self.frequency_callback(topic_name)
    
    def frequency_callback(self, topic_name):
        """주기 측정 콜백"""
        current_time = time.time()
        
        if not hasattr(self, 'last_times'):
            self.last_times = {}
        
        if topic_name in self.last_times:
            interval = current_time - self.last_times[topic_name]
            if interval > 0:  # 유효한 간격인지 확인
                self.frequency_data[topic_name].append(interval)
                
                # 윈도우 크기 제한
                if len(self.frequency_data[topic_name]) > self.window_size:
                    self.frequency_data[topic_name].pop(0)
        
        self.last_times[topic_name] = current_time
        self.message_counts[topic_name] += 1
    
    def print_statistics(self, event):
        """통계 출력"""
        rospy.loginfo("=" * 60)
        rospy.loginfo("ROS COMMUNICATION PERFORMANCE REPORT")
        rospy.loginfo("=" * 60)
        
        for topic in self.monitored_topics:
            rospy.loginfo(f"\n📡 Topic: {topic}")
            rospy.loginfo("-" * 40)
            
            # 1. 통신 지연 통계
            if topic in self.latency_data and len(self.latency_data[topic]) > 0:
                latencies = self.latency_data[topic]
                avg_latency = statistics.mean(latencies)
                std_latency = statistics.stdev(latencies) if len(latencies) > 1 else 0
                min_latency = min(latencies)
                max_latency = max(latencies)
                
                rospy.loginfo(f"⏱️  Latency (ms):")
                rospy.loginfo(f"   Average: {avg_latency*1000:.2f}ms")
                rospy.loginfo(f"   Std Dev:  {std_latency*1000:.2f}ms")
                rospy.loginfo(f"   Min:      {min_latency*1000:.2f}ms")
                rospy.loginfo(f"   Max:      {max_latency*1000:.2f}ms")
            else:
                rospy.loginfo("⏱️  Latency: No data")
            
            # 2. 주기 안정도 통계
            if topic in self.frequency_data and len(self.frequency_data[topic]) > 0:
                intervals = self.frequency_data[topic]
                avg_interval = statistics.mean(intervals)
                std_interval = statistics.stdev(intervals) if len(intervals) > 1 else 0
                expected_freq = 1.0 / avg_interval if avg_interval > 0 else 0
                
                rospy.loginfo(f"📊 Frequency Stability:")
                rospy.loginfo(f"   Average Interval: {avg_interval:.4f}s")
                rospy.loginfo(f"   Std Dev:          {std_interval:.4f}s")
                rospy.loginfo(f"   Effective Hz:     {expected_freq:.2f}Hz")
                rospy.loginfo(f"   Stability:        {std_interval/avg_interval*100:.1f}% CV")
            else:
                rospy.loginfo("📊 Frequency: No data")
            
            # 3. 메시지 수
            msg_count = self.message_counts.get(topic, 0)
            rospy.loginfo(f"📈 Message Count: {msg_count}")
        
        rospy.loginfo("\n" + "=" * 60)
    
    def save_results_to_file(self, filename=None):
        """결과를 파일로 저장"""
        # 출력 디렉토리 생성
        os.makedirs(self.output_dir, exist_ok=True)
        
        if filename is None:
            filename = os.path.join(self.output_dir, f"ros_comm_performance_{int(time.time())}.txt")
        
        with open(filename, 'w') as f:
            f.write("ROS Communication Performance Report\n")
            f.write("=" * 50 + "\n\n")
            
            for topic in self.monitored_topics:
                f.write(f"Topic: {topic}\n")
                f.write("-" * 30 + "\n")
                
                # 지연 데이터
                if topic in self.latency_data and len(self.latency_data[topic]) > 0:
                    latencies = self.latency_data[topic]
                    avg_latency = statistics.mean(latencies)*1000
                    std_latency = statistics.stdev(latencies)*1000 if len(latencies) > 1 else 0.0
                    f.write(f"Latency (ms): avg={avg_latency:.2f}, std={std_latency:.2f}\n")
                
                # 주기 데이터
                if topic in self.frequency_data and len(self.frequency_data[topic]) > 0:
                    intervals = self.frequency_data[topic]
                    avg_interval = statistics.mean(intervals)
                    std_interval = statistics.stdev(intervals) if len(intervals) > 1 else 0.0
                    f.write(f"Frequency: avg_interval={avg_interval:.4f}s, std={std_interval:.4f}s\n")
                
                # 메시지 수
                f.write(f"Message Count: {self.message_counts.get(topic, 0)}\n\n")
        
        rospy.loginfo(f"Results saved to: {filename}")
    
    def run(self):
        """모니터링 실행"""
        try:
            rospy.loginfo("Starting communication monitoring...")
            rospy.sleep(self.monitoring_duration)
            
            # 최종 결과 출력
            self.print_statistics(None)
            self.save_results_to_file()
            
        except rospy.ROSInterruptException:
            rospy.loginfo("Monitoring interrupted by user")
        finally:
            rospy.loginfo("Communication monitoring completed")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='ROS Communication Performance Monitor')
    parser.add_argument('--duration', type=float, default=40.0, 
                       help='Monitoring duration in seconds (default: 40)')
    parser.add_argument('--output-dir', type=str, 
                       default='/home/cobot/catkin_ws/src/system_coordinator/scripts/ros_records/Latency',
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    try:
        monitor = ROSCommunicationMonitor(duration=args.duration, output_dir=args.output_dir)
        monitor.run()
    except rospy.ROSInterruptException:
        pass
