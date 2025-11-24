#!/usr/bin/env python3

"""
ROS 메시지 구독 기반 주기 안정도 측정 도구
표준편차를 통한 주기 안정도 분석
"""

import time
import statistics
import rospy
import argparse
import os
from collections import deque, defaultdict
from std_msgs.msg import Header, String
from geometry_msgs.msg import PoseStamped
from system_msgs.msg import CubeInfo
from sensor_msgs.msg import Image

class FrequencyStabilityMonitor:
    def __init__(self, topics=None, duration=40, output_dir=None):
        rospy.init_node('frequency_stability_monitor')
        
        self.topics = topics or [
            '/cube_pose',
            '/cube_info',
            '/camera/color/image_raw',
            '/camera/depth/image_rect_raw',
            '/arm_work_status'
        ]
        self.duration = duration  # 기본 40초
        self.output_dir = output_dir or "/home/cobot/catkin_ws/src/system_coordinator/scripts/ros_records/Frequency"
        
        # 주기 데이터 저장
        self.frequency_data = defaultdict(list)
        self.last_times = {}
        self.message_counts = defaultdict(int)
        
        # 구독자 설정
        self.subscribers = {}
        self.setup_subscribers()
        
        rospy.loginfo("Frequency Stability Monitor started")
        rospy.loginfo(f"Monitoring topics: {self.topics}")
        rospy.loginfo(f"Monitoring duration: {self.duration}s")
    
    def setup_subscribers(self):
        """모니터링할 토픽들에 대한 구독자 설정"""
        
        # Cube Pose 토픽
        self.subscribers['/cube_pose'] = rospy.Subscriber(
            '/cube_pose', PoseStamped, 
            lambda msg: self.frequency_callback('/cube_pose')
        )
        
        # Cube Info 토픽
        self.subscribers['/cube_info'] = rospy.Subscriber(
            '/cube_info', CubeInfo,
            lambda msg: self.frequency_callback('/cube_info')
        )
        
        # 카메라 이미지 토픽들
        self.subscribers['/camera/color/image_raw'] = rospy.Subscriber(
            '/camera/color/image_raw', Image,
            lambda msg: self.frequency_callback('/camera/color/image_raw')
        )
        
        self.subscribers['/camera/depth/image_rect_raw'] = rospy.Subscriber(
            '/camera/depth/image_rect_raw', Image,
            lambda msg: self.frequency_callback('/camera/depth/image_rect_raw')
        )
        
        # 로봇팔 상태 토픽
        self.subscribers['/arm_work_status'] = rospy.Subscriber(
            '/arm_work_status', String,
            lambda msg: self.frequency_callback('/arm_work_status')
        )
    
    def frequency_callback(self, topic_name):
        """주기 측정 콜백"""
        current_time = time.time()
        
        if topic_name in self.last_times:
            interval = current_time - self.last_times[topic_name]
            if interval > 0:  # 유효한 간격인지 확인
                self.frequency_data[topic_name].append(interval)
                
                # 윈도우 크기 제한 (최근 1000개만 유지)
                if len(self.frequency_data[topic_name]) > 1000:
                    self.frequency_data[topic_name].pop(0)
        
        self.last_times[topic_name] = current_time
        self.message_counts[topic_name] += 1
    
    def analyze_results(self):
        """주기 안정도 분석 및 결과 출력"""
        rospy.loginfo("\n" + "="*60)
        rospy.loginfo("FREQUENCY STABILITY ANALYSIS")
        rospy.loginfo("="*60)
        
        for topic in self.topics:
            if topic not in self.frequency_data or not self.frequency_data[topic]:
                rospy.logwarn(f"No data for {topic}")
                continue
            
            intervals = self.frequency_data[topic]
            
            # 기본 통계
            avg_interval = statistics.mean(intervals)
            std_interval = statistics.stdev(intervals) if len(intervals) > 1 else 0.0
            min_interval = min(intervals)
            max_interval = max(intervals)
            
            # 주파수 계산
            avg_freq = 1.0 / avg_interval if avg_interval > 0 else 0
            
            # 안정도 지표
            cv = (std_interval / avg_interval * 100) if avg_interval > 0 else 0  # 변동계수
            stability_score = max(0, 100 - cv)  # 안정도 점수 (0-100)
            
            rospy.loginfo(f"\n📡 Topic: {topic}")
            rospy.loginfo("-" * 40)
            rospy.loginfo(f"📊 Frequency Statistics:")
            rospy.loginfo(f"   Average Interval: {avg_interval:.4f}s")
            rospy.loginfo(f"   Std Dev:          {std_interval:.4f}s")
            rospy.loginfo(f"   Min Interval:     {min_interval:.4f}s")
            rospy.loginfo(f"   Max Interval:     {max_interval:.4f}s")
            rospy.loginfo(f"   Average Hz:       {avg_freq:.2f}Hz")
            rospy.loginfo(f"   Samples:          {len(intervals)}")
            rospy.loginfo(f"")
            rospy.loginfo(f"🎯 Stability Metrics:")
            rospy.loginfo(f"   CV (Coeff of Variation): {cv:.2f}%")
            rospy.loginfo(f"   Stability Score:        {stability_score:.1f}/100")
            
            # 안정도 등급
            if cv < 5:
                grade = "Excellent"
            elif cv < 10:
                grade = "Good"
            elif cv < 20:
                grade = "Fair"
            else:
                grade = "Poor"
            
            rospy.loginfo(f"   Grade:                  {grade}")
    
    def save_results(self, filename=None):
        """결과를 파일로 저장"""
        # 출력 디렉토리 생성
        os.makedirs(self.output_dir, exist_ok=True)
        
        if filename is None:
            filename = os.path.join(self.output_dir, f"frequency_stability_{int(time.time())}.txt")
        
        with open(filename, 'w') as f:
            f.write("Frequency Stability Analysis\n")
            f.write("=" * 40 + "\n\n")
            
            for topic in self.topics:
                if topic not in self.frequency_data or not self.frequency_data[topic]:
                    f.write(f"{topic}: No data\n\n")
                    continue
                
                intervals = self.frequency_data[topic]
                avg_interval = statistics.mean(intervals)
                std_interval = statistics.stdev(intervals) if len(intervals) > 1 else 0.0
                avg_freq = 1.0 / avg_interval if avg_interval > 0 else 0
                cv = (std_interval / avg_interval * 100) if avg_interval > 0 else 0.0
                
                f.write(f"Topic: {topic}\n")
                f.write(f"Average Interval: {avg_interval:.4f}s\n")
                f.write(f"Standard Deviation: {std_interval:.4f}s\n")
                f.write(f"Average Frequency: {avg_freq:.2f} Hz\n")
                f.write(f"Coefficient of Variation: {cv:.2f}%\n")
                f.write(f"Samples: {len(intervals)}\n\n")
        
        rospy.loginfo(f"Results saved to: {filename}")
    
    def run(self):
        """모니터링 실행"""
        try:
            rospy.loginfo("Starting frequency stability monitoring...")
            rospy.sleep(self.duration)
            
            # 최종 결과 분석
            self.analyze_results()
            self.save_results()
            
        except rospy.ROSInterruptException:
            rospy.loginfo("Monitoring interrupted by user")
        finally:
            rospy.loginfo("Frequency stability monitoring completed")

if __name__ == '__main__':
    import sys
    
    parser = argparse.ArgumentParser(description='Frequency Stability Monitor')
    parser.add_argument('duration', type=int, nargs='?', default=40,
                       help='Monitoring duration in seconds (default: 40)')
    parser.add_argument('--topics', type=str, 
                       help='Comma-separated list of topics to monitor')
    parser.add_argument('--output-dir', type=str,
                       default='/home/cobot/catkin_ws/src/system_coordinator/scripts/ros_records/Frequency',
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    # 토픽 파싱
    topics = None
    if args.topics:
        topics = args.topics.split(',')
    
    monitor = FrequencyStabilityMonitor(topics=topics, duration=args.duration, output_dir=args.output_dir)
    monitor.run()