#!/usr/bin/env python3

"""
ROS 메시지 손실률 측정 도구
송신-수신 카운트 비교를 통한 패킷 손실률 분석
"""

import rospy
import time
import threading
import argparse
import os
from collections import defaultdict, deque
from std_msgs.msg import Header, String
from geometry_msgs.msg import PoseStamped
from system_msgs.msg import CubeInfo
from sensor_msgs.msg import Image

class PacketLossMonitor:
    def __init__(self, duration=300.0, output_dir=None):
        rospy.init_node('packet_loss_monitor')
        
        # 측정 설정
        self.monitoring_duration = duration  # 기본 40초
        self.sequence_window = rospy.get_param('~sequence_window', 1000)
        self.output_dir = output_dir or "/home/cobot/catkin_ws/src/system_coordinator/scripts/ros_records/Loss"
        
        # 모니터링할 토픽들
        self.monitored_topics = [
            '/cube_pose',
            '/cube_info',
            '/camera/color/image_raw',
            '/camera/depth/image_rect_raw',
            '/arm_work_status'
        ]
        
        # 메시지 카운터
        self.received_counts = defaultdict(int)
        self.sequence_numbers = defaultdict(deque)  # 시퀀스 번호 추적
        self.last_sequence = defaultdict(int)
        self.start_times = defaultdict(float)
        
        # 통계 데이터
        self.loss_stats = defaultdict(lambda: {
            'total_received': 0,
            'total_expected': 0,
            'duplicate_packets': 0,
            'out_of_order': 0,
            'gaps_detected': 0
        })
        
        # 구독자 설정
        self.subscribers = {}
        self.setup_subscribers()
        
        # 통계 출력 타이머
        self.stats_timer = rospy.Timer(rospy.Duration(5.0), self.print_loss_statistics)
        
        rospy.loginfo("Packet Loss Monitor started")
        rospy.loginfo(f"Monitoring topics: {self.monitored_topics}")
        rospy.loginfo(f"Monitoring duration: {self.monitoring_duration}s")
    
    def setup_subscribers(self):
        """모니터링할 토픽들에 대한 구독자 설정"""
        
        # Cube Pose 토픽
        self.subscribers['/cube_pose'] = rospy.Subscriber(
            '/cube_pose', PoseStamped,
            lambda msg: self.message_callback('/cube_pose', msg.header.seq, msg.header.stamp)
        )
        
        # Cube Info 토픽
        self.subscribers['/cube_info'] = rospy.Subscriber(
            '/cube_info', CubeInfo,
            lambda msg: self.message_callback('/cube_info', msg.pose.header.seq, msg.pose.header.stamp)
        )
        
        # 카메라 이미지 토픽들
        self.subscribers['/camera/color/image_raw'] = rospy.Subscriber(
            '/camera/color/image_raw', Image,
            lambda msg: self.message_callback('/camera/color/image_raw', msg.header.seq, msg.header.stamp)
        )
        
        self.subscribers['/camera/depth/image_rect_raw'] = rospy.Subscriber(
            '/camera/depth/image_rect_raw', Image,
            lambda msg: self.message_callback('/camera/depth/image_rect_raw', msg.header.seq, msg.header.stamp)
        )
        
        # 로봇팔 상태 토픽 (시퀀스 번호가 없으므로 타임스탬프 기반)
        self.subscribers['/arm_work_status'] = rospy.Subscriber(
            '/arm_work_status', String,
            lambda msg: self.timestamp_callback('/arm_work_status')
        )
    
    def message_callback(self, topic, seq, timestamp):
        """시퀀스 번호가 있는 메시지 콜백"""
        current_time = rospy.Time.now()
        
        # 첫 번째 메시지인 경우 초기화
        if topic not in self.start_times:
            self.start_times[topic] = current_time.to_sec()
            self.last_sequence[topic] = seq
            self.received_counts[topic] = 1
            return
        
        # 시퀀스 번호 분석
        expected_seq = self.last_sequence[topic] + 1
        
        if seq == expected_seq:
            # 정상적인 순서
            self.received_counts[topic] += 1
            self.last_sequence[topic] = seq
            
        elif seq > expected_seq:
            # 패킷 손실 감지
            lost_packets = seq - expected_seq
            self.loss_stats[topic]['gaps_detected'] += lost_packets
            self.loss_stats[topic]['total_expected'] += lost_packets
            self.received_counts[topic] += 1
            self.last_sequence[topic] = seq
            
            rospy.logwarn(f"Packet loss detected in {topic}: {lost_packets} packets lost (seq: {expected_seq} -> {seq})")
            
        elif seq < expected_seq:
            # 순서가 바뀐 패킷 (늦게 도착)
            self.loss_stats[topic]['out_of_order'] += 1
            rospy.logdebug(f"Out-of-order packet in {topic}: seq {seq} (expected: {expected_seq})")
        
        # 시퀀스 번호 저장 (윈도우 크기 제한)
        self.sequence_numbers[topic].append(seq)
        if len(self.sequence_numbers[topic]) > self.sequence_window:
            self.sequence_numbers[topic].popleft()
    
    def timestamp_callback(self, topic):
        """타임스탬프 기반 메시지 콜백 (시퀀스 번호가 없는 경우)"""
        current_time = rospy.Time.now()
        
        if topic not in self.start_times:
            self.start_times[topic] = current_time.to_sec()
        
        self.received_counts[topic] += 1
    
    def calculate_loss_rate(self, topic):
        """손실률 계산"""
        stats = self.loss_stats[topic]
        
        if stats['total_expected'] == 0:
            return 0.0
        
        total_expected = stats['total_expected'] + self.received_counts[topic]
        total_received = self.received_counts[topic]
        
        if total_expected == 0:
            return 0.0
        
        loss_rate = (total_expected - total_received) / total_expected * 100
        return loss_rate
    
    def print_loss_statistics(self, event):
        """손실률 통계 출력"""
        rospy.loginfo("\n" + "="*60)
        rospy.loginfo("PACKET LOSS ANALYSIS")
        rospy.loginfo("="*60)
        
        for topic in self.monitored_topics:
            rospy.loginfo(f"\n📡 Topic: {topic}")
            rospy.loginfo("-" * 40)
            
            received = self.received_counts[topic]
            stats = self.loss_stats[topic]
            
            # 기본 통계
            rospy.loginfo(f"📊 Message Statistics:")
            rospy.loginfo(f"   Messages Received: {received}")
            rospy.loginfo(f"   Gaps Detected:     {stats['gaps_detected']}")
            rospy.loginfo(f"   Out-of-order:     {stats['out_of_order']}")
            
            # 손실률 계산
            if topic in self.start_times:
                elapsed_time = rospy.Time.now().to_sec() - self.start_times[topic]
                if elapsed_time > 0:
                    msg_rate = received / elapsed_time
                    rospy.loginfo(f"   Message Rate:     {msg_rate:.2f} msg/s")
            
            # 손실률 (시퀀스 번호가 있는 토픽만)
            if topic != '/arm_work_status':  # 시퀀스 번호가 없는 토픽 제외
                loss_rate = self.calculate_loss_rate(topic)
                rospy.loginfo(f"   Loss Rate:        {loss_rate:.2f}%")
                
                # 손실률 등급
                if loss_rate < 1:
                    grade = "Excellent"
                elif loss_rate < 5:
                    grade = "Good"
                elif loss_rate < 10:
                    grade = "Fair"
                else:
                    grade = "Poor"
                
                rospy.loginfo(f"   Grade:            {grade}")
        
        rospy.loginfo("\n" + "="*60)
    
    def save_results_to_file(self, filename=None):
        """결과를 파일로 저장"""
        # 출력 디렉토리 생성
        os.makedirs(self.output_dir, exist_ok=True)
        
        if filename is None:
            filename = os.path.join(self.output_dir, f"packet_loss_analysis_{int(time.time())}.txt")
        
        with open(filename, 'w') as f:
            f.write("Packet Loss Analysis Report\n")
            f.write("=" * 40 + "\n\n")
            
            for topic in self.monitored_topics:
                received = self.received_counts[topic]
                stats = self.loss_stats[topic]
                
                f.write(f"Topic: {topic}\n")
                f.write(f"Messages Received: {received}\n")
                f.write(f"Gaps Detected: {stats['gaps_detected']}\n")
                f.write(f"Out-of-order: {stats['out_of_order']}\n")
                
                if topic != '/arm_work_status':
                    loss_rate = self.calculate_loss_rate(topic)
                    f.write(f"Loss Rate: {loss_rate:.2f}%\n")
                
                f.write("\n")
        
        rospy.loginfo(f"Results saved to: {filename}")
    
    def run(self):
        """모니터링 실행"""
        try:
            rospy.loginfo("Starting packet loss monitoring...")
            rospy.sleep(self.monitoring_duration)
            
            # 최종 결과 출력
            self.print_loss_statistics(None)
            self.save_results_to_file()
            
        except rospy.ROSInterruptException:
            rospy.loginfo("Monitoring interrupted by user")
        finally:
            rospy.loginfo("Packet loss monitoring completed")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Packet Loss Monitor')
    parser.add_argument('--duration', type=float, default=40.0,
                       help='Monitoring duration in seconds (default: 40)')
    parser.add_argument('--output-dir', type=str,
                       default='/home/cobot/catkin_ws/src/system_coordinator/scripts/ros_records/Loss',
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    try:
        monitor = PacketLossMonitor(duration=args.duration, output_dir=args.output_dir)
        monitor.run()
    except rospy.ROSInterruptException:
        pass
