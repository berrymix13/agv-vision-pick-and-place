#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick Move Script for MyCobot
간단한 6-DOF 좌표 입력으로 로봇팔 제어
"""

import rospy
import sys
from mycobot_communication.msg import MycobotSetCoords
from mycobot_communication.srv import SetCoords


def move_robot(x, y, z, rx, ry, rz, speed=50, use_service=True):
    """
    로봇팔을 지정된 좌표로 이동

    Args:
        x, y, z: 위치 좌표 (mm)
        rx, ry, rz: 회전 좌표 (도)
        speed: 속도 (0-100)
        use_service: True면 Service 사용, False면 Topic 사용
    """
    rospy.init_node("quick_move", anonymous=True)

    if use_service:
        # Service 방식 (동기)
        try:
            rospy.wait_for_service("/set_joint_coords", timeout=5)
            set_coords = rospy.ServiceProxy("/set_joint_coords", SetCoords)
            response = set_coords(x, y, z, rx, ry, rz, speed, 0)
            if response:
                print(
                    f"Service로 이동 완료: [{x}, {y}, {z}, {rx}, {ry}, {rz}] speed={speed}"
                )
            else:
                print("Service 호출 실패")
        except Exception as e:
            print(f"Service 오류: {e}")
    else:
        # Topic 방식 (비동기)
        try:
            coords_pub = rospy.Publisher(
                "/mycobot/coords_goal", MycobotSetCoords, queue_size=1
            )
            rospy.sleep(1)  # Publisher 등록 대기

            goal = MycobotSetCoords()
            goal.x = float(x)
            goal.y = float(y)
            goal.z = float(z)
            goal.rx = float(rx)
            goal.ry = float(ry)
            goal.rz = float(rz)
            goal.speed = int(speed)
            goal.model = 0

            coords_pub.publish(goal)
            print(
                f"Topic으로 이동 명령 전송: [{x}, {y}, {z}, {rx}, {ry}, {rz}] speed={speed}"
            )
        except Exception as e:
            print(f"Topic 오류: {e}")


def main():
    if len(sys.argv) < 7:
        print("사용법: python quick_move.py x y z rx ry rz [speed] [service/topic]")
        print("예시: python quick_move.py 200 0 200 0 0 0 50 service")
        print("예시: python quick_move.py 150 100 250 0 0 90 30 topic")
        sys.exit(1)

    try:
        x = float(sys.argv[1])
        y = float(sys.argv[2])
        z = float(sys.argv[3])
        rx = float(sys.argv[4])
        ry = float(sys.argv[5])
        rz = float(sys.argv[6])
        speed = int(sys.argv[7]) if len(sys.argv) > 7 else 50
        use_service = sys.argv[8].lower() == "service" if len(sys.argv) > 8 else True

        print(f"로봇팔 이동 시작...")
        print(f"   좌표: [{x}, {y}, {z}, {rx}, {ry}, {rz}]")
        print(f"   속도: {speed}")
        print(f"   방식: {'Service' if use_service else 'Topic'}")

        move_robot(x, y, z, rx, ry, rz, speed, use_service)

    except ValueError as e:
        print(f"잘못된 숫자 형식: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"오류 발생: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
