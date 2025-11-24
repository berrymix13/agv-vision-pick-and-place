# AGV Vision Pick-and-Place

Real-time 3D vision-based autonomous pick-and-place system using AGV, MyCobot robotic arm, RealSense camera, and ROS.

![System Overview](docs/system_overview.png)

## 🎯 Project Overview

This project implements a complete autonomous manipulation system that combines:
- **AGV (Autonomous Ground Vehicle)**: Mobile robot platform with LIDAR-based navigation
- **MyCobot 280**: 6-DOF robotic arm for precise manipulation
- **Intel RealSense**: Depth camera for 3D object detection
- **YOLO Pose Estimation**: Real-time cube detection and pose estimation

## 🏗️ System Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Vision Server  │────▶│  System Coord.   │────▶│   AGV + Cobot   │
│   (WebSocket)   │     │   (ROS Bridge)   │     │  (Navigation)   │
└─────────────────┘     └──────────────────┘     └─────────────────┘
    │                            │                        │
    ▼                            ▼                        ▼
 YOLO + 3D              Action Server              MoveIt! + SLAM
```

## 📁 Project Structure

```
agv-vision-pick-and-place/
├── Vision_server/          # 3D object detection & pose estimation
│   ├── cube_detect_api_visualization_v3.py
│   ├── utils/             # Camera calibration & coordinate transforms
│   └── yolo/              # YOLO training & model files
├── myagv_ros/             # AGV navigation & control
│   ├── agv_controller/    # High-level AGV controller
│   ├── myagv_navigation/  # SLAM, mapping, path planning
│   └── myagv_odometry/    # Odometry & sensor fusion
└── MyCobot/               # Robot arm control
    ├── mycobot_ros/       # MyCobot ROS interface
    ├── realsense-ros/     # RealSense camera driver
    └── system_coordinator/ # System orchestration
```

## 🚀 Quick Start

### Prerequisites

- Ubuntu 20.04 LTS
- ROS Noetic
- Python 3.8+
- CUDA (optional, for GPU acceleration)

### Installation

1. **Clone the repository**
```bash
cd ~/catkin_ws/src
git clone https://github.com/YOUR_USERNAME/agv-vision-pick-and-place.git
```

2. **Install Python dependencies**
```bash
cd agv-vision-pick-and-place/Vision_server
pip install -r requirements.txt
```

3. **Build ROS workspace**
```bash
cd ~/catkin_ws
catkin_make
source devel/setup.bash
```

4. **Setup RealSense camera**
```bash
# Follow instructions in MyCobot/realsense-ros/README.md
```

### Running the System

1. **Start the Vision Server**
```bash
cd Vision_server
python cube_detect_api_visualization_v3.py
```

2. **Launch AGV Navigation**
```bash
roslaunch myagv_odometry myagv_active.launch
roslaunch myagv_navigation navigation_active.launch
```

3. **Start Robot Arm Controller**
```bash
roslaunch mycobot_280 mycobot_280_moveit.launch
```

4. **Run System Coordinator**
```bash
roslaunch system_coordinator full_system.launch
```

## 🔧 Configuration

### Camera Calibration

Hand-eye calibration data is stored in:
```
Vision_server/data/Calibration/
├── camera_matrix.json
├── dist_coeffs.json
└── hand_eye_transform.json
```

To recalibrate:
```bash
python Vision_server/utils/eyetohand_calibrator_v2.py
```

### YOLO Model Training

Train your own cube detection model:
```bash
cd Vision_server/yolo
python yolo_train_main.py
```

## 📊 System Workflow

1. **Object Detection**: RealSense captures RGB-D images → YOLO detects cubes → 3D coordinates calculated
2. **Navigation**: AGV navigates to target position using SLAM
3. **Manipulation**: MyCobot picks cube using MoveIt! motion planning
4. **Placement**: Robot places cube at designated location
5. **Return**: AGV returns to home position

## 🛠️ Hardware Requirements

- **AGV**: myAGV (Elephant Robotics) with LIDAR
- **Robot Arm**: myCobot 280 (6-DOF, 280mm reach)
- **Camera**: Intel RealSense D435/D455
- **Gripper**: Adaptive or parallel gripper
- **Computer**: Ubuntu PC with min. 8GB RAM

## 📖 Documentation

- [AGV Setup Guide](myagv_ros/README.md)
- [MyCobot Setup Guide](MyCobot/mycobot_ros/README.md)
- [Vision System Guide](Vision_server/README.md)
- [Calibration Tutorial](docs/calibration.md)

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is licensed under the BSD-3-Clause License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [Elephant Robotics](https://www.elephantrobotics.com/) - myAGV & myCobot
- [Intel RealSense](https://www.intelrealsense.com/) - Depth camera
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) - Object detection
- ROS Community

## 📧 Contact

For questions or issues, please open an issue on GitHub.

---

**Keywords**: ROS, Robot Manipulation, Computer Vision, SLAM, MoveIt, YOLO, Pick and Place, AGV, Mobile Manipulation

