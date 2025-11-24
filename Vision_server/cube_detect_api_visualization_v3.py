# cube_detect_api_visualization.py 
# 베이스 기준 좌표계로의 변환 추가 
# ZYX 순서로 변환
import io, cv2, json, os
import numpy as np
from ultralytics import YOLO
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import uvicorn
from scipy.spatial.transform import Rotation

from utils.cam2base_eyetohand import transform_xyz_cam2base, transform_rpy_cam2base_zyx
from utils.pixel_to_cam_coords import detect_objects
from utils.pointcloud_utils import create_roi_pcd_from_depth, calculate_wall_rpy_zyx

app = FastAPI()

model_path = "yolo/runs/pose/yolo11n_640_500ep/weights/best.pt"
model = YOLO(model_path)
target_list = ["cube"]


def decode_color(jpeg_bytes: bytes):
    arr = np.frombuffer(jpeg_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode color JPEG.")
    return img


def decode_depth_png(png_bytes: bytes):
    arr = np.frombuffer(png_bytes, np.uint8)
    depth = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if depth is None or depth.dtype != np.uint16:
        raise ValueError("Depth PNG must be uint16 (Z16).")
    return depth


@app.websocket("/ws")
async def ws_infer(websocket: WebSocket):
    await websocket.accept()
    print("[INFO] Cube detection client connected.")

    try:
        # 1️⃣ 카메라 정보 수신
        init_msg = await websocket.receive_text()
        init = json.loads(init_msg)

        if init.get("type") == "camera_info":
            camera_info = init["data"]
            camera_matrix = np.array(camera_info["camera_matrix"], dtype=np.float32).reshape(3, 3)
            dist_coeffs = np.array(camera_info["dist_coeffs"], dtype=np.float32).reshape(-1)
            print("[INFO] Received camera matrix from client.")
        else:
            print("[WARN] No camera matrix received. Using default.")
            camera_matrix = np.eye(3)
            dist_coeffs = np.zeros(5)

        # 2️⃣ cam2base 변환행렬 수신
        cam2base_msg = await websocket.receive_text()
        cam2base_init = json.loads(cam2base_msg)

        if cam2base_init.get("type") == "cam2base_info":
            cam2base_data = cam2base_init["data"]
            R_cam2base = np.array(cam2base_data["R_cam2base"], dtype=np.float32).reshape(3, 3)
            t_cam2base = np.array(cam2base_data["t_cam2base"], dtype=np.float32).reshape(3)
            print("[INFO] Received cam2base transformation matrix from client.")
        else:
            print("[WARN] No cam2base transformation received. Using identity.")
            R_cam2base = np.eye(3)
            t_cam2base = np.zeros(3)

        # 3️⃣ 프레임 루프
        while True:
            header_text = await websocket.receive_text()
            header = json.loads(header_text)
            if header.get("type") != "frame":
                continue

            color_jpeg = await websocket.receive_bytes()
            depth_png = await websocket.receive_bytes()

            bgr = decode_color(color_jpeg)
            tmp_dir = "data/tmp"
            cv2.imwrite(os.path.join(tmp_dir, "color.jpg"), bgr)
            depth_u16 = decode_depth_png(depth_png)

            # YOLO 탐지
            yolo_outputs = detect_objects(
                bgr, depth_u16, target_list, camera_matrix, dist_coeffs, model
            )

            vis_frame = bgr.copy()
            
            # 신뢰도 0.6 이상인 탐지만 필터링
            filtered_outputs = [det for det in yolo_outputs if det.get("conf", 0.0) >= 0.6] if yolo_outputs else []

            if yolo_outputs and len(yolo_outputs) > 0:
                
                for det in yolo_outputs:
                    if "bbox" in det:
                        x1, y1, x2, y2 = map(int, det["bbox"])
                        label = det.get("label", "cube")
                        confidence = det.get("conf", 0.0)
                        
                        # 신뢰도에 따라 색상 구분
                        if confidence >= 0.6:
                            color = (0, 255, 0)  # 녹색 - 신뢰도 높음
                        else:
                            color = (0, 165, 255)  # 주황색 - 신뢰도 낮음
                        
                        cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(vis_frame, f"{label} ({confidence:.2f})", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                if filtered_outputs:
                    cam_xyz = filtered_outputs[0]["cam_xyz"]
                    confidence = filtered_outputs[0]["conf"]
                    
                    # 시각화용으로 베이스 좌표계 변환 미리보기
                    base_xyz_preview = transform_xyz_cam2base(R_cam2base, cam_xyz, t_cam2base)
                    
                    text1 = f"Cam XYZ: {cam_xyz[0]:.3f}, {cam_xyz[1]:.3f}, {cam_xyz[2]:.3f} m | Conf: {confidence:.2f}"
                    text2 = f"Base XYZ: {base_xyz_preview[0]:.1f}, {base_xyz_preview[1]:.1f}, {base_xyz_preview[2]:.1f} mm"
                    
                    cv2.putText(vis_frame, text1, (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                    cv2.putText(vis_frame, text2, (20, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                else:
                    cv2.putText(vis_frame, "No High Confidence Detection (Conf < 0.6)", (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                cv2.putText(vis_frame, "No Detection", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

            # 시각화 (항상 표시)
            cv2.imshow("YOLO Detection", vis_frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

            # 결과 없으면 다음 루프 (filtered_outputs는 이미 line 93에서 정의됨)
            if not filtered_outputs:
                await websocket.send_text(json.dumps({
                    "frame_id": header["frame_id"],
                    "detections": []
                }))
                continue

            # ROI PCD 생성 및 RPY 계산 시도
            try:
                pcd_plane = create_roi_pcd_from_depth(depth_u16, filtered_outputs, camera_matrix)

                # 포인트 수 확인
                if pcd_plane is None:
                    print("[WARN] ROI PCD is None → sending XYZ only")
                    # RPY 없이 XYZ만 전송
                    cam_xyz = filtered_outputs[0]["cam_xyz"]
                    confidence = filtered_outputs[0]["conf"]
                    base_xyz = transform_xyz_cam2base(R_cam2base, cam_xyz, t_cam2base)
                    
                    reply = {
                        "frame_id": header["frame_id"],
                        "detections": [{
                            "base_xyz": base_xyz.tolist(),
                            "base_rpy": [0.0, 0.0, 0.0],  # 기본값
                            "cam_xyz": cam_xyz,
                            "cam_rpy": [0.0, 0.0, 0.0],  # 기본값
                            "confidence": confidence,
                            "warning": "RPY calculation failed - insufficient point cloud data"
                        }]
                    }
                    await websocket.send_text(json.dumps(reply))
                    continue

                points = np.asarray(pcd_plane.points)
                if points.shape[0] < 10:
                    print(f"[WARN] Too few points ({points.shape[0]}) for RANSAC → sending XYZ only")
                    # RPY 없이 XYZ만 전송
                    cam_xyz = filtered_outputs[0]["cam_xyz"]
                    confidence = filtered_outputs[0]["conf"]
                    base_xyz = transform_xyz_cam2base(R_cam2base, cam_xyz, t_cam2base)
                    
                    reply = {
                        "frame_id": header["frame_id"],
                        "detections": [{
                            "base_xyz": base_xyz.tolist(),
                            "base_rpy": [0.0, 0.0, 0.0],  # 기본값
                            "cam_xyz": cam_xyz,
                            "cam_rpy": [0.0, 0.0, 0.0],  # 기본값
                            "confidence": confidence,
                            "warning": "RPY calculation failed - insufficient points for RANSAC"
                        }]
                    }
                    await websocket.send_text(json.dumps(reply))
                    continue

                # RPY 계산 시도 (카메라 좌표계 기준) - ZYX 방식 사용
                try:
                    roll_cam, pitch_cam, yaw_cam = calculate_wall_rpy_zyx(pcd_plane)
                    
                    # RPY 값 유효성 검사
                    if np.isnan([roll_cam, pitch_cam, yaw_cam]).any():
                        print("[WARN] Invalid RPY values → sending XYZ only")
                        # RPY 없이 XYZ만 전송
                        cam_xyz = filtered_outputs[0]["cam_xyz"]
                        confidence = filtered_outputs[0]["conf"]
                        base_xyz = transform_xyz_cam2base(R_cam2base, cam_xyz, t_cam2base)
                        
                        reply = {
                            "frame_id": header["frame_id"],
                            "detections": [{
                                "base_xyz": base_xyz.tolist(),
                                "base_rpy": [0.0, 0.0, 0.0],  # 기본값
                                "cam_xyz": cam_xyz,
                                "cam_rpy": [0.0, 0.0, 0.0],  # 기본값
                                "confidence": confidence,
                                "warning": "RPY calculation failed - invalid RPY values"
                            }]
                        }
                        await websocket.send_text(json.dumps(reply))
                        continue
                    
                    # 정상적인 경우: XYZ + RPY 모두 전송
                    cam_xyz = filtered_outputs[0]["cam_xyz"]
                    confidence = filtered_outputs[0]["conf"]
                    
                    # XYZ 변환 (카메라 → 베이스)
                    base_xyz = transform_xyz_cam2base(R_cam2base, cam_xyz, t_cam2base)
                    
                    # RPY 변환 (카메라 → 베이스) - ZYX 방식 사용
                    rpy_cam = np.array([roll_cam, pitch_cam, yaw_cam])
                    base_rpy = transform_rpy_cam2base_zyx(rpy_cam, R_cam2base)
                    
                    reply = {
                        "frame_id": header["frame_id"],
                        "detections": [{
                            "base_xyz": base_xyz.tolist(),  # 베이스 좌표계 XYZ (mm)
                            "base_rpy": base_rpy.tolist(),  # 베이스 좌표계 RPY (deg)
                            "cam_xyz": cam_xyz,  # 참고용: 카메라 좌표계 XYZ (m)
                            "cam_rpy": rpy_cam.tolist(),  # 참고용: 카메라 좌표계 RPY (deg)
                            "confidence": confidence
                        }]
                    }
                    await websocket.send_text(json.dumps(reply))
                    
                except Exception as e:
                    print(f"[WARN] RPY calculation failed ({e}) → sending XYZ only")
                    # RPY 계산 실패 시 XYZ만 전송
                    cam_xyz = filtered_outputs[0]["cam_xyz"]
                    confidence = filtered_outputs[0]["conf"]
                    base_xyz = transform_xyz_cam2base(R_cam2base, cam_xyz, t_cam2base)
                    
                    reply = {
                        "frame_id": header["frame_id"],
                        "detections": [{
                            "base_xyz": base_xyz.tolist(),
                            "base_rpy": [0.0, 0.0, 0.0],  # 기본값
                            "cam_xyz": cam_xyz,
                            "cam_rpy": [0.0, 0.0, 0.0],  # 기본값
                            "confidence": confidence,
                            "warning": f"RPY calculation failed: {str(e)}"
                        }]
                    }
                    await websocket.send_text(json.dumps(reply))

            except Exception as e:
                # 여기서 RANSAC 관련 오류 포함 모든 예외를 잡음
                if "ransac_n" in str(e):
                    print("[WARN] RANSAC point requirement not met → sending XYZ only")
                else:
                    print(f"[WARN] PCD processing failed ({e}) → sending XYZ only")
                
                # 최후의 수단: XYZ만 전송
                try:
                    cam_xyz = filtered_outputs[0]["cam_xyz"]
                    confidence = filtered_outputs[0]["conf"]
                    base_xyz = transform_xyz_cam2base(R_cam2base, cam_xyz, t_cam2base)
                    
                    reply = {
                        "frame_id": header["frame_id"],
                        "detections": [{
                            "base_xyz": base_xyz.tolist(),
                            "base_rpy": [0.0, 0.0, 0.0],  # 기본값
                            "cam_xyz": cam_xyz,
                            "cam_rpy": [0.0, 0.0, 0.0],  # 기본값
                            "confidence": confidence,
                            "warning": f"PCD processing failed: {str(e)}"
                        }]
                    }
                    await websocket.send_text(json.dumps(reply))
                except Exception as final_e:
                    print(f"[ERROR] Even XYZ transmission failed: {final_e}")
                    continue

    except WebSocketDisconnect:
        print("[INFO] Client disconnected.")
    except Exception as e:
        print(f"[ERROR] {e}")
        try:
            await websocket.send_text(json.dumps({"error": str(e)}))
        except Exception:
            pass
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    uvicorn.run("cube_detect_api_visualization_v3:app", host="0.0.0.0", port=8001, reload=False)
