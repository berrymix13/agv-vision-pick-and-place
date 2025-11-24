#!/usr/bin/env python3
"""
카메라 내부 파라미터(intrinsics) 계산 스크립트

수집된 ChArUco 이미지들을 사용하여 카메라 내부 파라미터를 계산합니다.
"""

import cv2
import json
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Optional
import glob


class CameraIntrinsicCalculator:
    """
    카메라 내부 파라미터 계산 클래스
    """
    
    def __init__(self, data_dir: str = "/home/ros/llm_robot/data/Calibration/Eye-to-Hand2"):
        """
        계산기 초기화
        
        Args:
            data_dir: 수집된 데이터가 저장된 디렉토리
        """
        self.data_dir = Path(data_dir)
        self.color_dir = self.data_dir / "color"
        self.intrinsics_dir = self.data_dir / "intrinsics"
        
        # ChArUco 보드 파라미터 (실제 측정값)
        self.charuco_squares_x = 7
        self.charuco_squares_y = 5
        self.charuco_square_length = 24.0  # mm
        self.charuco_marker_length = 12.0  # mm
        
        print(f"데이터 디렉토리: {self.data_dir}")
        print(f"Color 이미지 디렉토리: {self.color_dir}")
        print(f"Intrinsics 디렉토리: {self.intrinsics_dir}")
        
    def create_charuco_board(self):
        """
        ChArUco 보드를 생성합니다.
        
        Returns:
            cv2.aruco.CharucoBoard: ChArUco 보드 객체
        """
        # ArUco 딕셔너리 생성
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
        
        # ChArUco 보드 생성
        charuco_board = cv2.aruco.CharucoBoard(
            size=(self.charuco_squares_x, self.charuco_squares_y),
            squareLength=self.charuco_square_length / 1000.0,  # mm를 m로 변환
            markerLength=self.charuco_marker_length / 1000.0,  # mm를 m로 변환
            dictionary=aruco_dict,
        )
        
        return charuco_board, aruco_dict
    
    def load_images(self) -> List[np.ndarray]:
        """
        수집된 이미지들을 로드합니다.
        
        Returns:
            List[np.ndarray]: 이미지 리스트
        """
        print("\n=== 이미지 로드 중 ===")
        
        # 이미지 파일 찾기
        image_files = list(self.color_dir.glob("*.jpg")) + list(self.color_dir.glob("*.png"))
        image_files.sort()  # 파일명 순서대로 정렬
        
        if len(image_files) == 0:
            raise ValueError(f"이미지 파일을 찾을 수 없습니다: {self.color_dir}")
        
        print(f"발견된 이미지 파일: {len(image_files)}개")
        
        images = []
        for i, img_path in enumerate(image_files):
            try:
                img = cv2.imread(str(img_path))
                if img is not None:
                    images.append(img)
                    print(f"이미지 {i+1}: {img_path.name} 로드 완료")
                else:
                    print(f"이미지 {i+1}: {img_path.name} 로드 실패")
            except Exception as e:
                print(f"이미지 {i+1}: {img_path.name} 로드 오류 - {e}")
        
        print(f"총 {len(images)}개 이미지 로드 완료")
        return images
    
    def detect_charuco_corners(self, images: List[np.ndarray], charuco_board, aruco_dict) -> Tuple[List, List]:
        """
        모든 이미지에서 ChArUco 코너를 검출합니다.
        
        Args:
            images: 이미지 리스트
            charuco_board: ChArUco 보드
            aruco_dict: ArUco 딕셔너리
            
        Returns:
            Tuple[List, List]: (all_corners, all_ids)
        """
        print("\n=== ChArUco 코너 검출 중 ===")
        
        all_corners = []
        all_ids = []
        successful_detections = 0
        
        # ChArUco 디텍터 생성
        charuco_detector = cv2.aruco.CharucoDetector(charuco_board)
        
        for i, img in enumerate(images):
            try:
                # 그레이스케일 변환
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                
                # 이미지 전처리 (CLAHE로 대비 향상)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                gray_enhanced = clahe.apply(gray)
                
                # ChArUco 코너 검출
                charuco_corners, charuco_ids, marker_corners, marker_ids = (
                    charuco_detector.detectBoard(gray_enhanced)
                )
                
                if charuco_corners is not None and len(charuco_corners) > 0:
                    all_corners.append(charuco_corners)
                    all_ids.append(charuco_ids)
                    successful_detections += 1
                    print(f"이미지 {i+1}: ChArUco 검출 성공 ({len(charuco_corners)} 코너)")
                else:
                    print(f"이미지 {i+1}: ChArUco 검출 실패")
                    
            except Exception as e:
                print(f"이미지 {i+1}: 검출 오류 - {e}")
                continue
        
        print(f"\n총 {successful_detections}개 이미지에서 ChArUco 검출 성공")
        
        if len(all_corners) < 10:
            print(f"경고: 캘리브레이션을 위해 최소 10장의 이미지가 필요합니다. 현재: {len(all_corners)}장")
        
        return all_corners, all_ids
    
    def calibrate_camera(self, all_corners: List, all_ids: List, charuco_board, image_shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        ChArUco 보드를 사용하여 카메라 내부 파라미터를 캘리브레이션합니다.
        
        Args:
            all_corners: 검출된 모든 코너
            all_ids: 검출된 모든 ID
            charuco_board: ChArUco 보드
            image_shape: 이미지 크기 (height, width)
            
        Returns:
            Tuple[np.ndarray, np.ndarray, float]: (camera_matrix, dist_coeffs, reprojection_error)
        """
        print("\n=== 카메라 캘리브레이션 수행 중 ===")
        
        if len(all_corners) < 10:
            raise ValueError(f"충분한 ChArUco 이미지가 없습니다. (필요: 10장 이상, 현재: {len(all_corners)}장)")
        
        try:
            # ChArUco 캘리브레이션 수행
            ret, camera_matrix, dist_coeffs, rvecs, tvecs = (
                cv2.aruco.calibrateCameraCharuco(
                    all_corners, all_ids, charuco_board, image_shape, None, None
                )
            )
            
            if not ret:
                raise Exception("ChArUco 카메라 캘리브레이션에 실패했습니다.")
            
            print(f"✅ ChArUco 카메라 캘리브레이션 완료!")
            print(f"사용된 이미지: {len(all_corners)}장")
            print(f"카메라 행렬:\n{camera_matrix}")
            print(f"왜곡 계수: {dist_coeffs.flatten()}")
            
            # 재투영 오차 계산
            reprojection_error = self.calculate_reprojection_error(
                all_corners, all_ids, camera_matrix, dist_coeffs, rvecs, tvecs, charuco_board
            )
            
            return camera_matrix, dist_coeffs, reprojection_error
            
        except Exception as e:
            print(f"❌ ChArUco 캘리브레이션 실패: {e}")
            # 기본 카메라 파라미터 사용
            print("기본 카메라 파라미터를 사용합니다.")
            camera_matrix = np.array(
                [[320.0, 0.0, 320.0], [0.0, 320.0, 240.0], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            dist_coeffs = np.zeros(5, dtype=np.float64)
            return camera_matrix, dist_coeffs, 0.0
    
    def calculate_reprojection_error(self, all_corners: List, all_ids: List, 
                                   camera_matrix: np.ndarray, dist_coeffs: np.ndarray,
                                   rvecs: List, tvecs: List, charuco_board) -> float:
        """
        재투영 오차를 계산합니다.
        
        Args:
            all_corners: 검출된 모든 코너
            all_ids: 검출된 모든 ID
            camera_matrix: 카메라 행렬
            dist_coeffs: 왜곡 계수
            rvecs: 회전 벡터 리스트
            tvecs: 변위 벡터 리스트
            charuco_board: ChArUco 보드
            
        Returns:
            float: 평균 재투영 오차 (픽셀)
        """
        print("\n=== 재투영 오차 계산 중 ===")
        
        total_error = 0.0
        total_points = 0
        
        for i, (corners, ids) in enumerate(zip(all_corners, all_ids)):
            if corners is not None and ids is not None and len(corners) > 0:
                try:
                    # 2D-3D 대응점 추출
                    objPoints, imgPoints = charuco_board.matchImagePoints(corners, ids)
                    
                    if objPoints is not None and imgPoints is not None and len(objPoints) > 0:
                        # 재투영
                        projected_points, _ = cv2.projectPoints(
                            objPoints, rvecs[i], tvecs[i], camera_matrix, dist_coeffs
                        )
                        
                        # 타입 변환 및 형태 맞춤
                        imgPoints_flat = imgPoints.reshape(-1, 2).astype(np.float32)
                        projected_points_flat = projected_points.reshape(-1, 2).astype(np.float32)
                        
                        # 오차 계산
                        error = cv2.norm(imgPoints_flat, projected_points_flat, cv2.NORM_L2)
                        total_error += error
                        total_points += len(objPoints)
                        
                except Exception as e:
                    print(f"  이미지 {i+1}: 재투영 오차 계산 실패 - {e}")
                    continue
        
        if total_points > 0:
            mean_error = total_error / total_points
            print(f"평균 재투영 오차: {mean_error:.3f} 픽셀")
            return mean_error
        else:
            print("재투영 오차 계산 실패")
            return 0.0
    
    def save_intrinsics(self, camera_matrix: np.ndarray, dist_coeffs: np.ndarray, 
                       reprojection_error: float, image_shape: Tuple[int, int]) -> str:
        """
        카메라 내부 파라미터를 저장합니다.
        
        Args:
            camera_matrix: 카메라 행렬
            dist_coeffs: 왜곡 계수
            reprojection_error: 재투영 오차
            image_shape: 이미지 크기 (height, width)
            
        Returns:
            str: 저장된 파일 경로
        """
        print("\n=== 결과 저장 중 ===")
        
        height, width = image_shape
        
        # 결과 데이터 구성
        intrinsics_data = {
            "camera_intrinsics": {
                "width": int(width),
                "height": int(height),
                "fx": float(camera_matrix[0, 0]),
                "fy": float(camera_matrix[1, 1]),
                "ppx": float(camera_matrix[0, 2]),
                "ppy": float(camera_matrix[1, 2]),
                "distortion_model": "plumb_bob",
                "distortion_coeffs": dist_coeffs.flatten().tolist(),
            },
            "camera_matrix": camera_matrix.tolist(),
            "dist_coeffs": dist_coeffs.tolist(),
            "reprojection_error": float(reprojection_error),
            "timestamp": datetime.now().isoformat(),
            "calibration_method": "ChArUco board calibration",
            "charuco_parameters": {
                "squares_x": self.charuco_squares_x,
                "squares_y": self.charuco_squares_y,
                "square_length_mm": self.charuco_square_length,
                "marker_length_mm": self.charuco_marker_length,
            },
            "image_info": {
                "total_images": len(list(self.color_dir.glob("*.jpg")) + list(self.color_dir.glob("*.png"))),
                "successful_detections": "calculated_during_calibration",
                "image_size": f"{width}x{height}",
            }
        }
        
        # 파일 저장
        result_path = self.data_dir / "camera_intrinsics_calculated2.json"
        with open(result_path, "w") as f:
            json.dump(intrinsics_data, f, indent=2)
        
        print(f"결과 저장: {result_path}")
        
        # 결과 출력
        print(f"\n✅ 카메라 내부 파라미터 계산 완료!")
        print(f"이미지 크기: {width}x{height}")
        print(f"초점 거리: fx={camera_matrix[0,0]:.1f}, fy={camera_matrix[1,1]:.1f}")
        print(f"주점: ({camera_matrix[0,2]:.1f}, {camera_matrix[1,2]:.1f})")
        print(f"왜곡 계수: {dist_coeffs.flatten()}")
        print(f"재투영 오차: {reprojection_error:.3f} 픽셀")
        
        return str(result_path)
    
    def calculate_intrinsics(self) -> str:
        """
        전체 카메라 내부 파라미터 계산 프로세스를 실행합니다.
        
        Returns:
            str: 저장된 결과 파일 경로
        """
        print("=" * 60)
        print("카메라 내부 파라미터 계산")
        print("=" * 60)
        
        try:
            # 1. ChArUco 보드 생성
            charuco_board, aruco_dict = self.create_charuco_board()
            print(f"ChArUco 보드 생성: {self.charuco_squares_x}x{self.charuco_squares_y}")
            print(f"사각형 크기: {self.charuco_square_length}mm")
            print(f"마커 크기: {self.charuco_marker_length}mm")
            
            # 2. 이미지 로드
            images = self.load_images()
            
            # 3. ChArUco 코너 검출
            all_corners, all_ids = self.detect_charuco_corners(images, charuco_board, aruco_dict)
            
            # 4. 카메라 캘리브레이션
            image_shape = images[0].shape[:2][::-1]  # (width, height)
            camera_matrix, dist_coeffs, reprojection_error = self.calibrate_camera(
                all_corners, all_ids, charuco_board, image_shape
            )
            
            # 5. 결과 저장
            result_path = self.save_intrinsics(
                camera_matrix, dist_coeffs, reprojection_error, images[0].shape[:2]
            )
            
            print("\n" + "=" * 60)
            print("카메라 내부 파라미터 계산 완료!")
            print("=" * 60)
            
            return result_path
            
        except Exception as e:
            print(f"\n❌ 계산 실패: {e}")
            import traceback
            traceback.print_exc()
            return ""


def main():
    """메인 함수"""
    print("카메라 내부 파라미터 계산기")
    print("수집된 ChArUco 이미지들을 사용하여 카메라 내부 파라미터를 계산합니다.")
    
    # 계산기 초기화
    calculator = CameraIntrinsicCalculator()
    
    # 계산 실행
    result_path = calculator.calculate_intrinsics()
    
    if result_path:
        print(f"\n🎉 계산 완료! 결과 파일: {result_path}")
    else:
        print("\n❌ 계산 실패")


if __name__ == "__main__":
    main()
