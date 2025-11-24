"""
PGO 최적화 결과에서 Y(target2ee) 추출
"""
import json
import numpy as np
from glob import glob
from scipy.spatial.transform import Rotation, Slerp
from PGO import se3_from_Rt, se3_mul, se3_inv

def main():
    MAIN_PATH = "/home/ros/llm_robot/data/Calibration/Eye-to-Hand2"
    
    # PGO 결과 로드
    with open(f"{MAIN_PATH}/cam2base_wall_normal_fix_pgo.json", 'r') as f:
        pgo_result = json.load(f)
    
    X = se3_from_Rt(
        np.array(pgo_result['R_cam2base']),
        np.array(pgo_result['t_cam2base'])
    )
    
    # 데이터 로드
    pose_files = sorted(glob(f"{MAIN_PATH}/poses/*.json"))
    charuco_files = sorted(glob(f"{MAIN_PATH}/*_charuco.json"))
    
    # 각 프레임에서 Y 역산: 수정된 PGO 잔차식 X^{-1} * A * Y * B = I 에서
    # Y = A^{-1} * X * B^{-1}
    Y_list = []
    
    for pose_file, charuco_file in zip(pose_files, charuco_files):
        with open(pose_file, 'r') as f:
            pose = json.load(f)
        A = se3_from_Rt(
            np.array(pose['R_base2ee']),
            np.array(pose['t_base2ee'])
        )
        
        with open(charuco_file, 'r') as f:
            charuco = json.load(f)
        r_tc = np.array(charuco['rvec_target2cam'], float).reshape(3)
        t_tc = np.array(charuco['tvec_target2cam'], float).reshape(3)
        B = se3_from_Rt(Rotation.from_rotvec(r_tc).as_matrix(), t_tc)
        
        # 수정된 PGO 잔차식: X^{-1} * A * Y * B = I 에서
        # Y = A^{-1} * X * B^{-1}
        Y = se3_mul(se3_mul(se3_inv(A), X), se3_inv(B))
        Y_list.append(Y)
    
    # Y의 평균 계산 (회전은 평균 쿼터니언, 평행이동은 산술평균)
    t_list = [Y[:3, 3] for Y in Y_list]
    t_mean = np.mean(t_list, axis=0)
    
    # 회전 평균 (쿼터니언 평균)
    rots = [Rotation.from_matrix(Y[:3, :3]) for Y in Y_list]
    quats = np.array([r.as_quat() for r in rots])
    
    # 첫 번째 쿼터니언과 부호 맞추기
    for i in range(1, len(quats)):
        if np.dot(quats[0], quats[i]) < 0:
            quats[i] = -quats[i]
    
    quat_mean = np.mean(quats, axis=0)
    quat_mean = quat_mean / np.linalg.norm(quat_mean)
    R_mean = Rotation.from_quat(quat_mean).as_matrix()
    
    Y_mean = se3_from_Rt(R_mean, t_mean)
    
    print("="*80)
    print("Y (target2ee) 추정 결과")
    print("="*80)
    print(f"\n평균 Y (target2ee):")
    print(f"  R_target2ee:")
    for row in Y_mean[:3, :3]:
        print(f"    {row}")
    print(f"  t_target2ee: {Y_mean[:3, 3]}")
    print(f"             = [{Y_mean[:3, 3][0]*1000:.1f}, {Y_mean[:3, 3][1]*1000:.1f}, {Y_mean[:3, 3][2]*1000:.1f}] mm")
    
    # 표준편차
    t_std = np.std(t_list, axis=0)
    print(f"\n  t 표준편차: [{t_std[0]*1000:.2f}, {t_std[1]*1000:.2f}, {t_std[2]*1000:.2f}] mm")
    
    # 저장
    result = {
        "R_target2ee": Y_mean[:3, :3].tolist(),
        "t_target2ee": Y_mean[:3, 3].tolist(),
        "description": "Charuco board position relative to end-effector (from PGO optimization)"
    }
    
    output_path = f"{MAIN_PATH}/target2ee_from_pgo.json"
    with open(output_path, 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"\n저장 완료: {output_path}")

if __name__ == "__main__":
    main()

