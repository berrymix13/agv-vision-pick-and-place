#!/bin/bash

# ROS 통신 성능 통합 모니터링 스크립트
# - 통신 지연 측정
# - 주기 안정도 측정  
# - 손실률 측정
# 
# 사용법:
#   ./monitor_ros_performance.sh [DURATION]
#   
# 제어:
#   - 'q' 키: 현재까지 데이터를 저장하고 종료
#   - Ctrl+C: 저장 없이 즉시 종료

# 색상 정의
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 설정
MONITORING_DURATION=${1:-40}   # 기본 40초 - 빠른 모니터링
OUTPUT_DIR="/home/cobot/catkin_ws/src/system_coordinator/scripts/ros_records/ros_performance_$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$OUTPUT_DIR/monitoring.log"

# 결과 분류 폴더들
LATENCY_DIR="$OUTPUT_DIR/Latency"
FREQUENCY_DIR="$OUTPUT_DIR/Frequency"
LOSS_DIR="$OUTPUT_DIR/Loss"

# 종료 플래그
SAVE_AND_EXIT=false
FORCE_EXIT=false

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  ROS Communication Performance Monitor${NC}"
echo -e "${BLUE}========================================${NC}"
echo -e "Monitoring Duration: ${GREEN}${MONITORING_DURATION}s${NC}"
echo -e "Output Directory: ${GREEN}${OUTPUT_DIR}${NC}"
echo ""
echo -e "${YELLOW}Controls:${NC}"
echo -e "  - Press ${GREEN}'q'${NC} to save results and exit"
echo -e "  - Press ${RED}Ctrl+C${NC} to save and exit immediately"
echo ""

# 출력 디렉토리 생성
mkdir -p "$OUTPUT_DIR"
mkdir -p "$LATENCY_DIR"
mkdir -p "$FREQUENCY_DIR"
mkdir -p "$LOSS_DIR"

# 로그 함수
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG_FILE"
}

# Cleanup 함수 (Ctrl+C로 종료 시)
cleanup() {
    echo ""
    echo -e "${YELLOW}🛑 Monitoring interrupted by user (Ctrl+C)${NC}"
    log "Monitoring interrupted by user - saving current results"
    
    # 모든 백그라운드 프로세스 종료
    [ ! -z "$LATENCY_PID" ] && kill $LATENCY_PID 2>/dev/null
    [ ! -z "$FREQUENCY_PID" ] && kill $FREQUENCY_PID 2>/dev/null
    [ ! -z "$LOSS_PID" ] && kill $LOSS_PID 2>/dev/null
    [ ! -z "$INPUT_MONITOR_PID" ] && kill $INPUT_MONITOR_PID 2>/dev/null
    
    # 프로세스가 종료될 때까지 대기
    sleep 1
    
    # 강제 종료가 필요하면 SIGKILL
    kill -9 $LATENCY_PID 2>/dev/null
    kill -9 $FREQUENCY_PID 2>/dev/null
    kill -9 $LOSS_PID 2>/dev/null
    
    # 임시 신호 파일 제거
    rm -f "$OUTPUT_DIR/.save_and_exit"
    
    # 최종 보고서 생성
    log "Generating final report..."
    {
        echo "=========================================="
        echo "  ROS Communication Performance Report"
        echo "=========================================="
        echo "Monitoring Date: $(date)"
        echo "Duration: INTERRUPTED (Ctrl+C)"
        echo "Output Directory: $OUTPUT_DIR"
        echo ""
        
        echo "=== SUMMARY ==="
        echo "1. Latency Measurement:"
        if [ -d "$LATENCY_DIR" ] && [ "$(ls -A "$LATENCY_DIR")" ]; then
            echo "   ✓ Completed - Check $LATENCY_DIR/"
        else
            echo "   ✗ Failed or no data"
        fi
        
        echo "2. Frequency Stability:"
        if [ -d "$FREQUENCY_DIR" ] && [ "$(ls -A "$FREQUENCY_DIR")" ]; then
            echo "   ✓ Completed - Check $FREQUENCY_DIR/"
        else
            echo "   ✗ Failed or no data"
        fi
        
        echo "3. Packet Loss Analysis:"
        if [ -d "$LOSS_DIR" ] && [ "$(ls -A "$LOSS_DIR")" ]; then
            echo "   ✓ Completed - Check $LOSS_DIR/"
        else
            echo "   ✗ Failed or no data"
        fi
        
        echo ""
        echo "=== FILES GENERATED ==="
        ls -la "$OUTPUT_DIR"
        
    } > "$OUTPUT_DIR/FINAL_REPORT.txt"
    
    echo -e "${GREEN}✅ Results saved to: ${BLUE}$OUTPUT_DIR${NC}"
    echo -e "${YELLOW}Generated Files:${NC}"
    ls -la "$OUTPUT_DIR" | sed 's/^/  /'
    echo ""
    
    log "ROS communication performance monitoring completed (interrupted)"
    echo -e "${GREEN}🎉 Monitoring completed with saved results!${NC}"
    exit 0
}

# Ctrl+C trap 설정
trap cleanup SIGINT

log "Starting ROS communication performance monitoring..."

# 1. 기본 시스템 정보 수집
log "Collecting system information..."
{
    echo "=== SYSTEM INFORMATION ==="
    echo "Hostname: $(hostname)"
    echo "OS: $(uname -a)"
    echo "ROS Version: $ROS_DISTRO"
    echo "Python Version: $(python3 --version)"
    echo "Date: $(date)"
    echo ""
} > "$OUTPUT_DIR/system_info.txt"

# 2. ROS 네트워크 정보
log "Collecting ROS network information..."
{
    echo "=== ROS NETWORK INFORMATION ==="
    echo "ROS_MASTER_URI: $ROS_MASTER_URI"
    echo "ROS_IP: $ROS_IP"
    echo "ROS_HOSTNAME: $ROS_HOSTNAME"
    echo ""
    echo "Active ROS Nodes:"
    rosnode list
    echo ""
    echo "Active ROS Topics:"
    rostopic list
    echo ""
} > "$OUTPUT_DIR/ros_network.txt"

# 3. 통신 지연 측정
log "Starting latency measurement..."
echo -e "${YELLOW}📡 Measuring communication latency...${NC}"
cd /home/cobot/catkin_ws && source devel/setup.bash && cd src/system_coordinator/scripts/ros_monitor && python3 ros_communication_monitor.py --duration $MONITORING_DURATION --output-dir "$LATENCY_DIR" &
LATENCY_PID=$!

# 4. 주기 안정도 측정
log "Starting frequency stability measurement..."
echo -e "${YELLOW}📊 Measuring frequency stability...${NC}"
cd /home/cobot/catkin_ws && source devel/setup.bash && cd src/system_coordinator/scripts/ros_monitor && python3 frequency_stability_monitor.py $MONITORING_DURATION --output-dir "$FREQUENCY_DIR" &
FREQUENCY_PID=$!

# 5. 손실률 측정
log "Starting packet loss measurement..."
echo -e "${YELLOW}📈 Measuring packet loss...${NC}"
cd /home/cobot/catkin_ws && source devel/setup.bash && cd src/system_coordinator/scripts/ros_monitor && python3 packet_loss_monitor.py --duration $MONITORING_DURATION --output-dir "$LOSS_DIR" &
LOSS_PID=$!

# 5-1. 키 입력 모니터 (완전히 다른 방식)
# 파일 시스템을 통한 키 입력 감지
echo "Press 'q' + Enter to save and exit early"
echo "Press Ctrl+C to abort without saving"
echo ""

# 6. 실시간 모니터링 (rostopic hz)
log "Starting real-time topic monitoring..."
echo -e "${YELLOW}🔄 Real-time topic monitoring...${NC}"
{
    echo "=== REAL-TIME TOPIC MONITORING ==="
    echo "Monitoring duration: ${MONITORING_DURATION}s"
    echo ""
    
    # 주요 토픽들의 실시간 주파수 모니터링
    for topic in "/cube_pose" "/cube_info" "/camera/color/image_raw" "/camera/depth/image_rect_raw" "/arm_work_status"; do
        echo "--- $topic ---"
        timeout $MONITORING_DURATION rostopic hz "$topic" 2>/dev/null || echo "No data received"
        echo ""
    done
} > "$OUTPUT_DIR/realtime_monitoring.txt" &

# 7. 시스템 리소스 모니터링
log "Starting system resource monitoring..."
echo -e "${YELLOW}💻 Monitoring system resources...${NC}"
{
    echo "=== SYSTEM RESOURCE MONITORING ==="
    echo "Monitoring duration: ${MONITORING_DURATION}s"
    echo ""
    
    # CPU, 메모리 사용률 모니터링
    timeout $MONITORING_DURATION top -b -n 1 -d 1 | grep -E "(Cpu|Mem|Tasks)" || true
    echo ""
    
    # 네트워크 통계
    echo "Network Statistics:"
    cat /proc/net/dev | head -2
    cat /proc/net/dev | grep -E "(eth|wlan)" || true
    echo ""
} > "$OUTPUT_DIR/system_resources.txt" &

# 8. 대기 및 진행 상황 표시
log "Waiting for monitoring to complete..."
echo -e "${BLUE}⏳ Monitoring in progress... (${MONITORING_DURATION}s max)${NC}"
echo -e "${GREEN}Type 'q' and press Enter to save and exit early${NC}"

# 사용자 입력을 기다리는 별도 프로세스
(
    while true; do
        read -p "Command: " user_input
        if [ "$user_input" = "q" ] || [ "$user_input" = "Q" ]; then
            echo -e "${GREEN}✅ Save and exit requested by user${NC}"
            touch "$OUTPUT_DIR/.save_and_exit"
            break
        elif [ "$user_input" = "status" ]; then
            echo "Monitoring is running... Type 'q' to exit"
        elif [ -z "$user_input" ]; then
            # 빈 입력은 무시
            continue
        else
            echo "Unknown command. Type 'q' to exit or 'status' for status"
        fi
    done
) &
INPUT_MONITOR_PID=$!

# 시간 기반 모니터링 (백그라운드에서 실행)
for i in $(seq 1 $MONITORING_DURATION); do
    # 'q' 입력 확인
    if [ -f "$OUTPUT_DIR/.save_and_exit" ]; then
        echo ""
        echo -e "${GREEN}✅ Save and exit requested by user${NC}"
        log "User requested save and exit at ${i}s"
        break
    fi
    
    # 진행 상황 표시 (10초마다)
    if [ $((i % 10)) -eq 0 ]; then
        echo -e "${YELLOW}Progress: ${i}s/${MONITORING_DURATION}s ($((i * 100 / MONITORING_DURATION))%)${NC}"
    fi
    sleep 1
done
echo ""

# 9. 백그라운드 프로세스 종료
log "Stopping monitoring processes..."

# 키 입력 모니터 종료
kill $INPUT_MONITOR_PID 2>/dev/null

# 모니터링 프로세스 종료 (SIGTERM으로 정상 종료)
kill $LATENCY_PID 2>/dev/null
kill $FREQUENCY_PID 2>/dev/null
kill $LOSS_PID 2>/dev/null

# 프로세스가 종료될 때까지 대기
sleep 2

# 강제 종료가 필요하면 SIGKILL (즉시 종료)
kill -9 $LATENCY_PID 2>/dev/null
kill -9 $FREQUENCY_PID 2>/dev/null
kill -9 $LOSS_PID 2>/dev/null

# 모든 관련 프로세스 강제 종료
pkill -f "ros_communication_monitor.py" 2>/dev/null
pkill -f "frequency_stability_monitor.py" 2>/dev/null
pkill -f "packet_loss_monitor.py" 2>/dev/null

log "All monitoring processes stopped"

# 10. 결과 수집 및 정리
log "Collecting results..."

# 임시 신호 파일 제거
rm -f "$OUTPUT_DIR/.save_and_exit"

# 결과 파일들이 이미 올바른 폴더에 저장되므로 추가 작업 불필요
log "Results are already organized in respective folders"

# 11. 최종 보고서 생성
log "Generating final report..."
{
    echo "=========================================="
    echo "  ROS Communication Performance Report"
    echo "=========================================="
    echo "Monitoring Date: $(date)"
    echo "Duration: ${MONITORING_DURATION}s"
    echo "Output Directory: $OUTPUT_DIR"
    echo ""
    
    echo "=== SUMMARY ==="
    echo "1. Latency Measurement:"
    if [ -d "$LATENCY_DIR" ] && [ "$(ls -A "$LATENCY_DIR")" ]; then
        echo "   ✓ Completed - Check $LATENCY_DIR/"
    else
        echo "   ✗ Failed or no data"
    fi
    
    echo "2. Frequency Stability:"
    if [ -d "$FREQUENCY_DIR" ] && [ "$(ls -A "$FREQUENCY_DIR")" ]; then
        echo "   ✓ Completed - Check $FREQUENCY_DIR/"
    else
        echo "   ✗ Failed or no data"
    fi
    
    echo "3. Packet Loss Analysis:"
    if [ -d "$LOSS_DIR" ] && [ "$(ls -A "$LOSS_DIR")" ]; then
        echo "   ✓ Completed - Check $LOSS_DIR/"
    else
        echo "   ✗ Failed or no data"
    fi
    
    echo ""
    echo "=== FILES GENERATED ==="
    ls -la "$OUTPUT_DIR"
    
} > "$OUTPUT_DIR/FINAL_REPORT.txt"

# 12. 결과 출력
echo ""
echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Monitoring Completed Successfully!${NC}"
echo -e "${GREEN}========================================${NC}"
echo -e "Results saved to: ${BLUE}$OUTPUT_DIR${NC}"
echo ""
echo -e "${YELLOW}Generated Files:${NC}"
ls -la "$OUTPUT_DIR" | sed 's/^/  /'
echo ""

# 13. 주요 결과 요약 출력
if [ -f "$OUTPUT_DIR/FINAL_REPORT.txt" ]; then
    echo -e "${BLUE}=== QUICK SUMMARY ===${NC}"
    cat "$OUTPUT_DIR/FINAL_REPORT.txt" | grep -E "(✓|✗|Duration|Output Directory)"
fi

log "ROS communication performance monitoring completed successfully!"
echo -e "${GREEN}🎉 All monitoring tasks completed!${NC}"
