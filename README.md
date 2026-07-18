# AutoVehi

자율주행 소형 차량 프로젝트.

카메라와 RPLiDAR A1을 이용해 차선 추종, 장애물 회피, 신호등 인식을 수행하며 Arduino Mega로 모터와 조향을 제어한다.

---

## 실행

```bash
python scripts/run_autovehi_main.py
```

카메라, LiDAR, Arduino 시리얼을 초기화한 뒤 메인 루프를 실행한다. 각 장치는 연결 실패 시에도 나머지가 동작하도록 독립적으로 처리된다.

---

## 구조

```
config/
scripts/
src/
  measurement/
  perception/
  estimation/
  localization/
  decision/
  planning/
  control/
arduino/
tests/
docs/
```

---

## 상세 설명

### config/

프로젝트 전역 설정값. 코드에서 직접 수정하는 대신 이 파일들의 상수를 바꿔 동작을 조정한다.

| 파일 | 내용 |
|------|------|
| `config.py` | 시리얼 포트 및 보드레이트 설정. `platform.system()`으로 macOS(`/dev/cu.*`)와 Linux(`/dev/ttyACM0`, `/dev/ttyUSB0`)를 자동 분기 |
| `vehicle_params.py` | 차량 물리 파라미터. 휠베이스(0.545m), 최대 조향각(20도), PWM-속도 변환 모델, 오도메트리 안전 제한값 |
| `sensor_params.py` | 카메라 해상도, 차선/정지선/신호등/LiDAR 검출에 사용하는 모든 튜닝 파라미터 |

---

### src/measurement/ — 하드웨어 드라이버

센서·액추에이터와 직접 통신하는 계층. 상위 계층은 이 클래스를 통해서만 하드웨어에 접근한다.

#### `arduino_serial.py`
Arduino Mega와의 시리얼 통신 인터페이스.

프로토콜:
- `M <left_pwm> <right_pwm>` — 좌우 모터 PWM 설정
- `ST <steer_pwm> <duration_ms>` — 조향 PWM과 지속 시간 설정
- `SC` — 조향 센터 리셋
- `STOP` — 모터 정지

#### `lidar_sensor.py`
RPLiDAR A1 래퍼 (`rplidar-roboticia` 패키지 사용).

- 출력: `(angle_rad, distance_m)` 리스트
- 각도 기준: 차량 전진 방향 = 0, 좌측 = 양수, 우측 = 음수 (원시 0~360° → [-π, π] 변환)

---

### src/perception/ — 인지

카메라 프레임 및 LiDAR 스캔에서 의미 있는 객체를 검출하는 계층. 각 검출기는 독립적으로 동작하며 dataclass로 결과를 반환한다.

#### `lane_detector.py`
오른쪽 실선 차선 검출.

- Canny Edge → Hough Transform으로 선분 추출
- ROI 상단 비율(`LANE_ROI_TOP_RATIO`)로 원거리 노이즈 차단
- 선분들을 x좌표 기반으로 클러스터링해 오른쪽 실선 위치 추정
- 결과: 차선까지의 횡방향 오차(`e_y`), 헤딩 오차(`e_theta`), 우측 여백(px)

#### `obstacle_detector.py`
LiDAR 데이터 기반 전방 장애물 검출.

- 전방 FOV 50도(`LIDAR_FRONT_FOV_DEG`) 내 포인트만 사용
- 유효 범위: 0.08m ~ 4.0m
- 정지 판단 거리: 0.35m (`LIDAR_OBSTACLE_STOP_DISTANCE_M`)
- 결과: `ObstacleResult` (검출 여부, 최근접 거리, 위치)

#### `stop_line_detector.py`
카메라 기반 정지선 검출.

- 하단 ROI에서 흰색 가로 선 탐색
- 면적, 종횡비(≥3.0), 폭 비율로 정지선 여부 판단
- 결과: `StopLineResult` (검출 여부, 신뢰도, 중심 좌표)

#### `traffic_light_detector.py`
HSV 색공간 기반 신호등 검출.

- 빨강: 두 개의 HSV 범위로 검출 (0~10°, 170~180°)
- 초록: HSV 40~85°
- 원형도 필터(`TL_MIN_CIRCULARITY = 0.55`)로 오검출 억제
- 결과: `TrafficLightResult` (상태 `"red"/"green"/"unknown"`, 신뢰도, 위치)

---

### src/estimation/ — 상태 추정

검출 결과의 노이즈를 필터링하고 안정적인 상태값을 상위 계층에 제공한다.

#### `kalman_filter.py`
선형 칼만 필터 기본 구현 (`LinearKalmanFilter`).

상태 모델: `x_k = A·x_{k-1} + B·u_k + w`
관측 모델: `z_k = H·x_k + v`

#### `sensor_fusion.py`
차선 검출 결과를 칼만 필터로 퓨전 (`LaneStateEstimator`).

- 횡방향 오차(`e_y`)와 헤딩 오차(`e_theta`)를 독립적으로 필터링
- 결과: `LaneState` (raw값과 filtered값 모두 포함)

#### `distance_filter.py`
LiDAR 장애물 거리 1D 칼만 필터 (`DistanceEstimator`).

- 단순 1차원 필터로 거리 측정 노이즈 제거
- 결과: `DistanceState` (raw 거리, filtered 거리, 신뢰도)

#### `traffic_light_filter.py`
신호등 상태 안정화 필터 (`TrafficLightStateEstimator`).

- 연속 프레임의 red/green/unknown 카운트를 집계해 상태 결정
- 한 프레임의 오검출이 동작에 영향을 주지 않도록 방지

#### `vehicle_state.py`
차량 상태 데이터클래스 (`VehicleState`).

- 오돔 프레임 기준 x, y, yaw, 속도 보관
- `localization/odometry.py`가 이 값을 갱신

---

### src/localization/ — 위치 추정

#### `odometry.py`
명령 기반 Ackermann 오도메트리 (`CommandOdometry`).

외부 위치 센서 없이 모터 PWM 명령과 조향 명령으로 위치를 추정한다.
- PWM → 속도 변환 (`MAX_SPEED_MPS_AT_PWM_255` 기준 선형 스케일)
- 조향 명령 → 실제 조향각 (1차 응답 모델, `STEERING_RESPONSE_RATE`)
- Ackermann 운동학으로 x, y, yaw 갱신

---

### src/decision/ — 행동 결정

인지·추정 결과를 종합해 차량이 무엇을 할지 결정하는 계층.

#### `behavior_state_machine.py`
행동 상태 머신 (`BehaviorStateMachine`).

| 상태 | 설명 |
|------|------|
| `IDLE` | 대기 |
| `LANE_FOLLOW` | 차선 추종 중 |
| `LANE_RECOVERY` | 차선 재탐색 중 |
| `LANE_LOST` | 차선 완전 소실 |
| `APPROACH_STOP_LINE` | 정지선 접근 중 |
| `STOPPED_RED` | 적신호 정지 |
| `TOO_CLOSE_TO_RIGHT_LINE` | 우측 차선 너무 근접 |
| `OBSTACLE_AVOIDANCE` | 장애물 회피 중 |
| `EMERGENCY_STOP` | 비상 정지 |

#### `main_algorithm.py`
전체 파이프라인 통합 (`AutoVehiAlgorithm`).

매 프레임마다 아래 순서로 처리한다:
1. 카메라 프레임 → perception (차선, 정지선, 신호등)
2. LiDAR 스캔 → perception (장애물)
3. perception 결과 → estimation (칼만 필터 적용)
4. estimation 결과 → behavior state machine (상태 전이)
5. 상태 → control (VehicleCommand 생성)

#### `obstacle_avoidance.py`
단순 좌측 회피 로직 (`SimpleObstacleAvoidance`).

오른쪽 차선 주행 중 전방 장애물 발견 시 좌측으로 우회하는 순차 상태 머신.

전이: `STOPPING → AVOID_LEFT → RETURN_TO_LANE → INACTIVE`

---

### src/planning/ — 경로 계획

`motion_planner.py`, `path_planner.py`, `nonholonomic_planner.py` 파일이 있으나 현재 미구현 상태.

---

### src/control/ — 제어

행동 결정 결과를 실제 모터 명령으로 변환한다.

#### `pid_controller.py`
기본 PID 컨트롤러 (`PIDController`).

출력 클램핑, 적분 와인드업 방지 포함.

#### `vehicle_controller.py`
차량 제어기 모음.

- `RightLinePIDController`: 오른쪽 실선까지의 횡방향 오차를 PID로 제어해 조향값 산출
- `LaneRecoveryController`: 차선 소실 시 마지막 조향 방향으로 저속 복구 주행
- `VehicleCommand`: 드라이브/조향 명령 및 상태를 담는 dataclass

#### `manual_drive.py`
pygame 키보드 기반 수동 주행.

| 키 | 동작 |
|----|------|
| `w` | 전진 |
| `s` | 후진 |
| `a` | 좌회전 |
| `d` | 우회전 |
| `x` | 정지 |
| `c` | 조향 센터 리셋 |
| `q` | 종료 |

---

### scripts/

#### `run_autovehi_main.py`
메인 실행 진입점.

- 카메라(`cv2.VideoCapture`), LiDAR(`RPLidarSensor`), Arduino(`ArduinoSerial`) 순서로 초기화
- 메인 루프: 카메라 프레임 캡처 → `AutoVehiAlgorithm.run()` → Arduino 명령 전송 → 화면 표시
- 스페이스바로 자율주행 활성/비활성 토글
- Ctrl+C 또는 `q`로 종료 시 STOP 명령 전송 후 모든 장치 종료

---

### arduino/

#### `mega_motor_controller/mega_motor_controller.ino`
Arduino Mega 모터 컨트롤러 펌웨어.

시리얼로 명령을 수신해 L298N 모터 드라이버와 서보 모터를 제어한다.

---

### tests/

각 서브시스템별 테스트 파일. 현재 파일만 생성된 상태로 테스트 코드는 미작성.

| 파일 | 대상 |
|------|------|
| `test_arduino.py` | Arduino 시리얼 통신 |
| `test_camera.py` | 카메라 입력 |
| `test_lidar.py` | LiDAR 센서 |
| `test_ultrasonic.py` | 초음파 센서 |
| `test_controller.py` | 제어기 |
| `test_kalman_filter.py` | 칼만 필터 |

---

## 의존성

```bash
pip install -r requirements.txt
```

주요 패키지: `opencv-python`, `numpy`, `pyserial`, `pygame`, `rplidar-roboticia`
