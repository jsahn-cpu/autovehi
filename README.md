# AutoVehi

자율주행 소형 차량 프로젝트.

## 구조

```
config/          설정 (포트, 차량 파라미터, 센서 파라미터)
src/
  measurement/   센서 드라이버 (카메라, LiDAR, 초음파, 아두이노 시리얼)
  perception/    인지 (장애물, 차선, 객체 검출)
  estimation/    상태 추정 (칼만 필터, 센서 퓨전)
  localization/  위치 추정 (오도메트리, LiDAR 위치 추정)
  decision/      행동 결정 (상태 머신, 규칙 기반)
  planning/      경로 계획
  control/       제어 (수동 주행, 구동, 조향)
  visualization/ 시각화
  utils/         공통 유틸리티
arduino/         Arduino Mega 모터 컨트롤러 코드
scripts/         실행 진입점
data/            데이터 저장
tests/           테스트
docs/            문서
```

## 실행

```bash
python scripts/run_camera.py
python scripts/run_lidar.py
python scripts/run_lidar_viz.py
python scripts/run_drive_live.py
python scripts/run_traffic_light.py
```
