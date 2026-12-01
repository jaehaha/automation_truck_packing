# camera: 카메라 (손목 + 전체뷰) + ArUco 상자 인식

상자 윗면 ArUco 마커(`DICT_5X5_50`, ID 0~24, 검은 테두리 한 변 50 mm)를 검출해 마커 중심 = 상자 윗면 중심의 좌표와 yaw 를 구한다.

**overview 카메라 보정 방법은 [`calibration/설명서.md`](calibration/설명서.md).**

## 파일

| 파일 | 내용 |
|---|---|
| `calibration/calibrate.py` | overview 카메라 → CF 보정 창 (마커 3개의 좌표를 입력). `Coordinates` (CF ↔ PiPER 베이스 변환) 도 여기 있다 |
| `calibration/output.py` | 보정 확인: 보이는 마커 옆에 CF 좌표를 실시간 표시 |
| `calibration/설명서.md` | 보정과 확인 순서 |
| `camera_config.json` | 역할(wrist/overview)별 장치·해상도·K·카메라→CF, 마커 크기, PiPER 장착 위치 |
| `target_marker.json` | 손목 카메라 align 목표 모습 (GUI 키보드 모드에서 저장, `modules/arm/skills.py` 가 읽음) |
| `using/camera.py` | 장치 인터페이스. `Camera` (추상), `SimCamera`, `RealCamera`, `DualCamera`. `markers() -> [(id, xyz_cf, yaw_cf)]` |
| `using/preview.py` | GUI 미리보기 표시: 검출 + 거리 + CF 좌표 (CF 보정 없으면 카메라 좌표) |
| `using/devices.py` | 영상 장치 찾기. `/dev/videoN` 번호 대신 USB 제품명·시리얼·인터페이스 키로 고른다 (`python modules/camera/using/devices.py` 로 목록) |
| `using/aruco_utils.py` | 공통 코드: 검출기 (서브픽셀 코너), 화면상 크기, pose 추정, 검출 결과 그리기 |
| `using/box_pose.py` | 계산 라이브러리: 마커 → 상자 윗면 중심 → 기준 좌표 (`Calibration`, `locate_boxes`) |

`using/` 은 다른 프로그램이 불러 쓰는 내부 코드라 고칠 필요가 없다. 가져올 때는 `modules/camera/using` 을 `sys.path` 에 넣는다.

의존성: `opencv-contrib-python`, sim 은 `mujoco`.

## GUI 미리보기 (gui.py → Camera / 통합 화면)

마커마다 ID·px, 거리, 좌표를 표시한다. `ArUco 인식` 체크박스로 끈다.
- 카메라는 이름으로 고른다 (`D435 RGB`, `USB Camera` …). 선택은 `camera_config.json` 의 `roles.<role>.device` 에 저장.
- 영상이 끊기면 장치를 놓고 다시 찾아 재연결한다. 다시 연결한 직후 또 끊기면 멈춘다 (USB 문제).
- 카메라는 PC 의 USB 포트에 직접 꽂는다 (D435 는 USB 3). 허브에 같이 꽂으면 대역폭이 모자라 허브 전체가 리셋될 수 있다.
- K 가 없으면 HFOV 로 추정 → 거리 앞에 `~`, 화면에 `K est`. overview 는 D435 공장값이 들어 있다 (1920×1080).
- 카메라→CF 가 없으면 `cam x y z` (카메라 좌표) + `no CF calib`. `calibration/calibrate.py` 후에는 `CF x y z yaw`.
- 손목 카메라 CF 는 팔 관절 피드백 + 레일 + hand-eye 가 필요해서 아직 카메라 좌표로 나온다.

## 아직 안 한 것

- 실물 카메라로 `calibration/calibrate.py`, `output.py` 검증.
- `camera_config.json` 의 `piper` (베이스 장착 위치) 실측.
- 손목 카메라 K 보정과 hand-eye.

쓰는 쪽: [`gui.py`](../../gui.py), [`manager/robot.py`](../../manager/robot.py), [`modules/arm/skills.py`](../arm/skills.py). 설계: [`../../pipeline/details_by_modules/camera.md`](../../pipeline/details_by_modules/camera.md).
