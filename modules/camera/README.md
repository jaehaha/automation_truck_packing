# camera: 카메라 (손목 + 전체뷰) + ArUco 상자 인식

`Camera` 인터페이스: `frame() -> ndarray`, `markers() -> [(id, xyz_cf, yaw_cf)]` (Container Frame, 화면상 큰 마커부터).
자세한 결과가 필요하면 `boxes() -> [BoxTop]` (tilt, 화면 픽셀 크기, 거리 출처 rgb/depth 등).

상자 윗면 ArUco 마커(`DICT_5X5_50`)를 검출해 마커 중심 = 상자 윗면 중심의 CF 좌표와 yaw 를 구한다.
원래 `~/camera` 에서 마커 크기 결정용으로 만든 코드를 여기로 옮겨 합쳤다.

## 파일

| 파일 | 내용 |
|---|---|
| `camera.py` | 장치 인터페이스. `Camera` (추상), `SimCamera` (MuJoCo 렌더링 + 검출), `RealCamera` (OpenCV USB, K 직접 입력), `D435Camera` (RealSense, K·depth 자동), `DualCamera` |
| `aruco_utils.py` | 공통 코드: 검출기 (서브픽셀 코너), 화면상 크기, pose 추정 (IPPE_SQUARE + 위쪽 법선으로 해 선택) |
| `box_pose.py` | 마커 → 상자 윗면 중심 → 기준 좌표 변환 (`locate_boxes`, depth 로 거리 보정). CLI: `selftest`, `calibrate`, `live` |
| `preview.py` | GUI 미리보기 표시: 검출 + 거리 + CF 좌표 (CF 보정 없으면 카메라 좌표). `camera_config.json` 을 읽는다 |
| `camera_config.json` | 역할(wrist/overview)별 K·왜곡·해상도·카메라→CF·마커 크기 |
| `devices.py` | 영상 장치 찾기. `/dev/videoN` 번호 대신 USB 제품명·시리얼·인터페이스 키로 고른다 (`python modules/camera/devices.py` 로 목록) |
| `realsense_io.py` | D435 캡처 (USB 2 면 fps 자동 하향) + 실제 intrinsics |
| `tools/calibrate_intrinsics.py` | 체커보드로 K·왜곡을 구해 `camera_config.json` 에 저장 (`--role wrist --device 4 --square-mm 25`) |
| `tools/live_view.py` | D435 화면 창 + 마커 표시 (ID, 크기, px, 거리, 각도, 좌표축). `s` 저장, `q` 종료 |
| `tools/real_sheet_test.py` | 실물 테스트 시트(ID 0~8, 70~20 mm) 인식률 측정 → `results/real_sheet.csv` |
| `sim/sim_marker_sweep.py` | 합성 렌더링: 카메라 높이·거리별 인식률 표 |
| `sim/sim_mujoco_marker_test.py` | MuJoCo 가벽 위 카메라 `rgb` 로 인식 확인 (모델: `~/Desktop/sangbu/sim_with_dc`) |
| `results/` | sim 결과 표 (`*.md`, `*.csv`). 실물 측정 CSV·저장 프레임도 여기에 쌓인다 |
| `docs/floor_plan.drawio` | 프레임 바닥 평면도 (원점이 프레임 안쪽 모서리라 CF 와 40 mm 차이) |

의존성: `opencv-contrib-python`, D435 쓰면 `pyrealsense2`, sim 은 `mujoco`.

## 좌표

`box_pose.Calibration` 의 `base0` 자리에 CF 를 넣어 쓴다: `T_base0_cam` = 카메라→CF, `up_in_base` = (0,0,1), `rail_pos` = 0.
(box_pose 단독 CLI 는 원래대로 Piper 베이스 + 레일 위치 기준으로도 쓸 수 있다.)

- 전체뷰 카메라: `transform.OVERVIEW_CAM_IN_CF` (기본값) 또는 `recalibrate_extrinsics_from_fiducials()`.
- 손목 카메라: `extrinsics_cam_to_cf=lambda: eef_pose_in_cf() @ transform.WRIST_CAM_IN_EEF` 처럼 callable 로.
- 마커 한 변: 기본 `transform.ARUCO_BOX_SIZE_M`, ID 별로 다르면 `marker_size_by_id={id: m}`.

```python
from camera import D435Camera
cam = D435Camera(role="overview", with_depth=True, marker_size_m=0.06)
for mid, xyz_cf, yaw in cam.markers():
    ...
```

## GUI 미리보기 (gui.py → Camera / 통합 화면)

마커마다 ID·px, 거리, 좌표를 표시한다. `ArUco 인식` 체크박스로 끈다.
- 카메라는 이름으로 고른다 (`D435 RGB`, `USB Camera` …). 선택은 `camera_config.json` 의 `roles.<role>.device` 에 저장.
- 영상이 끊기면 장치를 놓고 1초마다 다시 찾아 자동 재연결한다 (번호가 바뀌어도 같은 카메라).
- D435 와 웹캠을 같은 USB 2.0 허브에 꽂으면 대역폭이 모자라 허브 전체가 리셋될 수 있다. D435 는 PC 의 USB 3 포트에 직접 꽂는다.
- K 보정이 없으면 HFOV 로 추정 → 거리 앞에 `~`, 화면에 `K est`. GUI 와 같은 해상도로 `calibrate_intrinsics.py` 를 돌리면 사라진다.
- 카메라→CF 가 없거나 항등행렬이면 `cam x y z` (카메라 좌표) + `no CF calib`. `camera_config.json` 의 `T_cf_cam` 에 넣으면 `CF x y z yaw`.
- 손목 카메라 CF 는 팔 관절 피드백 + 레일 + hand-eye 가 필요해서 아직 카메라 좌표로 나온다.

## 실행 (저장소 루트에서, conda env `capstone2`)

```bash
python modules/camera/box_pose.py selftest          # 하드웨어 없이 변환 검증 (depth 경로 < 3 mm)
python modules/camera/tools/live_view.py            # D435 화면 + 마커
python modules/camera/tools/real_sheet_test.py --label D1.12 --save-frame
python modules/camera/sim/sim_mujoco_marker_test.py --layers 1 2 3 --hide-arm
```

## 지금까지 확인한 것 (`~/camera` 측정 기준)

- D435 실제 intrinsics: fx=1366.1, fy=1362.9, cx=968.3, cy=580.3, 왜곡 0.
- sim 투입 위치(수평 1.12 m)에서 마커 60 mm 이상이면 안정적. 50 mm 는 화질 나쁘면 80%.
  → `transform.ARUCO_BOX_SIZE_M` (현재 0.040) 은 최종 마커 크기가 정해지면 바꿀 것.
- 컬러만으로 구한 위치는 1 m 거리에서 10~20 mm 오차 (대부분 거리 방향). depth 를 쓰면 줄어든다.

## 아직 안 한 것

- 실물 시트 측정, `box_pose.py calibrate / live` 실물 실행.
- `OVERVIEW_CAM_IN_CF`, `WRIST_CAM_IN_EEF` 실측값.

쓰는 쪽: [`manager/robot.py`](../../manager/robot.py), [`modules/arm/skills.py`](../arm/skills.py). 설계: [`../../pipeline/details_by_modules/camera.md`](../../pipeline/details_by_modules/camera.md).
