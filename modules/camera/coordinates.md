# coordinates: overview 카메라 → 컨테이너 좌표(CF) → PiPER 좌표

overview 카메라(D435)가 본 ArUco 마커의 위치를 컨테이너 좌표계(CF)로 바꾸고,
레일 위치를 넣어 PiPER 베이스 기준 좌표로 계산한다. 프로그램: [`coordinates.py`](coordinates.py).

명령은 저장소 루트에서 conda env `capstone2` 로 실행한다. 명령줄의 길이 단위는 **mm**, 코드 안에서는 m.
GUI 미리보기가 켜져 있으면 카메라를 못 여니 먼저 Stop 한다.

## 좌표계

| 이름 | 정의 |
|---|---|
| CF | `modules/transform/transform.py` 의 컨테이너 좌표계. 원점 = 바깥 프레임의 문 쪽·가까운 벽·바닥 모서리. x = 문→정면 벽, y = 가까운 벽→먼 벽, z = 위 |
| PiPER | 지금 레일 위치에서의 PiPER 베이스 좌표계 (SDK EndPose 기준). 레일과 함께 움직인다 |

```text
p_cf    = T_cf_cam · p_cam                                         ← 1번 calibrate 가 구한다
p_piper = R_cf_baseᵀ · (p_cf − base_at_rail0 − rail_axis · rail)   ← camera_config.json 의 "piper"
```

## 1. 카메라 보정 (카메라를 옮기거나 건드렸을 때마다 한 번)

1. ArUco 마커(`DICT_5X5_50`) 2~4개를 작업 영역 양 끝에 흩어서 **평평하게, 윗면이 위를 보게** 놓는다.
2. 각 마커 **중심**의 CF 좌표를 자로 잰다. z 는 마커 면의 높이 (바닥판 위면 40).
3. 마커 방향: 위에서 내려다볼 때 마커의 오른쪽이 CF +x, 위쪽이 CF +y 를 향하게 둔다.
   돌려 놓았으면 반시계 방향 각도를 5번째 값으로 준다.
4. 실행:

```bash
python modules/camera/coordinates.py calibrate \
    --marker 0 300 280 40 \
    --marker 1 900 120 40 \
    --marker 2 900 440 40 90        # ID X Y Z [YAW_DEG]  (ID 는 종이에 적힌 번호)
```

결과는 `camera_config.json` 의 `roles.overview.T_cf_cam` 에 저장된다. 출력에서 확인할 것:

- **재투영 RMS**: 1 px 안팎이면 정상. 2 px 를 넘으면 입력한 위치·방향·마커 크기를 다시 확인.
- **마커별 차이(mm)**: 각 마커를 따로 계산한 위치와 입력값의 차이. 한 마커만 크면 그 마커의 입력이 틀린 것.
- **카메라 위치**: 실제 설치 위치와 비슷한지.

`--dry-run` 은 저장 없이 결과만 본다. 마커 1개로도 되지만 멀어질수록 오차가 커진다.

마커는 `aruco_5x5_70mm_5x5_50.pdf` (딕셔너리 `DICT_5X5_50`, ID 0~24, 검은 테두리 한 변 **70 mm**) 를 쓴다.
크기는 `camera_config.json` 의 `marker_size_m` = 0.07 (`transform.ARUCO_BOX_SIZE_M` 도 같은 값), ID 별로 다르면 `marker_size_by_id`.
**100% 로 인쇄하고 페이지 아래 눈금자로 확인한다. 실제 크기가 다르면 모든 좌표가 그 비율만큼 틀린다.**
자를 때 검은 테두리 바깥에 흰 여백을 남긴다 (여백이 없으면 어두운 상자 위에서 인식되지 않는다).

## 2. 마커 위치 읽기

```bash
python modules/camera/coordinates.py locate --rail-mm 250          # 한 번
python modules/camera/coordinates.py locate --rail-mm 250 --watch  # 계속 (Ctrl+C)
```

```text
ID  5  CF (  +550.0,   +220.0,   +140.0) mm  yaw  +40.0°   PiPER (   +90.0,    +60.0,   +532.0) mm  yaw  -40.0°
```

- `--rail-mm` 은 지금 레일 위치 (아두이노 `POSITION`). 레일이 움직이면 PiPER 좌표만 달라진다.
- 좌표는 마커 중심 = 상자 윗면 중심. yaw 는 마커 x 축의 방향.
- 보정 후에는 GUI 미리보기의 overview 화면에도 `CF x y z yaw` 가 표시된다.

점 하나만 바꿀 때 (카메라 없이):

```bash
python modules/camera/coordinates.py convert --cf 600 300 140 --rail-mm 250
python modules/camera/coordinates.py convert --piper 140 -20 532 --rail-mm 250
```

## 3. 코드에서 쓰기

```python
import sys; sys.path.insert(0, "modules/camera")
from coordinates import Coordinates

co = Coordinates.load()
for m in co.locate(frame_bgr, rail_mm=250.0):     # overview 프레임 (1920x1080)
    m.marker_id, m.xyz_cf, m.yaw_cf               # CF [m], [rad]
    m.xyz_piper, m.yaw_piper                      # PiPER 베이스 [m], [rad]
co.cf_to_piper([0.6, 0.3, 0.14], rail_mm=250.0)
co.piper_to_cf([0.14, -0.02, 0.532], rail_mm=250.0)
```

`camera.py` 의 `RealCamera` 도 extrinsic 을 따로 주지 않으면 이 보정값을 쓴다.

## 4. 설정값 (`camera_config.json`)

| 키 | 뜻 | 지금 값의 출처 |
|---|---|---|
| `roles.overview.K`, `image_size`, `capture_size` | 내부 파라미터와 캡처 해상도 (1920×1080) | D435 공장 보정값을 장치에서 읽음 |
| `roles.overview.T_cf_cam` | 카메라→CF | 1번 `calibrate` |
| `piper.base_at_rail0_cf_m` | 레일 0 mm 일 때 PiPER 베이스 원점의 CF 좌표 | **모델 값 (0.210, 0.280, 0.672) — 실측 필요** |
| `piper.rail_axis_cf` | 레일 mm 가 늘 때 베이스가 가는 방향 | 모델 값 (+x) |
| `piper.base_rpy_deg` | CF 에서 본 베이스 자세 | 모델 값 (180, 0, 0) = 천장에 거꾸로 장착 |

PiPER 쪽 값은 MuJoCo 모델에서 가져온 것이라 실물과 다를 수 있다. 확인 방법:
마커 하나를 놓고 `locate` 가 출력한 PiPER 좌표와, 흡착컵 끝을 그 마커 중심에 댔을 때 SDK 가 알려 주는 EndPose 위치를 비교한다.
일정하게 어긋나면 `base_at_rail0_cf_m` 을 그만큼 고친다.

## 5. 정확도와 검증

- `python modules/camera/coordinates.py selftest` — 하드웨어 없이 계산 검증.
- MuJoCo 장면 (가벽 위 카메라, 60 mm 마커 3개로 보정): 카메라 위치 오차 0.6 mm, 0.4~1 m 거리의 마커 위치 오차 1~7 mm.
- 오차는 대부분 카메라 시선 방향(거리)이다. 마커가 작게 보일수록 커진다.
- 실물 카메라로는 아직 검증하지 않았다.
