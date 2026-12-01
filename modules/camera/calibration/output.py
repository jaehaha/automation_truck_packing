"""보정 결과 확인: overview 카메라에 보이는 마커 옆에 컨테이너 좌표(CF)를 실시간으로 표시한다.

  python modules/camera/calibration/output.py                 # 창에서 q 또는 Esc 로 종료
  python modules/camera/calibration/output.py --rail-mm 250   # PiPER 베이스 좌표도 터미널에 출력
  python modules/camera/calibration/output.py --calib         # 보정용 마커(크기가 다름)를 볼 때

화면 글자: 첫 줄 = 카메라에서 마커까지의 거리, 둘째 줄 = `CF x y z [m] yaw`. 마커 중심 = 상자 윗면 중심.
보정(calibrate.py)을 하기 전에는 `cam x y z` (카메라 좌표)와 `no CF calib` 가 표시된다.
그리기와 좌표 계산은 GUI 미리보기와 같은 코드 (using/preview.py) 를 쓴다.
"""
from __future__ import annotations

import argparse
import time

import cv2

from calibrate import Coordinates, open_overview      # sys.path 에 using/ 도 넣어 준다
from preview import PreviewAnnotator                   # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rail-mm", type=float, help="지금 레일 위치 [mm]. 주면 PiPER 베이스 좌표도 1초마다 출력")
    ap.add_argument("--calib", action="store_true",
                    help="보이는 마커를 보정용 크기(calibration_marker_size_m)로 계산. 기본은 상자 마커 크기")
    args = ap.parse_args()
    co = Coordinates.load()
    annotator = PreviewAnnotator("overview")
    if args.calib and co.calib_marker_size_m:
        annotator.marker_size, annotator.marker_size_by_id = float(co.calib_marker_size_m), {}
    print(f"마커 한 변 = {annotator.marker_size * 1000:g} mm 로 계산", flush=True)
    cap, dev = open_overview()
    print(f"{dev.label} ({dev.node}) — 창에서 q 또는 Esc 로 종료", flush=True)
    last_print, misses = 0.0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                misses += 1
                if misses > 30:
                    raise SystemExit("카메라에서 프레임을 읽을 수 없다.")
                continue
            misses = 0
            results = annotator.annotate(frame)
            for note in annotator.notes:
                print(note, flush=True)
            annotator.notes.clear()
            if time.time() - last_print > 1.0 and results:
                last_print = time.time()
                for r in sorted(results, key=lambda r: r["id"]):
                    x, y, z = (v * 1000 for v in r["xyz"])
                    line = f"ID {r['id']:2d}  {r['frame']} ({x:+8.1f}, {y:+8.1f}, {z:+8.1f}) mm"
                    if r["frame"] == "CF" and args.rail_mm is not None:
                        px, py, pz = co.cf_to_piper(r["xyz"], args.rail_mm) * 1000
                        line += f"   PiPER ({px:+8.1f}, {py:+8.1f}, {pz:+8.1f}) mm"
                    print(line, flush=True)
                print(flush=True)
            cv2.imshow("output", cv2.resize(frame, None, fx=0.5, fy=0.5) if frame.shape[1] > 1280 else frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
