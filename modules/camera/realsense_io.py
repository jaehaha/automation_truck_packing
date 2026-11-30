"""D435 캡처 헬퍼: RGB 1920x1080 (+ 선택적으로 컬러에 정렬된 depth) 와 실제 intrinsics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np


@dataclass
class Frame:
    color: np.ndarray  # BGR, (1080, 1920, 3)
    depth_m: np.ndarray | None  # 컬러에 정렬된 z-depth [m], 0 = 무효


class D435:
    def __init__(self, with_depth: bool = False, width: int = 1920, height: int = 1080, fps: int = 30):
        import pyrealsense2 as rs

        self._rs = rs
        self.pipeline = rs.pipeline()
        # USB 2 포트에 꽂히면 1080p 는 8fps 까지만 나온다. 요청한 fps 가 안 되면 낮춰서 다시 시도한다.
        profile = None
        for try_fps in dict.fromkeys((fps, 15, 8, 6)):
            cfg = rs.config()
            cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, try_fps)
            if with_depth:
                cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, try_fps)
            try:
                profile = self.pipeline.start(cfg)
            except RuntimeError:
                continue
            self.fps = try_fps
            if try_fps != fps:
                print(f"[D435] {width}x{height}@{fps} 을 열 수 없어 {try_fps}fps 로 연다 (USB 2 연결로 보인다).", flush=True)
            break
        if profile is None:
            raise RuntimeError(f"D435 를 {width}x{height} 로 열 수 없다. 연결과 USB 포트를 확인할 것.")
        self.align = rs.align(rs.stream.color) if with_depth else None
        self.depth_scale = (
            profile.get_device().first_depth_sensor().get_depth_scale() if with_depth else None
        )
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], dtype=np.float64)
        self.dist = np.array(intr.coeffs, dtype=np.float64)
        for _ in range(15):  # 자동 노출이 안정될 때까지 버린다
            self.pipeline.wait_for_frames()

    def frames(self, n: int | None = None) -> Iterator[Frame]:
        i = 0
        while n is None or i < n:
            fs = self.pipeline.wait_for_frames()
            if self.align is not None:
                fs = self.align.process(fs)
            color = fs.get_color_frame()
            if not color:
                continue
            depth_m = None
            if self.align is not None:
                depth = fs.get_depth_frame()
                if not depth:
                    continue
                depth_m = np.asanyarray(depth.get_data()).astype(np.float32) * self.depth_scale
            yield Frame(color=np.asanyarray(color.get_data()).copy(), depth_m=depth_m)
            i += 1

    def close(self) -> None:
        self.pipeline.stop()

    def __enter__(self) -> "D435":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
