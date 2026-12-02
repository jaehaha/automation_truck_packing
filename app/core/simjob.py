"""MuJoCo 화면을 그리는 subprocess 스크립트 생성 (arm 함수 호출 · 미러링 · 키보드 · XYZ)."""
from __future__ import annotations

from pathlib import Path

BACKGROUND_JOBS = ("mirror", "preview")      # 로그를 남기지 않고, 함수 호출이 오면 먼저 멈추는 배경 작업
RAIL_RESET_MARKER = "[reset] 팔 이동 시작 · 레일 MOVE 0"
PLAY_PREFIX = "[PLAY] "   # manager/test_play.py PLAY_PREFIX 와 같게 유지
PLAY_JOBS = ("test_play", "pack_cycle", "unload_cycle", "goto_xyz", "demo")
REAL_SKILLS = ("reset", "mv_pos", "approach_to_buffer", "packing", "power_off", "align")
SIM_W, SIM_H = 480, 300


def build_sim_script(kind: str, robot_init: str, call: str, mirror: bool, frame_path: Path,
                     can_interface: str) -> str:
    """mirror=True 면 CAN 관절 피드백을 계속 읽어 시뮬 팔 관절을 실물 각도로 맞춘다."""
    mirror_init = (f"from arm import JointMirror\nmirror = JointMirror({can_interface!r})\n"
                   if mirror else "mirror = None\n")
    quiet = kind in BACKGROUND_JOBS
    on_stop = ("        raise\n" if quiet else
               "        print('[중지됨] 사용자 중지 — 현재 자세 유지')\n"
               "        raise\n")
    on_ok = "" if quiet else "        print('OK')\n"
    return (
        "import signal, sys, time\n"
        "from pathlib import Path\n"
        "def cancel_motion(signum, frame):\n"
        "    raise SystemExit(130)\n"
        "signal.signal(signal.SIGTERM, cancel_motion)\n"
        "sys.path.insert(0, 'modules/arm')\n"
        "sys.path.insert(0, 'manager')\n"
        "sys.path.insert(0, '.')\n"
        "import mujoco\n"
        "import numpy as np\n"
        "from stacking import Stacker, READY, set_view\n"
        "from robot import Robot\n"
        "import skills\n"
        + mirror_init +
        "s = Stacker([1])\n"
        "s.q = READY.copy(); s.d.qpos[:] = s.q\n"
        "mujoco.mj_forward(s.m, s.d)\n"
        f"frame = Path({str(frame_path)!r})\n"
        "pending = frame.with_suffix('.tmp')\n"
        "cam = mujoco.MjvCamera()\n"
        "set_view(cam)\n"
        "last_frame = 0.0\n"
        "mirror_live = None\n"
        f"with mujoco.Renderer(s.m, height={SIM_H}, width={SIM_W}) as renderer:\n"
        "    def on_step(force=False):\n"
        "        global last_frame, mirror_live\n"
        "        now = time.monotonic()\n"
        "        if not force and now - last_frame < 1 / 20:\n"
        "            mujoco.mj_forward(s.m, s.d)\n"
        "            return\n"
        "        last_frame = now\n"
        "        if mirror is not None:\n"
        "            q = mirror.latest()\n"
        "            if q is not None:\n"
        "                s.d.qpos[1:7] = np.radians(q)\n"
        "            if (q is not None) != mirror_live:\n"
        "                mirror_live = q is not None\n"
        "                print('[실물 미러] 관절 피드백 수신 · 시뮬에 실물 각도 반영' if mirror_live\n"
        "                      else '[실물 미러] 관절 피드백 없음 · 시뮬 화면 멈춤', flush=True)\n"
        "        mujoco.mj_forward(s.m, s.d)\n"
        "        renderer.update_scene(s.d, camera=cam)\n"
        "        pixels = renderer.render()\n"
        f"        pending.write_bytes(b'P6\\n{SIM_W} {SIM_H}\\n255\\n' + pixels.tobytes())\n"
        "        pending.replace(frame)\n"
        "    on_step(force=True)\n"
        f"    {robot_init}\n"
        "    try:\n"
        f"        {call}\n"
        + on_ok +
        "    except SystemExit:\n"
        + on_stop +
        "    except Exception as e:\n"
        "        print('[예외]', type(e).__name__, e)\n"
        "    finally:\n"
        "        on_step(force=True)\n"
    )


SHOW_JOINTS_RAIL = (
    "    def show_joints(q_deg):\n"
    "        s.d.qpos[1:7] = np.radians(q_deg)\n"
    "        on_step()\n"
    "    def show_rail(mm):\n"
    "        s.d.qpos[0] = mm / 1000.0\n"
    "        on_step(force=True)"
)
