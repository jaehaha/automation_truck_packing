"""Build one offline HTML file with embedded local PiPER meshes and FK config."""
from pathlib import Path
import argparse
from html import escape
import json
import struct
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEQUENCE_COLORS = ("#276cba", "#147c63", "#8b4fa3", "#ad570f", "#b92e56")
# Final packing envelope in modules/packing_algorithm/GUIDE_motion.md.
# The preview keeps the trailer's axis directions and moves the origin to the packing area.
PACKING_ORIGIN_CF_MM = (41, 40, 0)
PACKING_SIZE_MM = (1200, 480, 568)


def sequence_preview():
    """Replan the same five benchmark goals without connecting to devices."""
    sys.path.insert(0, str(ROOT / "modules/arm"))
    from plan_tcp_sequence import RAIL_ACCEL, RAIL_CAP, SequencePlanner
    from run_tcp_sequence import snapshot_state

    rail, joints = snapshot_state(HERE / "manibox_tcp_600_300_0.json")
    planner = SequencePlanner()
    samples, segments, legs = [], [], []
    elapsed = 0.0
    goals = (([600, 300, 0], "vertical"), ([700, 300, 110], "horizontal"),
             ([520, 250, 100], "horizontal"), ([500, 300, 60], "vertical"),
             ([600, 300, 0], "vertical"))
    for (target, direction), color in zip(goals, SEQUENCE_COLORS):
        plan = planner.plan(rail, joints, target, direction)
        end = elapsed + plan["duration_s"]
        first_point = max(0, len(samples) - 1)
        points = plan["points"][1:] if samples else plan["points"]
        samples.extend({**point, "t": point["t"] + elapsed} for point in points)
        segments.extend({**stage, "start_s": stage["start_s"] + elapsed, "end_s": stage["end_s"] + elapsed}
                        for stage in plan["segments"])
        legs.append({"color": color, "target_mm": target, "target_axis_cf": plan["target_axis_cf"],
                     "direction": "수직 아래" if direction == "vertical" else "수평 안쪽",
                     "start_s": elapsed, "end_s": end, "start_idx": first_point, "end_idx": len(samples) - 1,
                     "rail_start_mm": rail, "rail_end_mm": plan["final_rail_mm"],
                     "rail_peak_mm_s": max((s["rail_profile"]["speed_mm_s"] for s in plan["segments"]
                                            if "rail_profile" in s), default=0)})
        rail, joints = samples[-1]["rail_mm"], samples[-1]["q_deg"]
        elapsed = end
    return {"title": "흡착컵 5개 목표 이동 경로", "motion_type": "tcp_sequence_preview",
            "config_used": planner.model.c, "initial_rail_mm": samples[0]["rail_mm"],
            "initial_joint_deg": samples[0]["q_deg"], "duration_s": elapsed,
            "rail_cap_mm_s": RAIL_CAP, "rail_accel_mm_s2": RAIL_ACCEL,
            "points": samples, "segments": segments, "legs": legs}


def compact_mesh(path, grid=0.006):
    raw = path.read_bytes()
    count = struct.unpack_from("<I", raw, 80)[0]
    records = np.frombuffer(raw, dtype=np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")]), count=count, offset=84)
    vertices = records["v"].reshape(-1, 3).astype(float)
    cells, inverse = np.unique(np.rint(vertices / grid).astype(int), axis=0, return_inverse=True)
    points = np.zeros((len(cells), 3))
    np.add.at(points, inverse, vertices)
    points /= np.bincount(inverse)[:, None]
    faces = inverse.reshape(-1, 3)
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 0] != faces[:, 2]) & (faces[:, 1] != faces[:, 2])]
    _, indices = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    faces = faces[np.sort(indices)]
    return {"vertices": np.round(points * 1000, 3).tolist(), "faces": faces.tolist()}


def build(motion_path=None, output=None, *, sequence=False):
    config = json.loads((HERE / "manibox_fk_config.json").read_text())
    urdf = ET.parse(ROOT / "modules/packing_algorithm/rig/piper/urdf/piper_description.urdf").getroot()
    joints = []
    for joint in urdf.findall("joint[@type='revolute']"):
        o = joint.find("origin")
        joints.append({"xyz": [float(x) for x in o.get("xyz").split()],
                       "rpy": [float(x) for x in o.get("rpy").split()]})
    meshes = {name: compact_mesh(ROOT / "modules/arm/assets/piper" / f"{name}.stl")
              for name in ["base_link", *[f"link{i}" for i in range(1, 7)], "flange"]}
    package = {"config": config, "joints": joints, "meshes": meshes}
    if sequence:
        package["packing_space"] = {"origin_cf_mm": PACKING_ORIGIN_CF_MM, "size_mm": PACKING_SIZE_MM}
    if motion_path or sequence:
        package["motion"] = sequence_preview() if sequence else json.loads(Path(motion_path).read_text())
        if package["motion"].get("config_used") != config:
            raise ValueError("Motion plan config differs from the preview config; rebuild the plan first")
    data = json.dumps(package, ensure_ascii=False, separators=(",", ":"))
    js = (HERE / "manibox_fk_preview.js").read_text()
    template = (HERE / "manibox_fk_preview.template.html").read_text()
    if "motion" in package:
        motion = package["motion"]
        title = escape(motion["title"])
        template = template.replace("ManiBox · 실물 좌표 확인", f"ManiBox · {title}")
        template = template.replace("실물 기준으로 보는 PiPER와 흡착점", title)
        template = template.replace('<div class="legend">', '<div class="legend"><span><i style="background:#337fc2"></i>파란 점선 · TCP 계획 경로</span>', 1)
        controls = '''<section class="motion-panel" aria-label="경로 재생 제어">
<div class="motion-title"><div><b>현재 피드백에서 목표점까지</b><p>레일 0 → 120 mm · 중간 자세 · 바닥 위 20 mm 접근 · 마지막 수직 하강</p></div><span class="offline motion-badge">실물 미실행</span></div>
<div class="motion-actions"><button id="motion-play" class="primary">경로 재생</button><button id="motion-reset">처음으로</button><label>재생 배속 <select id="motion-speed"><option value="1">1배속</option><option value="4" selected>4배속</option><option value="10">10배속</option></select></label><b id="motion-clock"></b></div>
<input id="motion-time" type="range" aria-label="경로 재생 시간" min="0" step="0.05">
<div class="motion-stage" id="motion-stage"></div><div class="motion-actions"><button data-stage="0">중간 자세</button><button data-stage="1">목표 위 접근</button><button data-stage="2">바닥 접촉 미리보기</button></div>
<p class="motion-note">예정 속도 상한: 관절 2°/s · 레일 5 mm/s · TCP 5 mm/s · 마지막 하강 1 mm/s. 마지막 바닥 접촉은 가상 구간입니다. 구조물·공구 형상은 참고 모델이며 실제 충돌 검증을 완료한 경로는 아닙니다.</p></section>'''
        if sequence:
            dimensions = " · ".join(f"{axis} 0–{limit:,} mm" for axis, limit in zip("XYZ", PACKING_SIZE_MM))
            origin = ", ".join(str(v) for v in PACKING_ORIGIN_CF_MM)
            template = template.replace('<!-- LOADING_SPACE -->',
                f'<section class="packing-space" aria-label="적재 공간"><strong>적재 공간</strong>'
                f'<span>{dimensions}</span><small>적재 구역의 입구 쪽 오른쪽 바닥판 윗면이 원점입니다. '
                f'트레일러 좌표로는 ({origin}) mm입니다.</small></section>')
            template = template.replace('프레임 좌표 · mm', '적재 공간 좌표 · mm')
            template = template.replace('현재 베이스 위치 <small class="hint">mm</small>',
                                        '현재 베이스 위치 <small class="hint">트레일러 좌표 · mm</small>')
            template = template.replace('TCP 변환 행렬 보기', '트레일러 기준 TCP 변환 행렬 보기')
            template = template.replace('<div class="legend">',
                                        '<div class="legend"><span><i style="background:#21828e"></i>적재 공간 경계</span>', 1)
            controls = controls.replace("레일 0 → 120 mm · 중간 자세 · 바닥 위 20 mm 접근 · 마지막 수직 하강",
                                        "목표는 적재 공간 좌표로 표시합니다. 카드를 누르면 해당 도착 자세를 볼 수 있습니다.")
            stage_buttons = '<div class="motion-actions"><button data-stage="0">중간 자세</button><button data-stage="1">목표 위 접근</button><button data-stage="2">바닥 접촉 미리보기</button></div>'
            cards = []
            for index, leg in enumerate(motion["legs"]):
                coordinate = ", ".join(f"{v - offset:g}" for v, offset in zip(leg["target_mm"], PACKING_ORIGIN_CF_MM))
                duration = leg["end_s"] - leg["start_s"]
                rail = f'{leg["rail_start_mm"]:.1f} → {leg["rail_end_mm"]:.1f} mm'
                peak = (f'최고 {leg["rail_peak_mm_s"]:.1f} mm/s' if leg["rail_peak_mm_s"] else "레일 고정")
                cards.append(f'<button class="goal-card" data-leg="{index}" style="--goal-color:{leg["color"]}" aria-pressed="false">'
                             f'<strong>{index + 1}. ({coordinate}) mm</strong><span>{leg["direction"]} · {duration:.2f}초</span>'
                             f'<span>레일 {rail}</span><span>{peak}</span></button>')
            controls = controls.replace(stage_buttons, '<div class="goal-cards">' + "".join(cards) + '</div>')
            controls = controls.replace('예정 속도 상한: 관절 2°/s · 레일 5 mm/s · TCP 5 mm/s · 마지막 하강 1 mm/s.',
                                        f'전체 {motion["duration_s"]:.2f}초 · 레일 상한 {motion["rail_cap_mm_s"]:g} mm/s · 가속도 {motion["rail_accel_mm_s2"]:g} mm/s².')
            template = template.replace("파란 점선 · TCP 계획 경로", "색상별 선 · 목표까지의 TCP 경로")
            template = template.replace('</style>', '''
.packing-space{display:flex;align-items:baseline;flex-wrap:wrap;gap:6px 16px;margin-bottom:18px;padding:13px 17px;background:#eef7f8;border:1px solid #b9dce0;border-radius:10px;color:#19535c}.packing-space small{flex-basis:100%;color:#47636b}
.goal-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:9px;margin:14px 0}.goal-card{min-width:0;text-align:left;border-top:3px solid var(--goal-color);display:flex;flex-direction:column;gap:4px;padding:10px 11px}.goal-card strong{color:var(--goal-color);font-size:.92rem}.goal-card span{font-size:.8rem}.goal-card[aria-pressed=true]{background:#eef4fb;border-color:var(--goal-color);color:#203148;box-shadow:inset 0 0 0 1px var(--goal-color)}</style>''')
        elif motion.get("motion_type") == "fixed_rail_tcp":
            speeds = motion["speed_report"]
            controls = controls.replace("레일 0 → 120 mm · 중간 자세 · 바닥 위 20 mm 접근 · 마지막 수직 하강",
                                        "레일 0 mm 고정 · 컵 접촉점 직선 이동")
            controls = controls.replace('<div class="motion-actions"><button data-stage="0">중간 자세</button><button data-stage="1">목표 위 접근</button><button data-stage="2">바닥 접촉 미리보기</button></div>', '')
            controls = controls.replace('<option value="1">1배속</option>', '<option value="1" selected>1배속</option>')
            controls = controls.replace('<option value="4" selected>', '<option value="4">')
            controls = controls.replace('예정 속도 상한: 관절 2°/s · 레일 5 mm/s · TCP 5 mm/s · 마지막 하강 1 mm/s. 마지막 바닥 접촉은 가상 구간입니다.',
                f'계획 시간 {motion["duration_s"]:.2f}초 · 최대 컵 이동 속도 {speeds["tcp_mm_s"]:.1f} mm/s · 최대 관절 속도 {speeds["joint_deg_s"]:.1f}°/s. 컵의 방향은 이동 중 변합니다.')
        elif "retiming" in motion:
            speeds = motion["speed_report"]
            controls = controls.replace("레일 0 → 120 mm", f'레일 0 → {motion["final_rail_mm"]:g} mm')
            controls = controls.replace('<option value="1">1배속</option>', '<option value="1" selected>1배속</option>')
            controls = controls.replace('<option value="4" selected>', '<option value="4">')
            controls = controls.replace('예정 속도 상한: 관절 2°/s · 레일 5 mm/s · TCP 5 mm/s · 마지막 하강 1 mm/s.',
                f'{motion["duration_s"]:g}초 시간표의 최대 속도: 관절 {speeds["joint_deg_s"]:.1f}°/s · 레일 {speeds["rail_mm_s"]:.1f} mm/s · TCP {speeds["tcp_mm_s"]:.1f} mm/s · 마지막 하강 {speeds["last_descent_tcp_mm_s"]:.1f} mm/s. 실물은 피드백 추종·정착 시간에 따라 더 걸리거나 중단될 수 있습니다.')
        controls = controls.replace('현재 피드백에서 목표점까지', '저장된 시작 자세에서 목표점까지')
        template = template.replace('<div class="layout">', controls + '<div class="layout">', 1)
        style = '''.motion-panel{background:#fff;border:1px solid #ccdced;border-radius:12px;padding:20px 23px;margin-bottom:18px}.motion-title{display:flex;justify-content:space-between;gap:16px}.motion-title b{font-size:1.1rem}.motion-title p,.motion-note{font-size:.875rem;color:#5b6f88;line-height:1.7;margin:6px 0 13px}.motion-badge{color:#245e91;border-color:#b8cce0;height:fit-content}.motion-actions{display:flex;align-items:center;gap:10px;flex-wrap:wrap;font-size:.875rem}.motion-actions select{font:inherit;padding:6px;border:1px solid #cbd8e7;border-radius:6px;background:#fff}.motion-actions b{margin-left:auto;font-variant-numeric:tabular-nums}.motion-stage{color:#245e91;font-weight:600;font-size:.95rem;margin:6px 0 11px}.motion-note{margin:12px 0 0}.motion-panel input[type=range]{margin:18px 0 7px}button:disabled{opacity:.45;cursor:default}'''
        template = template.replace("</style>", style + "</style>")
    html = template.replace("/* EMBEDDED_DATA */", "const DATA = " + data + ";").replace("/* EMBEDDED_ENGINE */", js)
    license_text = (ROOT / "modules/arm/assets/piper/LICENSE").read_text()
    html += "\n<!-- Embedded AgileX PiPER mesh license:\n" + license_text + "\n-->\n"
    target = Path(output) if output else HERE / ("manibox_5_goal_preview.html" if sequence else "manibox_fk_preview.html")
    target.write_text(html)
    print(target)
    print("mesh faces:", {name: len(mesh["faces"]) for name, mesh in meshes.items()})
    # Node uses the exact same scene/FK functions to export the SVG for visual QA.
    Path("/tmp/manibox_motion_engine.cjs" if "motion" in package else "/tmp/manibox_fk_preview_engine.cjs").write_text("const DATA = " + data + ";\n" + js)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    motion_source = parser.add_mutually_exclusive_group()
    motion_source.add_argument("--motion", type=Path)
    motion_source.add_argument("--sequence", action="store_true", help="Preview the five benchmark targets")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    build(args.motion, args.output, sequence=args.sequence)
