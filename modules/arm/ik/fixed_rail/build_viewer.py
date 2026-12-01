"""face_reach_x+.npz, face_reach_roll0.npz → modules/arm/ik/fixed_rail/face_viewer.html (슬라이더로 offset 을 바꾸며 보는 뷰어).

    ~/miniconda3/envs/capstone2/bin/python modules/arm/ik/fixed_rail/build_viewer.py
"""
import json

import numpy as np

import common as C

A = np.load(C.HERE / "face_reach_x+.npz")
R = np.load(C.HERE / "face_reach_roll0.npz")
offs = [int(o) for o in R["offsets"]]
ia = [list(map(int, A["offsets"])).index(o) for o in offs]
rolls = (A["env"][ia] > 0).astype(int)                  # [no, ny, nh, 4]
q = np.where(np.isfinite(R["q"]), np.round(R["q"], 1), None)   # [no, ny, nh, 6]
data = {
    "offsets": offs, "ys": [int(y) for y in C.YS], "hs": [int(h) for h in C.HS],
    "rolls": [int(r) for r in C.ROLLS], "yHalf": C.Y_HALF, "zoneH": C.ZONE_H, "baseX0": C.BASE_X0,
    "rail": list(C.RAIL_MM), "zoneX": list(C.ZONE_X),
    "roll_ok": rolls.tolist(),          # [offset][iy][ih][iroll] 0/1 (벽 검사 포함)
    "q0": q.tolist(),                   # roll 0 대표 해 [J1..J6] deg, 없으면 null
}
html = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>면 도달 뷰어 — 레일 offset</title>
<style>
 body{font-family:system-ui,sans-serif;margin:0;background:#fafafa;color:#222;display:flex;flex-direction:column;align-items:center}
 .top{width:min(960px,96vw);padding:14px 0 6px}
 h1{font-size:18px;margin:0 0 8px}
 .row{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin:6px 0}
 .row label{font-size:14px}
 input[type=range]{flex:1;min-width:240px}
 .val{font-variant-numeric:tabular-nums;min-width:90px;font-weight:600}
 canvas{background:#fff;border:1px solid #ddd;border-radius:6px;touch-action:none}
 .info{font-size:13px;color:#444;width:min(960px,96vw);margin:8px 0 20px;line-height:1.5}
 .legend span{display:inline-block;margin-right:14px}
 .dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px;vertical-align:middle}
 select{font-size:14px}
</style></head><body>
<div class="top">
 <h1>y-z 면 도달 — 레일 offset 을 끌어서 보기 (공구 +x, 벽 검사 포함)</h1>
 <div class="row"><label>offset (접촉면 x − 베이스 x)</label>
  <input id="off" type="range" min="0" max="0" step="1"><span class="val" id="offv"></span></div>
 <div class="row">
  <label>보기 <select id="mode">
   <option value="any">roll 넷 중 하나라도 됨 (색 = 되는 roll 수)</option>
   <option value="roll0">roll 0° 고정, 손목 한도 적용</option>
  </select></label>
  <label id="fliprow">손목 한도 |J4|,|J6| ≤ <input id="flip" type="range" min="10" max="170" step="5" value="90" style="width:160px"><span class="val" id="flipv"></span></label>
 </div>
</div>
<canvas id="c"></canvas>
<div class="info">
 <div id="stat"></div>
 <div class="legend" id="legend"></div>
 <div id="hover">점 위에 마우스를 올리면 roll 0° 대표 해의 관절각이 보입니다.</div>
 <div>점선 = 벽에서 40 mm 안쪽 (든 상자 중심이 올 수 있는 범위). 가로축 = 베이스 y (왼쪽 = 월드 +y 쪽 벽), 세로축 = 바닥판 위 높이.
 IK 는 cuRobo (자기 충돌만) + 벽 안쪽 검사 (팔꿈치·손목·플랜지 반지름 40 mm 구). 경로·상자 충돌은 보지 않았다. 계산값이며 실물 미검증.</div>
</div>
<script>
const D = __DATA__;
const cv = document.getElementById('c'), ctx = cv.getContext('2d');
const off = document.getElementById('off'), offv = document.getElementById('offv');
const mode = document.getElementById('mode'), flip = document.getElementById('flip'), flipv = document.getElementById('flipv');
const stat = document.getElementById('stat'), legend = document.getElementById('legend'), hover = document.getElementById('hover');
off.max = D.offsets.length - 1; off.value = D.offsets.indexOf(525) >= 0 ? D.offsets.indexOf(525) : 0;
const COL = {1:'#9ecae1', 2:'#4292c6', 3:'#08519c', 4:'#e6550d'};
const W = Math.min(960, window.innerWidth * 0.96), PAD = 50;
const scale = (W - 2 * PAD) / (2 * D.yHalf + 60);
const H = Math.round((D.zoneH + 60) * scale + 2 * PAD);
cv.width = W; cv.height = H;
const X = y => PAD + (y + D.yHalf + 30) * scale, Y = h => H - PAD - (h + 30) * scale;
const inset = (y, h) => Math.abs(y) <= D.yHalf - 40 && h >= 40 && h <= D.zoneH - 40;
let io = +off.value, pts = [];
function cell(iy, ih) {
  const r = D.roll_ok[io][iy][ih];
  if (mode.value === 'any') { const n = r.reduce((a, b) => a + b, 0); return {ok: n > 0, color: COL[n] || '#d9d9d9', n}; }
  const q = D.q0[io][iy][ih], lim = +flip.value;
  if (!r[0]) return {ok: false, color: '#d9d9d9'};
  if (q && Math.abs(q[3]) <= lim && Math.abs(q[5]) <= lim) return {ok: true, color: '#08519c'};
  return {ok: false, color: '#fdae6b', flipped: true};
}
function draw() {
  io = +off.value; const o = D.offsets[io];
  offv.textContent = (o >= 0 ? '+' : '') + o + ' mm';
  flipv.textContent = flip.value + '°';
  document.getElementById('fliprow').style.visibility = mode.value === 'roll0' ? 'visible' : 'hidden';
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = '#000'; ctx.lineWidth = 1.5; ctx.setLineDash([]);
  ctx.strokeRect(X(-D.yHalf), Y(D.zoneH), 2 * D.yHalf * scale, D.zoneH * scale);
  ctx.setLineDash([5, 4]); ctx.lineWidth = 1;
  ctx.strokeRect(X(-D.yHalf + 40), Y(D.zoneH - 40), 2 * (D.yHalf - 40) * scale, (D.zoneH - 80) * scale);
  ctx.setLineDash([]);
  ctx.fillStyle = '#555'; ctx.font = '12px system-ui'; ctx.textAlign = 'center';
  for (let y = -200; y <= 200; y += 100) ctx.fillText(y, X(y), H - PAD + 18);
  ctx.textAlign = 'right';
  for (let h = 0; h <= D.zoneH; h += 100) ctx.fillText(h, X(-D.yHalf) - 8, Y(h) + 4);
  ctx.textAlign = 'center'; ctx.fillText('base y [mm]  (왼쪽 = 월드 +y 쪽 벽)', W / 2, H - 10);
  ctx.save(); ctx.translate(14, H / 2); ctx.rotate(-Math.PI / 2); ctx.fillText('바닥판 위 높이 [mm]', 0, 0); ctx.restore();
  let n = 0, ok = 0, flipped = 0; pts = [];
  D.ys.forEach((y, iy) => D.hs.forEach((h, ih) => {
    const c = cell(iy, ih);
    if (inset(y, h)) { n++; if (c.ok) ok++; if (c.flipped) flipped++; }
    ctx.fillStyle = c.color; ctx.beginPath();
    ctx.arc(X(y), Y(h), c.ok || c.flipped ? 4.5 : 2, 0, 2 * Math.PI); ctx.fill();
    pts.push({x: X(y), y: Y(h), iy, ih, yy: y, hh: h});
  }));
  const x0 = Math.max(D.baseX0 + D.rail[0] + o, D.zoneX[0]), x1 = Math.min(D.baseX0 + D.rail[1] + o, D.zoneX[1]);
  stat.innerHTML = `<b>offset ${o >= 0 ? '+' : ''}${o} mm</b> — 40 mm 안쪽 ${n} 칸 중 <b>${ok} 칸 (${(100 * ok / n).toFixed(1)}%)</b>`
    + (mode.value === 'roll0' ? `, 손목 한도 때문에 빠진 칸 ${flipped}` : '')
    + ` &nbsp;|&nbsp; 이 offset 에서 접촉면이 닿는 월드 X ${x0} ~ ${x1} (레일 ${D.rail[0]} ~ ${D.rail[1]})`;
  legend.innerHTML = mode.value === 'any'
    ? `<span><i class="dot" style="background:#d9d9d9"></i>안 됨</span>` + [1, 2, 3, 4].map(k => `<span><i class="dot" style="background:${COL[k]}"></i>roll ${k}/4 됨</span>`).join('')
    : `<span><i class="dot" style="background:#d9d9d9"></i>안 됨</span><span><i class="dot" style="background:#fdae6b"></i>손목 한도 넘는 해만 있음</span><span><i class="dot" style="background:#08519c"></i>됨 (roll 0°, 한도 안)</span>`;
}
cv.addEventListener('mousemove', e => {
  const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  let best = null, bd = 100;
  for (const p of pts) { const d = Math.hypot(p.x - mx, p.y - my); if (d < bd) { bd = d; best = p; } }
  if (!best) return;
  const q = D.q0[io][best.iy][best.ih], r4 = D.roll_ok[io][best.iy][best.ih];
  hover.textContent = `y ${best.yy >= 0 ? '+' : ''}${best.yy}, 높이 ${best.hh} mm — roll 0/90/180/270: ${r4.map(v => v ? 'O' : 'x').join(' ')}`
    + (q ? ` — roll 0° 대표 해 [J1..J6] = [${q.join(', ')}] deg` : ' — roll 0° 해 없음');
});
let dragging = false;
cv.addEventListener('pointerdown', e => { dragging = true; dragTo(e); });
cv.addEventListener('pointermove', e => { if (dragging) dragTo(e); });
window.addEventListener('pointerup', () => dragging = false);
function dragTo(e) {   // 캔버스 위에서 좌우로 끌어도 offset 이 바뀐다
  const r = cv.getBoundingClientRect();
  off.value = Math.round((e.clientX - r.left) / r.width * (D.offsets.length - 1)); draw();
}
off.addEventListener('input', draw); mode.addEventListener('change', draw); flip.addEventListener('input', draw);
window.addEventListener('keydown', e => { if (e.key === 'ArrowLeft') { off.value = +off.value - 1; draw(); } if (e.key === 'ArrowRight') { off.value = +off.value + 1; draw(); } });
draw();
</script></body></html>
"""
out = C.HERE / "face_viewer.html"
out.write_text(html.replace("__DATA__", json.dumps(data, separators=(",", ":"))), encoding="utf-8")
print(f"저장: {out} ({out.stat().st_size // 1024} KB)")
