"""rail_ik.npz → viewer.html (목표 X 를 바꾸며 칸별 상태·레일 위치 s·σ_min·pre-place 를 보는 뷰어).
    ~/miniconda3/envs/capstone2/bin/python modules/arm/ik/unfixed_rail/test/build_viewer.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = np.load(HERE / "rail_ik.npz")


def clean(a, nd=1):
    return np.where(np.isfinite(a), np.round(a, nd), None).tolist()


data = {
    "xs": D["x_targets"].tolist(), "ys": D["ys"].tolist(), "hs": D["hs"].tolist(), "yHalf": 240, "zoneH": 568,
    "status": D["status"].tolist(), "s": clean(D["s_mm"], 0), "sigma": clean(D["sigma_sel"], 4),
    "q": clean(np.degrees(D["q_sel"])), "preOk": D["pre_ok"].astype(int).tolist(), "preJump": clean(D["pre_jump"]),
    "base": D["base_union"].astype(int).tolist(), "width": D["ok_wall"].sum(-1).tolist(),
}
html = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>레일 비고정 IK 뷰어</title>
<style>
 body{font-family:system-ui,sans-serif;margin:0;background:#fafafa;color:#222;display:flex;flex-direction:column;align-items:center}
 .top{width:min(960px,96vw);padding:14px 0 6px} h1{font-size:18px;margin:0 0 8px}
 .row{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin:6px 0} .row label{font-size:14px}
 input[type=range]{flex:1;min-width:240px} .val{font-variant-numeric:tabular-nums;min-width:90px;font-weight:600}
 .info{width:min(960px,96vw);font-size:13px;line-height:1.5;padding:6px 0 20px}
 .legend span{margin-right:14px} .dot{display:inline-block;width:10px;height:10px;border-radius:5px;margin-right:4px;vertical-align:middle}
 #hover{min-height:2.6em;font-family:ui-monospace,monospace;font-size:12.5px;background:#eee;padding:4px 8px}
</style></head><body>
<div class="top">
 <h1>레일 비고정 IK — 목표 접촉면 X 를 바꾸며 보기 (5제약 IK + s 역산, roll 0°, 벽 검사 포함)</h1>
 <div class="row"><label>목표 접촉면 X (월드)</label><input id="xi" type="range" min="0" max="0" step="1"><span class="val" id="xv"></span></div>
 <div class="row"><label>보기 <select id="mode">
   <option value="status">상태 (됨 / 왜 안 됨)</option>
   <option value="s">레일 위치 s [mm] (고른 해)</option>
   <option value="sigma">σ_min (조작성, 고른 해)</option>
   <option value="pre">pre-place −40 mm 레일 고정 삽입 가능</option>
   <option value="cmp">fixed(cuRobo 합집합) 와 비교</option>
   <option value="width">해 곡선 폭 (벽 안 격자점 수 × 25 mm, X 무관)</option>
 </select></label></div>
</div>
<canvas id="c"></canvas>
<div class="info"><div id="stat"></div><div class="legend" id="legend"></div><div id="hover">점 위에 마우스를 올리면 s, σ_min, 관절각이 보입니다.</div>
<div>점선 = 벽에서 40 mm 안쪽. 가로축 = 베이스 y (왼쪽 = 월드 +y 쪽 벽), 세로축 = 바닥판 위 높이. 레일 s = X − 210 − 접촉x(q), 0 ~ 1000 만 유효.
IK 는 scipy least squares (자기 충돌 안 봄) + 벽 안쪽 검사. 경로·상자 충돌은 보지 않았다. 계산값이며 실물 미검증.</div></div>
<script>
const D = __DATA__;
const cv = document.getElementById('c'), ctx = cv.getContext('2d');
const xi = document.getElementById('xi'), xv = document.getElementById('xv'), mode = document.getElementById('mode');
const stat = document.getElementById('stat'), legend = document.getElementById('legend'), hover = document.getElementById('hover');
xi.max = D.xs.length - 1; xi.value = D.xs.length - 1;
const ST = ['ok', 'ok_edge', 'wall', 'rail', 'none'];
const STC = {0:'#08519c', 1:'#4292c6', 2:'#fdae6b', 3:'#d94801', 4:'#d9d9d9'};
const STN = {0:'됨 (격자점)', 1:'됨 (창 경계 재풀이)', 2:'창 안 해가 모두 벽 밖', 3:'해 곡선이 레일 창 밖', 4:'5제약 해 없음'};
const W = Math.min(960, window.innerWidth * 0.96), PAD = 50, scale = (W - 2 * PAD) / (2 * D.yHalf + 60);
const H = Math.round((D.zoneH + 60) * scale + 2 * PAD); cv.width = W; cv.height = H;
const X = y => PAD + (y + D.yHalf + 30) * scale, Y = h => H - PAD - (h + 30) * scale;
const inset = (y, h) => Math.abs(y) <= D.yHalf - 40 && h >= 40 && h <= D.zoneH - 40;
const heat = t => `hsl(${Math.round(240 - 240 * Math.min(1, Math.max(0, t)))},80%,45%)`;
let ix = 0, pts = [];
function cell(iy, ih) {
  const st = D.status[ix][iy][ih], ok = st <= 1, m = mode.value;
  if (m === 'status') return {ok, color: STC[st]};
  if (!ok && m !== 'width' && m !== 'cmp') return {ok: false, color: '#d9d9d9'};
  if (m === 's') return {ok, color: heat(D.s[ix][iy][ih] / 1000)};
  if (m === 'sigma') return {ok, color: heat(D.sigma[ix][iy][ih] / 0.12)};
  if (m === 'pre') return {ok, color: D.preOk[ix][iy][ih] ? '#08519c' : '#d94801'};
  if (m === 'width') { const w = D.width[iy][ih]; return {ok: w > 0, color: w ? heat(w / 24) : '#d9d9d9'}; }
  const b = D.base[ix][iy][ih]; return {ok: ok || b, color: ok && b ? '#08519c' : ok ? '#31a354' : b ? '#d94801' : '#d9d9d9'};
}
function draw() {
  ix = +xi.value; const x = D.xs[ix]; xv.textContent = x + ' mm';
  ctx.clearRect(0, 0, W, H); ctx.strokeStyle = '#000'; ctx.lineWidth = 1.5; ctx.setLineDash([]);
  ctx.strokeRect(X(-D.yHalf), Y(D.zoneH), 2 * D.yHalf * scale, D.zoneH * scale);
  ctx.setLineDash([5, 4]); ctx.lineWidth = 1; ctx.strokeRect(X(-D.yHalf + 40), Y(D.zoneH - 40), 2 * (D.yHalf - 40) * scale, (D.zoneH - 80) * scale); ctx.setLineDash([]);
  ctx.fillStyle = '#555'; ctx.font = '12px system-ui'; ctx.textAlign = 'center';
  for (let y = -200; y <= 200; y += 100) ctx.fillText(y, X(y), H - PAD + 18);
  ctx.textAlign = 'right'; for (let h = 0; h <= D.zoneH; h += 100) ctx.fillText(h, X(-D.yHalf) - 8, Y(h) + 4);
  ctx.textAlign = 'center'; ctx.fillText('base y [mm]  (왼쪽 = 월드 +y 쪽 벽)', W / 2, H - 10);
  ctx.save(); ctx.translate(14, H / 2); ctx.rotate(-Math.PI / 2); ctx.fillText('바닥판 위 높이 [mm]', 0, 0); ctx.restore();
  let n = 0, ok = 0, pre = 0, base = 0, cnt = [0, 0, 0, 0, 0]; pts = [];
  D.ys.forEach((y, iy) => D.hs.forEach((h, ih) => {
    const c = cell(iy, ih), st = D.status[ix][iy][ih];
    if (inset(y, h)) { n++; cnt[st]++; if (st <= 1) { ok++; pre += D.preOk[ix][iy][ih]; } base += D.base[ix][iy][ih]; }
    ctx.fillStyle = c.color; ctx.beginPath(); ctx.arc(X(y), Y(h), c.ok ? 4.5 : 2, 0, 2 * Math.PI); ctx.fill();
    pts.push({x: X(y), y: Y(h), iy, ih, yy: y, hh: h});
  }));
  stat.innerHTML = `<b>X ${x} mm</b> — 40 mm 안쪽 ${n} 칸 중 <b>${ok} 칸 (${(100 * ok / n).toFixed(1)}%)</b> 됨, 그중 pre-place −40 mm 삽입 가능 ${pre}`
    + ` &nbsp;|&nbsp; fixed(cuRobo roll 0, 레일 창 합집합) ${base} 칸 (${(100 * base / n).toFixed(1)}%) &nbsp;|&nbsp; 허용 접촉x offset ${x - 1210} ~ ${x - 210}`
    + `<br>상태별: ` + [0, 1, 2, 3, 4].map(k => `${STN[k]} ${cnt[k]}`).join(' · ');
  const m = mode.value;
  legend.innerHTML = m === 'status' ? [0, 1, 2, 3, 4].map(k => `<span><i class="dot" style="background:${STC[k]}"></i>${STN[k]}</span>`).join('')
    : m === 's' ? `<span><i class="dot" style="background:${heat(0)}"></i>s = 0</span><span><i class="dot" style="background:${heat(0.5)}"></i>500</span><span><i class="dot" style="background:${heat(1)}"></i>1000 mm</span>`
    : m === 'sigma' ? `<span><i class="dot" style="background:${heat(0)}"></i>σ_min 0</span><span><i class="dot" style="background:${heat(1)}"></i>≥ 0.12 (클수록 특이점에서 멂)</span>`
    : m === 'pre' ? `<span><i class="dot" style="background:#08519c"></i>−40 mm 도 같은 레일에서 됨</span><span><i class="dot" style="background:#d94801"></i>안 됨</span>`
    : m === 'width' ? `<span><i class="dot" style="background:${heat(0.05)}"></i>격자점 1</span><span><i class="dot" style="background:${heat(1)}"></i>≥ 24 (600 mm)</span><span><i class="dot" style="background:#d9d9d9"></i>0</span>`
    : `<span><i class="dot" style="background:#08519c"></i>둘 다 됨</span><span><i class="dot" style="background:#31a354"></i>unfixed 만</span><span><i class="dot" style="background:#d94801"></i>fixed(cuRobo) 만</span><span><i class="dot" style="background:#d9d9d9"></i>둘 다 안 됨</span>`;
}
cv.addEventListener('mousemove', e => {
  const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  let best = null, bd = 100;
  for (const p of pts) { const d = Math.hypot(p.x - mx, p.y - my); if (d < bd) { bd = d; best = p; } }
  if (!best) return;
  const {iy, ih} = best, st = D.status[ix][iy][ih], q = D.q[ix][iy][ih];
  hover.textContent = `y ${best.yy >= 0 ? '+' : ''}${best.yy}, 높이 ${best.hh} mm — ${STN[st]}; 해 곡선 폭 ${D.width[iy][ih]} 격자점`
    + (st <= 1 ? `; s = ${D.s[ix][iy][ih]} mm, σ_min ${D.sigma[ix][iy][ih]}, q [J1..J6] = [${q.join(', ')}] deg, pre-place ${D.preOk[ix][iy][ih] ? '됨 (점프 ' + D.preJump[ix][iy][ih] + '°)' : '안 됨'}` : '');
});
xi.addEventListener('input', draw); mode.addEventListener('change', draw);
window.addEventListener('keydown', e => { if (e.key === 'ArrowLeft') { xi.value = +xi.value - 1; draw(); } if (e.key === 'ArrowRight') { xi.value = +xi.value + 1; draw(); } });
draw();
</script></body></html>
"""
(HERE / "viewer.html").write_text(html.replace("__DATA__", json.dumps(data, separators=(",", ":"))), encoding="utf-8")
print("→", HERE / "viewer.html")
