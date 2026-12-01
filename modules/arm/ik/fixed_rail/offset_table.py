"""기존 sweep(face_reach_x+.npz, roll 0, 벽 40 mm 안쪽)에 레일 창 0~1000 을 적용해 목표 접촉면 X 별로
문서 방식(= 모든 offset 합집합) vs 최고 offset 하나/둘 vs 고정 레일 삽입(o 와 o−50 둘 다 가능) 커버리지를 표로 낸다.
    ~/miniconda3/envs/capstone2/bin/python modules/arm/ik/fixed_rail/offset_table.py
"""
import itertools
from pathlib import Path
import numpy as np

d = np.load(Path(__file__).with_name("face_reach_x+.npz"))
off, ys, hs = d["offsets"], d["ys"], d["hs"]
ok = d["env"][:, :, :, 0] > 0                                   # roll 0 만
reg = (np.abs(ys) <= 200)[:, None] & ((hs >= 40) & (hs <= 528))[None, :]
n = reg.sum()
print(f"칸 {n}, offset {off[0]}..{off[-1]} ({len(off)}개)")
print("X[mm]  허용 offset | 합집합(문서) | 최고 1 | 최고 2 | 삽입(o,o-50) | 칸별 가능 offset 수 min/median")
for X in (560, 660, 785, 910, 1040, 1241):
    allow = (off >= X - 1210) & (off <= X - 210)                 # 레일 = X − 210 − offset ∈ [0, 1000]
    oa, A = off[allow], ok[allow][:, reg]
    b1 = A.mean(1).argmax()
    b2 = max(((A[i] | A[j]).mean(), oa[i], oa[j]) for i, j in itertools.combinations(range(len(oa)), 2))
    ins = np.zeros(n, bool)
    for i, o in enumerate(oa):
        j = np.where(oa == o - 50)[0]
        if len(j):
            ins |= A[i] & A[j[0]]
    cnt = A.sum(0)
    print(f"{X:5d}  {oa[0]:+d}..{oa[-1]:+d} | {100*A.any(0).mean():5.1f}% | {100*A.mean(1).max():5.1f}% @{oa[b1]:+d}"
          f" | {100*b2[0]:5.1f}% @{b2[1]:+d},{b2[2]:+d} | {100*ins.mean():5.1f}% | {cnt.min()} / {np.median(cnt):.0f}")
