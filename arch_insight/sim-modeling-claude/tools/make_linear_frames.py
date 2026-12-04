"""linear attention을 roofline 식에 넣는 과정 — sparse와 같은 틀(위 HBM · 아래 SM · 화살표 = 읽고 쓰는 양).
그림에는 데이터 · op · 이동량만 넣고, 식과 설명은 본문(guide-roofline.md)에 씀.

  <venv python> tools/make_linear_frames.py [l1 l1b ...]   → figures/l*.svg · *.png

l1-state      state S를 읽고 S를 씀
l1b-state     Full KV(1줄 쓰기) vs linear state(전부 다시 씀)
l2-shape      일반 연산기 · head마다 큰 덩어리
l2b-shape     원소마다 곱 · 더하기 · 64 KB를 이어 읽음
l5-prefill    prefill — chunk(C토큰)씩 op 3개, op 사이 결과는 HBM을 거침
l5b-prefill   chunk 경계 state 왕복 + op마다 시간
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import make_sparse_frames as sf   # noqa: E402

rf, st, mr = sf.rf, sf.st, sf.mr
INK, MU = sf.INK, sf.MU
READ_C, PINK, TEAL, DONE_C, MISS_C = sf.READ_C, sf.PINK, sf.TEAL, sf.DONE_C, sf.MISS_C
WRITE_C, CMP_C = rf.WRITE_C, rf.CMP_C
arrow, kb, tag = sf.arrow, sf.kb, sf.tag
frame, data_card, op_card, CropFig = sf.frame, sf.data_card, sf.op_card, sf.CropFig
HL_S, HL, LIGHT = sf.HL_S, sf.HL, sf.LIGHT
BW, PV, P16 = rf.BW, rf.PV, rf.P16
GREEN, GREEN_L = mr.GREEN, "#d4f0e3"


# ------------------------------------------------------------------ 수치
def kda():
    d = st.D("kda-k3", 1, 131072)
    S = d["state_b"] * d["n_h"] * d["d_k"] * d["d_v"]
    o = st.ops_layer("kda-k3", 1, 131072)
    conv = o["conv_r"]
    F = 7 * d["n_h"] * d["d_k"] * d["d_v"]
    win = 128 * 2 * (512 + 64)                 # 지금 근사: MLA latent BF16 128줄 (Kimi-K3 config)
    return dict(S=S, conv=conv, F=F, H=d["n_h"], dk=d["d_k"], dv=d["d_v"], win=win,
                tm=(2 * S + 2 * conv) / BW, tc=F / PV, head=d["d_k"] * d["d_v"] * d["state_b"])


def prefill(T=8192, C=64):
    """prefill chunk 방식 op 3개 (fla chunk 구조) — 요청 1개 · 층 1개.
    주요 텐서만 셈 (BF16): q · k · v · w · u · 새 v · o (토큰 · head마다 d개), 경계 state h = (T÷C)개 × S_h.
    chunk 안 작은 행렬 A · gate는 뺌.
      준비       읽기 k · v            쓰기 w · u      계산 C·(4d_k + 2d_v) + ⅔C²    (KKᵀ · 역행렬 · W · U)
      경계 state 읽기 k · w · u         쓰기 새 v · h    계산 4·d_k·d_v               (V' = U − WSᵀ · S += KᵀV')
      출력       읽기 q · k · 새 v · h  쓰기 o          계산 C·(2d_k + 2d_v) + 2·d_k·d_v (QKᵀ · O_intra · QS)
    세 op 계산의 합 = sim_terms.chunk_flops_per_token_head."""
    k = kda()
    H, dk, dv = k["H"], k["dk"], k["dv"]
    th = T * H                                                  # 토큰 × head
    vk, vv, h = 2 * dk, 2 * dv, 2 * dk * dv / C                 # 토큰 · head당 바이트 (h = 경계 state 몫)
    spec = [("준비", 2 * vk + 2 * vv, 0, C * (4 * dk + 2 * dv) + 2 * C * C / 3),
            ("경계 state", 2 * vk + 2 * vv, h, 4 * dk * dv),
            ("출력", 2 * vk + 2 * vv, h, C * (2 * dk + 2 * dv) + 2 * dk * dv)]
    ops = []
    for name, b_act, b_h, fl in spec:
        ops.append(dict(name=name, B=th * (b_act + b_h), Bh=th * b_h, F=th * fl,
                        tm=th * (b_act + b_h) / BW, th=th * b_h / BW, tc=th * fl / P16))
    F = sum(o["F"] for o in ops)
    assert abs(F - th * st.chunk_flops_per_token_head(dk, dv, C)) < 1e-6 * F
    hb = sum(o["Bh"] for o in ops)                              # 경계 state 쓰기 + 읽기
    return dict(T=T, C=C, ops=ops, F=F, tc=F / P16, hb=hb, th=hb / BW,
                tm=sum(o["tm"] for o in ops), t=sum(max(o["tm"], o["tc"]) for o in ops),
                B=sum(o["B"] for o in ops))


# ------------------------------------------------------------------ 왼쪽: linear 층 decode
def linear_left(f, hl_op=None, hl_state=False, write_x=1):
    data_card(f, 70, 168, 240, "conv state · (K−1)줄", PINK, 3, sel=(0, 1, 2), light="#fde7f0", dark="#f3a9c6")
    data_card(f, 340, 168, 640, "state S · 요청마다 고정 크기", GREEN, 16, sel=tuple(range(16)), light=GREEN_L, dark="#7fd1ad")
    if hl_state:
        f.raw(f'<rect x="334" y="162" width="652" height="108" rx="12" fill="none" stroke="{HL_S}" stroke-width="2.4"/>')
    boxes = [(70, 310, "짧은 합성곱", "일반 연산기", GREEN), (340, 760, "state 갱신", "일반 연산기 FP32", GREEN),
             (800, 990, "gate · 출력", "일반 연산기", GREEN)]
    for i, (x0, x1, t, u, c) in enumerate(boxes):
        op_card(f, x0, x1, t, u, c, hl=(hl_op == t))
        if i < len(boxes) - 1:
            rf.dash_arrow(f, x1 + 6, 482, boxes[i + 1][0] - 4)
    arrow(f, 160, 266, 160, 428, READ_C, 3)
    arrow(f, 220, 428, 220, 268, WRITE_C, 3)
    arrow(f, 480, 266, 480, 428, READ_C, 12)
    arrow(f, 640, 428, 640, 268, WRITE_C, 12 * write_x)


# ------------------------------------------------------------------ l1 state 읽기 + 쓰기
def l1():
    f = frame("l1-state")
    linear_left(f)
    tag(f, 498, 352, "읽기 S", READ_C)
    tag(f, 658, 352, "쓰기 S", WRITE_C)
    tag(f, 190, 352, "conv (작음)", MU, "middle", 13)
    mr.save(f)


# ------------------------------------------------------------------ l2 읽는 모양 · 연산기
def l2():
    k = kda()
    f = frame("l2-shape")
    linear_left(f, hl_op="state 갱신", hl_state=True)
    tag(f, 660, 300, f"head마다 {k['head'] // 1024} KB 덩어리", READ_C)
    mr.save(f)


# ------------------------------------------------------------------ l5 prefill
def l5():
    f = frame("l5-prefill")
    data_card(f, 70, 168, 270, "q · k · v · T토큰", mr.BLUE, 8, sel=tuple(range(8)))
    data_card(f, 370, 168, 280, "중간값 w · u · 새 v", mr.ORANGE, 8, sel=tuple(range(8)), light="#fde3d6", dark="#f6b08f")
    data_card(f, 680, 168, 300, "경계 state · T÷C개", GREEN, 8, sel=tuple(range(8)), light=GREEN_L, dark="#7fd1ad")
    boxes = [(70, 330, "준비", False), (380, 640, "경계 state", True), (690, 990, "출력", False)]
    for i, (x0, x1, t, hl) in enumerate(boxes):
        op_card(f, x0, x1, t, "tensor core", TEAL, hl=hl)
        if i < len(boxes) - 1:
            rf.dash_arrow(f, x1 + 6, 482, boxes[i + 1][0] - 4)
    arrow(f, 150, 266, 150, 428, READ_C, 6)          # q · k · v → 준비
    arrow(f, 300, 428, 410, 268, WRITE_C, 6)         # 준비 → 중간값
    arrow(f, 510, 266, 510, 428, READ_C, 6)          # 중간값 → 경계 state
    arrow(f, 610, 428, 720, 268, WRITE_C, 6)         # 경계 state → 경계 state 카드
    arrow(f, 860, 266, 860, 428, READ_C, 6)          # 경계 state 카드 → 출력
    tag(f, 162, 352, "읽기", READ_C, size=13)
    tag(f, 372, 362, "쓰기", WRITE_C, size=13)
    tag(f, 522, 330, "읽기", READ_C, size=13)
    tag(f, 682, 362, "쓰기", WRITE_C, size=13)
    tag(f, 872, 330, "읽기", READ_C, size=13)
    mr.save(f)


# ------------------------------------------------------------------ l1b Full KV vs linear state
def l1b():
    f = mr.Fig("l1b-state", 840, 320)
    x = 20
    for lab, col in (("읽음", READ_C), ("씀", WRITE_C), ("그대로 둠", LIGHT)):
        f.rect(x, 22, 18, 18, col, "#c9ccd6" if col == LIGHT else "none", 3, 1)
        f.text(x + 26, 37, lab, 14.5, color=MU)
        x += 26 + mr.text_w(lab, 14.5) + 34
    cx, w, h = 100, 28, 26
    groups = [("Full — KV cache", "1줄만 씀 · 저장이 T에 비례", 25, 1,
               lambda i: READ_C if i < 24 else LIGHT, lambda i: WRITE_C if i == 24 else LIGHT, MU),
              ("Linear — state S", "전부 다시 씀 · 저장 S로 고정", 12, 2,
               lambda i: READ_C, lambda i: WRITE_C, DONE_C)]
    for g, (name, note, n, span, rd, wr, ncol) in enumerate(groups):
        y = 82 + g * 130
        f.text(20, y, name, 15.5, weight=800)
        f.text(20 + mr.text_w(name, 15.5) + 24, y, note, 14.5, weight=800, color=ncol)
        for r_, (lab, fill) in enumerate((("읽기", rd), ("쓰기", wr))):
            yy = y + 14 + r_ * (h + 8)
            f.text(20, yy + 18, lab, 14, weight=700, color=MU)
            for i in range(n):
                f.rect(cx + i * span * w + 1, yy, span * w - 2, h, fill(i), "none", 3)
    mr.save(f)


# ------------------------------------------------------------------ l2b 원소별 계산 · 큰 덩어리
def grid(f, x0, y0, n, s, color):
    for r_ in range(n):
        for c_ in range(n):
            f.rect(x0 + c_ * s + 0.5, y0 + r_ * s + 0.5, s - 1, s - 1, color, "none", 1.5)


def l2b():
    k = kda()
    f = mr.Fig("l2b-shape", 980, 290)
    s, y0 = 13, 40
    grid(f, 30, y0, 8, s, "#7fd1ad")
    f.text(30 + 4 * s, y0 + 8 * s + 22, "S", 14, "middle", 800, GREEN)
    f.text(156, y0 + 58, "× 감쇠", 15, weight=800)
    f.text(222, y0 + 60, "+", 22, "middle", 800)
    for i in range(8):                                           # key ⊗ value (바깥곱)
        f.rect(250, y0 + i * s + 0.5, s - 1, s - 1, mr.ORANGE, "none", 1.5)
        f.rect(270 + i * s + 0.5, y0 - 18, s - 1, s - 1, mr.BLUE, "none", 1.5)
    grid(f, 270, y0, 8, s, "#cfd8f0")
    f.text(330, y0 + 8 * s + 22, "key ⊗ value", 14, "middle", 800, mr.BLUE)
    f.text(402, y0 + 60, "=", 22, "middle", 800)
    grid(f, 426, y0, 8, s, "#7fd1ad")
    f.text(426 + 4 * s, y0 + 8 * s + 22, "새 S", 14, "middle", 800, GREEN)
    f.text(590, y0 + 46, "원소마다 곱 · 더하기", 15.5, weight=800)
    f.text(590, y0 + 76, "→ 일반 연산기", 15.5, weight=800, color=DONE_C)
    bx, bw = 30, 920
    f.rect(bx, 222, bw, 40, "#7fd1ad", "none", 5)
    f.text(bx + bw / 2, 248, f"head 하나 {k['head'] // 1024} KB — 한 번에 이어 읽음", 15, "middle", 800, "#ffffff")
    mr.save(f)


# ------------------------------------------------------------------ l5b prefill chunk
def l5b():
    p = prefill(C=64)
    f = mr.Fig("l5b-prefill", 980, 400)
    w, h, y = 20, 26, 14
    x, xs = 30, []
    for c in range(4):
        f.raw(f'<rect x="{x - 4}" y="{y + 12}" width="{8 * w + 8}" height="{h + 8}" rx="6" fill="none" '
              f'stroke="{TEAL}" stroke-width="2"/>')
        for i in range(8):
            f.rect(x + i * w + 1, y + 16, w - 2, h, mr.BLUE, "none", 3)
        x += 8 * w + 8
        if c < 3:
            xs.append(x + 14)
            x += 36
    f.text(x + 10, y + 34, "chunk = C토큰", 14, weight=800, color=TEAL)
    f.rect(20, y + 92, 940, 22, "#e6e8f1", "none", 4)
    f.text(28, y + 108, "HBM", 12.5, weight=800, color=MU)
    for sx in xs:
        f.rect(sx - 13, y + 18, 26, 22, "#7fd1ad", "none", 4)
        f.text(sx, y + 34, "S", 12.5, "middle", 800, "#ffffff")
        arrow(f, sx - 5, y + 44, sx - 5, y + 90, WRITE_C, 2)
        arrow(f, sx + 5, y + 90, sx + 5, y + 46, READ_C, 2)
    # op마다 시간 (8K · C = 64)
    act_c, st_c = rf.MEM_C, "#7fd1ad"
    mr.legend(f, [("메모리 — 활성값 · 중간값", act_c), ("메모리 — 경계 state", st_c), ("계산", CMP_C)], 20, 182, 22)
    bx, sc = 140, 600 / max(o["tm"] for o in p["ops"])
    for i, o in enumerate(p["ops"]):
        yy = 204 + i * 64
        f.text(20, yy + 26, o["name"], 15, weight=800)
        wa, wh = (o["tm"] - o["th"]) * sc, o["th"] * sc
        f.rect(bx, yy + 4, wa, 22, act_c, "none", 3)
        if wh:
            f.rect(bx + wa, yy + 4, wh, 22, st_c, "none", 3)
        f.text(bx + wa + wh + 10, yy + 21, f"{o['tm'] * 1e6:.0f} µs", 14, weight=800, color=INK)
        f.rect(bx, yy + 30, o["tc"] * sc, 18, CMP_C, "none", 3)
        f.text(bx + o["tc"] * sc + 10, yy + 45, f"{o['tc'] * 1e6:.0f} µs", 13.5, weight=700, color=CMP_C)
    mr.save(f)


ALL = (l1, l1b, l2, l2b, l5, l5b)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "print":
        print(kda(), prefill())
    else:
        only = sys.argv[1:]
        for g in ALL:
            if not only or g.__name__ in only:
                g()
