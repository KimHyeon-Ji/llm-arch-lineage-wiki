"""linear attention을 roofline 식에 넣는 과정 — sparse와 같은 틀(왼쪽 실제 연산 · 오른쪽 roofline 식).

  <venv python> tools/make_linear_frames.py [l0 l1 ...]   → figures/l*.svg · *.png

l1-state      state S를 읽고 S를 씀 — B = 2S, M = S, 문맥 T가 식에서 사라짐
l1b-state     KV는 1줄만 쓰지만 state는 전부 다시 씀 — 읽기 S + 쓰기 S (칸 그림, HW 값 = 읽기 · 쓰기 대역폭)
l2-shape      연산기 · 읽는 모양 — 일반 연산기, 큰 덩어리라 η ≈ 1
l2b-shape     원소별 곱 · 더하기 · 64 KB 덩어리 (칸 그림, HW 값 = 일반 연산기 피크 · g)
l5-prefill    prefill — chunk 단위 행렬 곱, decode와 다른 식
l5b-prefill   chunk 경계 state 왕복과 chunk 크기 C (칸 그림, HW 값 = tensor core 피크 · 칩 안 메모리)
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
frame, formula, data_card, op_card = sf.frame, sf.formula, sf.data_card, sf.op_card
HL_S, HL, W = sf.HL_S, sf.HL, sf.W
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
    k = kda()
    F = T * k["H"] * st.chunk_flops_per_token_head(k["dk"], k["dv"], C)
    hb = 2 * (T / C) * k["H"] * k["dk"] * k["dv"] * 2          # chunk 경계 state, BF16, 쓰기 + 읽기
    return dict(T=T, C=C, F=F, hb=hb, tc=F / P16, tm=hb / BW)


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
    k = kda()
    f = frame("l1-state", "Linear ① state S를 읽고 같은 크기로 다시 씀 — B = 2S, M = S, 문맥 T가 식에서 사라짐",
              f"KDA 층 · S = head {k['H']} × {k['dk']} × {k['dv']} × 4 B = {kb(k['S'])} · 요청 1개 · decode 1스텝")
    linear_left(f)
    tag(f, 498, 352, "읽기 S", READ_C)
    tag(f, 658, 352, "쓰기 S", WRITE_C)
    tag(f, 190, 352, "conv (작음)", MU, "middle", 13)
    formula(f, "t = max(  2S ÷ BW ,  F ÷ P_일반  )",
            [("이동 B = 읽기 S + 쓰기 S = 2S", READ_C, True),
             ("계산 F ≈ 7·H·d_k·d_v  (원소마다 곱 · 더하기)", CMP_C, False),
             (f"예측: 메모리 {k['tm'] * 1e6:.1f} µs · 계산 {k['tc'] * 1e6:.2f} µs", MU, False)],
            (f"저장량 M = S (+ conv)  = {kb(k['S'] + k['conv'])}", "문맥 T와 무관 · 메모리 모델의 '요청당 고정' 칸"),
            "T가 사라지고, 쓰기가 읽기만큼 생김",
            "KV는 1줄만 새로 쓰지만 state는 전부 다시 씀 — 저장량 S, 스텝 이동 2S (config만으로 계산)")
    mr.save(f)


# ------------------------------------------------------------------ l2 읽는 모양 · 연산기
def l2():
    k = kda()
    f = frame("l2-shape", "Linear ② 연산기 · 읽는 모양 — tensor core가 아닌 일반 연산기, 큰 덩어리라 η ≈ 1",
              f"head 1개 state = {k['dk']} × {k['dv']} × 4 B = {k['head'] // 1024} KB를 이어서 읽음 · 원소 하나에 계산 약 7회 · 이동 8 B")
    linear_left(f, hl_op="state 갱신", hl_state=True)
    tag(f, 660, 300, f"head마다 {k['head'] // 1024} KB 덩어리", READ_C)
    formula(f, "t = max(  2S ÷ (BW·η) ,  F ÷ P_일반  )",
            [("η ≈ 1  (덩어리가 커서 흩어진 읽기 문제 없음)", READ_C, True),
             (f"P_일반 = {PV / 1e12:.0f} TFLOPS  (tensor core BF16의 {PV / P16:.0%})", CMP_C, True),
             (f"1바이트당 계산 {k['F'] / (2 * k['S']):.1f}회 → 메모리 항이 정함", MU, False)],
            ("저장량 M = S  (그대로)", "읽는 모양 · 연산기는 저장량과 무관"),
            "새 항 없음 — η ≈ 1, 피크만 일반 연산기 값으로",
            "sparse의 '흩어진 읽기'와 반대 — state는 크게 이어서 읽어 η 걱정이 적고, 계산도 시간을 거의 안 정함")
    mr.save(f)


# ------------------------------------------------------------------ l5 prefill
def l5():
    p = prefill()
    f = frame("l5-prefill", "Linear ③ prefill — 토큰을 chunk(64개)씩 묶어 행렬 곱으로 계산, decode와 다른 식",
              f"KDA 층 · prompt {p['T'] // 1024}K · 요청 1개 · S_h = chunk 경계 state 1개 (BF16 가정, S의 절반) · 시간 = 예측")
    data_card(f, 70, 168, 450, "q · k · v · 감쇠 · T토큰", mr.BLUE, 12, sel=tuple(range(12)))
    data_card(f, 550, 168, 430, "chunk 경계 state · T÷C개", GREEN, 8, sel=tuple(range(8)), light=GREEN_L, dark="#7fd1ad")
    op_card(f, 200, 760, "chunk scan · C토큰씩", "tensor core BF16", TEAL, hl=True)
    op_card(f, 800, 990, "출력", "일반 연산기", GREEN)
    rf.dash_arrow(f, 766, 482, 796)
    arrow(f, 300, 266, 300, 428, READ_C, 8)
    arrow(f, 680, 428, 680, 268, WRITE_C, 8)
    arrow(f, 740, 266, 740, 428, READ_C, 8)
    tag(f, 318, 352, "활성값 (T에 비례)", READ_C)
    tag(f, 600, 300, "쓰기 · 읽기", MU, "end", 13)
    formula(f, "t = max(  B_prefill ÷ BW ,  T·H·f_chunk ÷ P_BF16  )",
            [("계산: chunk 안은 행렬 곱 → tensor core 피크", CMP_C, True),
             ("f_chunk ≈ 6·d_k·d_v + C·(6d_k + 4d_v) + ⅔C²  (delta형)", MU, False),
             ("바이트: 활성값 + chunk 경계 state (T÷C)·S_h × 2", READ_C, True),
             (f"{p['T'] // 1024}K: 계산 {p['tc'] * 1e6:.0f} µs · chunk state 왕복 {p['tm'] * 1e6:.0f} µs", MU, False)],
            ("저장량 M = S  (마지막 state만 남김)", "chunk 경계 state는 prefill 중에만 쓰고 버림"),
            "prefill은 따로 — T에 비례 · tensor core",
            "decode(2S ÷ BW, 일반 연산기)와 prefill(T에 비례, tensor core)은 식이 달라 op를 따로 둠")
    mr.save(f)


# ------------------------------------------------------------------ 블록 그림 공통
LIGHT = "#eceef4"
card = sf.card


def hw_box(f, x0, x1, y, lines):
    """HW 값 상자 — 기기 스펙에서 오는 값."""
    f.rect(x0, y, x1 - x0, 30 + 26 * len(lines), "#f3f6fc", "none", 10)
    f.text(x0 + 16, y + 24, "HW 값 (기기 스펙)", 13.5, weight=800, color=MU)
    for i, t in enumerate(lines):
        f.text(x0 + 16, y + 52 + 26 * i, t, 15, weight=800)


def answer(f, x0, x1, y, t):
    f.rect(x0, y, x1 - x0, 48, DONE_C, "none", 24)
    f.text((x0 + x1) / 2, y + 30, t, 15.5, "middle", 800, "#ffffff")


# ------------------------------------------------------------------ l1b 읽기 S + 쓰기 S
def l1b():
    k = kda()
    full = rf.full_terms()
    real = k["tm"] * BW
    f = mr.Fig("l1b-state", W, 640)
    mr.title(f, "Linear ① 모델링 — KV는 1줄만 새로 쓰지만 state는 전부 다시 씀: 스텝마다 읽기 S + 쓰기 S",
             f"칸 = 데이터 덩어리 (그림용) · decode 1스텝 · 요청 1개 · KDA 층 S = {kb(k['S'])} · 숫자 = 128K")
    card(f, 40, 1000, 116, 548, "무엇을 읽고 쓰나")
    x = 70
    for lab, col in (("읽음", READ_C), ("씀", WRITE_C), ("그대로 둠", LIGHT)):
        f.rect(x, 180, 18, 18, col, "#c9ccd6" if col == LIGHT else "none", 3, 1)
        f.text(x + 26, 195, lab, 14, color=MU)
        x += 26 + mr.text_w(lab, 14) + 30
    cx, w, h = 150, 28, 26
    groups = [("Full — KV cache (스텝마다 1줄 늘어남)", "읽기 T줄 · 쓰기 1줄 · 저장이 T에 비례", 25, 1,
               lambda i: READ_C if i < 24 else LIGHT, lambda i: WRITE_C if i == 24 else LIGHT, MU),
              ("Linear — state (요청마다 고정 크기)", "읽기 S · 쓰기 S (전부) · 저장 S — T와 무관", 12, 2,
               lambda i: READ_C, lambda i: WRITE_C, DONE_C)]
    for g, (name, note, n, span, rd, wr, ncol) in enumerate(groups):
        y = 236 + g * 150
        f.text(70, y, name, 15.5, weight=800)
        for r_, (lab, fill) in enumerate((("읽기", rd), ("쓰기", wr))):
            yy = y + 16 + r_ * (h + 8)
            f.text(70, yy + 18, lab, 13.5, weight=700, color=MU)
            for i in range(n):
                f.rect(cx + i * span * w + 1, yy, span * w - 2, h, fill(i), "none", 3)
        if g == 0:
            tag(f, cx + 24 * w + 14, y + 4, "새 줄", WRITE_C, "middle", 12)
        f.text(70, y + 106, note, 14, weight=800, color=ncol)
    f.line(60, 506, 980, 506, mr.GRID, 1.4)
    f.text(70, 532, f"층 하나 (128K): Full MLA는 {kb(full['M'])} 읽기 · KDA는 읽기 {kb(k['S'])} + 쓰기 {kb(k['S'])}",
           14, weight=700, color=MU)
    # ---- 오른쪽
    X0, X1 = 1040, 1720
    card(f, X0, X1, 116, 548, "식에서")
    f.text(X0 + 30, 206, "t = max( S ÷ BW_읽기 + S ÷ BW_쓰기 ,  F ÷ P_일반 )", 17.5, weight=800)
    f.text(X0 + 30, 236, "HBM은 읽기 · 쓰기 대역폭이 같음 → 2S ÷ BW", 13.5, weight=600, color=MU)
    f.rect(X0 + 20, 256, X1 - X0 - 40, 40, HL, HL_S, 8, 1.4)
    f.text(X0 + 30, 282, "저장 M = S → 메모리 모델의 '요청당 고정' 칸", 16, weight=800)
    f.text(X0 + 30, 322, f"예측 (요청 1개 · 층 하나): 메모리 {k['tm'] * 1e6:.1f} µs · 계산 {k['tc'] * 1e6:.2f} µs", 14, weight=700, color=MU)
    hw_box(f, X0 + 20, X1 - 20, 346, ["읽기 대역폭 · 쓰기 대역폭", "→ 쓰기가 느린 기기면 쓰기 항이 커짐"])
    answer(f, X0, X1, 480, "새 op — 짧은 창 attention 대신 'state 읽기 + 쓰기'")
    mr.takeaway(f, 596, "쓰기가 읽기만큼 커서 쓰기 대역폭이 그대로 시간에 들어감 — 문맥 길이 T는 식에서 사라짐",
                f"흔한 근사(최근 몇 줄만 읽는 짧은 창 attention · 저장 0)는 이동량을 실제의 약 {real / k['win']:.0f}분의 1로, 저장량을 0으로 셈")
    mr.save(f)


# ------------------------------------------------------------------ l2b 원소별 계산 · 큰 덩어리
def grid(f, x0, y0, n, s, color):
    for r_ in range(n):
        for c_ in range(n):
            f.rect(x0 + c_ * s + 0.5, y0 + r_ * s + 0.5, s - 1, s - 1, color, "none", 1.5)


def l2b():
    k = kda()
    f = mr.Fig("l2b-shape", W, 640)
    mr.title(f, "Linear ② 모델링 — 원소마다 곱 · 더하기라 일반 연산기, 큰 덩어리로 읽어 η ≈ 1 → 시간은 메모리가 정함",
             f"state 한 head = d_k × d_v = {k['dk']} × {k['dv']} (그림은 8 × 8) · 원소 하나에 계산 약 7회 · 이동 8 B (읽기 4 + 쓰기 4) · H200")
    card(f, 40, 1000, 116, 548, "무슨 계산 · 어떻게 읽나")
    f.text(70, 196, "무슨 계산인가 (head 하나)", 15.5, weight=800)
    s, y0 = 13, 232
    grid(f, 80, y0, 8, s, "#7fd1ad")
    f.text(80 + 4 * s, y0 + 8 * s + 22, "S", 14, "middle", 800, GREEN)
    f.text(206, y0 + 58, "× 감쇠", 15, weight=800)
    f.text(272, y0 + 60, "+", 22, "middle", 800)
    for i in range(8):                                           # k ⊗ v (바깥곱)
        f.rect(300, y0 + i * s + 0.5, s - 1, s - 1, mr.ORANGE, "none", 1.5)
        f.rect(320 + i * s + 0.5, y0 - 18, s - 1, s - 1, mr.BLUE, "none", 1.5)
    grid(f, 320, y0, 8, s, "#cfd8f0")
    f.text(306, y0 + 8 * s + 22, "k", 14, "middle", 800, mr.ORANGE)
    f.text(372, y0 + 8 * s + 22, "k ⊗ v", 14, "middle", 800, mr.BLUE)
    f.text(452, y0 + 60, "=", 22, "middle", 800)
    grid(f, 476, y0, 8, s, "#7fd1ad")
    f.text(476 + 4 * s, y0 + 8 * s + 22, "새 S", 14, "middle", 800, GREEN)
    f.text(620, y0 + 30, "원소마다 곱 · 더하기 5 ~ 7회", 14.5, weight=800)
    f.text(620, y0 + 56, "토큰 1개라 행렬 곱 타일이 안 생김", 13.5, weight=700, color=MU)
    f.text(620, y0 + 80, "→ tensor core 못 씀 · 일반 연산기", 14.5, weight=800, color=DONE_C)
    f.line(60, 384, 980, 384, mr.GRID, 1.4)
    f.text(70, 416, "어떻게 읽나 (head 하나)", 15.5, weight=800)
    bx, bw = 80, 860
    f.rect(bx, 434, bw, 34, "#7fd1ad", "none", 4)
    f.text(bx + bw / 2, 456, f"state 한 head {k['head'] // 1024} KB — 한 덩어리로 이어 읽음", 14, "middle", 800, "#ffffff")
    for xe in (bx - 6, bx + bw + 2):
        f.rect(xe, 434, 4, 34, "#f2a7a0", "none", 1)
    f.text(70, 498, f"덩어리 {k['head'] // 1024} KB ≫ 최소 읽기 단위 g 32 B → 끝자락 손해 {32 / k['head']:.2%} → η ≈ 1 (3.2 ②)",
           14, weight=800, color=DONE_C)
    f.text(70, 526, "양 끝 빨간 줄 = 끝자락 (실제로는 그림보다 훨씬 작음)", 13, weight=600, color=MU)
    # ---- 오른쪽
    X0, X1 = 1040, 1720
    card(f, X0, X1, 116, 548, "식에서")
    f.text(X0 + 30, 206, "t = max( 2S ÷ (BW·η) ,  F ÷ P_일반 )", 18, weight=800)
    sc = 380 / P16
    for i, (lab, v, col) in enumerate((("tensor core BF16", P16, TEAL), ("일반 연산기 FP32", PV, GREEN))):
        y = 230 + i * 38
        f.text(X0 + 30, y + 20, lab, 13.5, weight=700, color=MU)
        f.rect(X0 + 190, y + 4, v * sc, 22, col, "none", 3)
        f.text(X0 + 190 + v * sc + 10, y + 21, f"{v / 1e12:,.0f} TFLOPS", 13.5, weight=800, color=col)
    f.rect(X0 + 20, 314, X1 - X0 - 40, 40, HL, HL_S, 8, 1.4)
    f.text(X0 + 30, 340, f"1바이트당 계산 {k['F'] / (2 * k['S']):.1f}회 < 일반 연산기 경계 {PV / BW:.0f}회 → 메모리 항", 15.5, weight=800)
    hw_box(f, X0 + 20, X1 - 20, 370, ["일반 연산기 피크 (tensor core 피크와 따로)", "최소 읽기 단위 g (3.2와 같은 값)"])
    answer(f, X0, X1, 480, "새 항 없음 — op의 연산기를 '일반'으로, η = 1")
    mr.takeaway(f, 596, f"연산기가 tensor core의 {PV / P16:.0%}여도 시간은 메모리가 정함 — 메모리 {k['tm'] * 1e6:.1f} µs vs 계산 {k['tc'] * 1e6:.2f} µs (요청 1개 · 층 하나)",
                "요청이 늘어도 바이트와 계산이 같이 늘어 비율은 그대로 → decode는 항상 메모리 항")
    mr.save(f)


# ------------------------------------------------------------------ l5b prefill chunk
def l5b():
    p64, p128 = prefill(C=64), prefill(C=128)
    f = mr.Fig("l5b-prefill", W, 640)
    mr.title(f, "Linear ③ 모델링 — prefill은 chunk(C토큰)씩: chunk 안은 행렬 곱, chunk 경계마다 state를 HBM에 썼다 다시 읽음",
             "칸 = 토큰 (그림용) · C = chunk 크기 (칩 안 메모리에 chunk 하나가 들어가는 크기, 보통 64) · S_h = chunk 경계 state 1개")
    card(f, 40, 1000, 116, 548, "어떻게 계산하나")
    w, h = 20, 26

    def row(y, nchunk, per, label):
        f.text(70, y, label, 15, weight=800)
        x = 80
        xs = []
        for c in range(nchunk):
            f.raw(f'<rect x="{x - 4}" y="{y + 12}" width="{per * w + 8}" height="{h + 8}" rx="6" fill="none" '
                  f'stroke="{TEAL}" stroke-width="2"/>')
            for i in range(per):
                f.rect(x + i * w + 1, y + 16, w - 2, h, mr.BLUE, "none", 3)
            x += per * w + 8
            if c < nchunk - 1:
                xs.append(x + 14)
                x += 36
        f.rect(70, y + 92, 900, 18, "#e6e8f1", "none", 4)
        f.text(76, y + 106, "HBM", 12, weight=800, color=MU)
        for sx in xs:
            f.rect(sx - 13, y + 18, 26, 22, "#7fd1ad", "none", 4)
            f.text(sx, y + 34, "S", 12.5, "middle", 800, "#ffffff")
            arrow(f, sx - 5, y + 44, sx - 5, y + 90, WRITE_C, 2)
            arrow(f, sx + 5, y + 90, sx + 5, y + 46, READ_C, 2)
        return len(xs)

    row(206, 4, 8, "C토큰씩 (그림은 C = 8) → 경계마다 state 왕복")
    row(356, 2, 16, "C를 2배로 → 왕복 절반 · chunk 안 행렬 곱은 커짐")
    f.text(560, 206, "□ chunk 안 = 행렬 곱 (tensor core)", 13.5, weight=700, color=TEAL)
    f.line(60, 488, 980, 488, mr.GRID, 1.4)
    f.text(70, 518, f"8K · KDA:  C = 64 → 계산 {p64['tc'] * 1e6:.0f} µs · 왕복 {p64['tm'] * 1e6:.0f} µs   /   "
                    f"C = 128 → 계산 {p128['tc'] * 1e6:.0f} µs · 왕복 {p128['tm'] * 1e6:.0f} µs", 14.5, weight=800, color=MU)
    # ---- 오른쪽
    X0, X1 = 1040, 1720
    card(f, X0, X1, 116, 548, "식에서")
    f.text(X0 + 30, 202, "t = max( (활성값 + (T÷C)·2·S_h) ÷ BW ,", 16.5, weight=800)
    f.text(X0 + 30, 230, "              T·H·f_chunk(C) ÷ P_tensor )", 16.5, weight=800)
    f.text(X0 + 30, 260, "f_chunk(C) = 토큰 · head당 계산 — C가 크면 커짐", 13.5, weight=600, color=MU)
    f.rect(X0 + 20, 278, X1 - X0 - 40, 40, HL, HL_S, 8, 1.4)
    f.text(X0 + 30, 304, "C를 키우면 왕복 (T÷C)은 줄고 chunk 안 계산은 늘어남", 16, weight=800)
    hw_box(f, X0 + 20, X1 - 20, 340, ["tensor core 피크", "칩 안 메모리 크기 → C의 상한"])
    answer(f, X0, X1, 480, "decode와 다른 별도 op — T에 비례 · tensor core")
    mr.takeaway(f, 596, "chunk 경계 state 왕복이 계산만큼 큼 — 칩 안 메모리가 C의 상한을 정하고, C를 키우면 왕복은 줄고 계산은 늘어남",
                "KDA 층 · prompt 8K · 요청 1개 · S_h는 BF16 가정 (S의 절반) · 활성값 바이트는 빼고 비교")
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
