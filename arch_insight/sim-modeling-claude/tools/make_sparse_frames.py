"""sparse attention을 roofline 식에 넣는 과정 — 같은 틀(왼쪽 실제 연산 · 오른쪽 roofline 식)로 이어 그림.

  <venv python> tools/make_sparse_frames.py [s0 s1 ...]   → figures/s*.svg · *.png

s0-full       기준: Full — 저장 = 읽기 = T·r
s1-store      저장량과 읽기량 구분 · 계산량도 T → k — roofline에는 읽고 계산하는 양만, 저장량은 메모리 모델로
s2-scatter    연속 vs 흩어진 읽기 — 흩어진 분만 BW·η로 나눔
s2b-eta       η 모델링 — 손해 = 덩어리 양 끝 칸 (칸 = 최소 읽기 단위 g) → (c + g)로 셈
s3-block      블록 vs 토큰 — b가 색인 바이트 · 덩어리 크기를 바꿈
s3b-block     b 하나가 바꾸는 곳 — 같은 8줄을 토큰 vs 블록으로 (칸 그림)
s4-topk       top-k — max 밖에 더하는 새 항 (op를 나눠 더함)
s4b-topk      top-k 시간을 정하는 것 — 행 수 (SM 칸 그림)
s5-prefill    prefill — 같은 op 3개, 새 토큰이 T개라 색인 점수가 T²
s5b-prefill   '새 토큰 수' 하나가 바꾸는 곳 — decode 1행 vs prefill 삼각형 (칸 그림)
"""
import random
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import make_roofline_figs as rf   # noqa: E402

st, mr = rf.st, rf.mr
W, INK, MU = rf.W, rf.INK, rf.MU
READ_C, KV_L, PINK, TEAL = rf.READ_C, rf.KV_L, rf.PINK, rf.TEAL
HBM_BG, SM_BG, DONE_C, MISS_C = rf.HBM_BG, rf.SM_BG, rf.DONE_C, rf.MISS_C
arrow, kb = rf.arrow, rf.kb
HL, HL_S = "#fff4d1", "#f2c14e"           # 이번 절에서 바뀐 곳
H = 640
SEL_TOK = (2, 7, 11, 14)
SEL_BLK = (8, 9, 10, 11)


# ------------------------------------------------------------------ 그리기 조각
def tag(f, x, y, text, color, anchor="start", size=14):
    """화살표 옆 숫자 라벨 — 흰 바탕 둥근 칸."""
    w = mr.text_w(text, size) + 18
    x0 = x if anchor == "start" else x - w if anchor == "end" else x - w / 2
    f.rect(x0, y - size - 4, w, size + 12, "#ffffff", "#dfe2ec", 8, 1)
    f.text(x0 + w / 2, y + 1, text, size, "middle", 800, color)


def data_card(f, x, y, w, title, color, cells, sel=(), blocks=0, light="#d6e6f8", dark=READ_C):
    """HBM 데이터 카드 — 왼쪽 색 막대 + 제목 + 칸 줄."""
    f.rect(x, y, w, 96, "#ffffff", color, 10, 1.8)
    f.rect(x, y, 8, 96, color, "none", 4)
    f.text(x + 22, y + 28, title, 14.5, weight=800)
    cw = (w - 40) / cells
    for i in range(cells):
        f.rect(x + 22 + i * cw, y + 44, cw - 4, 34, dark if i in sel else light, "none", 3)
    if blocks:
        per = cells // blocks
        for bi in range(blocks):
            bx = x + 19 + bi * per * cw
            f.raw(f'<rect x="{bx:.1f}" y="{y + 40}" width="{per * cw + 2:.1f}" height="42" rx="5" fill="none" '
                  f'stroke="#8a90a2" stroke-width="1.4"/>')


def op_card(f, x0, x1, title, unit, ucol, hl=False, dashed=False):
    y, h = 432, 100
    fill, stroke = (HL, HL_S) if hl else ("#ffffff", "#b8c7e0")
    if dashed:
        f.raw(f'<rect x="{x0}" y="{y}" width="{x1 - x0}" height="{h}" rx="12" fill="{fill}" stroke="{stroke}" '
              f'stroke-width="1.8" stroke-dasharray="6 4"/>')
    else:
        f.rect(x0, y, x1 - x0, h, fill, stroke, 12, 2 if hl else 1.6)
    f.text((x0 + x1) / 2, y + 40, title, 17, "middle", 800)
    pw = mr.text_w(unit, 12.5) + 20
    f.rect((x0 + x1) / 2 - pw / 2, y + 58, pw, 24, ucol, "none", 12)
    f.text((x0 + x1) / 2, y + 75, unit, 12.5, "middle", 800, "#ffffff")


def frame(name, title, sub):
    f = mr.Fig(name, W, H)
    mr.title(f, title, sub)
    f.rect(40, 116, 970, 176, HBM_BG, "none", 12)
    f.text(60, 144, "HBM", 16, weight=800)
    f.text(108, 144, "저장", 13, color=MU)
    f.rect(40, 404, 970, 150, SM_BG, "none", 12)
    f.text(60, 426, "SM", 16, weight=800)
    f.text(96, 426, "계산", 13, color=MU)
    return f


def sparse_left(f, mode, hl_op=None):
    blk = mode == "block"
    data_card(f, 70, 168, 270, "색인 키 · " + ("T ÷ b개" if blk else "T개"), mr.ORANGE, 4 if blk else 12,
              sel=tuple(range(12)), light="#fde3d6", dark="#f6b08f")
    data_card(f, 370, 168, 610, "KV cache · T줄", mr.BLUE, 16, sel=SEL_BLK if blk else SEL_TOK, blocks=4 if blk else 0)
    boxes = [(70, 300, "색인 점수", "tensor core FP8", TEAL), (336, 536, "top-k", "비교 · 선택", PINK),
             (572, 800, "골라 읽기", "tensor core BF16", TEAL)]
    if mode in ("others", "final"):
        boxes.append((836, 990, "합치기", "split일 때", mr.GREEN))
    hls = hl_op if isinstance(hl_op, (tuple, list)) else (hl_op,)
    for i, (x0, x1, t, u, c) in enumerate(boxes):
        op_card(f, x0, x1, t, u, c, hl=(t in hls), dashed=(t == "합치기"))
        if i < len(boxes) - 1:
            rf.dash_arrow(f, x1 + 6, 482, boxes[i + 1][0] - 4)
    arrow(f, 185, 266, 185, 428, READ_C, 4 if blk else 9)
    if blk:
        arrow(f, 690, 266, 690, 428, READ_C, 6)
    else:
        for i in SEL_TOK:
            x = 392 + i * (570 / 16) + 15
            arrow(f, x, 266, 690 + (x - 690) * 0.45, 428, READ_C, 2.4)


def formula(f, main, rows, store, answer, take):
    """오른쪽 roofline 카드. rows = [(텍스트, 색, 강조)]."""
    x0, x1 = 1040, 1720
    f.rect(x0, 116, x1 - x0, 300, "#ffffff", "#dfe2ec", 14, 1.6)
    pw = mr.text_w("roofline 식", 13) + 22
    f.rect(x0 + 20, 134, pw, 26, DONE_C, "none", 13)
    f.text(x0 + 20 + pw / 2, 152, "roofline 식", 13, "middle", 800, "#ffffff")
    f.text((x0 + x1) / 2, 204, main, 21, "middle", 800)
    y = 252
    for t, c, hl in rows:
        if hl:
            f.rect(x0 + 18, y - 24, x1 - x0 - 36, 38, HL, HL_S, 8, 1.4)
        f.raw(f'<circle cx="{x0 + 38}" cy="{y - 5}" r="5" fill="{c}"/>')
        f.text(x0 + 54, y + 1, t, 16, weight=700, color=INK)
        y += 44
    # 저장량 카드
    f.rect(x0, 432, x1 - x0, 82, "#ffffff", mr.GREEN, 12, 1.8)
    f.rect(x0, 432, 8, 82, mr.GREEN, "none", 4)
    f.text(x0 + 24, 466, store[0], 17, weight=800, color=mr.GREEN)
    f.text(x0 + 24, 494, store[1], 13.5, weight=600, color=MU)
    # 답
    f.rect(x0, 528, x1 - x0, 52, DONE_C, "none", 26)
    f.text((x0 + x1) / 2, 561, answer, 16, "middle", 800, "#ffffff")
    mr.takeaway(f, 618, take)


# ------------------------------------------------------------------ s0 Full
def s0():
    fu = rf.full_terms()
    f = frame("s0-full", "기준 — Full attention: 저장한 KV를 전부 읽음 → 저장량 = 읽기량",
              f"층 1개 · 요청 1개 · decode 1스텝 · r = KV 1줄 {fu['r']} B · T = 문맥 · 숫자 = 128K")
    data_card(f, 70, 168, 910, "KV cache · T줄", mr.BLUE, 24, sel=tuple(range(24)))
    op_card(f, 330, 710, "attention", "tensor core BF16", TEAL)
    arrow(f, 520, 266, 520, 428, READ_C, 14)
    tag(f, 548, 356, f"읽기 T·r = {kb(fu['M'])}", READ_C)
    formula(f, "t = max(  T·r ÷ BW ,  F ÷ P  )",
            [("읽기 B = T·r  (KV 전부)", READ_C, False),
             ("계산 F = 2·H·(d_qk + d_v)·T", rf.CMP_C, False),
             (f"128K 예측: 메모리 {fu['tm'] * 1e6:.0f} µs · 계산 {fu['tc'] * 1e6:.0f} µs", MU, False)],
            ("저장량 M = T·r  (= 읽기 B)", "배치 크기 · 선점 계산에 씀"),
            "지금 시뮬레이터 = 이 식",
            "이 틀을 그대로 두고 sparse에서 바뀌는 곳만 노란색으로 이어 감")
    mr.save(f)


# ------------------------------------------------------------------ s1 저장량 vs 읽기량
def s1():
    fu, ds = rf.full_terms(), rf.dsa_terms()
    t = ds["t1"] + ds["t2"] + ds["t3"]
    f = frame("s1-store", "Sparse ① 저장량 ≠ 읽기량, 계산량도 T → k — roofline에는 읽고 계산하는 양만, 저장량은 따로",
              f"DSA · r_I = 색인 키 1개 {ds['ri']} B · k = 고르는 수 {ds['k']:,} · 숫자 = 128K · 요청 1개")
    sparse_left(f, "store")
    f.raw(f'<rect x="60" y="158" width="930" height="116" rx="14" fill="none" stroke="{mr.GREEN}" stroke-width="2.6" stroke-dasharray="8 5"/>')
    tag(f, 986, 150, "저장 = 색인 키 전부 + KV 전부", mr.GREEN, "end", 13)
    tag(f, 204, 352, "T·r_I", READ_C)
    tag(f, 860, 352, "k·r", READ_C)
    formula(f, "t ≈ max(  B ÷ BW ,  F ÷ P  )",
            [("읽기 B = T·r_I + k·r  (색인 키 전부 + 고른 KV)", READ_C, True),
             ("계산 F = 색인 점수 T개 + 골라 읽기 k줄  (T → k)", rf.CMP_C, True),
             (f"128K: 읽기 = Full의 {ds['B'] / fu['M']:.0%} · 시간 = Full의 {t / fu['tc']:.0%} (roofline)", MU, False)],
            ("저장량 M = T·(r + r_I)", f"= Full의 {ds['M'] / fu['M']:.0%} · 메모리 모델로만 → 배치 크기 · 선점 (roofline에는 안 들어감)"),
            "새 항 없음 — B · F에 고른 양, 저장량은 따로",
            "Full MLA는 계산이 시간을 정해서 B만 줄이면 시간 그대로 — F도 T → k로 줄여야 sparse 효과가 보임")
    mr.save(f)


# ------------------------------------------------------------------ s2 연속 vs 흩어짐
def s2():
    f = frame("s2-scatter", "Sparse ② 연속 vs 흩어진 읽기 — 새 항이 아니라, 흩어진 분만 실효 대역폭 BW·η로 나눔",
              "c = 한 번에 이어서 읽는 크기 · η(c) = 그 크기로 읽을 때 나오는 대역폭 비율 (측정)")
    sparse_left(f, "scatter")
    f.raw(f'<rect x="364" y="162" width="622" height="108" rx="12" fill="none" stroke="{HL_S}" stroke-width="2.4"/>')
    tag(f, 204, 352, "연속 — 처음부터 끝까지", READ_C)
    tag(f, 752, 352, "흩어짐 — 656 B씩 k번", MISS_C)
    formula(f, "t ≈ max(  B연속 ÷ BW  +  B흩어짐 ÷ (BW·η) ,  F ÷ P  )",
            [("흩어진 분 = k·r ÷ (BW · η(c))", READ_C, True),
             ("연속 분 = T·r_I ÷ BW  (그대로)", READ_C, False),
             ("c: Full page 42 KB → η ≈ 1 · DSA 656 B → η < 1", MU, False)],
            ("저장량 M = T·(r + r_I)  (그대로)", "읽는 모양은 저장량과 무관"),
            "새 항 없음 — 메모리 항을 나눠 흩어진 분만 η로",
            "필요한 것은 η(c) 표 하나 — 같은 바이트를 덩어리 크기만 바꿔 읽는 마이크로벤치로 측정")
    mr.save(f)


# ------------------------------------------------------------------ s2b 손해 = 덩어리 양 끝 칸 → (c + g)로 셈
NEED_C, WASTE_C, IDLE_C = READ_C, "#f2a7a0", "#eceef4"     # 필요한 바이트 · 같이 가져와 버리는 바이트 · 안 읽음


def cell_row(f, x0, y, n, w, h, chunks):
    """메모리 칸 줄 — 칸 하나 = g. chunks = [(시작 칸, 길이 칸)] (소수 = 칸 중간)."""
    f.rect(x0, y, n * w, h, IDLE_C, "none", 4)
    for s, c in chunks:
        a, b = math.floor(s), math.ceil(s + c)
        f.rect(x0 + a * w, y, (b - a) * w, h, WASTE_C, "none", 0)
        f.rect(x0 + s * w, y, c * w, h, NEED_C, "none", 0)
    for i in range(1, n):
        f.line(x0 + i * w, y, x0 + i * w, y + h, "#ffffff", 2.4)


def s2b():
    f = mr.Fig("s2b-eta", W, 664)
    mr.title(f, "Sparse ② 모델링 — 손해 = 덩어리마다 양 끝 칸을 통째로 가져오는 것 → 가져오는 바이트를 (c + g)로 셈",
             "칸 하나 = g (메모리가 한 번에 읽어 오는 최소 크기 · GPU 32 B · SSD 4 KB) · c = 덩어리 크기 (한 번에 이어 읽는 크기)")
    # ---- 왼쪽: 무슨 손해인가
    f.rect(40, 116, 960, 464, "#ffffff", "#dfe2ec", 14, 1.6)
    pw = mr.text_w("무슨 손해인가", 13) + 22
    f.rect(60, 134, pw, 26, DONE_C, "none", 13)
    f.text(60 + pw / 2, 152, "무슨 손해인가", 13, "middle", 800, "#ffffff")
    f.text(72 + pw, 153, "메모리는 칸(g) 단위로만 읽어 옴 — 덩어리가 칸 중간에서 시작 · 끝나도 그 칸을 통째로", 15, weight=700)
    x = 70
    for lab, col in (("필요한 바이트", NEED_C), ("같이 가져와서 버리는 바이트", WASTE_C), ("안 읽음", IDLE_C)):
        f.rect(x, 182, 18, 18, col, "#c9ccd6" if col == IDLE_C else "none", 3, 1)
        f.text(x + 26, 197, lab, 14, color=MU)
        x += 26 + mr.text_w(lab, 14) + 30
    n, w, h = 28, 30.7, 40
    rows = [("연속 읽기 (Full · 색인 키)", "아주 긴 덩어리 1개 → 버리는 끝자락은 무시할 만함", [(0.5, 27.0)]),
            ("토큰 단위로 흩어짐 (DSA)", "덩어리마다 양 끝 칸 → 평균 g만큼 더 가져옴", [(1.4, 3.3), (10.7, 3.3), (19.6, 3.3)]),
            ("블록 단위로 흩어짐 (3.3)", "같은 바이트를 큰 덩어리로 → 끝자락 수가 줄어듦", [(7.6, 9.9)])]
    for k, (name, note, chunks) in enumerate(rows):
        y = 242 + k * 122
        f.text(70, y, name, 15.5, weight=800)
        f.text(70 + n * w, y, note, 13.5, "end", 700, MISS_C if k == 1 else MU)
        cell_row(f, 70, y + 14, n, w, h, chunks)
        if k == 1:                                      # 덩어리 하나 = c + 양 끝 자투리
            s0, c0 = chunks[0]
            xa, xb, yb = 70 + math.floor(s0) * w, 70 + math.ceil(s0 + c0) * w, y + 14 + h + 8
            f.line(xa + 1, yb, xa + 1, yb + 7, MISS_C, 1.8)
            f.line(xa + 1, yb + 7, xb - 1, yb + 7, MISS_C, 1.8)
            f.line(xb - 1, yb, xb - 1, yb + 7, MISS_C, 1.8)
            f.text(xb + 10, yb + 12, "가져오는 칸 = c + 양 끝 자투리 (자투리 합은 평균 g)", 13, weight=800, color=MISS_C)
    # ---- 오른쪽: 어떻게 반영하나
    X0, X1 = 1040, 1720
    f.rect(X0, 116, X1 - X0, 464, "#ffffff", "#dfe2ec", 14, 1.6)
    pw = mr.text_w("어떻게 반영하나", 13) + 22
    f.rect(X0 + 20, 134, pw, 26, DONE_C, "none", 13)
    f.text(X0 + 20 + pw / 2, 152, "어떻게 반영하나", 13, "middle", 800, "#ffffff")

    def pill(y, t, note):
        w_ = mr.text_w(t, 13) + 20
        f.rect(X0 + 24, y - 18, w_, 24, "#e8eefb", "none", 12)
        f.text(X0 + 24 + w_ / 2, y - 1, t, 13, "middle", 800, DONE_C)
        f.text(X0 + 36 + w_, y, note, 13.5, weight=600, color=MU)

    pill(200, "① 간단히", "숫자 하나 · 덩어리 크기 · 기기와 무관")
    f.text(X0 + 34, 242, "흩어진 바이트 ÷ (BW · η)", 18, weight=800)
    f.text(X0 + 34, 270, "버리는 몫을 따로 안 세고 η 하나로 뭉뚱그림", 13.5, weight=600, color=MU)
    f.line(X0 + 24, 294, X1 - 24, 294, mr.GRID, 1.4)
    pill(328, "② 최소 읽기 단위", "기기 스펙 g 하나")
    f.rect(X0 + 22, 348, X1 - X0 - 44, 38, HL, HL_S, 8, 1.4)
    f.text(X0 + 34, 374, "덩어리 하나 = c + g 바이트로 셈   →   η = c ÷ (c + g)", 17.5, weight=800)
    sc = 380 / 4752                                         # 바이트 → px (두 줄 같은 축)
    for i, (dev, g) in enumerate((("GPU · g 32 B", 32), ("SSD · g 4 KB", 4096))):
        y = 412 + i * 48
        f.text(X0 + 34, y + 21, dev, 14.5, weight=800)
        bx = X0 + 160
        f.rect(bx, y, 656 * sc, 30, NEED_C, "none", 3)
        f.text(bx + 656 * sc / 2, y + 20, "c 656 B", 12, "middle", 800, "#ffffff")
        f.rect(bx + 656 * sc, y, max(g * sc, 3), 30, WASTE_C, "none", 3)
        if g > 1000:
            f.text(bx + 656 * sc + g * sc / 2, y + 20, "g 4 KB를 더 가져옴", 12.5, "middle", 800, MISS_C)
        f.text(bx + 656 * sc + max(g * sc, 3) + 14, y + 21, f"η {656 / (656 + g):.2f}", 15, weight=800,
               color=MISS_C if g > 1000 else DONE_C)
    f.rect(X0, 514, X1 - X0, 50, DONE_C, "none", 25)
    f.text((X0 + X1) / 2, 545, "새 항 없음 — 가져오는 바이트를 (c + g)로 세는 것뿐", 16, "middle", 800, "#ffffff")
    mr.takeaway(f, 626, "덩어리(c)가 칸(g)보다 훨씬 크면 손해가 거의 없음 — GPU의 DSA 1줄(656 B)은 5%, 칸이 큰 SSD는 7배를 가져옴",
                "같은 바이트라도 덩어리를 키우면(블록 단위) 끝자락 수가 줄어 손해가 작아짐")
    mr.save(f)


# ------------------------------------------------------------------ s3 블록 vs 토큰
def s3():
    f = frame("s3-block", "Sparse ③ 블록 vs 토큰 — b가 색인 바이트를 줄이고 덩어리를 키움 (KV 바이트는 그대로)",
              "b = 고르는 단위의 토큰 수 (토큰 단위 b = 1 · 그림은 b = 4) · 읽는 예산 k토큰은 같다고 가정")
    sparse_left(f, "block")
    tag(f, 204, 352, "(T ÷ b)·r_I", READ_C)
    tag(f, 710, 352, "k·r · 덩어리 b·r", READ_C)
    formula(f, "t ≈ max( (T÷b)·r_I ÷ BW + k·r ÷ (BW·η(b·r)) , F ÷ P )",
            [("색인: T·r_I → (T ÷ b)·r_I", READ_C, True),
             ("덩어리: r → b·r  (η가 좋아짐)", READ_C, True),
             ("KV 바이트 k·r는 그대로 (예산 고정)", MU, False)],
            ("저장량 M = T·r + (T ÷ b)·r_I", "색인 키 저장도 b분의 1"),
            "새 항 없음 — 파라미터 b가 바이트와 η를 같이 바꿈",
            "b = 1 토큰 단위(DSA) · b = 4 QSA · b = page 크기에 전부 고르면 Full — 같은 식에서 b만 바꿔 비교")
    mr.save(f)


# ------------------------------------------------------------------ s3b b 하나가 바꾸는 곳 (블록 그림)
IDX_C, IDX_L = "#f6b08f", "#fde3d6"


def s3b():
    f = mr.Fig("s3b-block", W, 652)
    mr.title(f, "Sparse ③ 모델링 — b 하나가 세 곳을 같이 바꿈: 색인 키 수 · top-k 후보 · 덩어리 크기 (KV 읽기 바이트는 그대로)",
             "칸 하나 = 토큰 1개 · b = 고르는 단위의 토큰 수 (그림은 b = 4) · 읽는 예산은 둘 다 8줄로 같음")
    # ---- 왼쪽: 같은 8줄을 토큰으로 vs 블록으로
    f.rect(40, 116, 960, 436, "#ffffff", "#dfe2ec", 14, 1.6)
    pw = mr.text_w("무엇이 바뀌나", 13) + 22
    f.rect(60, 134, pw, 26, DONE_C, "none", 13)
    f.text(60 + pw / 2, 152, "무엇이 바뀌나", 13, "middle", 800, "#ffffff")
    f.text(72 + pw, 153, "같은 예산(8줄)을 토큰 하나씩 고를 때 vs 4토큰 블록으로 고를 때", 15, weight=700)
    x = 70
    for lab, col in (("읽는 색인 키", IDX_C), ("고른 KV 줄", READ_C), ("안 읽는 KV 줄", "#eceef4")):
        f.rect(x, 180, 18, 18, col, "#c9ccd6" if col == "#eceef4" else "none", 3, 1)
        f.text(x + 26, 195, lab, 14, color=MU)
        x += 26 + mr.text_w(lab, 14) + 30
    n, w, h, cx = 32, 24, 28, 186

    def cells(y, k, fill_fn, outline_blocks=0):
        for i in range(k):
            f.rect(cx + i * w + 1, y, w - 2, h, fill_fn(i), "none", 3)
        if outline_blocks:
            for bi in range(k // outline_blocks):
                f.raw(f'<rect x="{cx + bi * outline_blocks * w - 1.5:.1f}" y="{y - 3}" width="{outline_blocks * w + 3:.1f}" '
                      f'height="{h + 6}" rx="5" fill="none" stroke="#8a90a2" stroke-width="1.4"/>')

    tok_sel = (1, 5, 6, 11, 17, 22, 26, 30)
    blk_sel = (1, 5)
    groups = [("토큰 단위 (b = 1)", 32, lambda i: READ_C if i in tok_sel else "#eceef4", 0,
               "색인 키 T개 · top-k 후보 T개 · 1줄(r)씩 8번 따로 읽음", MU),
              ("블록 단위 (b = 4)", 8, lambda i: READ_C if i // 4 in blk_sel else "#eceef4", 4,
               "색인 키 T/4개 · top-k 후보 T/4개 · 4줄(4r)씩 2번 이어 읽음 — 같은 8줄", DONE_C)]
    for g, (name, nkey, kv_fill, ob, note, ncol) in enumerate(groups):
        y = 232 + g * 158
        f.text(70, y, name, 15.5, weight=800)
        f.text(70, y + 38, "색인 키", 13.5, weight=700, color=MU)
        cells(y + 18, nkey, lambda i: IDX_C)
        if nkey < n:
            f.text(cx + nkey * w + 12, y + 38, f"← 키 수 4분의 1", 13.5, weight=800, color=DONE_C)
        f.text(70, y + 80, "KV", 13.5, weight=700, color=MU)
        cells(y + 60, n, kv_fill, ob)
        f.text(70, y + 118, note, 13.5, weight=700, color=ncol)
    # ---- 오른쪽: 식에서 바뀌는 곳
    X0, X1 = 1040, 1720
    f.rect(X0, 116, X1 - X0, 436, "#ffffff", "#dfe2ec", 14, 1.6)
    pw = mr.text_w("식에서 바뀌는 곳", 13) + 22
    f.rect(X0 + 20, 134, pw, 26, DONE_C, "none", 13)
    f.text(X0 + 20 + pw / 2, 152, "식에서 바뀌는 곳", 13, "middle", 800, "#ffffff")
    c1, c2, c3 = X0 + 34, X0 + 176, X0 + 430
    f.text(c1, 198, "무엇", 13, weight=700, color=MU)
    f.text(c2, 198, "토큰 → 블록", 13, weight=700, color=MU)
    f.text(c3, 198, "효과", 13, weight=700, color=MU)
    rows = [("색인 바이트", "T·r_I → (T÷b)·r_I", "b분의 1", True, INK),
            ("top-k 후보", "T → T÷b", "top-k 시간 ↓ (3.4)", True, INK),
            ("덩어리", "r → b·r", "η 0.95 → 0.99 (GPU)", True, INK),
            ("KV 읽기", "k·r → k·r", "그대로", False, INK),
            ("고르는 위치", "k곳 → k÷b곳", "정확도 (시뮬레이터 밖)", False, MU)]
    for i, (a, b, c, hl, col) in enumerate(rows):
        y = 240 + i * 50
        if hl:
            f.rect(X0 + 20, y - 26, X1 - X0 - 40, 40, HL, HL_S, 8, 1.4)
        f.text(c1, y, a, 15, weight=800, color=col)
        f.text(c2, y, b, 16, weight=800, color=col)
        f.text(c3, y, c, 14, weight=700, color=MU if not hl else DONE_C)
    f.rect(X0, 484, X1 - X0, 50, DONE_C, "none", 25)
    f.text((X0 + X1) / 2, 515, "새 항 없음 — 파라미터 b 하나", 16, "middle", 800, "#ffffff")
    mr.takeaway(f, 600, "128K · DSA 차원에서 b = 4면 색인 읽기 17.3 → 4.3 MB인데 η는 0.95 → 0.99 — GPU에서 블록의 이득은 대부분 색인 · top-k 쪽",
                "블록 키 1개가 토큰 키(132 B)와 같은 크기라고 가정 · 실제 블록 키 크기는 모델마다 다름 (QSA는 256 B)")
    mr.save(f)


# ------------------------------------------------------------------ s4 top-k
def s4():
    ds = rf.dsa_terms()
    f = frame("s4-topk", "Sparse ④ top-k — 바이트 · FLOP로 안 잡혀서 max 밖에 더하는 새 항",
              "op로 나누면 시간 = op마다의 식을 더함 (앞 op가 끝나야 다음 op 시작) · 숫자 = 128K · 요청 1개")
    sparse_left(f, "topk", hl_op="top-k")
    tag(f, 436, 580, "행 수 = 요청 수 · 계산량 ≈ 0", MISS_C, "middle", 13)
    formula(f, "t = t색인 + t top-k + t골라읽기",
            [("t색인 = max( T·r_I ÷ BW , F색인 ÷ P_FP8 )", READ_C, False),
             ("t top-k = max( 행 지연 , 행 수 × T ÷ 처리량 )", MISS_C, True),
             ("t골라읽기 = max( k·r ÷ (BW·η) , F ÷ P )", READ_C, False),
             (f"top-k 예측 {ds['t2'] * 1e6:.1f} µs vs 측정 15 µs (예전 V4 경로, 층당)", MU, False)],
            ("저장량 M = T·(r + r_I)  (그대로)", "top-k는 저장량과 무관"),
            "새 항 있음 — top-k는 측정으로 정하는 식",
            "요청이 적으면 행이 적어 SM 대부분이 놂 → '행 하나를 끝까지 처리하는 지연'이 시간을 정함")
    mr.save(f)


# ------------------------------------------------------------------ s4b top-k: 행 수가 시간을 정함 (SM 칸 그림)
def card(f, x0, x1, y0, y1, pill, title=None):
    f.rect(x0, y0, x1 - x0, y1 - y0, "#ffffff", "#dfe2ec", 14, 1.6)
    pw = mr.text_w(pill, 13) + 22
    f.rect(x0 + 20, y0 + 18, pw, 26, DONE_C, "none", 13)
    f.text(x0 + 20 + pw / 2, y0 + 36, pill, 13, "middle", 800, "#ffffff")
    if title:
        f.text(x0 + 32 + pw, y0 + 37, title, 15, weight=700)


def sm_grid(f, x0, y0, busy, color, cols=22, rows=6, s=17, gap=2):
    for i in range(cols * rows):
        r_, c_ = divmod(i, cols)
        f.rect(x0 + c_ * (s + gap), y0 + r_ * (s + gap), s, s, color if i < busy else "#eceef4", "none", 3)


def s4b():
    ds = rf.dsa_terms()
    f = mr.Fig("s4b-topk", W, 610)
    mr.title(f, "Sparse ④ 모델링 — top-k 시간은 바이트가 아니라 '행' 수가 정함: 행이 적으면 지연, 많으면 처리량",
             "행 = 따로 처리할 수 있는 일 = 요청 수 (× 고르는 그룹 수) · 칸 하나 = SM 1개 (H200 132개) · 숫자 = 128K")
    # ---- 왼쪽: 무엇이 시간을 정하나
    card(f, 40, 1000, 116, 524, "무엇이 시간을 정하나", "한 행(점수 T개)은 여러 번 훑고 단계마다 맞춰야 해서 SM 몇 개로만 처리됨")
    for x0, head, busy, l1, l2 in ((70, "요청 1개 → 행 1개", 4, "SM 4개만 일하고 나머지는 놂", "시간 = 행 하나를 끝까지 처리하는 지연"),
                                   (540, "요청 64개 → 행 64개", 132, "행이 많아 SM이 다 참", "시간 = 행 수 × 후보 수 ÷ 처리량")):
        f.text(x0, 200, head, 15.5, weight=800)
        sm_grid(f, x0, 214, busy, PINK)
        f.text(x0, 358, l1, 13.5, weight=700, color=MU)
        f.text(x0, 384, l2, 14.5, weight=800, color=DONE_C)
    f.line(60, 408, 980, 408, mr.GRID, 1.4)
    f.text(70, 436, "식으로 세면 vs 실제", 14, weight=800)
    sc = 540 / 15e-6
    for i, (lab, t, col, note) in enumerate((("식 (점수 읽기 · 위치 쓰기 ÷ BW)", ds["t2"], READ_C, f"{ds['t2'] * 1e6:.1f} µs"),
                                             ("참고 측정 (요청 1개 · 후보 T/4)", 15e-6, PINK, "≈ 15 µs"))):
        y = 452 + i * 34
        f.text(70, y + 18, lab, 13, weight=700, color=MU)
        f.rect(310, y + 2, max(t * sc, 3), 22, col, "none", 3)
        f.text(310 + max(t * sc, 3) + 10, y + 19, note, 14, weight=800, color=col)
    # ---- 오른쪽: 식에서
    X0, X1 = 1040, 1720
    card(f, X0, X1, 116, 524, "식에서")
    f.text(X0 + 34, 196, "op를 나눠 더함", 13.5, weight=800, color=MU)
    x = X0 + 34
    for t, w, col in (("색인 점수", 180, TEAL), ("top-k", 110, PINK), ("골라 읽기", 180, TEAL)):
        f.rect(x, 210, w, 32, col, "none", 6)
        f.text(x + w / 2, 231, t, 13.5, "middle", 800, "#ffffff")
        x += w + 8
    f.text(X0 + 34, 270, "앞 op 결과(점수 · 위치)를 기다려야 다음 op 시작 → 시간은 더함", 13.5, weight=600, color=MU)
    f.text(X0 + 34, 314, "t = t색인 + t top-k + t골라읽기", 18, weight=800)
    f.rect(X0 + 20, 338, X1 - X0 - 40, 40, HL, HL_S, 8, 1.4)
    f.text(X0 + 34, 364, "t top-k = max( 행 하나 지연 ,  행 수 × 후보 수 ÷ 처리량 )", 16.5, weight=800)
    f.text(X0 + 34, 406, "두 값은 top-k 커널을 행 수 · 후보 수를 바꿔 재서 얻음", 13.5, weight=600, color=MU)
    f.text(X0 + 34, 430, "후보 수 = T (토큰 단위) 또는 T ÷ b (블록 단위, 3.3)", 13.5, weight=600, color=MU)
    f.rect(X0, 456, X1 - X0, 50, DONE_C, "none", 25)
    f.text((X0 + X1) / 2, 487, "새 항 — max 밖에 더하는 측정 식", 16, "middle", 800, "#ffffff")
    mr.takeaway(f, 570, "요청이 적을 때 top-k는 바이트가 아니라 '행 하나 지연'이 정함 — 후보가 더 적은 조건의 측정인데도 식의 100배 넘게 걸림")
    mr.save(f)


# ------------------------------------------------------------------ 칸 그림 공통 (linear도 씀)
def hw_box(f, x0, x1, y, lines):
    """HW 값 상자 — 기기 스펙에서 오는 값."""
    f.rect(x0, y, x1 - x0, 30 + 26 * len(lines), "#f3f6fc", "none", 10)
    f.text(x0 + 16, y + 24, "HW 값 (기기 스펙)", 13.5, weight=800, color=MU)
    for i, t in enumerate(lines):
        f.text(x0 + 16, y + 52 + 26 * i, t, 15, weight=800)


def answer(f, x0, x1, y, t):
    f.rect(x0, y, x1 - x0, 48, DONE_C, "none", 24)
    f.text((x0 + x1) / 2, y + 30, t, 15.5, "middle", 800, "#ffffff")


# ------------------------------------------------------------------ s5 prefill
def s5():
    pf = rf.dsa_prefill()
    f = frame("s5-prefill", "Sparse ⑤ prefill — 같은 op 3개, 새 토큰이 T개라 색인 점수가 T²로 커짐",
              "DSA · prompt 128K · 요청 1개 · 층 1개 · 시간 = 계산 항 roofline 예측 (prefill은 세 op 모두 계산이 정함)")
    sparse_left(f, "store", hl_op=("색인 점수", "top-k"))
    tag(f, 204, 352, "T·r_I (새 토큰 T개가 같이 씀)", READ_C)
    tag(f, 860, 352, "토큰마다 k줄", READ_C)
    tag(f, 185, 580, "점수 T × T/2개", MISS_C, "middle", 13)
    tag(f, 436, 580, "행 T개", MISS_C, "middle", 13)
    tag(f, 686, 580, "T × k줄", READ_C, "middle", 13)
    formula(f, "t = t색인 + t top-k + t골라읽기",
            [("F색인 = 2·H_I·d_I × (새 토큰 T × 앞 토큰 T/2)", rf.CMP_C, True),
             ("top-k 행 수 = 새 토큰 T개 → 처리량 항 (3.4)", MISS_C, True),
             ("F골라읽기 = 2·H·(d_qk + d_v) × (새 토큰 T × k)", rf.CMP_C, False),
             (f"128K: 색인 {pf['ti'] * 1e3:.0f} ms · 골라 읽기 {pf['ta'] * 1e3:.0f} ms (Full {pf['tf'] * 1e3:.0f} ms)", MU, False)],
            ("저장량 M = T·(r + r_I)  (decode와 같음)", "prefill이 끝나면 색인 키 · KV를 모두 남겨 decode가 씀"),
            "새 항 없음 — '새 토큰 수'만 1 → T",
            "prefill은 새 토큰이 T개라 색인 점수가 T²로 커짐 — 128K에서 골라 읽기 attention과 비슷한 크기")
    mr.save(f)


# ------------------------------------------------------------------ s5b '새 토큰 수' 하나 (점수 칸 그림)
def s5b():
    pf, cross = rf.dsa_prefill(), rf.dsa_cross()
    f = mr.Fig("s5b-prefill", W, 760)
    mr.title(f, "Sparse ⑤ 모델링 — '새 토큰 수' 하나: decode는 1개, prefill은 T개 → 색인 점수가 T개에서 T × T/2개로",
             "칸 하나 = 색인 점수 1개 (새 토큰 × 앞 토큰 한 쌍) · 진한 칸 = 그 토큰이 고른 위치 · 숫자 = 128K · 요청 1개 · 층 1개")
    # ---- 왼쪽: decode 1행 vs prefill 삼각형
    card(f, 40, 1000, 116, 664, "무엇이 다른가", "새 토큰마다 decode와 같은 일 — 자기 앞 토큰 중에서 따로 고름")
    x = 70
    for lab, col in (("색인 점수", IDX_L), ("고른 위치 (k개)", READ_C)):
        f.rect(x, 182, 18, 18, col, "none", 3)
        f.text(x + 26, 197, lab, 14, color=MU)
        x += 26 + mr.text_w(lab, 14) + 30
    n, s, y0 = 16, 14, 252
    rng = random.Random(7)
    f.text(70, 236, "decode — 새 토큰 1개", 15.5, weight=800)
    dsel = {2, 6, 11, 15}
    for j in range(n):
        f.rect(70 + j * s, y0, s - 2, s - 2, READ_C if j in dsel else IDX_L, "none", 2)
    f.text(70, y0 + 48, "점수 T개 · 행 1개", 14, weight=700, color=MU)
    f.text(70, y0 + 74, "시간: 색인 읽기(메모리) · top-k 지연", 14, weight=800, color=DONE_C)
    px = 540
    f.text(px, 236, "prefill — 새 토큰 T개 (행 하나 = 새 토큰 하나)", 15.5, weight=800)
    for i in range(n):
        pick = set(range(i + 1)) if i < 3 else set(rng.sample(range(i + 1), 3))
        for j in range(i + 1):
            f.rect(px + j * s, y0 + i * s, s - 2, s - 2, READ_C if j in pick else IDX_L, "none", 2)
    f.text(px + n * s + 14, y0 + (n - 1) * s + 11, "← 맨 아래 행 = decode 1스텝", 13, weight=700, color=MU)
    f.text(px, y0 + n * s + 26, "점수 T × T/2개 · 행 T개", 14, weight=700, color=MU)
    f.text(px, y0 + n * s + 52, "시간: 계산 (색인 · 골라 읽기)", 14, weight=800, color=DONE_C)
    f.line(60, 542, 980, 542, mr.GRID, 1.4)
    f.text(70, 572, f"층 1개 계산 시간 (prompt 128K)", 14, weight=800)
    sc, bx = 600 / pf["tf"], 200
    f.text(70, 604, "Full MLA", 14, weight=700, color=MU)
    f.rect(bx, 590, pf["tf"] * sc, 20, rf.CMP_C, "none", 3)
    f.text(bx + pf["tf"] * sc + 10, 605, f"{pf['tf'] * 1e3:.0f} ms", 14, weight=800)
    f.text(70, 640, "DSA", 14, weight=700, color=MU)
    wi, wa = pf["ti"] * sc, pf["ta"] * sc
    f.rect(bx, 626, wi, 20, IDX_C, "none", 3)
    f.rect(bx + wi, 626, wa, 20, TEAL, "none", 3)
    tot = pf["ti"] + pf["ta"]
    f.text(bx + wi + wa + 10, 641, f"색인 {pf['ti'] * 1e3:.0f} + 골라 읽기 {pf['ta'] * 1e3:.0f} = {tot * 1e3:.0f} ms (Full의 {tot / pf['tf']:.0%})",
           14, weight=800, color=DONE_C)
    # ---- 오른쪽: 식에서
    X0, X1 = 1040, 1720
    card(f, X0, X1, 116, 664, "식에서")
    f.text(X0 + 34, 200, "새 토큰 수가 들어가는 곳", 13.5, weight=800, color=MU)
    for i, t in enumerate(("F색인 = 2·H_I·d_I × 새 토큰 수 × 평균 앞 토큰 수",
                           "F골라읽기 = 2·H·(d_qk + d_v) × 새 토큰 수 × k",
                           "top-k 행 수 = 새 토큰 수 × 요청 수")):
        f.text(X0 + 34, 238 + i * 36, t, 16, weight=800)
    f.rect(X0 + 20, 334, X1 - X0 - 40, 40, HL, HL_S, 8, 1.4)
    f.text(X0 + 34, 360, "새 토큰 수: decode 1 · prefill T · 추측 디코딩 draft + 1", 16, weight=800)
    f.text(X0 + 34, 404, "prefill은 행이 T개라 top-k는 처리량 항이 정함 (3.4)", 13.5, weight=600, color=MU)
    f.text(X0 + 34, 430, f"색인은 T², 골라 읽기는 T·k에 비례 → 약 {cross / 1e4:.0f}만 토큰에서 같아짐", 13.5, weight=600, color=MU)
    hw_box(f, X0 + 20, X1 - 20, 452, ["FP8 · BF16 tensor core 피크", "top-k 처리량 (측정, 3.4와 같은 값)"])
    answer(f, X0, X1, 584, "새 항 없음 — 파라미터 '새 토큰 수' 하나")
    mr.takeaway(f, 706, "prefill에서는 색인 점수가 T²로 커져 128K에서 골라 읽기 attention과 비슷해짐 — 문맥이 더 길면 색인이 더 큼",
                "계산 항 roofline 예측 (색인 FP8 · 골라 읽기 BF16) · Full MLA prefill은 KV를 펼쳐 head별로 계산 (d_qk 192 · d_v 128)")
    mr.save(f)


ALL = (s0, s1, s2, s2b, s3, s3b, s4, s4b, s5, s5b)

if __name__ == "__main__":
    only = sys.argv[1:]
    for g in ALL:
        if not only or g.__name__ in only:
            g()
