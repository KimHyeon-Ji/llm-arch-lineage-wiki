"""sparse-attention-tensor-dataflow-claude.md 그림 (입문판) — t01 ~ t08 + 자세히 그림 (t05b · t06b · t06c · t07a ~ t07d · t08b).

  python make_tensor_figures.py        → 이 폴더에 t01 ~ t08 (*.svg · *.png, PNG는 headless Chrome 2배)
  python make_tensor_figures.py t05    → 이름에 t05가 들어간 그림만

글은 적게: 그림에는 텐서 이름 · 크기 · 일하는 유닛만 적고, 설명은 본문에 둠.
틀 (t04 ~ t08 공통): 맨 위 단계 지도 (지금 단계 = 검정) · 위 띠 = 메모리 (HBM) · 아래 띠 = 칩 (SM)
  · 띠 사이 화살표 = 메모리 읽기 · 쓰기 · 알약 = 일하는 유닛 (검정 = 행렬 · 흰색 = 벡터 · 회색 = 스칼라)
수치: DSA (DeepSeek-V3.2) · decode 1스텝 · 층 1개 · 요청 1개 · 문맥 128K (T = 131,072)
  KV 행 656 B (값 FP8 512 + scale 16 + RoPE BF16 128) · 색인 키 행 132 B (FP8 128 + scale 4)
  가중치 ① 85 MB · ⑥ 134 MB · ② 색인 키 17.3 MB · ③ 점수 0.5 MB · ④ KV 1.34 MB (2,048행) · 페이지 64토큰
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_figures import (Fig, arrow, save, text_w, INK, MUTED, AXIS, BOX, BOX_E,  # noqa: E402
                          MEM, MEM_L, CMP, CMP_L, IDX, IDX_L, CVT, GRAY_L, GRAY_M)

WHITE = "#ffffff"
WG = "#8b90a0"                       # 가중치 · 입력
RP = "#a9c8f0"                       # RoPE (연한 파랑)
CVT_T = "#8a5d00"                    # scale 글자
BAD, BAD_L = "#d6453d", "#fbe1df"    # 기다림 · 병목
GOOD, GOOD_L = "#1a9a6c", "#dcf3e9"
WARN, WARN_L = "#b88700", "#fdf3cf"
HL, HL_E = "#fff2a8", "#d9b400"      # 읽는 방식이 바뀐 단계 (노랑)
MEMBAND, MEMBAND_E = "#eef4fc", "#c9dcf5"
GG = 7                               # 줄임표 틈


# ---------------------------------------------------------------- 기본 도구
def title2(f, t, sub=None):
    f.text(40, 50, t, 27, weight=700)
    if sub:
        f.text(40, 82, sub, 16, color=MUTED)


def shade(i, j):
    return .25 + .6 * (((i * 7 + j * 13) % 11) / 10)


def cells(f, x, y, r, c, color, cs=12, a=.85, fn=None, div_c=None, gap_r=None, frame=True):
    """r × c 칸. fn(i, j) → 진하기 또는 (색, 진하기). gap_r = 그 번호 앞에 ⋮. 반환 = (폭, 높이)."""
    w = c * cs
    h = r * cs + (GG if gap_r else 0)
    if frame:
        f.rect(x - 2.5, y - 2.5, w + 5, h + 5, WHITE, GRAY_M, 3, 1.1)
    out = []
    for i in range(r):
        yy = y + i * cs + (GG if gap_r and i >= gap_r else 0)
        for j in range(c):
            xx = x + j * cs
            al = fn(i, j) if fn else a
            col = color
            if isinstance(al, tuple):
                col, al = al
            if al <= 0:
                continue
            out.append(f'<rect x="{xx + .5:.1f}" y="{yy + .5:.1f}" width="{cs - 1}" height="{cs - 1}" rx="1.5" '
                       f'fill="{col}" fill-opacity="{al:.2f}"/>')
    f.raw("".join(out))
    if gap_r:
        f.text(x + w / 2, y + gap_r * cs + GG / 2 + 4, "⋮", 12, "middle", 700, MUTED)
    if div_c:
        f.line(x + div_c * cs, y - 2.5, x + div_c * cs, y + h + 2.5, INK, 1.4)
    return w, h


def unit(f, x, y, s, kind="mat", anchor="start", size=15):
    """유닛 알약. y = 글자 기준선. mat = 행렬 (검정) · vec = 벡터 (흰색) · sca = 스칼라 (회색). 반환 = 폭."""
    pad = 10
    w = text_w(s, size) + 2 * pad
    x0 = x if anchor == "start" else x - w / 2 if anchor == "middle" else x - w
    h = size + 13
    fill, stroke, col = {"mat": (INK, INK, WHITE), "vec": (WHITE, INK, INK), "sca": (GRAY_L, GRAY_M, INK)}[kind]
    f.rect(x0, y - size - 4, w, h, fill, stroke, h / 2, 1.6)
    f.text(x0 + w / 2, y, s, size, "middle", 700, col)
    return w


def badge(f, x, y, s, fill, stroke, color, anchor="start", size=14.5):
    """작은 표지 (기다림 등). y = 글자 기준선. 반환 = 폭."""
    pad = 10
    w = text_w(s, size) + 2 * pad
    x0 = x if anchor == "start" else x - w / 2 if anchor == "middle" else x - w
    f.rect(x0, y - size - 5, w, size + 13, fill, stroke, 7, 1.6)
    f.text(x0 + w / 2, y, s, size, "middle", 700, color)
    return w


def stag(f, x, y, i, s, size=18):
    """단계 표지 = 검은 동그라미 번호 + 굵은 이름 (dataflow-claude.md 그림과 같은 모양)."""
    f.rect(x, y - 18, 24, 24, INK, rx=12)
    f.text(x + 12, y - 1, str(i), 14.5, "middle", 700, WHITE)
    f.text(x + 32, y, s, size, weight=700)


def dimh(f, x1, x2, y, label, color=MUTED, size=14):
    f.line(x1, y, x2, y, color, 1.4)
    for x, d in ((x1, 1), (x2, -1)):
        f.raw(f'<polygon points="{x:.1f},{y:.1f} {x + 7 * d:.1f},{y - 4:.1f} {x + 7 * d:.1f},{y + 4:.1f}" '
              f'fill="{color}"/>')
    f.text((x1 + x2) / 2, y - 7, label, size, "middle", 600, color)


def lab(f, cx, y, name, sub=None, color=INK, size=16, anchor="middle"):
    f.text(cx, y, name, size, anchor, 700, color)
    if sub:
        f.text(cx, y + 20, sub, 14, anchor, 400, MUTED)


def route(f, pts, color=INK, sw=1.8, dash=None):
    for a, b in zip(pts[:-2], pts[1:-1]):
        f.line(a[0], a[1], b[0], b[1], color, sw, dash)
    arrow(f, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color, sw, dash)


def xfer(f, x, y1, y2, s, color, side="right", sw=3.0, size=16, ly=None):
    """메모리 ↔ 칩 화살표 + 글자. ly = 글자 기준선 (없으면 화살표 가운데)."""
    arrow(f, x, y1, x, y2, color, sw)
    tx = x + 12 if side == "right" else x - 12
    ty = ly if ly is not None else (y1 + y2) / 2 + 6
    f.text(tx, ty, s, size, "start" if side == "right" else "end", 700, color)


# ---------------------------------------------------------------- 단계 지도 · 띠
STAGES = ["① 투영", "② 색인 점수", "③ top-k", "④ KV 읽기", "⑤ attention", "⑥ 출력 투영"]
GROUP = ["n", "s", "s", "r", "n", "n"]          # n = dense와 같음 · s = sparse가 더함 · r = 읽는 방식이 바뀜
PALE = {"n": (BOX, BOX_E), "s": (IDX_L, "#9fdcc3"), "r": (HL, HL_E)}


def stage_map(f, y, cur):
    """맨 위 단계 지도. 지금 단계 = 검정. ②→③ · ③→④ 화살표 = 빨강 (앞 단계가 끝나야 시작)."""
    gap = 26
    w = (f.w - 80 - gap * 5) / 6
    for i, s in enumerate(STAGES):
        x = 40 + i * (w + gap)
        if i == cur:
            f.rect(x, y, w, 34, INK, INK, 17, 1.5)
            f.text(x + w / 2, y + 22.5, s, 15, "middle", 700, WHITE)
        else:
            fill, stroke = PALE[GROUP[i]]
            f.rect(x, y, w, 34, fill, stroke, 17, 1.2)
            f.text(x + w / 2, y + 22.5, s, 15, "middle", 500, MUTED)
        if i < 5:
            red = i in (1, 2)
            arrow(f, x + w + 4, y + 17, x + w + gap - 3, y + 17, BAD if red else AXIS, 2.2 if red else 1.6)



def traits(f, items):
    """단계의 성격 띠 (그림 맨 아래 4칸) = (이름, 값). 디바이스와 상관없이 정해지는 값."""
    y = f.h - 8
    gap = 14
    w = (f.w - 80 - gap * (len(items) - 1)) / len(items)
    for i, (k, v) in enumerate(items):
        x = 40 + i * (w + gap)
        f.rect(x, y, w, 64, WHITE, BOX_E, 10, 1.4)
        f.text(x + 16, y + 24, k, 13, color=MUTED)
        f.text(x + 16, y + 49, v, 14.5, weight=700)
    f.h = y + 64 + 26


def frame(name, ttl, sub, cur, mh, ch, gap=84, w=1200):
    """단계 그림 틀. 반환 = (Fig, 메모리 띠 위, 칩 띠 위)."""
    my = 160
    cy = my + mh + gap
    f = Fig(name, w, cy + ch + 26)
    title2(f, ttl, sub)
    stage_map(f, 102, cur)
    f.rect(40, my, w - 80, mh, MEMBAND, MEMBAND_E, 14, 1.5)
    f.text(60, my + 30, "메모리 (칩 밖)", 17, weight=700, color=MEM)
    f.rect(40, cy, w - 80, ch, BOX, BOX_E, 14, 1.5)
    f.text(60, cy + 30, "칩", 17, weight=700, color=INK)
    return f, my, cy


# ---------------------------------------------------------------- t01 KV 행
def t01_row():
    f = Fig("t01-row", 1200, 432)
    title2(f, "KV 행 = 토큰 1개의 KV — 새 토큰이 올 때마다 1행씩 늘어남",
           "DSA (DeepSeek-V3.2) · 층 1개 · 칸 수는 줄여 그림")
    cs, R = 18, 9
    kx, ky = 150, 172
    cells(f, kx, ky, R, 18, MEM, cs=cs, gap_r=3, div_c=16,
          fn=lambda i, j: 1.0 if i == R - 1 else (.5 if j < 16 else .28))
    ix = kx + 18 * cs + 18
    cells(f, ix, ky, R, 4, IDX, cs=cs, gap_r=3, fn=lambda i, j: 1.0 if i == R - 1 else .5)
    dimh(f, kx, kx + 18 * cs, ky - 14, "576개")
    dimh(f, ix, ix + 4 * cs, ky - 14, "128개")
    ny = ky + (R - 1) * cs + GG                 # 새 행의 위
    f.rect(kx - 5, ny - 4, ix + 4 * cs - kx + 10, cs + 8, "none", BAD, 5, 2.4)
    for i, s in ((0, "토큰 0"), (1, "토큰 1"), (2, "토큰 2")):
        f.text(kx - 14, ky + i * cs + 13.5, s, 14, "end", 400, MUTED)
    f.text(kx - 14, ny + 14, "새 토큰", 15, "end", 700, BAD)
    lab(f, kx + 9 * cs, ny + cs + 40, "KV cache (층 1개)", "토큰마다 1행 · 128K면 131,072행", MEM)
    lab(f, ix + 2 * cs, ny + cs + 40, "색인 키", "토큰마다 1행", IDX)
    # 새 행을 펼친 모습
    bx, bw = 690, 466
    f.line(ix + 4 * cs + 6, ny + cs / 2, 652, ny + cs / 2, BAD, 2, "5 4")
    f.line(658, 188, 658, 372, MUTED, 1.6)
    f.line(658, 188, 668, 188, MUTED, 1.6)
    f.line(658, 372, 668, 372, MUTED, 1.6)
    v, s, r = (512 / 656 * bw, 16 / 656 * bw, 128 / 656 * bw)
    f.text(bx, 206, "KV 행 1개 = 656 B", 18, weight=700, color=MEM)
    f.rect(bx, 218, v, 44, MEM, rx=4)
    f.rect(bx + v, 218, s, 44, CVT, rx=0)
    f.rect(bx + v + s, 218, r, 44, RP, rx=4)
    f.text(bx + v / 2, 246, "값 512개", 16, "middle", 700, WHITE)
    f.text(bx + v + s + r / 2, 245.5, "RoPE 64개", 13.5, "middle", 700, INK)
    f.text(bx + v + s / 2, 207, "scale 16 B", 13.5, "middle", 700, CVT_T)
    f.text(bx + v / 2, 284, "512 B", 14.5, "middle", 400, MUTED)
    f.text(bx + v + s + r / 2, 284, "128 B", 14.5, "middle", 400, MUTED)
    v2, s2 = 128 / 656 * bw, 4 / 656 * bw
    f.text(bx, 318, "색인 키 행 1개 = 132 B", 18, weight=700, color=IDX)
    f.rect(bx, 330, v2, 38, IDX, rx=4)
    f.rect(bx + v2, 330, s2, 38, CVT, rx=0)
    f.text(bx + v2 / 2, 354, "값 128개", 13.5, "middle", 700, WHITE)
    f.text(bx + v2 + s2 + 12, 354, "+ scale 4 B  ·  KV 행의 약 5분의 1", 14, color=MUTED)
    save(f)


# ---------------------------------------------------------------- t02 메모리와 칩
def t02_hw():
    f = Fig("t02-hw", 1200, 448)
    title2(f, "하드웨어는 두 곳 — 데이터가 있는 메모리, 계산하는 칩",
           "어느 디바이스든 같은 틀 · 디바이스마다 부르는 이름과 개수만 다름")
    f.rect(40, 118, 350, 300, MEM_L, "#b9d3f3", 16, 1.6)
    f.text(215, 164, "메모리", 26, "middle", 700)
    f.text(215, 190, "(칩 밖 · HBM 등)", 16, "middle", 400, MUTED)
    for k, (c, s) in enumerate(((MEM, "KV cache"), (IDX, "색인 키"), (WG, "가중치"))):
        y = 216 + k * 62
        f.rect(75, y, 280, 48, WHITE, "#c9dcf5", 10, 1.2)
        f.rect(95, y + 16, 16, 16, c, rx=3)
        f.text(124, y + 30, s, 17, weight=700)
    arrow(f, 402, 246, 556, 246, MEM, 4)
    f.text(479, 232, "읽기", 17, "middle", 700, MEM)
    f.text(479, 274, "복사 장치가 옮김", 13.5, "middle", 400, MUTED)
    arrow(f, 556, 316, 402, 316, CMP, 2.4)
    f.text(479, 342, "쓰기", 15, "middle", 700, CMP)
    f.rect(568, 118, 592, 300, BOX, BOX_E, 16, 1.6)
    f.text(596, 160, "칩", 26, weight=700)
    f.text(632, 160, "(같은 구성의 코어가 여러 개)", 16, color=MUTED)
    f.rect(596, 190, 210, 200, WHITE, BOX_E, 12, 1.4)
    f.text(701, 262, "버퍼", 20, "middle", 700)
    f.text(701, 286, "(칩 안 SRAM)", 14, "middle", 400, MUTED)
    f.text(701, 326, "가져온 데이터를", 14.5, "middle")
    f.text(701, 348, "잠깐 두는 곳", 14.5, "middle")
    units = [("행렬 유닛", "", "행렬곱만 아주 빠르게", INK, INK, WHITE, "#c9ccd6", "#e9eaef"),
             ("벡터 유닛", "", "exp · 최댓값 · 비교 · 형식 변환", WHITE, INK, INK, MUTED, INK),
             ("스칼라 유닛", "", "주소 계산 · 복사 명령 · 반복 제어", GRAY_L, GRAY_M, INK, MUTED, INK)]
    for k, (n, g, d, fill, st, col, mcol, dcol) in enumerate(units):
        y = 190 + k * 70
        f.rect(850, y, 290, 60, fill, st, 12, 1.6)
        f.text(870, y + 26, n, 17, weight=700, color=col)
        f.text(870 + text_w(n, 17) + 8, y + 26, g, 13.5, color=mcol)
        f.text(870, y + 48, d, 14.5, color=dcol)
        arrow(f, 810, y + 30, 846, y + 30, AXIS, 1.8)
    save(f)


# ---------------------------------------------------------------- t03 전체 흐름
def t03_map():
    f = Fig("t03-map", 1320, 500)
    title2(f, "DSA decode 1스텝 — 단계마다 하드웨어가 하는 일",
           "층 1개 · 요청 1개 · 문맥 128K · 큰 숫자 = 그 단계가 메모리에서 읽는 양")
    x, ly = 40, 120
    for fill, st, s in ((IDX_L, IDX, "sparse가 더한 단계"), (HL, HL_E, "읽는 방식이 바뀐 단계")):
        f.rect(x, ly - 14, 28, 18, fill, st, 5, 1.6)
        f.text(x + 36, ly, s, 14.5)
        x += 36 + text_w(s, 14.5) + 26
    arrow(f, x, ly - 5, x + 30, ly - 5, BAD, 2.6)
    f.text(x + 40, ly, "앞 단계가 끝나야 시작", 14.5)
    x += 40 + text_w("앞 단계가 끝나야 시작", 14.5) + 30
    for kind, s in (("mat", "행렬"), ("vec", "벡터"), ("sca", "스칼라")):
        x += unit(f, x, ly, s, kind, size=13.5) + 8
    f.text(x + 2, ly, "= 일하는 유닛", 14.5)
    cw, gap, x0 = 182, 30, 40
    names = ["투영", "색인 점수", "top-k", "KV 읽기", "attention", "출력 투영"]
    does = ["입력 × 가중치", "색인 q × 색인 키", "상위 2,048개 고르기", "고른 행만 가져오기", "QKᵀ · softmax · PV", "출력 × 가중치"]
    reads = [("가중치", "85 MB", WG), ("색인 키 전부", "17.3 MB", IDX), ("점수", "0.5 MB", CMP),
             ("고른 KV만 (흩어 읽기)", "1.34 MB", MEM), None, ("가중치", "134 MB", WG)]
    us = [[("mat", "행렬")], [("mat", "행렬"), ("vec", "벡터")], [("vec", "벡터"), ("sca", "스칼라")],
          [("sca", "스칼라"), ("vec", "벡터")], [("mat", "행렬"), ("vec", "벡터")], [("mat", "행렬")]]
    for i in range(6):
        x = x0 + i * (cw + gap)
        cx = x + cw / 2
        g = GROUP[i]
        fill, st = {"n": (BOX, BOX_E), "s": (IDX_L, IDX), "r": (HL, HL_E)}[g]
        f.rect(x, 142, cw, 84, fill, st, 12, 1.6 if g != "n" else 1.3)
        stag(f, x + 16, 174, i + 1, names[i])
        f.text(x + 16, 206, does[i], 14.5)
        if i < 5:
            red = i in (1, 2)
            arrow(f, x + cw + 4, 184, x + cw + gap - 3, 184, BAD if red else AXIS, 2.8 if red else 1.8)
        f.rect(x, 242, cw, 178, WHITE, BOX_E, 12, 1.3)
        if i in (0, 5):
            cells(f, cx - 49.5, 276, 6, 9, WG, cs=11, a=.5)
        elif i == 1:
            cells(f, cx - 16.5, 258, 9, 3, IDX, cs=11, a=.9)
        elif i == 2:
            cells(f, cx - 66, 302, 1, 12, CMP, cs=11, fn=shade)
        elif i == 3:
            cells(f, cx - 33, 258, 9, 6, MEM, cs=11, fn=lambda r, c: .95 if r in (1, 4, 7) else .12)
        if reads[i]:
            n, s, c = reads[i]
            f.text(cx, 386, n, 14.5, "middle")
            f.text(cx, 411, s, 20, "middle", 700, c)
        else:
            f.text(cx, 318, "메모리 읽기 없음", 15, "middle", 700, MUTED)
            f.text(cx, 342, "(④가 칩으로 넘김)", 14, "middle", 400, MUTED)
        ws = [text_w(s, 14) + 20 for _, s in us[i]]
        ux = cx - (sum(ws) + 8 * (len(ws) - 1)) / 2
        for (kind, s), w in zip(us[i], ws):
            unit(f, ux, 462, s, kind, size=14)
            ux += w + 8
    save(f)


# ---------------------------------------------------------------- t04 ① 투영
def t04_proj():
    f, my, cy = frame("t04-proj", "① 투영 — 가중치를 읽어 쿼리를 만들고, 새 행 2개를 저장함",
                      "DSA · 층 1개 · 새 토큰 1개 · ⑥ 출력 투영도 같은 모양 (가중치 134 MB 읽기)", 0, 172, 222)
    gy = my + 52
    f.text(250, gy - 12, "가중치", 16, weight=700, color=WG)
    cells(f, 250, gy, 7, 12, WG, cs=13, a=.5)
    f.text(620, gy - 12, "KV cache", 16, weight=700, color=MEM)
    cells(f, 620, gy, 7, 14, MEM, cs=13, fn=lambda i, j: 1.0 if i == 6 else .3)
    f.text(900, gy - 12, "색인 키", 16, weight=700, color=IDX)
    cells(f, 900, gy, 7, 4, IDX, cs=13, fn=lambda i, j: 1.0 if i == 6 else .3)
    f.text(620 + 182 + 12, gy + 88, "새 1행", 14.5, weight=700, color=BAD)
    f.text(900 + 52 + 12, gy + 88, "새 1행", 14.5, weight=700, color=BAD)
    # 칩
    cells(f, 90, cy + 112, 1, 12, WG, cs=13, a=.7)
    lab(f, 168, cy + 156, "입력 x", "새 토큰 1개")
    arrow(f, 252, cy + 118, 294, cy + 118, INK, 1.8)
    unit(f, 328, cy + 128, "행렬", "mat", "middle")
    xfer(f, 328, gy + 96, cy + 100, "읽기 85 MB", WG, ly=my + 220)
    px = 360
    outs = [(cy + 56, 3, 10, CMP, 1.0), (cy + 108, 2, 5, IDX, .9), (cy + 147, 1, 10, MEM, 1.0), (cy + 181, 1, 4, IDX, 1.0)]
    for (y, r, c, col, a) in outs:
        cells(f, 452, y, r, c, col, cs=11, a=a)
        arrow(f, px, cy + 118, 446, y + r * 11 / 2, INK, 1.4)
    f.text(576, cy + 78, "쿼리 q → ⑤", 15, weight=700, color=CMP)
    f.text(521, cy + 125, "색인 q → ②", 15, weight=700, color=IDX)
    route(f, [(566, cy + 152.5), (711, cy + 152.5), (711, gy + 96)], MEM, 2.6)
    route(f, [(500, cy + 186.5), (926, cy + 186.5), (926, gy + 96)], IDX, 2.6)
    f.text(723, my + 216, "KV 행 쓰기 656 B", 15, weight=700, color=MEM)
    f.text(938, my + 216, "색인 키 행 쓰기 132 B", 15, weight=700, color=IDX)
    traits(f, [('메모리 → 칩 (읽기)', '가중치 85 MB · 이어서'), ('칩 → 메모리 (쓰기)', '새 행 788 B'), ('읽은 1 B당 계산', '약 2번 × 요청 수'), ('나눠 맡기', '나눠도 합칠 일 없음')])
    save(f)


# ---------------------------------------------------------------- t05 ② 색인 점수
def t05_index():
    f, my, cy = frame("t05-index", "② 색인 점수 — 색인 키를 64행씩 연속으로 읽어, 토큰마다 점수 1개를 만듦",
                      "DSA · 문맥 128K = 64행 묶음 2,048개 · 묶음마다 같은 일을 반복 (코어 여러 개가 나눠 맡음)", 1, 168, 238)
    ty = my + 74
    f.text(80, ty - 14, "색인 키 — 전부 읽음 (17.3 MB)", 16, weight=700, color=IDX)
    for t in range(16):
        x = 80 + t * 36 + (14 if t >= 12 else 0)
        hi = t == 5
        f.rect(x, ty, 30, 56, IDX if hi else IDX_L, IDX, 4, 2 if hi else 1.1)
    f.text(80 + 12 * 36 + 2, ty + 34, "…", 15, "middle", 700, MUTED)
    f.text(275, ty + 78, "64행", 14.5, "middle", 700, IDX)
    f.text(760, ty - 14, "점수 [T] — 토큰마다 1개", 16, weight=700, color=CMP)
    cells(f, 760, ty + 20, 1, 30, CMP, cs=12, fn=lambda i, j: .95 if 12 <= j < 18 else .18)
    # 칩
    top = cy + 66
    cells(f, 80, top, 8, 8, IDX, cs=13, a=.9)
    lab(f, 132, top + 134, "색인 q", "head 64개 · 계속 둠", IDX)
    f.text(204, top + 60, "×", 22, "middle", 700)
    cells(f, 223, top, 8, 8, IDX, cs=13, a=.42)
    lab(f, 275, top + 134, "색인 키 64행", "방금 읽음", IDX)
    xfer(f, 275, ty + 86, top - 8, "64행씩 연속 읽기", IDX)
    f.text(363, top + 60, "=", 22, "middle", 700)
    unit(f, 363, top + 100, "행렬", "mat", "middle", 14)
    cells(f, 400, top, 8, 8, CMP, cs=13, fn=shade)
    lab(f, 452, top + 134, "head별 점수", "64 head × 64토큰", CMP)
    arrow(f, 512, top + 52, 548, top + 52, INK, 1.8)
    w = unit(f, 552, top + 58, "ReLU · head 합", "vec")
    arrow(f, 556 + w, top + 52, 882, top + 52, INK, 1.8)
    cells(f, 888, top + 46, 1, 8, CMP, cs=13, fn=shade)
    lab(f, 940, top + 86, "점수 64개", None, CMP)
    xfer(f, 940, top + 40, ty + 38, "쓰기", CMP)
    traits(f, [('메모리 → 칩 (읽기)', '색인 키 17.3 MB · 이어서'), ('칩 → 메모리 (쓰기)', '점수 0.5 MB (33분의 1)'), ('읽은 1 B당 계산', '약 124번 (head 64개)'), ('나눠 맡기', '토큰마다 따로 · 합칠 일 없음')])
    save(f)


# ---------------------------------------------------------------- t06 ③ top-k
def t06_topk():
    f, my, cy = frame("t06-topk", "③ top-k — 점수 131,072개 중 큰 2,048개의 위치를 고름",
                      "DSA · 정렬하지 않고 개수를 세어 기준값을 찾음 · 행렬 유닛은 쓰지 않음", 2, 150, 290)
    ty = my + 76
    f.text(80, ty - 14, "점수 131,072개 (②가 씀)", 16, weight=700, color=CMP)
    cells(f, 80, ty, 1, 34, CMP, cs=12,
          fn=lambda i, j: .95 if j in (5, 17, 26, 30) else .15 + .35 * (((j * 7) % 9) / 8))
    badge(f, 80, ty + 50, "②가 다 끝나야 시작", BAD_L, BAD, BAD)
    f.text(800, ty - 14, "고른 위치 2,048개 → ④", 16, weight=700, color=IDX)
    cells(f, 800, ty, 1, 16, IDX, cs=14, a=.9)
    # 칩: 히스토그램
    base = cy + 236
    hs = [40, 88, 140, 168, 160, 128, 92, 60, 36, 20, 11, 6]
    f.text(110, cy + 62, "점수 구간별 개수", 15, weight=700)
    for k, h in enumerate(hs):
        x = 110 + k * 38
        sel = k >= 10
        f.rect(x, base - h, 30, h, CMP if sel else CMP_L, CMP, 3, 1.2)
    f.line(104, base, 570, base, MUTED, 1.4)
    f.text(110, base + 24, "점수 낮음", 14, color=MUTED)
    f.text(566, base + 24, "점수 높음", 14, "end", 400, MUTED)
    tx = 110 + 10 * 38 - 4
    f.line(tx, cy + 70, tx, base + 6, BAD, 2.2, "6 4")
    f.text(tx + 8, cy + 84, "기준값", 15, weight=700, color=BAD)
    f.text(tx + 8, cy + 104, "큰 쪽부터 2,048개째", 13.5, color=BAD)
    xfer(f, 300, ty + 18, cy + 40, "읽기 (여러 번 훑음)", CMP)
    ux = 640
    ux += unit(f, ux, cy + 150, "벡터", "vec") + 8
    unit(f, ux, cy + 150, "스칼라", "sca")
    arrow(f, 592, cy + 166, 836, cy + 166, INK, 1.8)
    cells(f, 842, cy + 159, 1, 10, IDX, cs=14, a=.9)
    lab(f, 912, cy + 200, "고른 위치", "기준값보다 큰 점수", IDX)
    xfer(f, 912, cy + 153, ty + 20, "쓰기 8 KB", IDX, ly=my + 206)
    traits(f, [('메모리 → 칩 (읽기)', '점수 0.5 MB · 여러 번'), ('칩 → 메모리 (쓰기)', '위치 8 KB'), ('읽은 1 B당 계산', '1번 안팎 (비교 · 세기)'), ('나눠 맡기', '점수 전체를 봐야 함')])
    save(f)


# ---------------------------------------------------------------- t07 ④ 고른 KV 읽기
def t07_gather():
    f, my, cy = frame("t07-gather", "④ 고른 KV 읽기 — 주소를 만들고, 흩어진 656 B 행을 64개씩 모아 옴",
                      "DSA · 고른 행 2,048개 = 64행 묶음 32개 · KV cache는 64토큰 페이지로 흩어져 저장됨", 3, 220, 214)
    ty = my + 76
    f.text(80, ty - 14, "고른 위치 (③)", 16, weight=700, color=IDX)
    for k, s in enumerate(("165", "3,018", "…")):
        f.rect(80, ty + k * 32, 96, 26, IDX_L, IDX, 6, 1.3)
        f.text(128, ty + k * 32 + 18.5, s, 15, "middle", 700, IDX)
    badge(f, 80, ty + 128, "③이 끝나야 시작", BAD_L, BAD, BAD)
    f.text(250, ty - 14, "페이지 표", 16, weight=700)
    cells(f, 250, ty, 4, 2, WG, cs=22, a=.35)
    f.text(440, ty - 14, "KV cache — 64토큰 페이지 여러 개", 16, weight=700, color=MEM)
    sel = {0: [2], 2: [1, 6], 3: [4], 5: [7], 6: [3], 7: [0, 5]}
    hits = []
    for p in range(8):
        px = 440 + p * 88
        f.rect(px, ty, 78, 112, WHITE, "#b9d3f3", 6, 1.3)
        for r in range(10):
            yy = ty + 7 + r * 10.2
            on = r in sel.get(p, [])
            f.rect(px + 7, yy, 64, 6.5, MEM if on else MEM_L, rx=2)
            if on:
                hits.append((px + 39, yy + 6.5))
    # 칩
    top = cy + 40
    unit(f, 100, cy + 106, "주소 계산", "sca")
    f.text(100, cy + 136, "토큰 번호 → 페이지 → 주소", 14, color=MUTED)
    arrow(f, 128, ty + 140, 128, cy + 82, AXIS, 1.8)
    arrow(f, 272, ty + 92, 176, cy + 82, AXIS, 1.8)
    arrow(f, 194, cy + 100, 590, cy + 100, INK, 1.8)
    f.text(392, cy + 90, "주소 → 복사 명령", 14, "middle", 400, MUTED)
    n = len(hits)
    for k, (hx, hy) in enumerate(hits):
        ex = 612 + k * (144 / (n - 1))
        arrow(f, hx, hy + 2, ex, top - 4, MEM, 1.6)
    f.text(900, my + 270, "656 B씩 흩어 읽기", 16, weight=700, color=MEM)
    cells(f, 600, top, 8, 14, MEM, cs=12,
          fn=lambda i, j: (CVT, .95) if j == 11 else ((RP, .95) if j >= 12 else (MEM, .9)))
    lab(f, 684, top + 128, "모인 64행 (FP8)", None, MEM)
    arrow(f, 774, top + 48, 806, top + 48, INK, 1.8)
    w = unit(f, 810, top + 54, "FP8 → BF16", "vec")
    arrow(f, 814 + w, top + 48, 962, top + 48, INK, 1.8)
    cells(f, 968, top, 8, 14, MEM, cs=12, fn=lambda i, j: (RP, .95) if j >= 12 else (MEM, .9))
    lab(f, 1052, top + 128, "K 타일 (BF16)", "→ ⑤", MEM)
    traits(f, [('메모리 → 칩 (읽기)', 'KV 1.34 MB · 흩어서'), ('칩 → 메모리 (쓰기)', '없음 (칩 안에서 ⑤로)'), ('읽은 1 B당 계산', '거의 없음 (주소 · 변환)'), ('나눠 맡기', '타일마다 따로')])
    save(f)


# ---------------------------------------------------------------- t08 ⑤ attention
def t08_attn():
    f, my, cy = frame("t08-attn", "⑤ attention — Q와 출력은 칩에 두고, 64행 타일마다 계산함",
                      "DSA · 고른 2,048행 = 타일 32개 · QKᵀ → softmax → PV", 4, 110, 250, gap=78)
    f.text(250, my + 64, "이 단계는 메모리를 읽지 않음 — KV 타일은 ④가 칩에 넘겨줌", 15, color=MUTED)
    f.text(865, my + 48, "출력", 16, weight=700, color=CMP)
    cells(f, 865, my + 60, 1, 12, CMP, cs=14, a=.9)
    top = cy + 60
    cells(f, 80, top, 10, 12, CMP, cs=11, a=.85)
    lab(f, 146, top + 140, "Q", "칩에 계속 둠", CMP)
    f.text(232, top + 62, "×", 22, "middle", 700)
    cells(f, 252, top, 10, 5, MEM, cs=11, a=.85)
    lab(f, 279, top + 140, "K 타일", "64행", MEM)
    arrow(f, 279, cy - 54, 279, top - 6, MEM, 2.4, "6 4")
    f.text(291, cy - 18, "④가 넘김 · 32번", 15, weight=700, color=MEM)
    f.text(342, top + 62, "=", 22, "middle", 700)
    unit(f, 342, top + 110, "행렬", "mat", "middle", 14)
    cells(f, 377, top, 10, 5, CMP, cs=11, fn=shade)
    lab(f, 404, top + 140, "점수", None, CMP)
    arrow(f, 438, top + 55, 464, top + 55, INK, 1.8)
    w = unit(f, 468, top + 61, "최댓값 · exp", "vec")
    arrow(f, 472 + w, top + 55, 613, top + 55, INK, 1.8)
    cells(f, 617, top, 10, 5, CMP, cs=11, fn=lambda i, j: .15 + .5 * (((i * 3 + j * 5) % 7) / 6))
    lab(f, 644, top + 140, "확률", None, CMP)
    f.text(694, top + 62, "×", 22, "middle", 700)
    cells(f, 714, top + 28, 5, 10, MEM, cs=11, a=.85)
    lab(f, 769, top + 140, "V 타일", "K 타일과 같은 데이터", MEM)
    f.text(859, top + 62, "=", 22, "middle", 700)
    unit(f, 859, top + 110, "행렬", "mat", "middle", 14)
    cells(f, 894, top, 10, 10, CMP, cs=11, a=.9)
    lab(f, 949, top + 140, "출력 누적", "칩에 계속 둠", CMP)
    xfer(f, 949, top - 6, my + 80, "32타일 뒤 1번 쓰기", CMP)
    traits(f, [('메모리 → 칩 (읽기)', '없음 (④가 넘김)'), ('칩 → 메모리 (쓰기)', '출력 128 KB'), ('읽은 1 B당 계산', '약 425번 (q head 128개)'), ('나눠 맡기', '타일 결과를 합쳐야 함')])
    save(f)


# ================================================================ 자세히 그림 (t05b · t06b · t06c · t07a ~ t07d · t08b)
def rect_a(f, x, y, w, h, color, a=1.0, rx=2.0, stroke="none", sw=1.2):
    f.raw(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{color}" '
          f'fill-opacity="{a:.2f}" stroke="{stroke}" stroke-width="{sw}"/>')


def brace(f, x1, x2, y, label=None, color=MUTED, size=14.5, down=True, weight=600):
    """범위 괄호. down=True면 y에서 아래로 꺾음 · 글자는 괄호 아래."""
    d = 8 if down else -8
    f.line(x1, y, x1, y + d, color, 1.5)
    f.line(x2, y, x2, y + d, color, 1.5)
    f.line(x1, y + d, x2, y + d, color, 1.5)
    if label:
        f.text((x1 + x2) / 2, y + d + (20 if down else -8), label, size, "middle", weight, color)


SUB4 = ["④-1 위치 → 행 번호", "④-2 주소 · scale", "④-3 모아 읽기", "④-4 변환 · 넘기기"]


def sub_map(f, y, labels, cur):
    """④ 자세히 그림의 맨 위 지도. 지금 단계 = 검정 · 나머지 = 노랑 (④ 색)."""
    gap = 30
    n = len(labels)
    w = (f.w - 80 - gap * (n - 1)) / n
    for i, s in enumerate(labels):
        x = 40 + i * (w + gap)
        if i == cur:
            f.rect(x, y, w, 34, INK, INK, 17, 1.5)
            f.text(x + w / 2, y + 22.5, s, 15, "middle", 700, WHITE)
        else:
            f.rect(x, y, w, 34, HL, HL_E, 17, 1.2)
            f.text(x + w / 2, y + 22.5, s, 15, "middle", 500, MUTED)
        if i < n - 1:
            arrow(f, x + w + 4, y + 17, x + w + gap - 3, y + 17, AXIS, 1.6)


def frame_sub(name, ttl, sub, cur, mh, ch, gap=84, w=1200):
    """④ 자세히 그림 틀 = frame과 같고, 맨 위 지도만 ④-1 ~ ④-4."""
    my = 160
    cy = my + mh + gap
    f = Fig(name, w, cy + ch + 26)
    title2(f, ttl, sub)
    sub_map(f, 102, SUB4, cur)
    f.rect(40, my, w - 80, mh, MEMBAND, MEMBAND_E, 14, 1.5)
    f.text(60, my + 30, "메모리 (칩 밖)", 17, weight=700, color=MEM)
    f.rect(40, cy, w - 80, ch, BOX, BOX_E, 14, 1.5)
    f.text(60, cy + 30, "칩", 17, weight=700, color=INK)
    return f, my, cy


def card2(f, x, y, w, h, head, line=None, color=INK, fill=WHITE, stroke=BOX_E, size=16):
    """작은 카드: 굵은 제목 1줄 + 보조 1줄."""
    f.rect(x, y, w, h, fill, stroke, 10, 1.5)
    f.text(x + w / 2, y + 30, head, size, "middle", 700, color)
    if line:
        f.text(x + w / 2, y + 54, line, 13.5, "middle", 400, MUTED)


# ---------------------------------------------------------------- t05b ② 나눠 맡기
def t05b_split():
    f, my, cy = frame("t05b-index-split", "② 나눠 맡기 — 코어 여러 개가 색인 키를 구간으로 나눠, 동시에 계산함",
                      "요청 1개 · 문맥 128K · 구간끼리 합칠 일이 없음 · 칸 수는 줄여 그림", 1, 150, 290, gap=72)
    W, n = 236, 14
    segs = [70, 326, 582, 890]
    names = ["코어 0", "코어 1", "코어 2", "마지막 코어"]
    f.text(200, my + 30, "색인 키 131,072행", 16, weight=700, color=IDX)
    by = my + 84
    cw = W / n
    for k, sx in enumerate(segs):
        for p in range(n):
            a = 1.0 if (k == 0 and p == 0) else .45
            rect_a(f, sx + p * cw, by, cw - 1.6, 40, IDX, a, 2)
    f.text(segs[2] + W + 36, by + 26, "…", 18, "middle", 700, MUTED)
    brace(f, segs[0], segs[0] + cw - 1.6, by - 6, None, IDX, down=False)
    f.text(segs[0], by - 22, "64행 = 페이지 1개 (복사 1번)", 14.5, weight=700, color=IDX)
    # 칩: 코어 상자
    bty = cy + 48
    off, step, bw = 50, 44, 40
    for k, sx in enumerate(segs):
        arrow(f, sx + W / 2, by + 46, sx + W / 2, bty - 6, IDX, 2.2)
        f.rect(sx, bty, W, 136, WHITE, BOX_E, 12, 1.4)
        f.text(sx + 14, bty + 26, names[k], 15, weight=700)
        for j in range(3):
            rx = sx + off + j * step
            for p in range(6):
                rect_a(f, rx + p * (bw / 6), bty + 44, bw / 6 - 1, 22, IDX, .85, 1)
            f.rect(sx + off + (j + 1) * step, bty + 82, bw, 22, INK, rx=4)
        if k == 0:
            f.text(sx + 14, bty + 61, "읽기", 13.5, color=MUTED)
            f.text(sx + 14, bty + 99, "계산", 13.5, color=MUTED)
            arrow(f, sx + off, bty + 120, sx + off + 2 * step + bw, bty + 120, AXIS, 1.4)
            f.text(sx + off + 2 * step + bw + 6, bty + 125, "시간", 13, color=MUTED)
    f.text(segs[2] + W + 36, bty + 74, "…", 18, "middle", 700, MUTED)
    f.text(segs[0] + W / 2 + 12, by + 76, "자기 구간만 읽음", 14, weight=700, color=IDX)
    brace(f, segs[0], segs[3] + W, bty + 150, "모든 코어가 동시에 — 각자 자기 구간을 앞에서부터", INK, 15, weight=700)
    # 범례
    lx, ly = 300, bty + 222
    for p in range(6):
        rect_a(f, lx + p * 4.4, ly - 13, 3.6, 16, IDX, .85, 1)
    f.text(lx + 34, ly, "읽기 = 페이지 단위로 복사", 14)
    f.rect(lx + 250, ly - 13, 28, 16, INK, rx=3)
    f.text(lx + 286, ly, "계산 = 읽어 둔 페이지 여러 개를 한 번에 곱함 (행렬 유닛)", 14)
    save(f)


# ---------------------------------------------------------------- t06b ③ top-k 예시
def t06b_example():
    f = Fig("t06b-topk-example", 1200, 612)
    title2(f, "③ top-k 예시 — 앞자리로 칸을 나눠 개수를 세고, 경계 칸만 다음 자리로 다시 셈",
           "예: 점수 16개에서 큰 4개 고르기 · 실제로는 점수 131,072개에서 2,048개를 칸 2,048개로 고름")
    scores = [412, 735, 128, 951, 263, 772, 590, 318, 724, 846, 205, 637, 159, 381, 476, 540]
    x0, y0 = 150, 112
    f.text(40, y0 + 23, "점수 16개", 16, weight=700, color=CMP)
    for i, s in enumerate(scores):
        x = x0 + i * 62
        f.rect(x, y0, 56, 34, WHITE, CMP, 6, 1.4)
        f.text(x + 28, y0 + 23, str(s), 15.5, "middle", 600)

    def panel(px, num, head, counts, sel, edge, cum, chips, axis):
        f.rect(px, 168, 550, 420, BOX, BOX_E, 14, 1.3)
        stag(f, px + 20, 204, num, head, 17)
        base = 380
        hx = px + 36
        for b, c in enumerate(counts):
            x = hx + b * 49
            if b in sel:
                fill, st, sw = CMP, CMP, 1.2
            elif b == edge:
                fill, st, sw = HL, HL_E, 2.2
            else:
                fill, st, sw = GRAY_L, GRAY_M, 1.1
            h = c * 34
            if c:
                f.rect(x, base - h, 40, h, fill, st, 3, sw)
                f.text(x + 20, base - h - 8, str(c), 14.5, "middle", 700, INK if b not in sel else CMP)
            f.text(x + 20, base + 21, str(b), 14.5, "middle", 600, MUTED)
        f.line(hx - 6, base, hx + 10 * 49 - 3, base, MUTED, 1.4)
        f.text(hx + 245, base + 44, axis, 14, "middle", 400, MUTED)
        # 비교: 큰 칸부터 누적
        cy_ = 242
        pts = []
        for b, v in cum:
            x = hx + b * 49 + 20
            f.rect(x - 13, cy_ - 13, 26, 26, WHITE, INK, 13, 1.5)
            f.text(x, cy_ + 5.5, str(v), 14, "middle", 700)
            pts.append(x)
        for a, b in zip(pts[:-1], pts[1:]):
            arrow(f, a - 15, cy_, b + 16, cy_, INK, 1.6)
        return base

    b1 = panel(40, 1, "백의 자리로 칸 나누기 → 세기", [0, 2, 2, 2, 2, 2, 1, 3, 1, 1], (8, 9), 7,
               [(9, 1), (8, 2), (7, 5)], None, "백의 자리")
    f.text(76, 278, "비교: 큰 칸부터 더해 4에 닿는 칸 = 경계 칸 (7)", 14, color=INK)
    b2 = panel(610, 2, "경계 칸(7xx)만 십의 자리로 → 세기", [0, 0, 1, 1, 0, 0, 0, 1, 0, 0], (3, 7), None,
               [(7, 1), (3, 2)], None, "십의 자리 (7xx 3개만)")
    f.text(646, 278, "비교: 남은 2개를 더하면 딱 2 → 여기서 끝", 14, color=INK)

    def chip(x, y, s, fill, color, stroke="none"):
        w = text_w(s, 14.5) + 24
        f.rect(x, y, w, 28, fill, stroke, 8, 1.4)
        f.text(x + 12, y + 19.5, s, 14.5, weight=700, color=color)
        return w

    chip(76, 466, "확정 2개: 951 · 846", CMP, WHITE)
    chip(76, 502, "다시 셀 후보 3개: 772 · 735 · 724", HL, INK, HL_E)
    chip(76, 538, "버림 11개", GRAY_L, MUTED)
    chip(646, 466, "확정 2개: 772 · 735", CMP, WHITE)
    chip(646, 502, "버림 1개: 724", GRAY_L, MUTED)
    f.rect(646, 538, 470, 32, INK, rx=8)
    f.text(662, 560, "큰 4개 = 951 · 846 · 772 · 735", 15.5, weight=700, color=WHITE)
    save(f)


# ---------------------------------------------------------------- t06c ③ 하드웨어에서
def t06c_hw():
    f, my, cy = frame("t06c-topk-hw", "③ top-k를 하드웨어에서 — 코어 1개가 칸 세기를 여러 번 반복함 (세기 방식)",
                      "쿼리 1개 = 코어 1개 · 칸 2,048개 · 반복할 때마다 점수를 다시 읽음 · 정렬 · 전용 명령을 쓰는 디바이스도 있음", 2, 128, 300)
    ty = my + 62
    f.text(250, my + 30, "점수 131,072개 (0.5 MB)", 16, weight=700, color=CMP)
    cells(f, 250, ty, 1, 30, CMP, cs=12, fn=lambda i, j: .15 + .5 * (((j * 7) % 9) / 8))
    f.text(860, my + 30, "고른 위치 2,048개 → ④", 16, weight=700, color=IDX)
    cells(f, 860, ty, 1, 16, IDX, cs=14, a=.9)
    # 코어 여러 개
    gx, gy = 70, cy + 58
    for k in range(96):
        r, c = divmod(k, 12)
        f.rect(gx + c * 15, gy + r * 15, 12, 12, INK if k == 0 else GRAY_L, "none", 2)
    f.text(gx + 90, gy + 150, "코어 여러 개 중", 15, "middle", 700)
    f.text(gx + 90, gy + 172, "1개만 일함", 15, "middle", 700)
    # 반복 1번 = 카드 4장
    xs = [290, 508, 726, 944]
    top, w, h = cy + 72, 200, 104
    heads = ["① 칸 번호", "② 세기 (+1)", "③ 기다림", "④ 비교"]
    lines = ["점수의 앞자리 → 0 ~ 2,047", "버퍼 안 칸 2,048개", "코어 안에서 다 셀 때까지", "큰 칸부터 더해 경계 칸 찾기"]
    for k, x in enumerate(xs):
        red = k == 2
        card2(f, x, top, w, h, heads[k], lines[k], BAD if red else INK, BAD_L if red else WHITE,
              BAD if red else BOX_E)
        if k < 3:
            arrow(f, x + w + 4, top + h / 2, xs[k + 1] - 4, top + h / 2, INK, 1.8)
    unit(f, xs[0] + w / 2, top + h - 12, "벡터", "vec", "middle", 13.5)
    unit(f, xs[3] + w / 2, top + h - 12, "벡터 · 스칼라", "vec", "middle", 13.5)
    # 다시 돌기
    lx1, lx2, ly = xs[3] + w / 2, xs[0] + w / 2, top + h + 46
    f.line(lx1, top + h + 6, lx1, ly, INK, 1.8)
    f.line(lx1, ly, lx2, ly, INK, 1.8)
    arrow(f, lx2, ly, lx2, top + h + 8, INK, 1.8)
    f.text((lx1 + lx2) / 2, ly + 26, "경계 칸에 든 점수만 다음 자리로 다시 셈", 15, "middle", 700)
    xfer(f, xs[0] + w / 2, ty + 20, top - 6, "반복마다 읽기", CMP, ly=my + 108)
    xfer(f, xs[3] + 120, top - 6, ty + 20, "경계보다 큰 위치 쓰기", IDX, side="left", ly=my + 108)
    save(f)


# ---------------------------------------------------------------- t07a ④-1 위치 → 행 번호
def t07a_row():
    f, my, cy = frame_sub("t07a-gather-row", "④-1 위치 → 행 번호 — 페이지 표를 찾아, 고른 위치를 KV cache의 행 번호로 바꿈",
                          "고른 위치 2,048개마다 같은 계산 · 나눗셈 · 표 찾기 · 곱셈 = 스칼라 일", 0, 232, 160)
    ty = my + 70
    f.text(80, ty - 14, "고른 위치 (③)", 16, weight=700, color=IDX)
    for k, s_ in enumerate(("165", "3,018", "…")):
        hi = k == 0
        f.rect(80, ty + k * 34, 110, 28, IDX if hi else IDX_L, IDX, 6, 1.4)
        f.text(135, ty + k * 34 + 19.5, s_, 15, "middle", 700, WHITE if hi else IDX)
    # 페이지 표
    px = 470
    f.text(px, ty - 14, "페이지 표 (이 요청)", 16, weight=700)
    rows = [("칸", "페이지 번호"), ("0", "4,210"), ("1", "88"), ("2", "907"), ("⋮", "⋮"), ("47", "12")]
    for k, (a, b) in enumerate(rows):
        y = ty + k * 24
        head, hi = k == 0, k == 3
        if head:
            f.text(px + 28, y + 15, a, 13, "middle", 700, MUTED)
            f.text(px + 105, y + 15, b, 13, "middle", 700, MUTED)
            continue
        f.rect(px, y, 56, 22, HL if hi else GRAY_L, HL_E if hi else GRAY_M, 3, 1.2)
        f.rect(px + 60, y, 90, 22, HL if hi else WHITE, HL_E if hi else GRAY_M, 3, 1.2)
        f.text(px + 28, y + 16, a, 13.5, "middle", 600, MUTED)
        f.text(px + 105, y + 16, b, 13.5, "middle", 700 if hi else 500)
    f.text(900, ty - 14, "행 번호 → ④-2", 16, weight=700, color=MEM)
    for k, s_ in enumerate(("58,085", "778", "…")):
        hi = k == 0
        f.rect(900, ty + k * 34, 110, 28, MEM if hi else MEM_L, MEM, 6, 1.4)
        f.text(955, ty + k * 34 + 19.5, s_, 15, "middle", 700, WHITE if hi else MEM)
    # 칩: 계산 3번
    top, h = cy + 44, 100
    cs = [(80, 260, "165 ÷ 64 = 2 … 37", "칸 2 · 페이지 안 37번째"),
          (420, 260, "표[2] = 907", "칸 2의 페이지 번호"),
          (760, 340, "907 × 64 + 37 = 58,085", "KV cache 전체의 행 번호")]
    for k, (x, w, head, line) in enumerate(cs):
        card2(f, x, top, w, h, head, line)
        if k < 2:
            arrow(f, x + w + 4, top + h / 2, cs[k + 1][0] - 4, top + h / 2, INK, 1.8)
    unit(f, 80 + 130, top + h - 12, "스칼라", "sca", "middle", 13.5)
    unit(f, 760 + 170, top + h - 12, "스칼라", "sca", "middle", 13.5)
    xfer(f, 135, ty + 104, top - 6, "읽기", IDX, ly=my + 268)
    xfer(f, px + 105, ty + 148, top - 6, "표 1칸 읽기", MUTED, ly=my + 268)
    xfer(f, 955, top - 6, ty + 104, "쓰기 (8 KB)", MEM, ly=my + 268)
    save(f)


# ---------------------------------------------------------------- t07b ④-2 주소 · scale
def t07b_addr():
    f, my, cy = frame_sub("t07b-gather-addr", "④-2 주소 · scale — 행 번호를 메모리 주소로 바꾸고, scale을 먼저 읽어 둠",
                          "64행 타일마다 · 다음 타일의 행 번호는 미리 읽어 둠 · 이 일을 맡는 곳은 디바이스마다 다름", 1, 180, 236)
    ty = my + 70
    sx = 250
    f.text(sx, ty - 14, "행 번호 2,048개 (④-1)", 16, weight=700, color=MEM)
    for k in range(10):
        x = sx + k * 34
        a = 1.0 if k == 0 else (.5 if k == 1 else .15)
        rect_a(f, x, ty, 30, 30, MEM, a, 4, MEM, 1.1)
    f.text(sx + 10 * 34 + 8, ty + 21, "… 32개", 14, color=MUTED)
    f.text(sx + 15, ty + 52, "지금", 13.5, "middle", 700, MEM)
    f.text(sx + 49, ty + 52, "다음 (미리 읽음)", 13.5, "start", 400, MUTED)
    # KV 행 1개
    rx, rw = 700, 420
    f.text(rx, ty - 14, "KV cache — 907번 페이지의 37번째 행", 16, weight=700, color=MEM)
    v, s_, r = 512 / 656 * rw, 16 / 656 * rw, 128 / 656 * rw
    f.rect(rx, ty, v, 40, MEM_L, MEM, 4, 1.2)
    f.rect(rx + v, ty, s_, 40, CVT, CVT, 0, 1.2)
    f.rect(rx + v + s_, ty, r, 40, RP, RP, 4, 1.2)
    f.text(rx + v / 2, ty + 26, "값 512 B (④-3이 읽음)", 14.5, "middle", 600, MEM)
    f.text(rx + v + s_ + r / 2, ty + 26, "RoPE", 13.5, "middle", 700)
    f.text(rx + v + s_ / 2, ty + 62, "scale 16 B", 14, "middle", 700, CVT_T)
    # 칩: 주소 계산 (스칼라 일)
    top = cy + 104
    f.text(sx + 36, cy + 64, "64행 모두 같은 계산 — 표를 다시 찾지 않음", 15, weight=700)
    card2(f, sx - 20, top, 236, 64, "행 58,085 ÷ 64", "= 907 (페이지) · 나머지 37 (칸)")
    arrow(f, sx + 220, top + 32, sx + 248, top + 32, INK, 1.8)
    card2(f, sx + 252, top, 380, 64, "주소 = 시작 + 907 × 페이지 크기 + 37 × 656 B", None, size=15)
    unit(f, sx + 252 + 190, top + 100, "스칼라", "sca", "middle", 13.5)
    arrow(f, sx + 636, top + 32, 958, top + 32, INK, 1.8)
    # 버퍼
    bx = 962
    f.rect(bx, top - 30, 170, 124, WHITE, BOX_E, 12, 1.4)
    f.text(bx + 85, top - 4, "버퍼", 16, "middle", 700)
    f.text(bx + 85, top + 22, "주소 64개", 14.5, "middle")
    f.text(bx + 85, top + 44, "scale 64개", 14.5, "middle")
    badge(f, bx + 85, top + 80, "다 찼음 → ④-3", GOOD_L, GOOD, GOOD, "middle", 13.5)
    xfer(f, sx + 15, ty + 60, top - 6, "읽기 (행 번호 64개)", MEM, ly=my + 226)
    xfer(f, rx + v + s_ / 2, ty + 70, top - 36, "scale 읽기", CVT_T, side="left", ly=my + 226)
    save(f)


# ---------------------------------------------------------------- t07c ④-3 모아 읽기
def t07c_copy():
    f, my, cy = frame_sub("t07c-gather-copy", "④-3 복사 명령 — 명령 1개가 옮기는 행이 많을수록, 명령 수가 줄어듦",
                          "64행 타일 1개 기준 · 명령 1개가 옮기는 행 수와 명령을 내는 곳은 디바이스마다 다름", 2, 176, 280)
    ty = my + 50
    f.text(250, my + 30, "KV cache — 64토큰 페이지 여러 개", 16, weight=700, color=MEM)
    sel = {0: [6], 2: [2], 5: [8], 7: [4]}
    hits = []
    for p in range(9):
        px = 250 + p * 98
        f.rect(px, ty, 86, 112, WHITE, "#b9d3f3", 6, 1.3)
        for r in range(10):
            yy = ty + 7 + r * 10.2
            on = r in sel.get(p, [])
            f.rect(px + 7, yy, 72, 6.5, MEM if on else MEM_L, rx=2)
            if on:
                hits.append((px + 43, yy + 6.5))
    top = cy + 50
    # 두 경우: 명령 1개 = 1행 · 명령 1개 = 4행
    lanes = [(top + 40, "명령 1개 = 1행", 16, 12, 4, "명령 64개"),
             (top + 112, "명령 1개 = 4행", 4, 52, 12, "명령 16개")]
    for y, name, n, cw, gap, tot in lanes:
        unit(f, 80, y, name, "sca", "start", 15)
        for k in range(n):
            x = 236 + k * (cw + gap)
            f.rect(x, y - 20, cw, 26, WHITE, INK, 4, 1.4)
            if cw > 20:
                for j in range(4):
                    f.rect(x + 6 + j * 10.5, y - 14, 7, 14, MEM, rx=1.5)
        f.text(500, y - 2, tot, 16, weight=700)
        arrow(f, 590, y - 7, 640, top + 76, INK, 1.6)
    # 복사 장치
    f.rect(644, top + 30, 160, 92, INK, INK, 12, 1.5)
    f.text(724, top + 82, "복사 장치", 17, "middle", 700, WHITE)
    for k, (hx, hy) in enumerate(hits):
        ex = 664 + k * 40
        arrow(f, hx, hy + 2, ex, top + 26, MEM, 1.8)
    arrow(f, 808, top + 76, 860, top + 76, INK, 1.8)
    # 버퍼
    bx = 864
    cells(f, bx, top, 16, 16, MEM, cs=9.5, fn=lambda i, j: .95 if i < 4 else (.35 if i < 8 else 0.08))
    f.text(bx + 76, top + 178, "버퍼 — 64행 타일", 14.5, "middle", 700, MEM)
    f.text(bx + 162, top + 22, "← 온 행", 13.5, color=MEM, weight=700)
    f.text(bx + 162, top + 60, "← 오는 중", 13.5, color=MUTED)
    badge(f, 80, top + 186, "명령을 기다리지 않고 연달아 내면, 여러 행이 동시에 옴", GOOD_L, GOOD, GOOD, size=14)
    save(f)


# ---------------------------------------------------------------- t07d ④-4 변환 · 넘기기
def t07d_convert():
    f, my, cy = frame_sub("t07d-gather-convert", "④-4 변환 · 넘기기 — 형식을 바꿔 타일을 채우고, 버퍼 2개로 계산과 겹침",
                          "FP8 × scale → BF16 = 벡터 일 · 버퍼마다 신호 2개 (다 찼음 · 다 씀) · RoPE는 이미 BF16", 3, 100, 390, gap=72)
    f.text(250, my + 30, "KV cache", 16, weight=700, color=MEM)
    cells(f, 250, my + 50, 2, 30, MEM, cs=12, fn=lambda i, j: .9 if (i * 7 + j * 3) % 11 == 0 else .14)
    top = cy + 54
    # 위: 버퍼 흐름
    f.text(80, top + 8, "원본 버퍼 2개 (FP8)", 14.5, weight=700, color=MEM)
    cells(f, 80, top + 22, 6, 10, MEM, cs=10, a=.9)
    cells(f, 196, top + 22, 6, 10, MEM, cs=10, fn=lambda i, j: .9 if i < 3 else .1)
    xfer(f, 246, my + 82, top + 16, "④-3: 다음 타일이 오는 중", MEM, ly=my + 132, sw=2.4)
    arrow(f, 304, top + 52, 340, top + 52, INK, 1.8)
    w = unit(f, 344, top + 58, "× scale → BF16", "vec")
    arrow(f, 348 + w, top + 52, 520, top + 52, INK, 1.8)
    f.text(524, top + 8, "타일 버퍼 2개 (BF16)", 14.5, weight=700, color=MEM)
    cells(f, 524, top + 22, 6, 12, MEM, cs=10, fn=lambda i, j: (RP, .95) if j >= 10 else (MEM, .9))
    cells(f, 660, top + 22, 6, 12, MEM, cs=10, fn=lambda i, j: (RP, .95) if j >= 10 else (MEM, .9))
    badge(f, 524, top + 112, "다 찼음 →", GOOD_L, GOOD, GOOD, size=13.5)
    badge(f, 640, top + 112, "← 다 씀", GRAY_L, GRAY_M, MUTED, size=13.5)
    arrow(f, 784, top + 52, 840, top + 52, INK, 1.8)
    unit(f, 844, top + 58, "⑤ 행렬 유닛", "mat")
    # 아래: 시간 흐름
    t0, ty0, sw_ = 250, top + 184, 120
    rowsn = [("④-3 복사", MEM, .85), ("④-4 변환", CVT, .9), ("⑤ 계산", INK, 1.0)]
    for r, (s, col, a) in enumerate(rowsn):
        y = ty0 + r * 40
        f.text(t0 - 16, y + 20, s, 14.5, "end", 700)
        for k in range(5 - r if r < 2 else 4):
            x = t0 + (k + r) * sw_
            if x + sw_ - 8 > 1140:
                break
            rect_a(f, x, y, sw_ - 8, 28, col, a, 5)
            f.text(x + (sw_ - 8) / 2, y + 19, f"타일 {k + 1}", 13.5, "middle", 700, WHITE)
    arrow(f, t0, ty0 + 128, 1130, ty0 + 128, AXIS, 1.4)
    f.text(1130, ty0 + 150, "시간", 13.5, "end", 400, MUTED)
    f.rect(t0 + 2 * sw_ - 4, ty0 - 8, sw_, 3 * 40 + 4, "none", BAD, 6, 2.0)
    f.text(t0 + 2.5 * sw_ - 4, ty0 - 18, "같은 시간에 세 일이 함께 돎", 14.5, "middle", 700, BAD)
    save(f)


# ---------------------------------------------------------------- t08b ⑤ 나눠 맡기
def t08b_split():
    f, my, cy = frame("t08b-attn-split", "⑤ 나눠 맡기 — 타일 결과를 합쳐야 해서, 요청이 적으면 나눠 계산한 뒤 다시 합침",
                      "요청 1개 = 64행 타일 32개 · 코어마다 일의 양을 같게 나누는 경우", 4, 128, 268, gap=78)
    f.line(600, my + 12, 600, cy + 256, GRAY_M, 1.4, "5 5")
    # 왼쪽: 요청이 많을 때
    f.text(80, cy + 64, "요청이 코어보다 많을 때", 16, weight=700)
    f.text(80, my + 64, "출력 (요청마다 1개)", 15, weight=700, color=CMP)
    cells(f, 80, my + 78, 1, 26, CMP, cs=14, a=.9)
    rows = [("코어 0", "요청 0"), ("코어 1", "요청 1"), (None, None), ("코어 N", "요청 N")]
    for k, (sm, rq) in enumerate(rows):
        y = cy + 92 + k * 38
        if sm is None:
            f.text(140, y + 18, "⋮", 16, "middle", 700, MUTED)
            continue
        f.text(80, y + 18, sm, 14.5, weight=700)
        for t in range(8):
            rect_a(f, 150 + t * 20, y + 2, 16, 20, MEM, .85, 2)
        f.text(316, y + 18, "… 32개", 13.5, color=MUTED)
        arrow(f, 376, y + 12, 410, y + 12, INK, 1.6)
        rect_a(f, 414, y + 2, 40, 20, CMP, .9, 3)
    f.text(150, cy + 250, "코어마다 요청 1개의 타일 32개를 차례로", 14, color=MUTED)
    xfer(f, 434, cy + 86, my + 98, "다 끝나면 1번 쓰기", CMP, ly=my + 132, sw=2.4)
    # 오른쪽: 요청 1개
    f.text(640, cy + 64, "요청 1개일 때", 16, weight=700)
    f.text(640, my + 64, "부분 출력 32개 (FP32)", 15, weight=700, color=CMP)
    cells(f, 640, my + 78, 1, 12, CMP, cs=14, a=.35)
    f.text(1000, my + 64, "출력", 15, weight=700, color=CMP)
    cells(f, 1000, my + 78, 1, 8, CMP, cs=14, a=.9)
    rows = [("코어 0", "타일 0"), ("코어 1", "타일 1"), (None, None), ("코어 31", "타일 31")]
    for k, (sm, tl) in enumerate(rows):
        y = cy + 92 + k * 38
        if sm is None:
            f.text(700, y + 18, "⋮", 16, "middle", 700, MUTED)
            continue
        f.text(640, y + 18, sm, 14.5, weight=700)
        rect_a(f, 706, y + 2, 16, 20, MEM, .85, 2)
        f.text(732, y + 18, tl, 13.5, color=MUTED)
        arrow(f, 790, y + 12, 820, y + 12, INK, 1.6)
        rect_a(f, 824, y + 2, 40, 20, CMP, .35, 3)
    f.text(706, cy + 250, "예: 타일마다 코어 1개 · 남는 코어는 쉼", 14, color=MUTED)
    xfer(f, 760, cy + 86, my + 98, "쓰기", CMP, side="left", ly=my + 132, sw=2.4)
    # 합치기 (다른 커널)
    ux = 1000
    w = unit(f, ux, cy + 168, "합치기", "vec")
    route(f, [(796, my + 98), (796, my + 118), (1024, my + 118), (1024, cy + 140)], CMP, 2.0, "6 4")
    f.text(1012, my + 160, "다시 읽기", 14, "end", 700, CMP)
    xfer(f, ux + w - 10, cy + 140, my + 98, "", CMP, sw=2.4)
    badge(f, ux + w / 2, cy + 214, "32개가 다 끝나야 시작", BAD_L, BAD, BAD, "middle", 13.5)
    save(f)


ALL = [t01_row, t02_hw, t03_map, t04_proj, t05_index, t06_topk, t07_gather, t08_attn,
       t05b_split, t06b_example, t06c_hw, t07a_row, t07b_addr, t07c_copy, t07d_convert, t08b_split]

if __name__ == "__main__":
    keys = sys.argv[1:]
    for fn in ALL:
        if not keys or any(k in fn.__name__ for k in keys):
            fn()
