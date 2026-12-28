"""sparse-attention-tensor-dataflow-claude.md 그림 (입문판 · 디바이스 공통) — t01 ~ t08 · t05l ~ t08l.
t06b (top-k 세기 예시)는 디바이스별 문서(sparse-attention-device-dataflow-claude.md) 3장 GPU에서 씀.

  python make_tensor_figures.py        → 이 폴더에 전부 (*.svg · *.png, PNG는 headless Chrome 2배)
  python make_tensor_figures.py t05    → 이름에 t05가 들어간 그림만

글은 적게: 그림에는 텐서 이름 · 크기 · 일하는 유닛만 적고, 설명은 본문에 둠.
틀 (t04 ~ t08 공통): 맨 위 단계 지도 (지금 단계 = 검정) · 위 띠 = 메모리 (칩 밖) · 아래 띠 = 칩
  · 띠 사이 화살표 = 메모리 읽기 · 쓰기 · 알약 = 일하는 유닛 (검정 = 행렬 · 흰색 = 벡터 · 회색 = 스칼라)
  · 빨간 동그라미 글자 (A · B · C · D) = 손해가 생길 수 있는 곳 · 맨 아래 4칸 = 단계의 성격 (디바이스와 상관없이 정해지는 값)
손해 요소 그림 (t05l ~ t08l): 요소마다 한 줄 = 요소 이름 | 손해가 없는 경우 | 손해가 생기는 경우 (디바이스 이름 없이 원리만)
  글자는 디바이스별 문서 3 ~ 5장의 A · B · C · D와 같음 (② 요소는 이 문서에서만 씀)
디바이스마다 어느 경우에 해당하는지는 그리지 않음 → make_device_figures.py
수치: DSA (DeepSeek-V3.2) · decode 1스텝 · 층 1개 · 요청 1개 · 문맥 128K (T = 131,072)
  KV 행 656 B (값 FP8 512 + scale 16 + RoPE BF16 128) · 색인 키 행 132 B (FP8 128 + scale 4)
  가중치 ① 85 MB · ⑥ 134 MB · ② 색인 키 17.3 MB · ③ 점수 0.5 MB · ④ KV 1.34 MB (2,048행)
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


def fac(f, x, y, letter, s=None, size=15):
    """손해 요소 표지: 빨간 동그라미 글자 (+ 빨간 굵은 설명). y = 글자 기준선."""
    f.rect(x, y - 18, 24, 24, BAD, BAD, 12, 1)
    f.text(x + 12, y - 1, letter, 14, "middle", 700, WHITE)
    if s:
        f.text(x + 32, y, s, size, "start", 700, BAD)


def lane(f, x, y, w, fill, stroke, s=None, col=INK, h=26):
    """시간 막대 1칸 (타일 1개 등)."""
    f.rect(x, y, w, h, fill, stroke, 5, 1.3)
    if s:
        f.text(x + w / 2, y + h / 2 + 4.5, s, 12.5, "middle", 700, col)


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
    traits(f, [('메모리 → 칩 (읽기)', '가중치 85 MB · 이어서'), ('칩 → 메모리 (쓰기)', '새 행 788 B'), ('읽은 1 B당 계산', '약 2번 × 요청 수'), ('여러 코어에 나누면', '합칠 일 없음')])
    save(f)


# ---------------------------------------------------------------- t05 ② 색인 점수
def t05_index():
    f, my, cy = frame("t05-index", "② 색인 점수 — 색인 키를 처음부터 끝까지 이어서 읽어, 토큰마다 점수 1개를 만듦",
                      "DSA · 문맥 128K · 타일 = 한 번에 가져와 계산하는 행 묶음 (크기는 구현마다 다름) · 빨간 글자 = 손해가 생길 수 있는 곳",
                      1, 196, 238, gap=120)
    ty = my + 78
    f.text(80, ty - 14, "색인 키 131,072행 (17.3 MB) — 타일로 나눠 처음부터 끝까지 읽음", 16, weight=700, color=IDX)
    HT = 4                                   # 지금 읽는 타일 (가운데 x = 275 = 칩 안 색인 키 타일 가운데)
    for t in range(14):
        x = 80 + t * 44 + (16 if t >= 12 else 0)
        hi = t == HT
        f.rect(x, ty, 38, 50, IDX if hi else IDX_L, IDX, 4, 2 if hi else 1.1)
        for i in range(1, 7):                # 타일 안의 행 경계
            lx = x + 38 * i / 7
            f.line(lx, ty + 7, lx, ty + 43, WHITE if hi else "#9fdcc3", 1)
    f.text(80 + 12 * 44 + 2, ty + 30, "…", 15, "middle", 700, MUTED)
    f.text(80, ty + 72, "토큰 0", 13, color=MUTED)
    f.text(80 + 13 * 44 + 16 + 38, ty + 72, "토큰 131,071", 13, "end", 400, MUTED)
    cx = 80 + HT * 44 + 19
    for (x1, y1, x2, y2) in ((cx - 19, ty + 56, cx - 19, ty + 62), (cx - 19, ty + 62, cx + 19, ty + 62),
                             (cx + 19, ty + 56, cx + 19, ty + 62)):
        f.line(x1, y1, x2, y2, IDX, 1.6)
    f.text(cx, ty + 84, "타일 1개 = 행 384개 (예)", 14.5, "middle", 700, IDX)
    f.text(cx, ty + 104, "한 번에 가져와 계산하는 단위", 13.5, "middle", 400, MUTED)
    f.text(760, ty - 14, "점수 131,072개 — 토큰마다 1개", 16, weight=700, color=CMP)
    cells(f, 760, ty + 20, 1, 30, CMP, cs=12, fn=lambda i, j: .95 if 12 <= j < 18 else .18)
    f.text(952, ty + 60, "이 타일의 점수", 13.5, weight=700, color=CMP)
    # 칩 — 타일마다 같은 계산
    f.text(92, cy + 30, "— 타일마다 반복함", 15, color=MUTED)
    top = cy + 66
    cells(f, 80, top, 8, 8, IDX, cs=13, a=.9)
    lab(f, 132, top + 134, "색인 q", "head 64개 · 칩에 계속 둠", IDX)
    f.text(204, top + 60, "×", 22, "middle", 700)
    cells(f, 223, top, 8, 8, IDX, cs=13, a=.42)
    lab(f, 275, top + 134, "색인 키 타일", "행 384개 (예)", IDX)
    gy = my + 196                            # 메모리 띠 아래
    xfer(f, 275, ty + 112, top - 8, "타일 1개씩 이어서 읽기", IDX, ly=gy + 36)
    fac(f, 287, gy + 70, "A", "나눠 읽는 코어 수")
    fac(f, 287, gy + 102, "B", "다음 타일 읽기와 겹치기")
    f.text(363, top + 60, "=", 22, "middle", 700)
    unit(f, 363, top + 100, "행렬", "mat", "middle", 14)
    cells(f, 400, top, 8, 8, CMP, cs=13, fn=shade)
    lab(f, 452, top + 134, "head별 점수", "head 64개 × 타일의 행", CMP)
    arrow(f, 512, top + 52, 548, top + 52, INK, 1.8)
    w = unit(f, 552, top + 58, "ReLU · 가중치 · head 합", "vec")
    fac(f, 552, top + 16, "C", "행렬 ↔ 벡터 유닛의 위치")
    arrow(f, 556 + w, top + 52, 882, top + 52, INK, 1.8)
    cells(f, 888, top + 46, 1, 8, CMP, cs=13, fn=shade)
    lab(f, 940, top + 86, "타일의 점수", "행마다 1개", CMP)
    xfer(f, 940, top + 40, ty + 38, "쓰기", CMP)
    traits(f, [('메모리 → 칩 (읽기)', '색인 키 17.3 MB · 이어서'), ('칩 → 메모리 (쓰기)', '점수 0.5 MB (33분의 1)'),
               ('읽은 1 B당 계산', '약 124번 (head 64개)'), ('여러 코어에 나누면', '합칠 일 없음 (토큰마다 따로)')])
    save(f)


# ---------------------------------------------------------------- t06 ③ top-k
def t06_topk():
    f, my, cy = frame("t06-topk", "③ top-k — 점수 131,072개를 모두 보고, 큰 2,048개의 위치를 고름",
                      "DSA · 행렬곱이 아닌 비교 · 빨간 글자 = 손해가 생길 수 있는 곳", 2, 150, 214)
    ty = my + 76
    hot = (5, 17, 26, 30)

    def pat(i, j):
        return .95 if j in hot else .15 + .35 * (((j * 7) % 9) / 8)
    f.text(80, ty - 14, "점수 131,072개 (②가 씀)", 16, weight=700, color=CMP)
    cells(f, 80, ty, 1, 34, CMP, cs=12, fn=pat)
    badge(f, 80, ty + 50, "②가 다 끝나야 시작", BAD_L, BAD, BAD)
    f.text(800, ty - 14, "고른 위치 2,048개 → ④", 16, weight=700, color=IDX)
    cells(f, 800, ty, 1, 16, IDX, cs=14, a=.9)
    # 칩
    top = cy + 84
    f.text(80, top - 14, "점수 전체", 15, weight=700, color=CMP)
    cells(f, 80, top, 1, 34, CMP, cs=12, fn=pat)
    f.text(80, top + 40, "131,072개를 모두 봐야 고를 수 있음", 14, color=MUTED)
    fac(f, 80, top + 86, "C", "한 번에 다루는 후보 수")
    xfer(f, 330, ty + 18, top - 6, "읽기 (방법에 따라 여러 번)", CMP, ly=my + 196)
    arrow(f, 500, top + 6, 552, top + 6, INK, 1.8)
    f.text(560, top - 14, "큰 2,048개 고르기 (비교)", 15, weight=700)
    ux = 560
    ux += unit(f, ux, top + 12, "벡터", "vec") + 8
    ux += unit(f, ux, top + 12, "스칼라", "sca")
    fac(f, 560, top + 58, "A", "고르는 방법 (세기 · 정렬 · 전용 명령)")
    fac(f, 560, top + 92, "B", "맡는 유닛")
    arrow(f, ux + 8, top + 6, 836, top + 6, INK, 1.8)
    cells(f, 842, top - 1, 1, 10, IDX, cs=14, a=.9)
    lab(f, 912, top + 40, "고른 위치", "큰 점수의 토큰 번호", IDX)
    xfer(f, 912, top - 8, ty + 20, "쓰기 8 KB", IDX, ly=my + 196)
    traits(f, [('메모리 → 칩 (읽기)', '점수 0.5 MB (방법에 따라 여러 번)'), ('칩 → 메모리 (쓰기)', '위치 8 KB'),
               ('읽은 1 B당 계산', '1번 안팎 (비교)'), ('여러 코어에 나누면', '다시 모아야 함 (전체를 봐야 고름)')])
    save(f)


# ---------------------------------------------------------------- t07 ④ 고른 KV 읽기
def num(f, x, y, n):
    """차례 표지 = 흰 동그라미 숫자 (단계 번호 ① ~ ⑥과 구분함). (x, y) = 가운데."""
    f.rect(x - 11, y - 11, 22, 22, WHITE, INK, 11, 1.5)
    f.text(x, y + 5, str(n), 13, "middle", 700, INK)


def t07_gather():
    f, my, cy = frame("t07-gather", "④ 고른 KV 읽기 — 위치를 주소로 바꾸고, 흩어진 행을 칩으로 모아 옴",
                      "DSA · 고른 행 2,048개 × 656 B = 1.34 MB · 고른 행은 KV cache 곳곳에 흩어져 있음 · 빨간 글자 = 손해가 생길 수 있는 곳",
                      3, 220, 236, gap=104)
    ty = my + 76
    f.text(80, ty - 14, "고른 위치 2,048개 (③)", 16, weight=700, color=IDX)
    for k, s in enumerate(("165", "3,018", "…")):
        f.rect(80, ty + k * 32, 96, 26, IDX_L, IDX, 6, 1.3)
        f.text(128, ty + k * 32 + 18.5, s, 15, "middle", 700, IDX)
    badge(f, 80, ty + 128, "③이 끝나야 시작", BAD_L, BAD, BAD)
    f.text(440, ty - 14, "KV cache (진한 칸 = 고른 행)", 16, weight=700, color=MEM)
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
    # 칩 — 1 주소 계산 → 2 복사 명령 → 3 복사 장치가 옮김 → 버퍼 → 4 형식 변환 → ⑤
    yc = cy + 100
    w1 = unit(f, 80, yc + 7, "주소 계산", "sca")
    arrow(f, 128, ty + 140, 128, yc - 16, IDX, 2.2)
    arrow(f, 80 + w1 + 6, yc, 80 + w1 + 48, yc, INK, 1.8)
    x2 = 80 + w1 + 56
    for k in range(3):
        o = (2 - k) * 5
        f.rect(x2 + o, yc - 16 - o, 52, 32, WHITE, INK, 5, 1.4)
    f.text(x2 + 26, yc + 5, "명령", 14, "middle", 700)
    arrow(f, x2 + 70, yc, 558, yc, INK, 1.8)
    f.rect(566, yc - 17, 120, 34, WHITE, MEM, 17, 2.0)
    f.text(626, yc + 6, "복사 장치", 15, "middle", 700, MEM)
    for (hx, hy) in hits:
        arrow(f, hx, hy + 2, 626, yc - 21, MEM, 1.5)
    gy = my + 220
    f.text(900, gy + 38, "656 B 행을 흩어 읽기", 15, weight=700, color=MEM)
    fac(f, 900, gy + 72, "C", "최소 읽기 단위 ↔ 행 656 B")
    arrow(f, 692, yc, 730, yc, INK, 1.8)
    cells(f, 738, yc - 36, 6, 10, MEM, cs=12,
          fn=lambda i, j: (CVT, .95) if j == 7 else ((RP, .95) if j >= 8 else (MEM, .9)))
    arrow(f, 866, yc, 900, yc, INK, 1.8)
    w4 = unit(f, 906, yc + 7, "FP8 → BF16", "vec")
    arrow(f, 906 + w4 + 6, yc, 906 + w4 + 40, yc, INK, 1.8)
    f.text(906 + w4 + 46, yc + 6, "⑤로", 16, weight=700)
    caps = [(80, 1, "위치 → 주소"), (x2 - 6, 2, "주소마다 복사 명령"), (566, 3, "흩어진 행을 옮김"),
            (738, None, "버퍼에 쌓임"), (906, 4, "형식 변환")]
    for (x, n, s) in caps:
        if n:
            num(f, x + 11, yc + 62, n)
            f.text(x + 28, yc + 67, s, 14, weight=600)
        else:
            f.text(x, yc + 67, s, 14, color=MUTED)
    fac(f, 80, yc + 110, "A", "주소 · 명령을 내는 곳의 수")
    fac(f, 566, yc + 110, "B", "명령 1개가 옮기는 행 수")
    fac(f, 906, yc + 110, "D", "⑤ 계산과 겹치기")
    traits(f, [('메모리 → 칩 (읽기)', 'KV 1.34 MB · 흩어서 (2,048곳)'), ('칩 → 메모리 (쓰기)', '없음 (칩 안에서 ⑤로)'),
               ('읽은 1 B당 계산', '거의 없음 (주소 · 변환)'), ('여러 코어에 나누면', '합칠 일 없음 (행마다 따로)')])
    save(f)


# ---------------------------------------------------------------- t08 ⑤ attention
def t08_attn():
    f, my, cy = frame("t08-attn", "⑤ attention — Q와 출력은 칩에 두고, 가져온 타일마다 계산함",
                      "DSA · 고른 2,048행 · QKᵀ → softmax → PV · 빨간 글자 = 손해가 생길 수 있는 곳", 4, 110, 250, gap=78)
    f.text(250, my + 64, "이 단계는 메모리를 읽지 않음 — KV 타일은 ④가 칩에 넘겨줌", 15, color=MUTED)
    f.text(865, my + 48, "출력", 16, weight=700, color=CMP)
    cells(f, 865, my + 60, 1, 12, CMP, cs=14, a=.9)
    top = cy + 60
    cells(f, 80, top, 10, 12, CMP, cs=11, a=.85)
    lab(f, 146, top + 140, "Q", "칩에 계속 둠", CMP)
    f.text(232, top + 62, "×", 22, "middle", 700)
    cells(f, 252, top, 10, 5, MEM, cs=11, a=.85)
    lab(f, 279, top + 140, "K 타일", "④가 가져온 행 묶음", MEM)
    arrow(f, 279, cy - 54, 279, top - 6, MEM, 2.4, "6 4")
    f.text(291, cy - 18, "④가 넘김 · 타일마다", 15, weight=700, color=MEM)
    f.text(342, top + 62, "=", 22, "middle", 700)
    unit(f, 342, top + 110, "행렬", "mat", "middle", 14)
    cells(f, 377, top, 10, 5, CMP, cs=11, fn=shade)
    lab(f, 404, top + 140, "점수", None, CMP)
    arrow(f, 438, top + 55, 464, top + 55, INK, 1.8)
    w = unit(f, 468, top + 61, "최댓값 · exp", "vec")
    fac(f, 468, top - 16, "A", "행렬 ↔ 벡터 유닛의 위치")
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
    xfer(f, 949, top - 6, my + 80, "모든 타일 뒤 1번 쓰기", CMP)
    fac(f, 962, top - 16, "B", "나눠 맡기 · 합치기")
    traits(f, [('메모리 → 칩 (읽기)', '없음 (④가 넘김)'), ('칩 → 메모리 (쓰기)', '출력 128 KB'), ('읽은 1 B당 계산', '약 425번 (q head 128개)'), ('여러 코어에 나누면', '부분 결과를 합쳐야 함')])
    save(f)


# ================================================================ 디바이스별 문서에서 쓰는 그림 (t06b)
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


# ================================================================ 단계별 손해 요소 (t05l ~ t08l)
# 요소마다 한 줄: 왼쪽 = 요소 이름 | 가운데 = 손해가 없는 경우 | 오른쪽 = 손해가 생기는 경우. 디바이스 이름은 쓰지 않음.
LX, LW = 40, 252                    # 왼쪽 요소 칸
PX, PWD = (306, 740), 420           # 두 판의 x · 폭
FH = 160                            # 줄 높이 (그림 = 위 120 · 아래 = 결과 표지)
SC = [.35, .8, .5, .25, .9, .6, .3, .7, .45, .2, .55, .4, .75, .3, .6, .5]   # 점수 칸 진하기


def loss_fig(name, ttl, sub, rows, heads=("손해 없음", "손해 생김")):
    """rows = (글자, [이름 줄], [설명 줄], (그리기, 결과), (그리기, 결과)). 그리기(f, x, y) = 판 왼쪽 위 기준."""
    y0 = 112
    f = Fig(name, 1200, 600)
    title2(f, ttl, sub)
    for x, s, col in zip(PX, heads, (GOOD, BAD)):
        f.text(x + PWD / 2, y0 + 14, s, 17, "middle", 700, col)
    y = y0 + 30
    for letter, names, subs, good, bad in rows:
        f.rect(LX, y, LW, FH, BOX, BOX_E, 12, 1.3)
        fac(f, LX + 18, y + 40, letter)
        for i, s in enumerate(names):
            f.text(LX + 52, y + 39 + i * 24, s, 17, weight=700)
        ys = y + 39 + len(names) * 24 + 10
        for i, s in enumerate(subs):
            f.text(LX + 18, ys + i * 20, s, 13.5, color=MUTED)
        for x, (draw, cap), fill, st in zip(PX, (good, bad), (GOOD_L, BAD_L), (GOOD, BAD)):
            f.rect(x, y, PWD, FH, WHITE, BOX_E, 12, 1.3)
            draw(f, x, y)
            badge(f, x + 16, y + FH - 14, cap, fill, st, st, "start", 14)
        y += FH + 14
    f.h = y + 6
    save(f)


def small(f, x, y, s, color=MUTED, anchor="start", size=13, weight=400):
    f.text(x, y, s, size, anchor, weight, color)


# ---------------------------------------------------------------- ② 색인 점수
def d2_cores(good):
    """A 나눠 읽는 코어 수 — 색인 키 구간 4개 ↔ 코어 4개."""
    def draw(f, x, y):
        small(f, x + 20, y + 26, "색인 키 (타일 12개로 그림)")
        sx = x + 20
        for t in range(12):
            f.rect(sx + t * 30 + (t // 3) * 6, y + 36, 28, 22, IDX_L, IDX, 3, 1.1)
        for c in range(4):
            seg = sx + c * 96
            bx = seg + 4
            if good or c == 0:
                f.rect(bx, y + 82, 80, 28, WHITE, INK, 6, 1.5)
                small(f, bx + 40, y + 101, f"코어 {c + 1}", INK, "middle", 13, 700)
            else:
                f.rect(bx, y + 82, 80, 28, WHITE, GRAY_M, 6, 1.3, "5 4")
                small(f, bx + 40, y + 101, "쉼", MUTED, "middle", 13, 700)
            arrow(f, seg + 44, y + 61, (seg + 44) if good else sx + 44, y + 79, IDX, 2 if good else 1.6)
    return draw


def d2_overlap(good):
    """B 다음 타일 읽기와 겹치기 — 시간 막대."""
    def draw(f, x, y):
        lx = x + 92
        small(f, lx - 10, y + 50, "타일 읽기", INK, "end", 13.5, 700)
        small(f, lx - 10, y + 86, "계산", INK, "end", 13.5, 700)
        small(f, x + 400, y + 22, "시간 →", MUTED, "end", 12.5)
        if good:
            for t in range(5):
                lane(f, lx + t * 56, y + 32, 52, IDX_L, IDX, str(t + 1))
                lane(f, lx + (t + 1) * 56, y + 68, 30, GRAY_L, GRAY_M, str(t + 1))
        else:
            for t in range(4):
                xr = lx + t * 80
                lane(f, xr, y + 32, 44, IDX_L, IDX, str(t + 1))
                lane(f, xr + 46, y + 68, 30, GRAY_L, GRAY_M, str(t + 1))
                if t < 3:
                    f.rect(xr + 46, y + 32, 32, 26, BAD_L, BAD, 5, 1.2, "4 3")
            small(f, lx + 62, y + 24, "읽기 멈춤", BAD, "middle", 12.5, 700)
    return draw


def d2_units(good):
    """C 행렬 ↔ 벡터 유닛의 위치 — head별 점수를 합치는 곳."""
    def draw(f, x, y):
        f.rect(x + 20, y + 92, 380, 26, MEMBAND, MEMBAND_E, 6, 1.2)
        small(f, x + 30, y + 110, "메모리", MEM, size=12.5, weight=700)
        if good:
            f.rect(x + 20, y + 14, 380, 62, BOX, INK, 10, 1.5)
            small(f, x + 32, y + 33, "코어 1개", INK, size=12.5, weight=700)
            w = unit(f, x + 40, y + 64, "행렬", "mat", "start", 13)
            arrow(f, x + 44 + w, y + 58, x + 120, y + 58, INK, 1.6)
            small(f, x + 154, y + 40, "head별 점수", CMP, "middle", 11.5, 700)
            cells(f, x + 124, y + 46, 2, 6, CMP, cs=10, fn=shade)
            arrow(f, x + 190, y + 58, x + 218, y + 58, INK, 1.6)
            w = unit(f, x + 222, y + 64, "head 합", "vec", "start", 13)
            arrow(f, x + 226 + w, y + 58, x + 318, y + 58, INK, 1.6)
            cells(f, x + 322, y + 52, 1, 4, CMP, cs=10, fn=shade)
            arrow(f, x + 342, y + 66, x + 342, y + 96, CMP, 2)
            small(f, x + 334, y + 110, "점수만 씀", CMP, "end", 12.5, 700)
        else:
            for bx, s, p, k in ((x + 20, "행렬 코어", "행렬", "mat"), (x + 250, "벡터 코어", "head 합", "vec")):
                f.rect(bx, y + 14, 150, 62, BOX, INK, 10, 1.5)
                small(f, bx + 12, y + 33, s, INK, size=12.5, weight=700)
                unit(f, bx + 75, y + 64, p, k, "middle", 13)
            route(f, [(x + 95, y + 76), (x + 95, y + 100), (x + 325, y + 100), (x + 325, y + 79)], BAD, 2.2)
            small(f, x + 210, y + 114, "head별 점수 (점수의 64배)", BAD, "middle", 12, 700)
    return draw


def t05l_loss():
    loss_fig("t05l-index-loss", "② 색인 점수 — 손해가 생길 수 있는 곳 3가지",
             "색인 키 17.3 MB를 타일로 나눠 읽음 · 읽기가 시간을 정하는 단계라서, 메모리를 쉬지 않고 읽는 것이 중요함", [
                 ("A", ["나눠 읽는 코어 수"], ["색인 키를 구간으로 나눠", "동시에 읽는 코어"],
                  (d2_cores(True), "여러 코어가 구간을 나눠 동시에 읽음"),
                  (d2_cores(False), "일부 코어만 읽어서 메모리 속도를 다 못 씀")),
                 ("B", ["다음 타일 읽기와", "겹치기"], ["읽기와 계산을 동시에 진행"],
                  (d2_overlap(True), "다음 타일을 읽는 동안 지금 타일을 계산함"),
                  (d2_overlap(False), "읽기와 계산을 번갈아 해서 읽기가 멈춤")),
                 ("C", ["행렬 ↔ 벡터", "유닛의 위치"], ["head별 점수를 합치는 곳"],
                  (d2_units(True), "head별 점수를 칩 안에서 바로 합침"),
                  (d2_units(False), "head별 점수를 메모리에 썼다가 다시 읽음")),
             ])


# ---------------------------------------------------------------- ③ top-k
def d3_method(good):
    """A 고르는 방법 — 세기 (훑으며 칸별 개수) vs 정렬 (둘씩 비교하며 합침)."""
    def draw(f, x, y):
        sx = x + 110
        small(f, x + 20, y + 42, "점수")
        if good:
            cells(f, sx, y + 28, 1, 16, CMP, cs=17, fn=lambda i, j: SC[j])
            arrow(f, sx, y + 62, sx + 16 * 17, y + 62, INK, 1.8)
            small(f, x + 20, y + 67, "훑으며 셈")
            small(f, x + 20, y + 108, "칸별 개수")
            base = y + 114
            for k, h in enumerate((8, 16, 26, 34, 22, 14, 8, 5)):
                fill, st = (CMP, CMP) if k >= 6 else ((HL, HL_E) if k == 5 else (GRAY_L, GRAY_M))
                f.rect(sx + k * 34, base - h, 26, h, fill, st, 2, 1.1)
            f.line(sx - 4, base, sx + 8 * 34, base, MUTED, 1.2)
        else:
            cs = 34
            cells(f, sx, y + 20, 1, 8, CMP, cs=cs, fn=lambda i, j: SC[j])
            for s, (g, yb) in enumerate(((2, y + 72), (4, y + 93), (8, y + 114))):
                small(f, x + 20, yb + 4, f"{s + 1}단계 · {g}개씩")
                for a in range(0, 8, g):
                    x1, x2 = sx + a * cs + 4, sx + (a + g) * cs - 4
                    f.line(x1, yb - 7, x1, yb, INK, 1.5)
                    f.line(x1, yb, x2, yb, INK, 1.5)
                    f.line(x2, yb - 7, x2, yb, INK, 1.5)
    return draw


def d3_unit(good):
    """B 맡는 유닛 — 넓은 유닛이 top-k만 vs ④와 같은 유닛을 나눠 씀."""
    def draw(f, x, y):
        if good:
            small(f, x + 20, y + 40, "점수")
            cells(f, x + 70, y + 26, 1, 16, CMP, cs=20, fn=lambda i, j: SC[j])
            f.rect(x + 20, y + 56, 380, 60, BOX, INK, 10, 1.5)
            for i in range(8):
                lx = x + 70 + i * 40 + 3
                arrow(f, lx + 17, y + 50, lx + 17, y + 64, CMP, 1.4)
                f.rect(lx, y + 66, 34, 20, WHITE, INK, 4, 1.2)
            small(f, x + 32, y + 107, "넓은 유닛 — 여러 갈래가 점수를 나눠 셈 · top-k만 함", INK, size=12.5, weight=700)
        else:
            lx = x + 124
            small(f, x + 20, y + 26, "두 일이 같은 유닛을 씀")
            small(f, x + 400, y + 26, "시간 →", MUTED, "end", 12.5)
            small(f, lx - 10, y + 59, "③ top-k", INK, "end", 13.5, 700)
            lane(f, lx, y + 40, 136, CMP_L, CMP, "고르기")
            small(f, lx - 10, y + 97, "④ 명령 내기", INK, "end", 13.5, 700)
            f.rect(lx, y + 78, 136, 26, BAD_L, BAD, 5, 1.2, "4 3")
            small(f, lx + 68, y + 95.5, "기다림", BAD, "middle", 12.5, 700)
            lane(f, lx + 140, y + 78, 132, MEM_L, MEM, "명령 내기")
    return draw


def d3_cands(good):
    """C 한 번에 다루는 후보 수 — 1번에 고름 vs 나눠 고른 뒤 한 번 더."""
    def box(f, x, y, w, s, fill, st):
        f.rect(x, y, w, 40, fill, st, 8, 1.4)
        small(f, x + w / 2, y + 25, s, INK, "middle", 13.5, 700)

    def draw(f, x, y):
        if good:
            box(f, x + 40, y + 40, 150, "후보 131,072개", CMP_L, CMP)
            arrow(f, x + 196, y + 60, x + 262, y + 60, INK, 1.8)
            box(f, x + 268, y + 40, 112, "2,048개", IDX_L, IDX)
            small(f, x + 229, y + 104, "1번 고름", INK, "middle", 13, 700)
        else:
            for k in (2, 1):
                f.rect(x + 20 + 5 * k, y + 40 - 5 * k, 120, 40, WHITE, CMP, 8, 1.2)
            box(f, x + 20, y + 40, 120, "16,384개 × 8", CMP_L, CMP)
            arrow(f, x + 156, y + 60, x + 186, y + 60, INK, 1.8)
            box(f, x + 190, y + 40, 100, "16,384개", CMP_L, CMP)
            arrow(f, x + 296, y + 60, x + 326, y + 60, INK, 1.8)
            box(f, x + 330, y + 40, 72, "2,048개", IDX_L, IDX)
            small(f, x + 171, y + 104, "1번째 고름", BAD, "middle", 13, 700)
            small(f, x + 311, y + 104, "2번째 고름", BAD, "middle", 13, 700)
    return draw


def t06l_loss():
    loss_fig("t06l-topk-loss", "③ top-k — 손해가 생길 수 있는 곳 3가지",
             "점수 131,072개에서 큰 2,048개를 고름 · ④는 이 결과를 기다리므로, 걸린 시간이 그대로 전체 시간에 더해짐", [
                 ("A", ["고르는 방법"], ["세기 · 정렬 · 전용 명령"],
                  (d3_method(True), "점수를 몇 번만 훑음 → 일이 후보 수에 비례"),
                  (d3_method(False), "단계마다 전체를 다시 봄 → 후보가 늘면 단계도 늘어남")),
                 ("B", ["맡는 유닛"], ["고르는 일을 하는 유닛과", "그 유닛이 맡은 다른 일"],
                  (d3_unit(True), "넓은 유닛이 top-k만 맡음"),
                  (d3_unit(False), "④와 같은 유닛을 나눠 써서 한쪽이 기다림")),
                 ("C", ["한 번에 다루는", "후보 수"], ["명령 1번에 넣을 수 있는", "점수 개수"],
                  (d3_cands(True), "후보 전체를 한 번에 다룸"),
                  (d3_cands(False), "나눠 고른 뒤 남은 후보에서 한 번 더 고름")),
             ], heads=("손해가 적음", "손해가 큼"))


# ---------------------------------------------------------------- ④ 고른 KV 읽기
def tbar(f, x, y, w, col, step=11):
    """명령 내는 시간 막대. 눈금 1칸 = 명령 1개."""
    f.rect(x, y, w, 14, col, col, 3, 1)
    for k in range(1, int(w // step)):
        f.line(x + k * step, y + 3, x + k * step, y + 11, WHITE, 1)


def d4_issue(good):
    """A 주소 · 명령을 내는 곳의 수 — 위치 2,048개를 4곳이 나눠 vs 1곳이 전부."""
    def draw(f, x, y):
        small(f, x + 20, y + 28, "위치 2,048개")
        small(f, x + 128, y + 28, "명령을 내는 곳")
        small(f, x + 232, y + 28, "명령 내는 시간 →")
        rys = [y + 40 + r * 21 for r in range(4)]
        for ry in rys:
            cells(f, x + 20, ry, 1, 4, IDX, cs=14, a=.9)
        if good:
            for ry in rys:
                c = ry + 7
                arrow(f, x + 82, c, x + 124, c, INK, 1.4)
                f.rect(x + 128, c - 9, 76, 18, GRAY_L, GRAY_M, 9, 1.2)
                small(f, x + 166, c + 4.5, "512개", INK, "middle", 12, 700)
                tbar(f, x + 232, c - 7, 44, GOOD)
        else:
            c = (rys[1] + rys[2]) / 2 + 7
            for ry in rys:
                arrow(f, x + 82, ry + 7, x + 124, c, INK, 1.4)
            f.rect(x + 128, c - 9, 76, 18, GRAY_L, BAD, 9, 2)
            small(f, x + 166, c + 4.5, "2,048개", INK, "middle", 12, 700)
            tbar(f, x + 232, c - 7, 176, BAD)
    return draw


def d4_rows(good):
    """B 명령 1개가 옮기는 행 수 — 4행 vs 1행 · 아래 = 명령 내는 차례."""
    def draw(f, x, y):
        f.rect(x + 20, y + 22, 78, 30, WHITE, INK, 6, 1.6)
        small(f, x + 59, y + 42, "명령 1개", INK, "middle", 13.5, 700)
        small(f, x + 59, y + 72, "명령 512개" if good else "명령 2,048개", GOOD if good else BAD, "middle", 13, 700)
        kx, ky, pw = x + 160, y + 14, 42
        hot = {0: 1, 2: 3, 3: 0, 5: 2} if good else {2: 3}
        bus = y + 66
        f.line(x + 98, y + 37, x + 112, y + 37, MEM, 1.8)
        f.line(x + 112, y + 37, x + 112, bus, MEM, 1.8)
        f.line(x + 112, bus, kx + max(hot) * pw - 4, bus, MEM, 1.8)
        for p in range(6):
            for r in range(4):
                f.rect(kx + p * pw, ky + r * 11, pw - 8, 6, MEM if hot.get(p) == r else "#c9dcf5", rx=2)
            if p in hot:
                gx, ry = kx + p * pw - 4, ky + hot[p] * 11 + 3
                f.line(gx, bus, gx, ry, MEM, 1.8)
                f.line(gx, ry, gx + 4, ry, MEM, 1.8)
        lx, ly = x + 100, y + 84
        small(f, x + 20, ly + 15, "명령 내기")
        if good:
            for k in range(8):
                lane(f, lx + k * 33, ly, 30, WHITE, INK, "명령", h=20)
        else:
            for k in range(4):
                lane(f, lx + k * 88, ly, 30, WHITE, INK, "명령", h=20)
                if k < 3:
                    f.rect(lx + k * 88 + 32, ly, 54, 20, BAD_L, BAD, 4, 1.1, "4 3")
                    small(f, lx + k * 88 + 59, ly + 14.5, "고정 시간", BAD, "middle", 11, 700)
    return draw


def d4_unit(good):
    """C 최소 읽기 단위 — 행 656 B를 덮는 단위 (가로 = 바이트, 비례)."""
    def draw(f, x, y):
        k, x0 = .25, x + 20
        ub, off = (32, 0) if good else (512, 400)
        small(f, x0, y + 28, f"최소 읽기 단위 {ub} B (예) · 가로 = 바이트")
        n = -(-(off + 656) // ub)
        for i in range(n):
            f.rect(x0 + i * ub * k, y + 40, ub * k, 40, GRAY_L, GRAY_M, 1.5 if ub < 100 else 4, 1.1)
        f.rect(x0 + off * k, y + 48, 656 * k, 24, MEM, rx=3)
        small(f, x0 + off * k + 656 * k / 2, y + 65, "행 656 B", WHITE, "middle", 12.5, 700)
        if good:
            small(f, x0, y + 104, "읽는 양 672 B (2% 더)", GOOD, size=13.5, weight=700)
        else:
            small(f, x0, y + 104, "읽는 양 1,024 ~ 1,536 B (1.6 ~ 2.3배)", BAD, size=13.5, weight=700)
    return draw


def d4_overlap(good):
    """D ⑤ 계산과 겹치기 — 시간 막대."""
    def draw(f, x, y):
        lx = x + 92
        small(f, lx - 10, y + 50, "④ 읽기", INK, "end", 13.5, 700)
        small(f, lx - 10, y + 86, "⑤ 계산", INK, "end", 13.5, 700)
        small(f, x + 400, y + 22, "시간 →", MUTED, "end", 12.5)
        if good:
            w = 56
            for t in range(4):
                lane(f, lx + t * w, y + 32, w - 4, MEM_L, MEM, f"타일 {t + 1}")
                lane(f, lx + (t + 1) * w, y + 68, w - 4, GRAY_L, GRAY_M, f"타일 {t + 1}")
            hx = lx + w - 3
            f.rect(hx, y + 27, w + 2, 72, "none", GOOD, 6, 1.6, "5 4")
            small(f, hx + w / 2 + 1, y + 114, "같은 시간에 진행", GOOD, "middle", 12.5, 700)
        else:
            w4, w5 = 70, 34
            for t in range(4):
                lane(f, lx + t * w4, y + 32, w4 - 4, MEM_L, MEM, f"타일 {t + 1}")
                x5 = lx + (t + 1) * w4
                lane(f, x5, y + 68, w5, GRAY_L, GRAY_M, str(t + 1))
                if t < 3:
                    f.rect(x5 + w5 + 2, y + 68, w4 - w5 - 6, 26, BAD_L, BAD, 5, 1.2, "4 3")
            small(f, lx + w4 + w5 + 17, y + 114, "⑤가 기다림", BAD, "middle", 12.5, 700)
    return draw


def t07l_loss():
    loss_fig("t07l-gather-loss", "④ 고른 KV 읽기 — 손해가 생길 수 있는 곳 4가지",
             "고른 행 2,048개 (656 B씩 · 주소가 모두 다름) · 데이터는 1.34 MB로 작아서, 주소 · 명령 일이 시간을 정하기 쉬움", [
                 ("A", ["주소 · 명령을", "내는 곳의 수"], ["2,048개의 주소를 만들고", "명령을 냄 (그림은 4곳)"],
                  (d4_issue(True), "여러 곳이 나눠 동시에 냄"),
                  (d4_issue(False), "1곳이 2,048개를 차례로 냄")),
                 ("B", ["명령 1개가", "옮기는 행 수"], ["명령 수 =", "2,048 ÷ 명령 1개의 행 수"],
                  (d4_rows(True), "명령 1개가 4행을 옮기고, 바로 다음 명령을 냄"),
                  (d4_rows(False), "명령 1개가 1행을 옮기고, 명령마다 고정 시간이 듦")),
                 ("C", ["최소 읽기 단위"], ["메모리가 한 번에 내주는", "가장 작은 크기"],
                  (d4_unit(True), "단위가 행보다 훨씬 작아서 필요한 만큼만 읽음"),
                  (d4_unit(False), "단위가 커서 행 1개에 단위 2 ~ 3개를 읽음")),
                 ("D", ["⑤ 계산과 겹치기"], ["④ 읽기와 ⑤ 계산을", "타일마다 동시에 진행"],
                  (d4_overlap(True), "다음 타일을 읽는 동안 지금 타일을 계산함"),
                  (d4_overlap(False), "④가 ⑤보다 길면 그 차이만큼 ⑤가 기다림")),
             ])


# ---------------------------------------------------------------- ⑤ attention
def d5_units(good):
    """A 행렬 ↔ 벡터 유닛의 위치 — 점수 · 확률이 넘어가는 길."""
    ops = (("QKᵀ", "mat"), ("softmax", "vec"), ("PV", "mat"))

    def draw(f, x, y):
        f.rect(x + 20, y + 92, 380, 26, MEMBAND, MEMBAND_E, 6, 1.2)
        small(f, x + 30, y + 110, "메모리", MEM, size=12.5, weight=700)
        if good:
            f.rect(x + 20, y + 14, 380, 62, BOX, INK, 10, 1.5)
            small(f, x + 32, y + 33, "코어 1개", INK, size=12.5, weight=700)
            cxs = (x + 90, x + 210, x + 330)
            ws = [unit(f, cx, y + 64, s, k, "middle", 13) for cx, (s, k) in zip(cxs, ops)]
            for i in range(2):
                arrow(f, cxs[i] + ws[i] / 2 + 6, y + 58, cxs[i + 1] - ws[i + 1] / 2 - 6, y + 58, INK, 1.6)
        else:
            bxs = (x + 20, x + 154, x + 288)
            for bx, s, (p, k) in zip(bxs, ("행렬 코어", "벡터 코어", "행렬 코어"), ops):
                f.rect(bx, y + 14, 112, 62, BOX, INK, 10, 1.5)
                small(f, bx + 10, y + 33, s, INK, size=12.5, weight=700)
                unit(f, bx + 56, y + 64, p, k, "middle", 13)
            for i, s in enumerate(("점수", "확률")):
                x1, x2 = bxs[i] + 86, bxs[i + 1] + 26
                route(f, [(x1, y + 76), (x1, y + 99), (x2, y + 99), (x2, y + 79)], BAD, 2.2)
                small(f, (x1 + x2) / 2, y + 113, s, BAD, "middle", 12, 700)
    return draw


def d5_split(good):
    """B 나눠 맡기 · 합치기 — 코어마다 요청 1개 vs 요청 1개를 4코어가 나눔."""
    def draw(f, x, y):
        for i in range(4):
            yy = y + 18 + i * 24
            f.rect(x + 20, yy, 160, 20, WHITE, INK, 5, 1.3)
            s = f"코어 {i + 1} — 요청 {i + 1}" if good else f"코어 {i + 1} — 요청 1의 1/4"
            small(f, x + 30, yy + 14.5, s, INK, size=12.5, weight=700)
            arrow(f, x + 186, yy + 10, x + 212, yy + 10, CMP, 1.4)
            f.rect(x + 216, yy + 3, 40, 14, CMP if good else CMP_L, CMP, 3, 1.1)
        if good:
            small(f, x + 268, y + 72, "출력 4개 · 바로 씀", CMP, size=13, weight=700)
        else:
            my_ = y + 64
            for i in range(4):
                f.line(x + 258, y + 28 + i * 24, x + 280, my_, CMP, 1.2)
            w = unit(f, x + 284, my_ + 6, "합치기", "vec", "start", 13)
            arrow(f, x + 288 + w, my_, x + 370, my_, INK, 1.6)
            f.rect(x + 374, my_ - 7, 30, 14, CMP, CMP, 3, 1.1)
            small(f, x + 216, y + 122, "부분 출력", CMP, size=12, weight=700)
    return draw


def t08l_loss():
    loss_fig("t08l-attn-loss", "⑤ attention — 손해가 생길 수 있는 곳 2가지",
             "고른 2,048행을 타일마다 QKᵀ → softmax → PV로 계산함 · 계산이 시간을 정하는 단계", [
                 ("A", ["행렬 ↔ 벡터", "유닛의 위치"], ["점수 · 확률이 넘어가는 길"],
                  (d5_units(True), "점수 · 확률이 칩 안에서 바로 넘어감"),
                  (d5_units(False), "점수 · 확률이 타일마다 메모리를 거침")),
                 ("B", ["나눠 맡기 · 합치기"], ["요청 수가 코어 수보다", "적을 때"],
                  (d5_split(True), "코어마다 요청 1개라서 합칠 일 없음"),
                  (d5_split(False), "요청 1개를 나눠 맡아서 합치기가 더해짐")),
             ])


ALL = [t01_row, t02_hw, t03_map, t04_proj, t05_index, t06_topk, t07_gather, t08_attn, t06b_example,
       t05l_loss, t06l_loss, t07l_loss, t08l_loss]

if __name__ == "__main__":
    keys = sys.argv[1:]
    for fn in ALL:
        if not keys or any(k in fn.__name__ for k in keys):
            fn()
