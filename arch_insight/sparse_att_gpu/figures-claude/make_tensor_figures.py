"""sparse-attention-tensor-dataflow-claude.md 그림 (입문판 · 디바이스 공통) — t01 ~ t08 · e05b ~ e08b.
t06b (top-k 세기 예시)는 디바이스별 문서(sparse-attention-device-dataflow-claude.md) 2장 top-k 선택에서 씀.
NAMED = True로 그리면 t06 ~ t08의 사본 x06 ~ x08을 만듦 (디바이스별 문서용 · 단계 번호 대신 연산 이름) → make_device_figures.py
  같은 방법으로 t04 · t05 · e05b ~ e08b의 사본 p1 ~ p5를 만듦 (연산별 정리 ops-claude/용) → make_ops_figures.py

  python make_tensor_figures.py        → 이 폴더에 전부 (*.svg · *.png, PNG는 headless Chrome 2배)
  python make_tensor_figures.py t05    → 이름에 t05가 들어간 그림만

글은 적게: 그림에는 텐서 이름 · 크기 · 일하는 유닛만 적고, 설명은 본문에 둠.
틀 (t04 ~ t08 공통): 맨 위 단계 지도 (지금 단계 = 검정) · 위 띠 = 메모리 (칩 밖) · 아래 띠 = 칩
  · 띠 사이 화살표 = 메모리 읽기 · 쓰기 · 알약 = 일하는 유닛 (검정 = 행렬 · 흰색 = 벡터 · 회색 = 스칼라)
  · 빨간 동그라미 글자 (A · B · C · D) = 처리 시간에 영향을 주는 요소 · 맨 아래 4칸 = 단계의 성격 (디바이스와 상관없이 정해지는 값)
요소 그림 (e05b ~ e08b): 필요한 요소만 1장씩, 두 경우만 비교함 (위 · 왼쪽 = 빨리 끝나는 경우). 수치 없이 모양만 그림.
  e05b = ② B · ④ D 겹치기 · e05c = ② C · ⑤ A 행렬 ↔ 벡터 유닛의 위치 · e06a · e06c = ③ A · C
  · e07a ~ e07c = ④ A ~ C · e08b = ⑤ B (② A · ③ B는 본문 글로만 설명)
  글자는 디바이스별 문서 2 ~ 4장의 A · B · C · D와 같음 (② 요소는 이 문서에서만 씀)
디바이스마다 어느 경우에 해당하는지는 → make_device_figures.py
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
    """요소 표지: 빨간 동그라미 글자 (+ 빨간 굵은 설명). y = 글자 기준선."""
    f.rect(x, y - 18, 24, 24, BAD, BAD, 12, 1)
    f.text(x + 12, y - 1, letter, 14, "middle", 700, WHITE)
    if s:
        f.text(x + 32, y, s, size, "start", 700, BAD)


# ---------------------------------------------------------------- 단계 지도 · 띠
STAGES = ["① 투영", "② 색인 점수", "③ top-k", "④ KV 읽기", "⑤ attention", "⑥ 출력 투영"]
OPS = ["투영", "색인 점수", "top-k 선택", "고른 KV 읽기", "attention 계산", "출력 투영"]
NAMED = False      # True = 디바이스별 문서 사본: 단계 번호 대신 연산 이름 · 파일 이름은 아래 표
NAMED_FILES = {"t06-topk": "x06-op-topk", "t07-gather": "x07-op-gather", "t08-attn": "x08-op-attn",      # 디바이스별 문서
               "t04-proj": "p1-op-proj", "t05-index": "p2-op-index",                                  # 연산별 정리 (ops-claude/)
               "e05b-overlap": "p2b-overlap", "e05c-units": "p2c-units", "e06a-select": "p3a-select",
               "e06c-candidates": "p3c-candidates", "e07a-issuers": "p4a-issuers", "e07b-rows": "p4b-rows",
               "e07c-read-unit": "p4c-read-unit", "e08b-split": "p5b-split"}
GROUP = ["n", "s", "s", "r", "n", "n"]          # n = dense와 같음 · s = sparse가 더함 · r = 읽는 방식이 바뀜
PALE = {"n": (BOX, BOX_E), "s": (IDX_L, "#9fdcc3"), "r": (HL, HL_E)}


def stage_map(f, y, cur):
    """맨 위 단계 지도. 지금 단계 = 검정. ②→③ · ③→④ 화살표 = 빨강 (앞 단계가 끝나야 시작)."""
    gap = 26
    w = (f.w - 80 - gap * 5) / 6
    for i, s in enumerate(OPS if NAMED else STAGES):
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


def nm(numbered, named):
    """단계 번호를 쓴 글 (이 문서) · 연산 이름을 쓴 글 (NAMED = 디바이스별 문서 사본)."""
    return named if NAMED else numbered


def fname(name):
    """그림 파일 이름. NAMED면 사본 이름 (NAMED_FILES)."""
    return NAMED_FILES.get(name, name) if NAMED else name


def frame(name, ttl, sub, cur, mh, ch, gap=84, w=1200):
    """단계 그림 틀. 반환 = (Fig, 메모리 띠 위, 칩 띠 위)."""
    my = 160
    cy = my + mh + gap
    f = Fig(fname(name), w, cy + ch + 26)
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
    f, my, cy = frame("t04-proj", nm("① 투영", "투영") + " — 가중치를 읽어 쿼리를 만들고, 새 행 2개를 저장함",
                      nm("DSA · 층 1개 · 새 토큰 1개 · ⑥ 출력 투영도 같은 모양 (가중치 134 MB 읽기)",
                         "DSA · 층 1개 · 새 토큰 1개 · 출력 투영도 같은 모양 (가중치 134 MB 읽기)"), 0, 172, 222)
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
    if NAMED:    # 연산 이름은 길어서 2줄 (오른쪽의 KV 행 쓰기 선을 넘지 않게)
        f.text(576, cy + 70, "쿼리 q", 15, weight=700, color=CMP)
        f.text(576, cy + 90, "→ attention", 15, weight=700, color=CMP)
        f.text(521, cy + 125, "색인 q → 색인 점수", 15, weight=700, color=IDX)
    else:
        f.text(576, cy + 78, "쿼리 q → ⑤", 15, weight=700, color=CMP)
        f.text(521, cy + 125, "색인 q → ②", 15, weight=700, color=IDX)
    route(f, [(566, cy + 152.5), (711, cy + 152.5), (711, gy + 96)], MEM, 2.6)
    route(f, [(500, cy + 186.5), (926, cy + 186.5), (926, gy + 96)], IDX, 2.6)
    f.text(723, my + 216, "KV 행 쓰기 656 B", 15, weight=700, color=MEM)
    f.text(938, my + 216, "색인 키 행 쓰기 132 B", 15, weight=700, color=IDX)
    traits(f, [('메모리 → 칩 (읽기)', '가중치 85 MB · 이어서'), ('칩 → 메모리 (쓰기)', '새 행 788 B'),
               ('읽은 1 B당 계산', nm('약 2번 × 요청 수', '약 2번 × 쿼리 수')), ('여러 코어에 나누면', '합칠 일 없음')])
    save(f)


# ---------------------------------------------------------------- t05 ② 색인 점수
def t05_index():
    f, my, cy = frame("t05-index", nm("② 색인 점수", "색인 점수") + " — 색인 키를 처음부터 끝까지 이어서 읽어, 토큰마다 점수 1개를 만듦",
                      "DSA · 문맥 128K · 빨간 글자 = 처리 시간에 영향을 주는 요소",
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
    f, my, cy = frame("t06-topk", nm("③ top-k", "top-k 선택") + " — 점수 131,072개를 모두 보고, 큰 2,048개의 위치를 고름",
                      "DSA · 행렬곱이 아닌 비교 · 빨간 글자 = 처리 시간에 영향을 주는 요소", 2, 150, 214)
    ty = my + 76
    hot = (5, 17, 26, 30)

    def pat(i, j):
        return .95 if j in hot else .15 + .35 * (((j * 7) % 9) / 8)
    f.text(80, ty - 14, nm("점수 131,072개 (②가 씀)", "점수 131,072개 (색인 점수가 씀)"), 16, weight=700, color=CMP)
    cells(f, 80, ty, 1, 34, CMP, cs=12, fn=pat)
    badge(f, 80, ty + 50, nm("②가 다 끝나야 시작", "색인 점수가 다 끝나야 시작"), BAD_L, BAD, BAD)
    f.text(800, ty - 14, nm("고른 위치 2,048개 → ④", "고른 위치 2,048개 → 고른 KV 읽기"), 16, weight=700, color=IDX)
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
    f, my, cy = frame("t07-gather", nm("④ 고른 KV 읽기 — 위치를 주소로 바꾸고, 흩어진 행을 칩으로 모아 옴",
                                         "고른 KV 읽기 — KV cache에서 고른 행만 흩어 읽어 칩으로 모아 옴"),
                      "DSA · 고른 행 2,048개 × 656 B = 1.34 MB · 빨간 글자 = 처리 시간에 영향을 주는 요소",
                      3, 220, 236, gap=104)
    ty = my + 76
    f.text(80, ty - 14, nm("고른 위치 2,048개 (③)", "고른 위치 2,048개 (top-k 선택)"), 16, weight=700, color=IDX)
    for k, s in enumerate(("165", "3,018", "…")):
        f.rect(80, ty + k * 32, 96, 26, IDX_L, IDX, 6, 1.3)
        f.text(128, ty + k * 32 + 18.5, s, 15, "middle", 700, IDX)
    badge(f, 80, ty + 128, nm("③이 끝나야 시작", "top-k 선택이 끝나야 시작"), BAD_L, BAD, BAD)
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
    if NAMED:
        f.text(906 + w4 + 46, yc - 3, "attention", 16, weight=700)
        f.text(906 + w4 + 46, yc + 16, "계산으로", 16, weight=700)
    else:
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
    fac(f, 906, yc + 110, "D", nm("⑤ 계산과 겹치기", "attention 계산과 겹치기"))
    traits(f, [('메모리 → 칩 (읽기)', 'KV 1.34 MB · 흩어서 (2,048곳)'), ('칩 → 메모리 (쓰기)', nm('없음 (칩 안에서 ⑤로)', '없음 (칩 안에서 바로 넘김)')),
               ('읽은 1 B당 계산', '거의 없음 (주소 · 변환)'), ('여러 코어에 나누면', '합칠 일 없음 (행마다 따로)')])
    save(f)


# ---------------------------------------------------------------- t08 ⑤ attention
def t08_attn():
    f, my, cy = frame("t08-attn", nm("⑤ attention", "attention 계산") + " — Q와 출력은 칩에 두고, 가져온 타일마다 계산함",
                      "DSA · 고른 2,048행 · QKᵀ → softmax → PV · 빨간 글자 = 처리 시간에 영향을 주는 요소", 4, 110, 250, gap=78)
    f.text(250, my + 64, nm("이 단계는 메모리를 읽지 않음 — KV 타일은 ④가 칩에 넘겨줌",
                            "이 연산은 메모리를 읽지 않음 — KV 타일은 고른 KV 읽기가 칩에 넘겨줌"), 15, color=MUTED)
    f.text(865, my + 48, "출력", 16, weight=700, color=CMP)
    cells(f, 865, my + 60, 1, 12, CMP, cs=14, a=.9)
    top = cy + 60
    cells(f, 80, top, 10, 12, CMP, cs=11, a=.85)
    lab(f, 146, top + 140, "Q", "칩에 계속 둠", CMP)
    f.text(232, top + 62, "×", 22, "middle", 700)
    cells(f, 252, top, 10, 5, MEM, cs=11, a=.85)
    lab(f, 279, top + 140, "K 타일", nm("④가 가져온 행 묶음", "가져온 행 묶음"), MEM)
    arrow(f, 279, cy - 54, 279, top - 6, MEM, 2.4, "6 4")
    f.text(291, cy - 18, nm("④가 넘김 · 타일마다", "고른 KV 읽기가 넘김 · 타일마다"), 15, weight=700, color=MEM)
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
    traits(f, [('메모리 → 칩 (읽기)', nm('없음 (④가 넘김)', '없음 (고른 KV 읽기가 넘김)')), ('칩 → 메모리 (쓰기)', '출력 128 KB'), ('읽은 1 B당 계산', '약 425번 (q head 128개)'), ('여러 코어에 나누면', '부분 결과를 합쳐야 함')])
    save(f)


# ================================================================ 디바이스별 문서에서 쓰는 그림 (t06b)
# ---------------------------------------------------------------- t06b top-k 선택 예시
def t06b_example():
    f = Fig("t06b-topk-example", 1200, 612)
    title2(f, "top-k 선택 예시 — 앞자리로 칸을 나눠 개수를 세고, 경계 칸만 다음 자리로 다시 셈",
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


# ---------------------------------------------------------------- e05b ~ e08b 처리 시간에 영향을 주는 요소
# 필요한 요소만 1장씩 · 두 경우만 비교 (위 · 왼쪽 = 빨리 끝나는 경우, 아래 · 오른쪽 = 시간이 더 걸리는 경우)
# 수치 없이 모양만 그림. 같은 원리는 1장을 같이 씀 (e05b = ② B · ④ D, e05c = ② C · ⑤ A)
def res(f, x, y, s, good=True, anchor="start"):
    """결과 표지 (초록 = 빨리 끝남 · 빨강 = 시간이 더 걸림). y = 글자 기준선."""
    c, cl = (GOOD, GOOD_L) if good else (BAD, BAD_L)
    return badge(f, x, y, s, cl, c, c, anchor, 15)


def two(f, y, h, heads):
    """나란한 두 칸 (왼쪽 = 빨리 끝나는 경우). 반환 = [(x, w), (x, w)]."""
    gap = 32
    w = (f.w - 80 - gap) / 2
    out = []
    for i, s in enumerate(heads):
        x = 40 + i * (w + gap)
        f.rect(x, y, w, h, WHITE, BOX_E, 14, 1.5)
        f.text(x + 24, y + 36, s, 18, weight=700)
        out.append((x, w))
    return out


def row(f, y, h, head, sub=None):
    """가로 = 시간인 줄 칸. 머리글은 왼쪽."""
    f.rect(40, y, f.w - 80, h, WHITE, BOX_E, 14, 1.5)
    f.text(64, y + 36, head, 18, weight=700)
    if sub:
        f.text(64, y + 60, sub, 14, color=MUTED)


def blk(f, x, y, w, fill, stroke, s=None, h=28, dash=None, col=INK):
    f.rect(x, y, w, h, fill, stroke, 5, 1.3, dash)
    if s:
        f.text(x + w / 2, y + h / 2 + 5, s, 13.5, "middle", 700, col)


def span(f, x1, x2, y, s, good):
    """걸리는 시간 (가로줄 + 양끝 눈금) + 결과 표지."""
    c = GOOD if good else BAD
    f.line(x1, y, x2, y, c, 2)
    for x in (x1, x2):
        f.line(x, y - 7, x, y + 7, c, 2)
    res(f, x2 + 16, y + 6, s, good)


def strip(f, x, y, vals, cs, h, color=CMP):
    """점수 줄 (진할수록 큰 점수). 칸 높이 h."""
    f.raw("".join(f'<rect x="{x + i * cs + .5:.1f}" y="{y:.1f}" width="{cs - 3}" height="{h}" rx="3" '
                  f'fill="{color}" fill-opacity="{v:.2f}"/>' for i, v in enumerate(vals)))


def e05b_overlap():
    f = Fig(fname("e05b-overlap"), 1200, 420)
    title2(f, nm("② B. ", "") + "다음 타일 읽기와 겹치기 — 겹치면 긴 쪽 시간만 걸림",
           nm("가로 = 시간 · 파랑 = 타일 읽기 · 주황 = 타일 계산 · ④와 ⑤ 사이도 같은 원리임 (④ D)",
              "가로 = 시간 · 파랑 = 타일 읽기 · 주황 = 타일 계산 · 고른 KV 읽기와 attention 계산 사이도 같은 원리임"))
    x0, R, C, g, n = 400, 78, 52, 4, 4
    y = 112
    row(f, y, 140, "겹치면", "읽는 동안 앞 타일을 계산함")
    f.text(x0 - 14, y + 43, "읽기", 14, "end", 700, MEM)
    f.text(x0 - 14, y + 81, "계산", 14, "end", 700, CMP)
    for i in range(n):
        blk(f, x0 + i * (R + g), y + 24, R, MEM_L, MEM, str(i + 1))
        blk(f, x0 + (i + 1) * (R + g), y + 62, C, CMP_L, CMP, str(i + 1))
    span(f, x0, x0 + n * (R + g) + C, y + 116, "읽기가 쉬지 않음", True)
    y2 = y + 140 + 16
    row(f, y2, 104, "번갈아 하면", "읽기와 계산이 서로 기다림")
    x = x0
    for i in range(n):
        blk(f, x, y2 + 24, R, MEM_L, MEM, str(i + 1))
        x += R + g
        blk(f, x, y2 + 24, C, CMP_L, CMP, str(i + 1))
        x += C + g
    span(f, x0, x - g, y2 + 80, "읽기 + 계산 시간", False)
    f.h = y2 + 104 + 24
    save(f)


def e05c_units():
    f = Fig(fname("e05c-units"), 1200, 400)
    title2(f, nm("② C · ⑤ A. ", "") + "행렬 ↔ 벡터 유닛의 위치 — 같은 코어에 있으면 중간 결과가 칩 안에서 넘어감",
           nm("중간 결과 = ②의 head별 점수 · ⑤의 점수와 확률",
              "중간 결과 = 색인 점수의 head별 점수 · attention 계산의 점수와 확률"))
    y, h = 112, 264
    (lx, w), (rx, _) = two(f, y, h, ["같은 코어에 있으면", "다른 코어에 있으면"])
    cy, ch, my = y + 58, 92, y + 176
    for x in (lx, rx):
        f.rect(x + 24, my, w - 48, 36, MEMBAND, MEMBAND_E, 10, 1.3)
        f.text(x + 40, my + 24, "메모리", 14, weight=700, color=MEM)
    # 같은 코어
    f.rect(lx + 24, cy, w - 48, ch, BOX, GRAY_M, 12, 1.4)
    f.text(lx + 40, cy + 24, "코어", 14, weight=700, color=MUTED)
    ax, bx = lx + 24 + (w - 48) * .28, lx + 24 + (w - 48) * .72
    unit(f, ax, cy + 64, "행렬", "mat", "middle")
    unit(f, bx, cy + 64, "벡터", "vec", "middle")
    arrow(f, ax + 36, cy + 59, bx - 36, cy + 59, GOOD, 2.4)
    f.text((ax + bx) / 2, cy + 46, "중간 결과", 14, "middle", 700, GOOD)
    res(f, lx + w / 2, y + h - 18, "칩 안에서 바로 넘김", True, "middle")
    # 다른 코어
    cw = (w - 48 - 24) / 2
    for i, (s, kind, us) in enumerate((("행렬 코어", "mat", "행렬"), ("벡터 코어", "vec", "벡터"))):
        x = rx + 24 + i * (cw + 24)
        f.rect(x, cy, cw, ch, BOX, GRAY_M, 12, 1.4)
        f.text(x + 16, cy + 24, s, 14, weight=700, color=MUTED)
        unit(f, x + cw / 2, cy + 64, us, kind, "middle")
    a, b = rx + 24 + cw / 2, rx + 24 + cw + 24 + cw / 2
    route(f, [(a, cy + ch), (a, my + 18), (b, my + 18), (b, cy + ch + 2)], BAD, 2.4)
    f.text(a - 10, my - 6, "쓰기", 14, "end", 700, BAD)
    f.text(b + 10, my - 6, "다시 읽기", 14, "start", 700, BAD)
    res(f, rx + w / 2, y + h - 18, "메모리를 오가는 시간이 더해짐", False, "middle")
    save(f)


def e06a_select():
    f = Fig(fname("e06a-select"), 1200, 460)
    title2(f, nm("③ A. ", "") + "고르는 방법 — 세면 점수를 몇 번만 훑고, 정렬하면 비교를 여러 단계 반복함",
           "점수 중 큰 k개를 고르는 두 방법 · 그림은 점수 10개에서 큰 3개 · 진할수록 큰 점수 · 초록 = 고른 것")
    y, h = 112, 320
    (lx, w), (rx, _) = two(f, y, h, ["세기", "정렬"])
    sc = [.35, .8, .5, .2, .95, .6, .3, .7, .45, .25]
    cs = 30
    # 세기: 1번 훑어 칸마다 개수를 셈 → 경계 칸만 다시 셈
    x = lx + (w - 10 * cs) / 2
    strip(f, x, y + 60, sc, cs, cs - 3)
    arrow(f, lx + w / 2, y + 98, lx + w / 2, y + 132, INK, 2)
    f.text(lx + w / 2 + 14, y + 121, "1번 훑으며 칸마다 개수를 셈", 14, color=MUTED)
    cnt, bw, bg, base = [1, 3, 2, 2, 2], 52, 16, y + 252
    hx = lx + (w - (5 * bw + 4 * bg)) / 2
    for i, c in enumerate(cnt):
        fill, stroke = (GOOD_L, GOOD) if i == 0 else (HL, HL_E) if i == 1 else (GRAY_L, GRAY_M)
        f.rect(hx + i * (bw + bg), base - c * 24, bw, c * 24, fill, stroke, 5, 1.4)
    f.line(hx - 10, base, hx + 5 * bw + 4 * bg + 10, base, MUTED, 1.4)
    f.text(hx + bw + bg + bw / 2, base - 3 * 24 - 10, "경계 칸만 한 번 더 셈", 13.5, "middle", 700, WARN)
    f.text(hx, base + 20, "큰 점수", 13, color=MUTED)
    f.text(hx + 5 * bw + 4 * bg, base + 20, "작은 점수", 13, "end", 400, MUTED)
    res(f, lx + w / 2, y + h - 16, "몇 번만 훑으면 끝남", True, "middle")
    # 정렬: 단계마다 둘씩 비교해 자리를 바꿈 → 앞에서 k개
    x = rx + (w - 10 * cs) / 2
    strip(f, x, y + 60, sc, cs, cs - 3)
    arrow(f, rx + w / 2, y + 98, rx + w / 2, y + 120, INK, 2)
    f.text(rx + w / 2 + 14, y + 115, "둘씩 비교해 자리를 바꿈", 14, color=MUTED)
    stages = [[.8, .35, .5, .2, .95, .6, .7, .3, .45, .25],
              [.8, .5, .35, .2, .95, .7, .6, .3, .45, .25],
              [.95, .8, .7, .6, .5, .35, .3, .2, .45, .25]]
    for k, v in enumerate(stages):
        strip(f, x, y + 128 + k * 20, v, cs, 12, MUTED)
    f.text(x + 10 * cs + 12, y + 140, "단계 1", 12.5, color=MUTED)
    f.text(x + 10 * cs + 12, y + 180, "⋯", 13, color=MUTED)
    srt = sorted(sc, reverse=True)
    strip(f, x, y + 204, srt, cs, cs - 3)
    f.rect(x - 2, y + 202, 3 * cs + 1, cs + 1, "none", GOOD, 5, 2.6)
    f.text(x + 1.5 * cs, y + 254, "줄 세운 뒤 앞에서 3개", 13.5, "middle", 700, GOOD)
    res(f, rx + w / 2, y + h - 16, "후보가 늘면 단계도 늘어남", False, "middle")
    save(f)


def e06c_candidates():
    f = Fig(fname("e06c-candidates"), 1200, 420)
    title2(f, nm("③ C. ", "") + "한 번에 다루는 후보 수 — 한도가 작으면 나눠 고른 뒤 한 번 더 고름",
           "후보 = 점수 전체 · 진할수록 큰 점수 · 초록 = 고른 k개")
    y, h = 112, 276
    (lx, w), (rx, _) = two(f, y, h, ["후보를 한 번에 다루면", "한도가 작으면"])
    n, cs, sm = 16, 26, 14
    vals = [shade(0, j) for j in range(n)]
    # 한 번에
    x = lx + (w - n * cs) / 2
    strip(f, x, y + 78, vals, cs, cs - 3)
    arrow(f, lx + w / 2, y + 112, lx + w / 2, y + 186, INK, 2)
    f.text(lx + w / 2 + 14, y + 154, "전체에서 1번 고름", 14, color=MUTED)
    strip(f, lx + w / 2 - 1.5 * cs, y + 194, [.9] * 3, cs, cs - 3, IDX)
    res(f, lx + w / 2, y + h - 16, "1번에 끝남", True, "middle")
    # 한도가 작으면
    gg = 14
    x0 = rx + (w - (n * cs + 3 * gg)) / 2
    for k in range(4):
        gx = x0 + k * (4 * cs + gg)
        strip(f, gx, y + 78, vals[k * 4:k * 4 + 4], cs, cs - 3)
        arrow(f, gx + 2 * cs - 1.5, y + 110, gx + 2 * cs - 1.5, y + 130, INK, 1.6)
        strip(f, gx + 2 * cs - 1.5 * sm - 1.5, y + 136, [.9] * 3, sm, sm - 2, IDX)
    dimh(f, x0, x0 + 4 * cs - 3, y + 66, "한도", MUTED, 13)
    arrow(f, rx + w / 2, y + 158, rx + w / 2, y + 186, INK, 2)
    f.text(rx + w / 2 + 14, y + 178, "남은 후보에서 한 번 더 고름", 14, color=MUTED)
    strip(f, rx + w / 2 - 1.5 * cs, y + 194, [.9] * 3, cs, cs - 3, IDX)
    res(f, rx + w / 2, y + h - 16, "한 번 더 고르는 시간이 더해짐", False, "middle")
    save(f)


def e07a_issuers():
    # ⑤ B (e08b)처럼 줄마다 누가 일하는지 적음. 명령을 내는 곳 = 주소 계산 · 복사 명령을 맡는 실행 단위
    # (GPU는 스레드, TPU · Ascend는 코어마다 스칼라 유닛 1개 · 행렬 · 벡터 유닛은 복사 명령을 못 냄)
    f = Fig(fname("e07a-issuers"), 1200, 460)
    title2(f, nm("④ A. 명령을 내는 곳의 수 — 여러 곳이 나눠 내면 금방 끝남",
                 "명령 발행 유닛 수 — 많을수록 명령을 나눠 발행해서 금방 끝남"),
           nm("명령을 내는 곳 = 행마다 주소를 계산하고 복사 명령을 내는 실행 단위 · 가로 = 시간 · 칸 = 행 1개의 주소 계산과 명령 · 고른 행 16개",
              "명령 발행 유닛 = 행마다 주소를 계산하고 복사 명령을 발행하는 실행 단위 · 가로 = 시간 · 칸 = 행 1개의 주소 계산과 명령 · 고른 행 16개"))
    x0, bw, g, lh = 420, 30, 2, 30
    y = 112
    row(f, y, 176, nm("여러 곳이 나눠 내면", "유닛 여러 개가 나눠 발행하면"), "예: GPU의 스레드")
    for k in range(4):
        f.text(x0 - 14, y + 41 + k * lh, f"스레드 {k + 1}", 13, "end", 600, MUTED)
        for i in range(4):
            blk(f, x0 + i * (bw + g), y + 22 + k * lh, bw, GRAY_L, GRAY_M, h=24)
    span(f, x0, x0 + 4 * (bw + g) - g, y + 156, "금방 끝남", True)
    y2 = y + 176 + 16
    row(f, y2, 116, nm("1곳이 모두 내면", "유닛 1개가 모두 발행하면"), "예: TPU · Ascend의 스칼라 유닛")
    f.text(x0 - 14, y2 + 41, "스칼라 유닛", 13, "end", 600, MUTED)
    for i in range(16):
        blk(f, x0 + i * (bw + g), y2 + 22, bw, GRAY_L, GRAY_M, h=24)
    f.text(x0 - 14, y2 + 41 + lh, "행렬 · 벡터 유닛", 13, "end", 600, MUTED)
    blk(f, x0, y2 + 22 + lh, 16 * (bw + g) - g, WHITE, GRAY_M, nm("복사 명령은 못 냄", "복사 명령은 발행하지 않음"), h=24, dash="5 4", col=MUTED)
    span(f, x0, x0 + 16 * (bw + g) - g, y2 + 96, "오래 걸림", False)
    f.h = y2 + 116 + 24
    save(f)


def e07b_rows():
    # 명령을 내는 곳 1곳 기준. 명령마다 같은 시간이 들고 차례로 냄 → 1행씩 옮기면 명령 시간이 행 수만큼 쌓임
    # 옮기는 양(파랑 4칸)은 두 경우가 같음
    f = Fig(fname("e07b-rows"), 1200, 440)
    title2(f, nm("④ B. 명령 1개가 옮기는 행 수 — 1행씩 옮기면 명령을 행 수만큼 차례로 내야 함",
                 "명령당 이동 행 수 — 1행씩 옮기면 명령을 행 수만큼 차례로 발행함"),
           nm("명령을 내는 곳 1곳", "명령 발행 유닛 1개")
           + " · 가로 = 시간 · 회색 = 명령 1개 (주소 · 크기를 적어 넘김, 명령마다 같은 시간) · 파랑 = 행을 옮김")
    x0, cw, rw, g = 460, 106, 44, 4
    y = 112
    row(f, y, 140, "명령 1개가 4행을 옮기면", "명령 1번으로 4행")
    f.text(x0 - 14, y + 43, nm("명령을 내는 곳", "명령 발행 유닛"), 14, "end", 700, INK)
    f.text(x0 - 14, y + 81, "복사 장치", 14, "end", 700, MEM)
    blk(f, x0, y + 24, cw, GRAY_L, GRAY_M, "명령 (4행)")
    for i in range(4):
        blk(f, x0 + cw + g + i * (rw + g), y + 62, rw, MEM_L, MEM, f"행 {i + 1}")
    span(f, x0, x0 + cw + g + 4 * (rw + g) - g, y + 116, "금방 끝남", True)
    y2 = y + 140 + 16
    row(f, y2, 140, "명령 1개가 1행만 옮기면", "옮기는 양은 같고 명령만 4번")
    f.text(x0 - 14, y2 + 43, nm("명령을 내는 곳", "명령 발행 유닛"), 14, "end", 700, INK)
    f.text(x0 - 14, y2 + 81, "복사 장치", 14, "end", 700, MEM)
    for i in range(4):
        blk(f, x0 + i * (cw + g), y2 + 24, cw, GRAY_L, GRAY_M, f"명령 {i + 1}")
        blk(f, x0 + (i + 1) * (cw + g), y2 + 62, rw, MEM_L, MEM, f"행 {i + 1}")
        if i < 3:  # 복사 장치는 다음 명령이 올 때까지 기다림
            blk(f, x0 + (i + 1) * (cw + g) + rw + g, y2 + 62, cw - rw - g, WHITE, GRAY_M, "기다림",
                dash="4 3", col=MUTED)
    span(f, x0, x0 + 4 * (cw + g) + rw, y2 + 116, "명령 수만큼 오래 걸림", False)
    f.h = y2 + 140 + 24
    save(f)


def e07c_read_unit():
    # 메모리는 최소 읽기 단위로만 내줌 → 행이 걸친 단위를 통째로 읽고, 행 밖 부분(회색)은 버림
    # 위 줄 = 메모리 (세로선 = 단위 경계) · 아래 줄 = 실제로 읽는 양 (길수록 오래 걸림) · 고른 행 3개는 흩어져 있음
    f = Fig(fname("e07c-read-unit"), 1200, 480)
    title2(f, nm("④ C. ", "") + "최소 읽기 단위 — 단위가 크면 행 밖 부분까지 읽고 버림",
           "최소 읽기 단위 = 메모리가 한 번에 내주는 가장 작은 크기 · 파랑 = 고른 행 · 회색 = 함께 읽고 버리는 부분")
    x0, L, rw, g, rh = 420, 512, 84, 4, 26
    starts = (36, 196, 380)

    def case(y, head, sub, u, tag, good):
        row(f, y, 148, head, sub)
        f.text(x0 - 14, y + 52, "메모리", 14, "end", 700, MEM)
        f.text(x0 - 14, y + 94, "실제로 읽는 양", 14, "end", 700, INK)
        my, by = y + 34, y + 76
        f.rect(x0, my, L, rh, MEMBAND, MEMBAND_E, 4, 1.2)
        cover = [((s // u) * u, -(-(s + rw) // u) * u, s) for s in starts]   # 행이 걸친 단위 전체
        for a, b, s in cover:
            f.rect(x0 + a, my, b - a, rh, GRAY_L, GRAY_M, 3, 1.2)
        f.raw("".join(f'<line x1="{x0 + k * u}" y1="{my}" x2="{x0 + k * u}" y2="{my + rh}" '
                      f'stroke="#aab7cc" stroke-width="1"/>' for k in range(1, L // u)))
        for a, b, s in cover:
            f.rect(x0 + s, my, rw, rh, MEM, "none", 3)
        x = x0
        for a, b, s in cover:
            f.rect(x, by, b - a, rh, GRAY_L, GRAY_M, 3, 1.2)
            f.rect(x + s - a, by, rw, rh, MEM, "none", 3)
            x += b - a + g
        span(f, x0, x - g, y + 128, tag, good)
        return my

    y = 112
    case(y, "단위가 작으면", "단위가 행보다 훨씬 작음", 8, "거의 필요한 만큼만 읽음", True)
    y2 = y + 148 + 16
    my = case(y2, "단위가 크면", "행이 단위 여러 개에 걸침", 64, "더 읽은 만큼 오래 걸림", False)
    dimh(f, x0, x0 + 64, my - 9, "단위 1개", MUTED, 13)
    f.h = y2 + 148 + 24
    save(f)


def e08b_split():
    f = Fig(fname("e08b-split"), 1200, 520)
    title2(f, nm("⑤ B. 나눠 맡기 · 합치기 — 요청이 적으면 나눠서 빨리 끝내고, 마지막에 합침",
                 "나눠 맡기 · 합치기 — 쿼리가 적으면 나눠서 빨리 끝내고, 마지막에 합침"),
           nm("요청 1개만 있을 때 · 가로 = 시간 · 칸 = 타일 1개의 계산 · 요청이 코어보다 많으면 코어마다 요청 1개를 맡아 나눌 일이 없음",
              "쿼리 1개만 있을 때 · 가로 = 시간 · 칸 = 타일 1개의 계산 · 쿼리가 코어보다 많으면 코어마다 쿼리 1개를 맡아 나눌 일이 없음"))
    x0, tw, g, lh = 400, 46, 3, 30
    y = 112
    row(f, y, 176, "여러 코어에 나누면", "코어마다 타일 2개")
    for k in range(4):
        f.text(x0 - 14, y + 41 + k * lh, f"코어 {k + 1}", 13, "end", 600, MUTED)
        for i in range(2):
            blk(f, x0 + i * (tw + g), y + 22 + k * lh, tw, CMP_L, CMP, h=24)
    mx = x0 + 2 * (tw + g) + 6
    f.rect(mx, y + 22, 72, 3 * lh + 24, IDX_L, IDX, 6, 1.4)
    f.text(mx + 36, y + 22 + (3 * lh + 24) / 2 + 5, "합치기", 13.5, "middle", 700, GOOD)
    span(f, x0, mx + 72, y + 156, "빨리 끝남 (합치기가 더해짐)", True)
    y2 = y + 176 + 16
    row(f, y2, 176, "코어 1개가 맡으면", "나머지 코어는 쉼")
    for k in range(4):
        f.text(x0 - 14, y2 + 41 + k * lh, f"코어 {k + 1}", 13, "end", 600, MUTED)
        if k == 0:
            for i in range(8):
                blk(f, x0 + i * (tw + g), y2 + 22, tw, CMP_L, CMP, h=24)
        else:
            blk(f, x0, y2 + 22 + k * lh, 8 * (tw + g) - g, WHITE, GRAY_M, "쉼", h=24, dash="5 4", col=MUTED)
    span(f, x0, x0 + 8 * (tw + g) - g, y2 + 156, "오래 걸림", False)
    f.h = y2 + 176 + 24
    save(f)


FACTOR_FIGS = [e05b_overlap, e05c_units, e06a_select, e06c_candidates, e07a_issuers, e07b_rows, e07c_read_unit,
               e08b_split]
ALL = [t01_row, t02_hw, t03_map, t04_proj, t05_index, t06_topk, t07_gather, t08_attn, t06b_example] + FACTOR_FIGS

if __name__ == "__main__":
    keys = sys.argv[1:]
    for fn in ALL:
        if not keys or any(k in fn.__name__ for k in keys):
            fn()
