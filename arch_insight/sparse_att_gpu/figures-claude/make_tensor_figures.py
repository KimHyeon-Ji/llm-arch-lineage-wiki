"""sparse-attention-tensor-dataflow-claude.md 그림 — 디바이스와 무관한 텐서 단위 데이터 흐름 (t01 ~ t11).

  python make_tensor_figures.py          → 이 폴더에 t01 ~ t11 (*.svg · *.png, PNG는 headless Chrome 2배)
  python make_tensor_figures.py t04      → 이름에 t04가 들어간 그림만

틀 (t03 ~ t11 공통):
  위 띠 = 바깥 메모리 (HBM · DRAM 등 — 요청마다 쌓이는 데이터 · 가중치)
  아래 띠 = 칩 안 (버퍼 · 레지스터 — 이번 단계 동안만 두는 데이터)
  두 띠 사이 화살표 = 메모리 읽기 · 쓰기 (바이트)
  맨 아래 줄 = 타일 1개 · 128K 전체의 바이트 · FLOP
  연산 표시: 검은 알약 = 행렬 유닛 · 흰 알약 = 벡터 연산 · 회색 알약 = 스칼라 · 주소 계산 · 노란 테두리 = 형식 변환

수치 (문맥 128K = 131,072토큰 · 요청 1개 · 층 1개):
  DSA — DeepSeek-V3.2 (hidden 7,168 · q latent 1,536 · KV latent 512 + RoPE 64 · head 128 · 색인 64 × 128 · top-k 2,048)
        KV 행 FP8 656 B (값 512 + scale FP32 4개 + RoPE BF16 64개) · 색인 키 FP8 132 B · 페이지 64토큰
        가중치 층 1개: 투영 85.0 MB · 출력 134.2 MB (FP8, W_UK · W_UV BF16, W_Iw FP32)
        ② 17.3 MB · 2.15 GFLOP · 124 FLOP/B · ④ 1.34 MB · ⑤ 570 MFLOP · 425 FLOP/B
  CSA · HCA — DeepSeek-V4-Flash (hidden 4,096 · head 64 × 512 · 색인 64 × 128 · top-k 512 · 창 128 · m = 4 · 128)
        압축 행 FP8 584 B · 압축기 state [8 × 1,024] FP32 kv · score (HCA [128 × 512]) — V4 공개 참조 코드
  MSA — MiniMax-M3 (q head 64 · KV head 4 · head 128 · 블록 128토큰 · top-k 16 · 색인 q 4 × 128 · 색인 키 1개 FP8 128 B/토큰)
        KV FP8 기준 (K 또는 V 128 B/토큰/head · 블록 16 KiB)
  QSA — Qwen3.8 (q head 24 · KV head 2 · head 256 · 색인 4 × 128 · 블록 4토큰 · 블록 512개 + 끝 3토큰 · KV BF16 · 블록 키 BF16 256 B)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_figures import (Fig, arrow, title, save, text_w, INK, MUTED, AXIS,  # noqa: E402
                          BOX, BOX_E, MEM, MEM_L, CMP, CMP_L, IDX, IDX_L, CVT, CVT_L, GRAY_L, GRAY_M)
from make_deepdive_figures import HL, HL_E  # noqa: E402
from make_report_figures import dim, tag, route  # noqa: E402

WHITE = "#ffffff"
TOK = "#7a4fd6"        # 토큰 수 축
CVT_T = "#8a5d00"      # 변환 글자
BAD = "#d6453d"
BAD_L = "#fbe1df"
WG = "#8b90a0"         # 가중치 · 입력
MEMBAND, MEMBAND_E = "#eef4fc", "#c9dcf5"
W = 1500
X0, X1 = 40, 1460
GG = 7                 # 줄임표 틈


# ---------------------------------------------------------------- 기본 도구
def cells(f, x, y, r, c, color, cs=8, a=.85, fn=None, div_c=None, div_r=None, gap_c=None, gap_r=None, frame=True):
    """r × c 칸. fn(i, j) → 진하기 또는 (색, 진하기). gap_c · gap_r = 그 번호 앞에 줄임표. 반환 = (폭, 높이)."""
    w = c * cs + (GG if gap_c else 0)
    h = r * cs + (GG if gap_r else 0)
    if frame:
        f.rect(x - 2.5, y - 2.5, w + 5, h + 5, WHITE, GRAY_M, 3, 1.1)
    out = []
    for i in range(r):
        yy = y + i * cs + (GG if gap_r and i >= gap_r else 0)
        for j in range(c):
            xx = x + j * cs + (GG if gap_c and j >= gap_c else 0)
            al = fn(i, j) if fn else a
            col = color
            if isinstance(al, tuple):
                col, al = al
            if al <= 0:
                continue
            out.append(f'<rect x="{xx + .5:.1f}" y="{yy + .5:.1f}" width="{cs - 1}" height="{cs - 1}" rx="1.2" '
                       f'fill="{col}" fill-opacity="{al:.2f}"/>')
    f.raw("".join(out))
    if gap_c:
        f.text(x + gap_c * cs + GG / 2, y + h / 2 + 4, "…", 11, "middle", 700, MUTED)
    if gap_r:
        f.text(x + w / 2, y + gap_r * cs + GG / 2 + 4, "⋮", 11, "middle", 700, MUTED)
    if div_c:
        xx = x + div_c * cs + (GG if gap_c and div_c >= gap_c else 0)
        f.line(xx, y - 2.5, xx, y + h + 2.5, INK, 1.3)
    if div_r:
        yy = y + div_r * cs + (GG if gap_r and div_r >= gap_r else 0)
        f.line(x - 2.5, yy, x + w + 2.5, yy, INK, 1.3)
    return w, h


def lab(f, cx, y, name, sub=None, size=13.5, color=INK, anchor="middle"):
    """텐서 이름 (굵게) + 아래 작은 글 (모양 · 형식 · 크기)."""
    f.text(cx, y, name, size, anchor, 700, color)
    if sub:
        for k, s in enumerate(sub if isinstance(sub, (list, tuple)) else [sub]):
            f.text(cx, y + 17 + 16 * k, s, 12, anchor, 400, MUTED)


def op(f, x, y, s, kind="mat", anchor="start", size=13):
    """연산 알약. kind: mat = 행렬 유닛 · vec = 벡터 · sca = 스칼라 · 주소 · cvt = 형식 변환 · sel = 고르기. y = 글자 기준선."""
    pad = 9
    w = text_w(s, size) + 2 * pad
    x0 = x if anchor == "start" else x - w / 2 if anchor == "middle" else x - w
    h = size + 12
    fill, stroke, col, wt = {"mat": (INK, INK, WHITE, 700), "vec": (WHITE, INK, INK, 600),
                             "sca": (GRAY_L, GRAY_M, INK, 600), "cvt": (WHITE, CVT, CVT_T, 700),
                             "sel": (WHITE, INK, INK, 600)}[kind]
    f.rect(x0, y - size - 4, w, h, fill, stroke, h / 2, 1.6)
    f.text(x0 + w / 2, y, s, size, "middle", wt, col)
    return w


def times(f, x, y, s="×", size=17):
    f.text(x, y + 6, s, size, "middle", 700, INK)


def legend(f, y=114, x=40, extra=()):
    items = [(MEM, "KV"), (IDX, "색인"), (CMP, "쿼리 · 점수 · 출력"), (WG, "가중치 · 입력")]
    for c, s in items:
        f.rect(x, y - 13, 15, 15, c, rx=3)
        f.text(x + 22, y, s, 13.5, color=INK)
        x += 22 + text_w(s, 13.5) + 24
    x += 8
    for kind, s in (("mat", "행렬 유닛"), ("vec", "벡터 연산"), ("sca", "스칼라 · 주소 계산"), ("cvt", "형식 변환")):
        x += op(f, x, y, s, kind, size=12) + 10
    for c, ce, s in extra:
        x += 14
        f.rect(x, y - 14, 30, 18, c, ce, 5, 1.6)
        f.text(x + 38, y, s, 13.5)
        x += 38 + text_w(s, 13.5)


def frame(name, ttl, sub, mem_h, chip_h, gap=70, strip_h=78, extra=()):
    """위 띠 = 바깥 메모리 · 아래 띠 = 칩 안 · 맨 아래 = 숫자 줄. 반환 = (Fig, 메모리 띠 위, 칩 띠 위, 숫자 줄 위)."""
    my = 136
    cy = my + mem_h + gap
    sy = cy + chip_h + 16
    f = Fig(name, W, sy + strip_h + 24)
    title(f, ttl, sub)
    legend(f, extra=extra)
    f.rect(X0, my, X1 - X0, mem_h, MEMBAND, MEMBAND_E, 14, 1.5)
    f.text(60, my + 28, "바깥 메모리", 16.5, weight=700, color=MEM)
    f.text(60 + text_w("바깥 메모리", 16.5) + 10, my + 28, "HBM · DRAM 등 — 요청마다 쌓이는 데이터 · 가중치", 13, color=MUTED)
    f.rect(X0, cy, X1 - X0, chip_h, BOX, BOX_E, 14, 1.5)
    f.text(60, cy + 28, "칩 안", 16.5, weight=700)
    return f, my, cy, sy


def strip(f, y, rows, h=78):
    """숫자 줄. rows = [(머리, 글)] 1 ~ 2줄."""
    f.rect(X0, y, X1 - X0, h, WHITE, BOX_E, 12, 1.5)
    for k, (head, body) in enumerate(rows):
        yy = y + 30 + k * 28 - (14 if len(rows) == 1 else 0) + (14 if len(rows) == 1 else 0)
        f.text(60, yy, head, 14, weight=700)
        f.text(60 + 118, yy, body, 14, color=INK)


def xfer(f, x, y1, y2, s, color=MEM, side="right", sw=2.6, size=12.5, sub=None):
    """메모리 ↔ 칩 화살표 + 바이트 글자."""
    arrow(f, x, y1, x, y2, color, sw)
    tx = x + 10 if side == "right" else x - 10
    an = "start" if side == "right" else "end"
    my = (y1 + y2) / 2 + 4 - (7 if sub else 0)
    f.text(tx, my, s, size, an, 700, color)
    if sub:
        f.text(tx, my + 16, sub, 11.5, an, 400, MUTED)


def memtag(f, x, y, s, color, anchor="start", size=12):
    """메모리 읽기 · 쓰기 표시 (▼ 읽기 · ▲ 쓰기). 화살표가 다른 그림을 가로지를 때 대신 씀. y = 글자 기준선."""
    pad = 8
    w = text_w(s, size) + 2 * pad
    x0 = x if anchor == "start" else x - w / 2 if anchor == "middle" else x - w
    f.rect(x0, y - size - 4, w, size + 11, WHITE, color, 6, 1.5)
    f.text(x0 + w / 2, y, s, size, "middle", 700, color)
    return w


def wbox(f, x, y, s, w=None, h=26):
    """가중치 상자 (회색). y = 가운데. 반환 = 폭."""
    w = w or text_w(s, 12.5) + 16
    f.rect(x, y - h / 2, w, h, GRAY_L, GRAY_M, 6, 1.3)
    f.text(x + w / 2, y + 4.5, s, 12.5, "middle", 700, MUTED)
    return w


def note(f, x, y, s, color=MUTED, size=12, anchor="start", weight=400):
    f.text(x, y, s, size, anchor, weight, color)


def band_head(f, x, y, num, s, size=14.5):
    return tag(f, x, y, num, s, size)


# ---------------------------------------------------------------- t01 지도
def t01_map():
    f = Fig("t01-map", W, 668)
    title(f, "DSA decode 1스텝 · 층 1개 — 단계마다 메모리에서 읽고 쓰는 것",
          "요청 1개 · 문맥 128K (T = 131,072) · 배포 형식 (KV FP8 656 B/행 · 색인 키 FP8 132 B/행) · 가중치는 요청 수와 관계없이 1번 읽음")
    # 범례
    x = 40
    for c, s in ((MEM, "KV"), (IDX, "색인"), (CMP, "쿼리 · 점수 · 출력"), (WG, "가중치")):
        f.rect(x, 101, 15, 15, c, rx=3)
        f.text(x + 22, 114, s, 13.5)
        x += 22 + text_w(s, 13.5) + 24
    for c, ce, s in ((IDX_L, IDX, "sparse가 더한 단계"), (HL, HL_E, "읽는 방식이 바뀐 단계"), (BAD_L, BAD, "앞 단계가 끝나야 시작")):
        x += 6
        f.rect(x, 100, 30, 18, c, ce, 5, 1.6)
        f.text(x + 38, 114, s, 13.5)
        x += 38 + text_w(s, 13.5) + 18
    LX, LW, CX, CW, CG = 40, 128, 180, 198, 18

    def cx(i):
        return CX + i * (CW + CG)

    stages = [
        ("0·1", "새 토큰 투영", "x × W", [("mat", "행렬")], (BOX, BOX_E)),
        ("2", "색인 점수", "q_I × 색인 키ᵀ", [("mat", "행렬"), ("vec", "벡터")], (IDX_L, IDX)),
        ("3", "top-k", "점수 T개 → 2,048개", [("vec", "벡터"), ("sca", "스칼라")], (IDX_L, IDX)),
        ("4", "모아 읽기", "idx → 주소 → 행", [("sca", "스칼라"), ("cvt", "변환")], (HL, HL_E)),
        ("5", "attention", "QK · softmax · PV", [("mat", "행렬"), ("vec", "벡터")], (BOX, BOX_E)),
        ("6", "출력 투영", "o × W", [("mat", "행렬")], (BOX, BOX_E)),
    ]
    hy, hh = 136, 100
    for i, (n, s, sub, units, (fill, edge)) in enumerate(stages):
        x = cx(i)
        f.rect(x, hy, CW, hh, fill, edge, 12, 1.8)
        tag(f, x + 12, hy + 30, n, s, 15)
        f.text(x + 14, hy + 56, sub, 13, color=INK)
        ux = x + 14
        for kind, u in units:
            ux += op(f, ux, hy + 86, u, kind, size=12) + 6
        if i < 5:
            bad = i in (1, 2)
            arrow(f, x + CW + 2, hy + hh / 2, x + CW + CG - 2, hy + hh / 2, BAD if bad else INK, 2.4)
    rows = [
        ("메모리에서 읽음", "128K · 요청 1개", 104, [
            (WG, "가중치 7개", "85 MB", "요청 수와 무관"),
            (IDX, "색인 키 T행 전부", "17.3 MB", "연속 읽기"),
            (CMP, "점수 [T] FP32", "0.5 MB × 여러 번", "연속 읽기"),
            (MEM, "KV 2,048행", "1.34 MB", "656 B씩 흩어 읽기"),
            (None, "없음", "", "④의 타일을 칩 안에서 받음"),
            (WG, "가중치 W_UV · W_o", "134 MB", "요청 수와 무관"),
        ]),
        ("메모리에 씀", None, 84, [
            (MEM, "KV 1행 656 B", "", "색인 키 1행 132 B"),
            (CMP, "점수 [T]", "0.5 MB", ""),
            (IDX, "idx [2,048] int32", "8 KB", ""),
            (None, "없음", "", ""),
            (CMP, "출력 [128 × 512]", "128 KB", "나누면 + 부분 출력"),
            (CMP, "y [7,168]", "14 KB", ""),
        ]),
        ("칩 안에서 끝남", "메모리에 안 씀", 84, [
            (None, "q latent [1,536]", "", "q [128 × 192]"),
            (None, "head별 점수 [64 × T]", "", "쓰면 33.6 MB"),
            (None, "히스토그램 · 기준값", "", ""),
            (None, "행 주소 64개", "", "K 타일 [64 × 576]"),
            (None, "점수 · 확률 [128 × 2,048]", "", "O 누적 [128 × 512] FP32"),
            (None, "head 출력 [128 × 128]", "", ""),
        ]),
        ("시작 조건", "기다리는 것", 84, [
            (None, "x (앞 층 출력)", "", ""),
            (None, "q_I · w (①)", "", ""),
            ("bad", "점수 T개 전부", "", "②가 끝나야 시작"),
            ("bad", "idx (③ 결과)", "", "그 뒤에 주소가 정해짐"),
            (None, "K 타일 (④)", "", "타일마다 이어서 계산"),
            (None, "⑤ 전부", "", "나눴으면 합친 뒤"),
        ]),
    ]
    y = hy + hh + 14
    for head, hsub, rh, items in rows:
        f.rect(LX, y, LW, rh, GRAY_L, "none", 10)
        f.text(LX + 12, y + 30, head, 14, weight=700)
        if hsub:
            f.text(LX + 12, y + 50, hsub, 12, color=MUTED)
        for i, (c, l1, big, l3) in enumerate(items):
            x = cx(i)
            bad = c == "bad"
            f.rect(x, y, CW, rh, BAD_L if bad else WHITE, BAD if bad else BOX_E, 10, 1.6 if bad else 1.3)
            if c and not bad:
                f.rect(x + 1, y + 10, 5, rh - 20, c, rx=2)
            ty = y + 27
            f.text(x + 14, ty, l1, 13.5, weight=700, color=BAD if bad else INK if c or l1 != "없음" else MUTED)
            if big:
                ty += 23
                f.text(x + 14, ty, big, 16, weight=700, color=c if c and not bad and c != WG else INK)
            if l3:
                ty += 20
                f.text(x + 14, ty, l3, 12.5, color=MUTED)
        y += rh + 8
    save(f)


# ---------------------------------------------------------------- t02 저장 배치
def t02_layout():
    f = Fig("t02-layout", W, 812)
    title(f, "메모리에 쌓이는 것 — KV 행 656 B · 색인 키 행 132 B · 64토큰 페이지",
          "DSA · 층 1개 · 요청 1개 · 페이지 1개 = 토큰 64개 (KV 41,984 B · 색인 키 8,448 B)")
    # ── A. 행 1개의 배치
    f.rect(X0, 104, X1 - X0, 250, BOX, BOX_E, 14, 1.5)
    f.text(60, 134, "행 1개의 배치 — 토큰 1개 · 층 1개", 16.5, weight=700)
    S = 1.25           # px / B
    bx, by, bh = 220, 170, 46
    f.text(60, by + 30, "KV 행", 15, weight=700, color=MEM)
    f.text(60, by + 48, "656 B", 13, color=MUTED)
    x = bx
    for k in range(4):
        w = 128 * S
        f.raw(f'<rect x="{x:.1f}" y="{by}" width="{w:.1f}" height="{bh}" fill="{MEM}" fill-opacity=".85" '
              f'stroke="{WHITE}" stroke-width="2"/>')
        f.text(x + w / 2, by + 29, "값 128개 · FP8", 13, "middle", 700, WHITE)
        x += w
    f.raw(f'<rect x="{x:.1f}" y="{by}" width="{16 * S:.1f}" height="{bh}" fill="{CVT}" fill-opacity=".9" '
          f'stroke="{WHITE}" stroke-width="1.5"/>')
    sx = x + 8 * S
    x += 16 * S
    f.raw(f'<rect x="{x:.1f}" y="{by}" width="{128 * S:.1f}" height="{bh}" fill="{MEM}" fill-opacity=".42" '
          f'stroke="{WHITE}" stroke-width="1.5"/>')
    f.text(x + 64 * S, by + 22, "RoPE 64개", 13, "middle", 700, INK)
    f.text(x + 64 * S, by + 38, "BF16 · 128 B", 12, "middle", 600, INK)
    f.line(sx, by + bh + 2, sx, by + bh + 22, CVT, 1.5)
    f.text(sx, by + bh + 38, "scale 4개 · FP32 · 16 B", 13, "middle", 700, CVT_T)
    f.text(sx, by + bh + 54, "값 128개마다 1개", 12, "middle", 400, MUTED)
    dim(f, bx, by - 10, bx + 512 * S, by - 10, "c_kv 512개 · 512 B → 읽을 때 scale을 곱해 BF16로 변환", MEM, 600, 12)
    dim(f, bx + 528 * S, by - 10, bx + 656 * S, by - 10, "그대로 사용", MUTED, 600, 12)
    # 색인 키 행
    iy = by + 106
    f.text(60, iy + 30, "색인 키 행", 15, weight=700, color=IDX)
    f.text(60, iy + 48, "132 B", 13, color=MUTED)
    f.raw(f'<rect x="{bx}" y="{iy}" width="{128 * S:.1f}" height="{bh}" fill="{IDX}" fill-opacity=".85" '
          f'stroke="{WHITE}" stroke-width="1.5"/>')
    f.text(bx + 64 * S, iy + 29, "값 128개 · FP8", 13.5, "middle", 700, WHITE)
    f.raw(f'<rect x="{bx + 128 * S:.1f}" y="{iy}" width="{6:.1f}" height="{bh}" fill="{CVT}" fill-opacity=".9"/>')
    f.text(bx + 128 * S + 14, iy + 22, "scale 1개 · FP32 · 4 B", 13, "start", 700, CVT_T)
    f.text(bx + 128 * S + 14, iy + 39, "점수를 낼 때 값과 곱함 (BF16로 풀지 않음)", 12, "start", 400, MUTED)
    # 오른쪽 설명
    rx = 1100
    f.rect(rx, 150, 340, 186, WHITE, BOX_E, 12, 1.3)
    for k, (s, c, wt) in enumerate([("요청 1개 · 층 1개 · 128K", INK, 700), ("KV  131,072 × 656 B = 86.0 MB", MEM, 700),
                                     ("색인 키  131,072 × 132 B = 17.3 MB", IDX, 700), ("block table  2,048 × 4 B = 8 KB", INK, 600),
                                     ("61층 합  6.3 GB", INK, 700), ("색인 키가 KV의 20%를 더함", MUTED, 400),
                                     ("(132 B ÷ 656 B)", MUTED, 400)]):
        f.text(rx + 18, 180 + k * 23, s, 13.5 if k < 5 else 12.5, color=c, weight=wt)
    # ── B. 페이지 · block table
    py = 372
    f.rect(X0, py, X1 - X0, 424, BOX, BOX_E, 14, 1.5)
    f.text(60, py + 30, "페이지와 block table — 토큰 번호를 물리 주소로", 16.5, weight=700)
    # 논리 토큰 축
    lx, ly = 60, py + 120
    f.text(lx, ly - 10, "요청의 토큰 (논리 순서)", 13, weight=700)
    pw = 92
    for p in range(4):
        x = lx + p * (pw + 6)
        f.rect(x, ly, pw, 34, MEM_L, MEM, 6, 1.3)
        f.text(x + 46, ly + 22, f"페이지 {p}", 13, "middle", 700, MEM)
        f.text(x + 46, ly + 52, f"토큰 {p * 64} ~ {p * 64 + 63}", 11.5, "middle", 400, MUTED)
    f.text(lx + 4 * (pw + 6) + 6, ly + 22, "…", 16, weight=700, color=MUTED)
    tx = lx + 2 * (pw + 6) + 83
    bt_x, bt_y = 520, py + 96
    r2 = bt_y + 8 + 2 * 32 + 14
    route(f, [(tx, ly + 34), (tx, ly - 34), (bt_x - 24, ly - 34), (bt_x - 24, r2), (bt_x - 6, r2)], BAD, 2)
    f.text(tx + 8, ly - 41, "토큰 165", 12.5, "start", 700, BAD)
    # block table
    f.text(bt_x, bt_y - 4, "block table (요청마다)", 13, weight=700)
    pairs = [(0, 7), (1, 2), (2, 11), (3, 4)]
    for k, (lp, pp) in enumerate(pairs):
        yy = bt_y + 8 + k * 32
        hi = lp == 2
        f.rect(bt_x, yy, 70, 28, HL if hi else WHITE, HL_E if hi else GRAY_M, 4, 1.3)
        f.rect(bt_x + 70, yy, 70, 28, HL if hi else WHITE, HL_E if hi else GRAY_M, 4, 1.3)
        f.text(bt_x + 35, yy + 19, str(lp), 13, "middle", 700)
        f.text(bt_x + 105, yy + 19, str(pp), 13, "middle", 700, MEM)
    f.text(bt_x + 35, bt_y + 152, "논리", 12, "middle", 400, MUTED)
    f.text(bt_x + 105, bt_y + 152, "물리", 12, "middle", 400, MUTED)
    # 물리 메모리 페이지 풀
    mx, my_ = 760, py + 92
    f.text(mx, my_ - 2, "KV cache 물리 페이지 (여러 요청이 같이 씀)", 13, weight=700)
    own = {7, 2, 11, 4}
    for p in range(12):
        x = mx + (p % 6) * 62
        y = my_ + 10 + (p // 6) * 44
        mine = p in own
        hi = p == 11
        f.rect(x, y, 56, 36, MEM if hi else MEM_L if mine else WHITE, MEM if mine else GRAY_M, 5, 1.5 if mine else 1.1)
        f.text(x + 28, y + 23, str(p), 13, "middle", 700, WHITE if hi else MEM if mine else MUTED)
    p11x, p11y = mx + 5 * 62, my_ + 10 + 44
    below = my_ + 10 + 88 + 14
    route(f, [(bt_x + 140, r2), (mx - 22, r2), (mx - 22, below), (p11x + 28, below), (p11x + 28, p11y + 40)], BAD, 2)
    # 페이지 11 펼침
    ex, ey = 1200, py + 84
    rh = 3.0
    f.text(ex, ey + 6, "물리 페이지 11 = 64행 × 656 B", 13, weight=700, color=MEM)
    f.rect(ex - 2, ey + 18, 224 + 4, 64 * rh + 4, WHITE, GRAY_M, 3, 1.1)
    for r in range(64):
        y = ey + 20 + r * rh
        hi = r == 37
        f.raw(f'<rect x="{ex:.1f}" y="{y:.1f}" width="175" height="{rh - .7:.1f}" fill="{BAD if hi else MEM}" '
              f'fill-opacity="{1 if hi else .55}"/>')
        f.raw(f'<rect x="{ex + 175:.1f}" y="{y:.1f}" width="6" height="{rh - .7:.1f}" fill="{CVT}" fill-opacity="{1 if hi else .6}"/>')
        f.raw(f'<rect x="{ex + 181:.1f}" y="{y:.1f}" width="43" height="{rh - .7:.1f}" fill="{BAD if hi else MEM}" '
              f'fill-opacity="{1 if hi else .3}"/>')
    sy_ = ey + 20 + 37 * rh + 1
    route(f, [(p11x + 56, p11y + 18), (ex - 34, p11y + 18), (ex - 34, sy_), (ex - 4, sy_)], BAD, 2)
    f.text(ex - 40, sy_ + 18, "slot 37", 12.5, "end", 700, BAD)
    # 식
    fy = py + 312
    f.rect(60, fy, 1380, 92, WHITE, BOX_E, 12, 1.3)
    f.text(80, fy + 30, "토큰 t → 페이지 = t ÷ 64의 몫 · slot = 나머지 → 물리 페이지 = block_table[페이지] → 주소 = 시작 + 물리 페이지 × 41,984 B + slot × 656 B",
           14, weight=700)
    f.text(80, fy + 58, "예: 토큰 165 → 페이지 2 · slot 37 → 물리 페이지 11 → 시작 + 461,824 + 24,272 = 시작 + 486,096 B", 13.5, color=MEM, weight=600)
    f.text(80, fy + 80, "색인 키 cache도 같은 64토큰 페이지로 저장 (페이지 = 64 × 132 B = 8,448 B) · 페이지 크기는 구현이 정함 (MSA는 128토큰 블록에 맞춤)",
           12.5, color=MUTED)
    save(f)


# ---------------------------------------------------------------- t03 ⓪① 새 토큰 투영
def t03_project():
    f, my, cy, sy = frame("t03-project", "⓪ · ① 새 토큰 1개 → 저장할 2행 + 이번 스텝에 쓸 3개 (Q · q_I · w)",
                          "DSA · 층 1개 · 요청 1개 · 모두 행렬 × 벡터 — 가중치를 읽는 시간이 정함 (요청 B개를 모으면 같은 가중치로 B배 계산)",
                          mem_h=128, chip_h=486)
    # 메모리: 가중치 · KV cache · 색인 키 cache
    f.rect(60, my + 42, 470, 70, WHITE, GRAY_M, 10, 1.3)
    f.text(76, my + 66, "가중치 7개 · 85 MB (층 1개 · 모든 요청이 같이 씀)", 13.5, weight=700, color=WG)
    f.text(76, my + 90, "W_kva 4.1 · W_Ik 0.9 · W_qa 11.0 · W_qb 37.7 · W_UK 16.8 · W_Iq 12.6 · W_Iw 1.8 MB", 12, color=MUTED)
    # 칩: x 버스
    xx, top = 70, cy + 58
    lanes = [cy + 92, cy + 186, cy + 290, cy + 404]
    f.text(xx, top + 4, "x [7,168]", 13.5, weight=700, color=WG)
    f.text(xx, top + 20, "앞 층 출력", 11.5, color=MUTED)
    cells(f, xx + 6, top + 32, 26, 1, WG, cs=10, gap_r=18)
    bus = xx + 30
    f.line(bus, top + 60, bus, lanes[2], INK, 1.6)
    for ly in lanes[:3]:
        arrow(f, bus, ly, bus + 50, ly, INK, 1.6)
    # lane 1 — KV 행
    y = lanes[0]
    x = bus + 54
    x += wbox(f, x, y, "W_kva [7,168 × 576]") + 10
    arrow(f, x, y, x + 24, y, INK, 1.6)
    x += 28
    cells(f, x, y - 5, 1, 18, MEM, cs=10, div_c=16)
    lab(f, x + 90, y - 14, "", None)
    f.text(x + 90, y + 24, "[576] = 512 + RoPE 64", 12, "middle", 400, MUTED)
    x += 190
    arrow(f, x, y, x + 22, y, INK, 1.6)
    x += 26
    x += op(f, x, y + 5, "RMSNorm (앞 512) · RoPE (뒤 64)", "vec") + 6
    arrow(f, x, y, x + 22, y, INK, 1.6)
    x += 26
    x += op(f, x, y + 5, "FP8 변환 · 값 128개마다 scale", "cvt") + 6
    arrow(f, x, y, x + 22, y, INK, 1.6)
    x += 28
    cells(f, x, y - 5, 1, 20, MEM, cs=10, fn=lambda i, j: (CVT, .9) if j == 16 else .85 if j < 16 else .45)
    f.text(x + 100, y + 24, "KV 행 656 B", 12.5, "middle", 700, MEM)
    kv_cx = x + 100
    xfer(f, kv_cx, y - 12, my + 78, "656 B 쓰기 (새 행)", BAD, "right")
    # lane 2 — 색인 키 행
    y = lanes[1]
    x = bus + 54
    x += wbox(f, x, y, "W_Ik [7,168 × 128]") + 10
    arrow(f, x, y, x + 24, y, INK, 1.6)
    x += 28
    cells(f, x, y - 5, 1, 8, IDX, cs=10)
    f.text(x + 40, y + 24, "[128]", 12, "middle", 400, MUTED)
    x += 96
    arrow(f, x, y, x + 22, y, INK, 1.6)
    x += 26
    x += op(f, x, y + 5, "LayerNorm · RoPE (앞 64)", "vec") + 6
    arrow(f, x, y, x + 22, y, INK, 1.6)
    x += 26
    x += op(f, x, y + 5, "Hadamard 회전 [128 × 128]", "mat") + 6
    arrow(f, x, y, x + 22, y, INK, 1.6)
    x += 26
    x += op(f, x, y + 5, "FP8 변환 · scale 1개", "cvt") + 6
    x2 = max(x + 28, kv_cx + 160)
    arrow(f, x, y, x2 - 6, y, INK, 1.6)
    x = x2
    cells(f, x, y - 5, 1, 9, IDX, cs=10, fn=lambda i, j: (CVT, .9) if j == 8 else .85)
    f.text(x + 45, y + 24, "색인 키 행 132 B", 12.5, "middle", 700, IDX)
    ik_cx = x + 45
    xfer(f, ik_cx, y - 12, my + 78, "132 B 쓰기 (새 행)", BAD, "left")
    # 메모리: 새 행이 들어갈 자리 (화살표 위)
    kx = kv_cx + 4.5 - (34 * 9 + GG)
    f.text(kx, my + 50, "KV cache [T × 656 B]", 13, weight=700, color=MEM)
    cells(f, kx, my + 60, 1, 34, MEM, cs=9, fn=lambda i, j: (BAD, 1) if j == 33 else .5, gap_c=26)
    ix_ = ik_cx + 4.5 - (16 * 9 + GG)
    f.text(ix_, my + 50, "색인 키 cache [T × 132 B]", 13, weight=700, color=IDX)
    cells(f, ix_, my + 60, 1, 16, IDX, cs=9, fn=lambda i, j: (BAD, 1) if j == 15 else .5, gap_c=10)
    # lane 3 — Q
    y = lanes[2]
    x = bus + 54
    x += wbox(f, x, y, "W_qa [7,168 × 1,536]") + 10
    arrow(f, x, y, x + 20, y, INK, 1.6)
    x += 24
    x += op(f, x, y + 5, "RMSNorm", "vec") + 6
    arrow(f, x, y, x + 20, y, INK, 1.6)
    x += 24
    qr_x = x
    cells(f, x, y - 5, 1, 10, CMP, cs=10, a=.6)
    f.text(x + 50, y + 24, "qr [1,536]", 12, "middle", 700, INK)
    x += 110
    arrow(f, x, y, x + 20, y, INK, 1.6)
    x += 24
    x += wbox(f, x, y, "W_qb [1,536 × 128·192]") + 10
    arrow(f, x, y, x + 20, y, INK, 1.6)
    x += 24
    cells(f, x, y - 32, 8, 12, CMP, cs=8, div_c=8)
    f.text(x + 48, y + 52, "q [128 × 192]", 12, "middle", 700)
    f.text(x + 48, y + 68, "nope 128 | RoPE 64", 11.5, "middle", 400, MUTED)
    x += 110
    arrow(f, x, y - 6, x + 20, y - 6, INK, 1.6)
    x += 24
    x += op(f, x, y - 1, "q_nope × W_UK (head마다 [128 × 512])", "mat") + 6
    arrow(f, x, y - 6, x + 20, y - 6, INK, 1.6)
    x += 24
    cells(f, x, y - 38, 8, 18, CMP, cs=8, div_c=16)
    f.text(x + 72, y + 46, "Q [128 × 576] BF16", 12.5, "middle", 700, CMP)
    f.text(x + 72, y + 62, "뒤 64 = q의 RoPE 부분 · 147 KB → ⑤", 12, "middle", 400, MUTED)
    # lane 4 — q_I · w
    y = lanes[3]
    route(f, [(qr_x + 50, lanes[2] + 32), (qr_x + 50, y)], INK, 1.6)
    x = qr_x + 50
    f.line(x, y, x + 10, y, INK, 1.6)
    x += 10
    arrow(f, x, y, x + 12, y, INK, 1.6)
    x += 16
    x += wbox(f, x, y, "W_Iq [1,536 × 64·128]") + 10
    arrow(f, x, y, x + 20, y, INK, 1.6)
    x += 24
    x += op(f, x, y + 5, "RoPE · Hadamard", "vec") + 6
    arrow(f, x, y, x + 20, y, INK, 1.6)
    x += 24
    x += op(f, x, y + 5, "FP8", "cvt") + 6
    arrow(f, x, y, x + 20, y, INK, 1.6)
    x += 24
    cells(f, x, y - 26, 8, 12, IDX, cs=7)
    f.text(x + 42, y + 46, "q_I [64 × 128] FP8", 12.5, "middle", 700, IDX)
    f.text(x + 42, y + 62, "8 KB → ②", 12, "middle", 400, MUTED)
    # w
    x += 190
    f.text(x - 8, y + 5, "x [7,168] →", 13, "end", 700, WG)
    x += wbox(f, x, y, "W_Iw [7,168 × 64]") + 10
    arrow(f, x, y, x + 20, y, INK, 1.6)
    x += 24
    cells(f, x, y - 26, 8, 1, IDX, cs=7, a=.6)
    f.text(x + 4, y + 46, "w [64] FP32", 12.5, "middle", 700, IDX)
    f.text(x + 4, y + 62, "head 가중치 → ②", 12, "middle", 400, MUTED)
    strip(f, sy, [("요청 1개", "가중치 85 MB 읽기 · 150 MFLOP (1.8 FLOP/B) · 쓰기 788 B (KV 656 + 색인 키 132) · 다음 단계로 넘길 것 Q 147 KB · q_I 8 KB · w 256 B"),
                  ("요청 B개", "가중치는 1번만 읽고 계산은 B배 (B = 64면 113 FLOP/B) — ①과 ⑥은 요청을 모을수록 행렬 유닛을 더 씀")])
    save(f)


# ---------------------------------------------------------------- t04 ② 색인 점수
def t04_index():
    f, my, cy, sy = frame("t04-index", "② 색인 점수 — 색인 키 64행 타일마다 [64 × 64] 점수를 만들고, 칩 안에서 토큰당 1개로 줄임",
                          "DSA · 층 1개 · 요청 1개 · 문맥 128K = 타일 2,048개 · head별 점수는 메모리에 쓰지 않음",
                          mem_h=150, chip_h=372)
    # 메모리: 색인 키 cache (타일 줄)
    kx, ky = 70, my + 64
    f.text(kx, ky - 8, "색인 키 cache [T × 128] FP8 + scale — 타일(페이지) 2,048개", 13, weight=700, color=IDX)
    for t in range(18):
        x = kx + t * 34 + (16 if t >= 13 else 0)
        hi = t == 10
        f.rect(x, ky + 4, 28, 54, IDX if hi else IDX_L, IDX, 4, 1.8 if hi else 1)
    f.text(kx + 13 * 34 + 2, ky + 36, "…", 14, "middle", 700, MUTED)
    f.text(kx + 10 * 34 + 14, ky + 74, "타일 j", 12, "middle", 700, IDX)
    # 점수 [T]
    sx, sy_ = 790, my + 64
    f.text(sx, sy_ - 8, "점수 [T] FP32 — 512 KB (③이 읽음)", 13, weight=700, color=CMP)
    cells(f, sx, sy_ + 8, 1, 56, CMP, cs=11, fn=lambda i, j: .9 if 21 <= j < 29 else .2, gap_c=44)
    f.text(sx + 25 * 11 - 8, sy_ + 44, "타일 j의 64칸", 12, "end", 700, CMP)
    # 칩 안
    top = cy + 84
    # q_I
    qx = 80
    cells(f, qx, top, 16, 16, IDX, cs=10)
    dim(f, qx, top - 10, qx + 160, top - 10, "128", MUTED, 600, 12)
    dim(f, qx - 12, top, qx - 12, top + 160, "head 64", MUTED, 600, 12)
    lab(f, qx + 80, top + 184, "색인 q [64 × 128] FP8", ["칩에 1번 올림 · 8 KB"], color=IDX)
    times(f, qx + 192, top + 78)
    # K tile^T
    kx2 = qx + 216
    cells(f, kx2, top, 16, 16, IDX, cs=10, a=.6)
    dim(f, kx2, top - 10, kx2 + 160, top - 10, "토큰 64", TOK, 600, 12)
    lab(f, kx2 + 80, top + 184, "색인 키 타일ᵀ [128 × 64]", ["타일마다 새로 읽음 · 8.4 KB"], color=IDX)
    xfer(f, kx + 10 * 34 + 14, my + 146, top - 26, "타일 j: 64행 × 132 B = 8,448 B", IDX, "right")
    f.text(kx2 + 196, top + 84, "=", 20, "middle", 700)
    op(f, kx2 + 196, top + 120, "행렬곱", "mat", "middle", 12)
    # logits
    lx = kx2 + 232
    cells(f, lx, top, 16, 16, CMP, cs=10, fn=lambda i, j: .25 + .6 * (((i * 7 + j * 13) % 11) / 10))
    dim(f, lx, top - 10, lx + 160, top - 10, "토큰 64", TOK, 600, 12)
    lab(f, lx + 80, top + 184, "head별 점수 [64 × 64] FP32", ["16 KB · 메모리에 안 씀"], color=CMP)
    # w column
    wx = lx + 172
    cells(f, wx, top, 16, 1, IDX, cs=10, a=.6)
    f.text(wx + 5, top - 8, "w", 13, "middle", 700, IDX)
    # 벡터 단계
    vx = wx + 46
    steps = [("× 키 scale (토큰마다 1개)", "vec"), ("ReLU", "vec"), ("× w (head마다 1개)", "vec"), ("head 64개 방향으로 합", "vec")]
    for k, (s, kind) in enumerate(steps):
        yy = top + 18 + k * 40
        op(f, vx, yy, s, kind, size=12.5)
        if k < 3:
            arrow(f, vx + 20, yy + 9, vx + 20, yy + 20, INK, 1.4)
    arrow(f, lx + 162, top + 80, vx - 4, top + 80, INK, 1.4)
    # 점수 타일
    ox = vx + 240
    arrow(f, vx + 180, top + 132, ox - 8, top + 132, INK, 1.6)
    cells(f, ox, top + 126, 1, 16, CMP, cs=10, fn=lambda i, j: .3 + .6 * ((j * 5 % 7) / 6))
    lab(f, ox + 80, top + 160, "점수 타일 [64] FP32", ["256 B → 메모리"], color=CMP)
    xfer(f, ox + 80, top + 118, my + 90, "256 B 쓰기", CMP, "right")
    # 반복
    f.rect(ox - 10, top + 210, 330, 58, WHITE, BOX_E, 10, 1.3)
    f.text(ox + 6, top + 234, "타일 j = 1 … 2,048 반복", 13.5, weight=700)
    f.text(ox + 6, top + 254, "색인 q · w는 칩에 그대로 · 타일 순서 무관", 12, color=MUTED)
    strip(f, sy, [("타일 1개", "읽기 8,448 B · 행렬곱 1.05 MFLOP (head 64개가 키 1행을 같이 씀) · 벡터 4,096칸 × 4번 · 쓰기 256 B"),
                  ("128K 전체", "읽기 17.3 MB (연속) · 2.15 GFLOP · 124 FLOP/B · 쓰기 512 KB · head별 점수를 메모리에 쓰면 33.6 MB 더 씀")])
    save(f)


# ---------------------------------------------------------------- t05 ③ top-k
def t05_topk():
    f, my, cy, sy = frame("t05-topk", "③ top-k — 점수 T개를 모두 본 뒤에야 2,048개가 정해짐",
                          "DSA · 문맥 128K · 기수(radix) 방식 예 — 점수를 비트 순서대로 나눠 세어 기준값을 찾고, 기준값 이상인 위치를 모음",
                          mem_h=112, chip_h=360)
    # 메모리: 점수 · idx
    sx, sy0 = 70, my + 62
    f.text(sx, sy0 - 8, "점수 [T] FP32 — 131,072개 · 512 KB", 13, weight=700, color=CMP)
    import random
    rnd = random.Random(3)
    vals = [rnd.random() ** 3 for _ in range(60)]
    for j in (4, 11, 23, 31, 38, 49, 55):
        vals[j] = .9 + rnd.random() * .1
    cells(f, sx, sy0 + 6, 1, 60, CMP, cs=11, fn=lambda i, j: .12 + .85 * vals[j], gap_c=48)
    ix = 1030
    f.text(ix, sy0 - 8, "idx [2,048] int32 — 8 KB (④가 읽음)", 13, weight=700, color=IDX)
    cells(f, ix, sy0 + 6, 1, 30, IDX, cs=11, a=.85, gap_c=24)
    # 칩: 3 단계
    top = cy + 60
    cw = 430

    def panel(px, n, s1, s2):
        f.rect(px, top, cw - 16, 270, WHITE, BOX_E, 12, 1.3)
        tag(f, px + 14, top + 30, n, s1, 14.5)
        f.text(px + 16, top + 54, s2, 12.5, color=MUTED)

    # 1차
    p1 = 60
    panel(p1, "1", "1차 훑기 — 위 비트로 나눠 세기", "점수를 정렬 가능한 정수로 바꾸고 위 8비트로 256칸 히스토그램")
    hx, hb = p1 + 24, top + 230
    hist = [2, 3, 5, 9, 14, 22, 30, 41, 55, 62, 60, 48, 33, 20, 11, 6, 3, 2, 1, 1]
    for k, v in enumerate(hist):
        hi = k == 14
        above = k > 14
        c = BAD if hi else CMP if above else GRAY_M
        f.rect(hx + k * 18, hb - v * 2.3, 14, v * 2.3, c, rx=2)
    f.line(hx - 4, hb, hx + 20 * 18, hb, AXIS, 1.2)
    f.text(hx + 15 * 18 + 30, hb - 100, "큰 칸부터 더해", 12, "start", 600, INK)
    f.text(hx + 15 * 18 + 30, hb - 84, "2,048을 넘는 칸", 12, "start", 600, BAD)
    f.text(hx + 15 * 18 + 30, hb - 68, "= 경계 칸", 12, "start", 700, BAD)
    f.text(hx, hb + 18, "작은 점수", 11.5, "start", 400, MUTED)
    f.text(hx + 20 * 18, hb + 18, "큰 점수", 11.5, "end", 400, MUTED)
    xfer(f, p1 + 340, my + 112, top - 6, "512 KB 읽기", CMP, "right")
    # 2차
    p2 = p1 + cw
    panel(p2, "2", "2차 훑기 — 경계 칸만 다시 나눔", "경계 칸에 든 후보만 다음 8비트로 히스토그램 → 기준값 확정")
    hx2 = p2 + 24
    hist2 = [1, 2, 4, 6, 9, 12, 10, 8, 7, 5, 4, 3, 2, 2, 1, 1]
    for k, v in enumerate(hist2):
        hi = k == 6
        c = BAD if hi else CMP if k > 6 else GRAY_M
        f.rect(hx2 + k * 20, hb - v * 9, 15, v * 9, c, rx=2)
    f.line(hx2 - 4, hb, hx2 + 16 * 20, hb, AXIS, 1.2)
    f.text(hx2 + 6 * 20 + 7, hb - 12 * 9 - 10, "기준값", 12, "middle", 700, BAD)
    f.text(p2 + 16, top + 250, "필요하면 남은 비트로 반복 (FP32 = 32비트)", 12, color=MUTED)
    xfer(f, p2 + 200, my + 112, top - 6, "후보만 읽기", CMP, "right")
    # 모으기
    p3 = p2 + cw
    panel(p3, "3", "모으기 — 기준값 이상인 위치를 씀", "점수를 다시 훑어 기준값보다 큰 것 + 같은 값은 남은 개수만큼")
    gx = p3 + 24
    cells(f, gx, top + 90, 1, 30, CMP, cs=11, fn=lambda i, j: .12 + .85 * vals[j])
    for j in range(30):
        if vals[j] > .85:
            arrow(f, gx + j * 11 + 5, top + 106, gx + j * 11 + 5, top + 150, IDX, 1.4)
    cells(f, gx, top + 156, 1, 30, IDX, cs=11, fn=lambda i, j: .85 if vals[j] > .85 else 0, frame=False)
    f.text(gx, top + 196, "위치 번호 = idx (순서는 상관없음)", 12.5, "start", 700, IDX)
    f.text(gx, top + 216, "softmax와 합은 순서와 무관 → 정렬할 필요 없음", 12, "start", 400, MUTED)
    f.text(gx, top + 236, "T ≤ 2,048이면 전부 고름 (빈 자리는 −1)", 12, "start", 400, MUTED)
    xfer(f, p3 + 140, my + 112, top - 6, "512 KB 읽기", CMP, "left")
    xfer(f, p3 + 300, top - 6, my + 112, "8 KB 쓰기", IDX, "right")
    strip(f, sy, [("128K", "점수 131,072개를 2번 이상 훑음 (GPU 공개 구현은 약 6번) · 연산은 비교 · 더하기 · 세기 — 행렬 유닛을 쓰지 않음"),
                  ("의존", "마지막 점수까지 봐야 기준값이 정해짐 → ②가 끝나기 전에 시작할 수 없고, ④는 ③이 끝나야 주소를 앎")])
    save(f)


# ---------------------------------------------------------------- t06 ④ 주소 변환 · 모아 읽기
def t06_gather():
    f, my, cy, sy = frame("t06-gather", "④ 모아 읽기 — 인덱스 → 물리 주소 → 656 B 행 64개 → BF16 [64 × 576] 타일",
                          "DSA · 타일 1개 = 고른 토큰 64개 · 2,048개면 타일 32개 · 읽기 3번이 차례로 이어짐 (앞 읽기가 끝나야 다음 주소를 앎)",
                          mem_h=150, chip_h=352)
    # 메모리
    ix, iy = 70, my + 62
    f.text(ix, iy - 8, "idx [2,048] int32", 13, weight=700, color=IDX)
    cells(f, ix, iy + 4, 1, 24, IDX, cs=11, fn=lambda i, j: .9 if j < 8 else .3, gap_c=16)
    bx = 420
    f.text(bx, iy - 8, "block table [2,048] int32", 13, weight=700)
    cells(f, bx, iy + 4, 1, 20, GRAY_M, cs=11, fn=lambda i, j: (MEM, .7) if j in (2, 9, 15) else .5, gap_c=12)
    kx = 760
    f.text(kx, iy - 8, "KV cache 물리 페이지 — 고른 행이 흩어져 있음", 13, weight=700, color=MEM)
    sel = {(0, 3), (0, 9), (1, 1), (2, 6), (2, 11), (3, 4), (4, 9), (5, 2), (5, 13), (6, 7), (7, 0), (7, 10), (8, 5)}
    for p in range(9):
        x = kx + p * 72
        f.rect(x - 2, iy + 2, 62, 74, WHITE, GRAY_M, 3, 1)
        for r in range(14):
            hi = (p, r) in sel
            f.rect(x, iy + 4 + r * 5, 58, 4, MEM if hi else MEM_L, rx=1)
    # 칩
    top = cy + 64
    # 1) idx 타일
    x = 70
    f.text(x, top, "idx 타일 64개", 13, weight=700, color=IDX)
    vals = ["165", "3,018", "77,402", "…"]
    for k, v in enumerate(vals):
        f.rect(x, top + 12 + k * 30, 84, 26, IDX_L, IDX, 5, 1.2)
        f.text(x + 42, top + 30 + k * 30, v, 12.5, "middle", 700, IDX)
    xfer(f, 110, my + 150, top - 18, "① 256 B", IDX, "right")
    f.line(110, my + 150, ix + 40, my + 92, IDX, 1.1, "3 3")
    # 2) 페이지 · slot
    x2 = 190
    arrow(f, x + 90, top + 25, x2 - 4, top + 25, INK, 1.5)
    op(f, x2, top + 30, "페이지 = idx ÷ 64 · slot = 나머지", "sca", size=12.5)
    f.text(x2 + 4, top + 58, "165 → 페이지 2 · slot 37", 12, color=MUTED)
    # 3) block table
    x3 = 470
    arrow(f, x2 + 240, top + 25, x3 - 4, top + 25, INK, 1.5)
    op(f, x3, top + 30, "block_table[2] = 11", "sca", size=12.5)
    f.text(x3 + 4, top + 58, "물리 페이지 11", 12, color=MUTED)
    xfer(f, x3 + 70, my + 150, top + 6, "② ≤ 256 B", INK, "right")
    f.line(x3 + 70, my + 150, bx + 100, my + 92, INK, 1.1, "3 3")
    # 4) 주소
    x4 = 660
    arrow(f, x3 + 150, top + 25, x4 - 4, top + 25, INK, 1.5)
    op(f, x4, top + 30, "주소 = 시작 + 11 × 41,984 + 37 × 656", "sca", size=12.5)
    f.text(x4 + 4, top + 58, "행 64개 → 읽기 요청 64개 (656 B씩)", 12, color=MUTED)
    # 5) 행 읽기
    rx = 1000
    xfer(f, rx + 60, my + 150, top + 82, "③ 64 × 656 B = 42 KB", MEM, "right")
    f.line(rx + 60, my + 150, kx + 300, my + 140, MEM, 1.1, "3 3")
    rt = top + 100
    cells(f, rx, rt, 8, 20, MEM, cs=8, fn=lambda i, j: (CVT, .9) if j == 16 else .85 if j < 16 else .45)
    lab(f, rx + 80, rt + 90, "받은 행 [64 × 656 B]", ["값 FP8 | scale | RoPE BF16"], color=MEM)
    arrow(f, rx + 168, rt + 32, rx + 196, rt + 32, INK, 1.5)
    op(f, rx + 200, rt + 37, "값 × scale → BF16", "cvt", size=12.5)
    arrow(f, rx + 260, rt + 48, rx + 260, rt + 70, INK, 1.5)
    kt = rt + 76
    cells(f, rx + 200, kt, 8, 18, MEM, cs=8, div_c=16)
    f.text(rx + 272, kt + 84, "K 타일 [64 × 576] BF16", 12.5, "middle", 700, MEM)
    f.text(rx + 272, kt + 100, "72 KiB → ⑤ · V = 앞 512열", 12, "middle", 400, MUTED)
    # 의존 표시
    f.rect(70, top + 160, 860, 96, WHITE, BAD, 10, 1.5)
    f.text(90, top + 188, "읽기 3번이 차례로 이어짐 — ① idx → ② block table → ③ KV 행", 14, weight=700, color=BAD)
    f.text(90, top + 212, "①②는 작지만(타일당 512 B 이하) 왕복 시간이 그대로 들어감 · 다음 타일의 ①②를 미리 해 두면 ③과 겹칠 수 있음", 12.5)
    f.text(90, top + 234, "물리 행 번호로 바꾸는 일(①②)은 별도 단계로 미리 하기도 하고, 모아 읽는 단계 안에서 하기도 함 (구현마다 다름)", 12.5, color=MUTED)
    strip(f, sy, [("타일 1개", "정수 연산 64 × 3 · 작은 읽기 2번 (512 B 이하) · KV 읽기 요청 64개 × 656 B = 42 KB · 변환 64 × 512 = 32,768개"),
                  ("전체 (32타일)", "KV 1.34 MB · 읽기 요청 2,048개 · 주소가 흩어져 있어 한 요청이 656 B — 최소 읽기 단위가 크면 실제로 옮기는 양이 늘어남")])
    save(f)


# ---------------------------------------------------------------- t07 ⑤ attention 타일 루프
def t07_attn():
    f, my, cy, sy = frame("t07-attention", "⑤ attention — Q와 출력 누적은 칩에 두고, KV 타일 32개를 차례로 흘려 보냄",
                          "DSA · 타일 1개 = 고른 행 64개 · online softmax: 타일마다 행별 최댓값 m과 합 l을 고쳐 가며 누적 → 마지막에 1번 나눔",
                          mem_h=110, chip_h=430)
    f.text(80, my + 70, "KV cache — ④가 타일 j를 읽어 칩으로 (42 KB)", 13.5, weight=700, color=MEM)
    f.text(1090, my + 70, "출력 [128 × 512] BF16 · 128 KB — 끝에 1번 씀", 13.5, weight=700, color=CMP)
    top = cy + 76
    # Q
    qx = 70
    cells(f, qx, top, 16, 18, CMP, cs=9, div_c=16)
    dim(f, qx, top - 10, qx + 162, top - 10, "576 = 512 + RoPE 64", MUTED, 600, 11.5)
    dim(f, qx - 12, top, qx - 12, top + 144, "head 128", MUTED, 600, 11.5)
    lab(f, qx + 81, top + 170, "Q [128 × 576] BF16", ["칩에 계속 둠 · 144 KiB"], color=CMP)
    times(f, qx + 184, top + 68)
    # K tile^T
    kx = qx + 204
    cells(f, kx, top, 18, 8, MEM, cs=8, div_r=16)
    dim(f, kx, top - 10, kx + 64, top - 10, "64", TOK, 600, 11.5)
    lab(f, kx + 32, top + 170, "K 타일ᵀ", ["[576 × 64] BF16", "72 KiB · ④에서"], color=MEM)
    xfer(f, kx + 58, my + 110, top - 22, "타일 j · 42 KB", MEM, "right")
    f.text(kx + 86, top + 74, "=", 19, "middle", 700)
    op(f, kx + 86, top + 108, "QKᵀ", "mat", "middle", 12)
    # S
    sx = kx + 116
    cells(f, sx, top, 16, 8, CMP, cs=9, fn=lambda i, j: .25 + .6 * (((i * 5 + j * 3) % 7) / 6))
    lab(f, sx + 36, top + 170, "S [128 × 64]", ["FP32 · 32 KiB"], color=CMP)
    # 벡터: m, P, l
    vx = sx + 100
    vs = [("m_new = max(m, 행 최댓값)", "vec"), ("P = exp(S − m_new)", "vec"), ("l = l × e^(m − m_new) + 행 합", "vec")]
    for k, (s, kind) in enumerate(vs):
        yy = top + 18 + k * 44
        op(f, vx, yy, s, kind, size=12.5)
        if k < 2:
            arrow(f, vx + 24, yy + 9, vx + 24, yy + 24, INK, 1.4)
    arrow(f, sx + 76, top + 40, vx - 4, top + 14, INK, 1.4)
    # m, l
    mx_ = vx + 10
    cells(f, mx_, top + 150, 1, 16, CMP, cs=7, a=.5)
    f.text(mx_ + 56, top + 176, "m · l [128] FP32 · 1 KiB", 12, "middle", 700, CMP)
    # P × V
    px = vx + 250
    cells(f, px, top, 16, 8, CMP, cs=9, fn=lambda i, j: .15 + .7 * (((i * 5 + j * 3) % 7) / 6) ** 2)
    lab(f, px + 36, top + 170, "P [128 × 64]", ["확률 (아직 안 나눈 값)"], color=CMP)
    arrow(f, vx + 200, top + 62, px - 6, top + 62, INK, 1.4)
    times(f, px + 90, top + 68)
    vx2 = px + 108
    cells(f, vx2, top + 20, 8, 16, MEM, cs=8)
    dim(f, vx2, top + 10, vx2 + 128, top + 10, "512 (K 타일의 앞 512열)", MUTED, 600, 11)
    lab(f, vx2 + 64, top + 108, "V 타일 [64 × 512]", ["K 타일과 같은 데이터"], color=MEM)
    op(f, vx2 + 64, top + 160, "PV", "mat", "middle", 12)
    # O
    ox = vx2 + 160
    arrow(f, vx2 + 132, top + 52, ox - 6, top + 52, INK, 1.4)
    cells(f, ox, top, 16, 16, CMP, cs=9)
    lab(f, ox + 72, top + 170, "O 누적 [128 × 512] FP32", ["칩에 계속 둠 · 256 KiB", "O × e^(m − m_new) + PV"], color=CMP)
    # 반복 · 마무리
    ly = top + 238
    f.rect(70, ly, 760, 76, WHITE, BOX_E, 10, 1.3)
    f.text(88, ly + 26, "타일 j = 1 … 32 반복 — 다음 타일로 넘어가는 것은 m · l · O뿐", 13.5, weight=700)
    f.text(88, ly + 50, "타일 순서를 바꿔도 결과가 같음 → 행을 여러 묶음으로 나눠 따로 계산한 뒤 합칠 수 있음 (다음 그림)", 12.5, color=MUTED)
    f.text(88, ly + 68, "칩 안에 두는 양 약 0.5 MB (Q 144 + O 256 + K 72 + S · P 32 KiB) — 부족하면 head를 나눠 맡고, 나눈 쪽마다 같은 KV를 읽음", 12.5, color=MUTED)
    arrow(f, ox + 150, top + 72, ox + 178, top + 72, INK, 1.4)
    ew = op(f, ox + 182, top + 77, "32타일 뒤: O ÷ l → BF16", "vec", size=12.5)
    xfer(f, ox + 182 + ew / 2, top + 54, my + 82, "128 KB 쓰기", CMP, "right")
    strip(f, sy, [("타일 1개", "읽기 42 KB (④) · QKᵀ 9.4 MFLOP + PV 8.4 MFLOP · exp 8,192개 · 행별 최댓값 · 합 128개씩"),
                  ("전체 (32타일)", "570 MFLOP · KV 1.34 MB · 425 FLOP/B (KV 1행을 head 128개가 같이 씀) · 쓰기 128 KB")])
    save(f)


# ---------------------------------------------------------------- t08 나눠 계산 · 합치기 · ⑥
def t08_combine():
    f, my, cy, sy = frame("t08-combine", "나눠 계산하기와 합치기 · ⑥ 출력 투영 — 나누면 부분 출력을 메모리에 쓰고 다시 읽음",
                          "DSA · 요청 1개 · 고른 2,048행을 s = 4묶음으로 나눈 예 (코어 여러 개가 한 요청을 나눠 맡을 때) · 요청이 많아 코어가 다 차면 나누지 않음",
                          mem_h=150, chip_h=330)
    # 메모리
    px, py0 = 70, my + 58
    f.text(px, py0 - 6, "부분 출력 O_i [128 × 512] FP32 · m_i · l_i [128] — 묶음마다 256 KiB", 13, weight=700, color=CMP)
    for i in range(4):
        cells(f, px + i * 120, py0 + 8, 6, 12, CMP, cs=8, a=.6)
        f.text(px + i * 120 + 48, py0 + 72, f"O_{i + 1}", 12, "middle", 700, CMP)
    wx = 620
    f.text(wx, py0 - 6, "가중치 (요청 수와 무관)", 13, weight=700, color=WG)
    wbox(f, wx, py0 + 22, "W_UV [128 × 512 × 128] · 16.8 MB")
    wbox(f, wx, py0 + 58, "W_o [16,384 × 7,168] · 117 MB")
    yx = 1180
    f.text(yx, py0 - 6, "y [7,168] BF16 · 14 KB", 13, weight=700, color=CMP)
    cells(f, yx, py0 + 8, 1, 20, CMP, cs=11)
    # 칩: 묶음 4개
    top = cy + 60
    for i in range(4):
        x = 70 + i * 120
        f.rect(x, top, 108, 120, WHITE, BOX_E, 10, 1.3)
        f.text(x + 54, top + 24, f"묶음 {i + 1}", 13, "middle", 700)
        f.text(x + 54, top + 44, "행 512개", 12, "middle", 400, MUTED)
        f.text(x + 54, top + 60, "(타일 8개)", 12, "middle", 400, MUTED)
        cells(f, x + 24, top + 72, 4, 8, CMP, cs=7, a=.6)
        xfer(f, x + 54, top - 4, my + 150, "", CMP, "right", sw=2)
    f.text(70, top + 146, "묶음마다 ⑤를 따로 계산해 O_i · m_i · l_i를 씀", 12.5, weight=700)
    f.text(70, top + 166, "쓰기 4 × 256 KiB = 1.05 MB", 12.5, color=CMP, weight=700)
    # 합치기
    cxx = 580
    xfer(f, cxx + 40, my + 150, top + 10, "읽기 1.05 MB", CMP, "right")
    f.rect(cxx, top + 20, 330, 150, WHITE, INK, 12, 1.5)
    f.text(cxx + 18, top + 48, "합치기", 14.5, weight=700)
    op(f, cxx + 18, top + 82, "m = max(m_1 … m_4)", "vec", size=12.5)
    op(f, cxx + 18, top + 118, "a_i = exp(m_i − m)", "vec", size=12.5)
    op(f, cxx + 18, top + 154, "O = Σ a_i · O_i ÷ Σ a_i · l_i", "vec", size=12.5)
    # ⑥
    ox = 960
    arrow(f, cxx + 334, top + 95, ox - 6, top + 95, INK, 1.6)
    cells(f, ox, top + 40, 8, 16, CMP, cs=7)
    f.text(ox + 56, top + 120, "O [128 × 512]", 12.5, "middle", 700, CMP)
    op(f, ox + 56, top + 150, "× W_UV (head마다)", "mat", "middle", 12)
    arrow(f, ox + 56, top + 160, ox + 56, top + 186, INK, 1.4)
    cells(f, ox + 28, top + 192, 8, 8, CMP, cs=7)
    f.text(ox + 56, top + 268, "[128 × 128] → 펼침 16,384", 12, "middle", 400, MUTED)
    tx = ox + 150
    arrow(f, ox + 90, top + 220, tx + 10, top + 220, INK, 1.4)
    op(f, tx + 14, top + 225, "× W_o", "mat", size=12.5)
    arrow(f, tx + 84, top + 220, tx + 120, top + 220, INK, 1.4)
    cells(f, tx + 124, top + 215, 1, 12, CMP, cs=10)
    f.text(tx + 184, top + 248, "y [7,168]", 12.5, "middle", 700, CMP)
    xfer(f, tx + 184, top + 206, my + 150, "14 KB", CMP, "right")
    xfer(f, ox + 20, my + 150, top + 30, "134 MB", WG, "left")
    strip(f, sy, [("나누기 s = 4", "부분 출력 쓰기 1.05 MB + 읽기 1.05 MB = KV 읽기(1.34 MB)의 1.6배 · s = 8이면 3.1배 · 합치기는 별도 단계 (모든 묶음이 끝나야 시작)"),
                  ("⑥ 출력 투영", "가중치 134 MB 읽기 (요청 수와 무관) · 요청 1개 252 MFLOP · ①처럼 요청을 모을수록 행렬 유닛을 더 씀")])
    save(f)


# ---------------------------------------------------------------- t09 CSA · HCA
def t09_csa():
    f, my, cy, sy = frame("t09-csa", "CSA · HCA — 저장할 때 4 · 128토큰을 1행으로 묶고, 고른 512행 + 최근 128행으로 attention",
                          "DeepSeek-V4-Flash · CSA 층 · DSA와 다른 곳만 · 압축기 state = 요청마다 · 층마다 메모리에 남는 FP32 버퍼 (공개 참조 코드 기준)",
                          mem_h=150, chip_h=500, gap=26)
    # 메모리
    mx, my0 = 70, my + 58
    f.text(mx, my0 - 6, "압축기 state — kv · score 각 [8 × 1,024] FP32 · 64 KiB", 13, weight=700, color=IDX)
    for k, nm in enumerate(("kv", "score")):
        cells(f, mx + k * 150, my0 + 8, 8, 16, IDX, cs=8, fn=lambda i, j: (BAD, .9) if i == 6 else .55)
        f.text(mx + k * 150 + 64, my0 + 86, nm, 12, "middle", 700, IDX)
    f.text(mx + 310, my0 + 46, "← 새 토큰 1행", 12, "start", 700, BAD)
    f.text(mx + 310, my0 + 62, "(행 4 + t % 4)", 12, "start", 400, MUTED)
    ax = 560
    f.text(ax, my0 - 6, "압축 KV [T/4 × 584 B]", 13, weight=700, color=MEM)
    cells(f, ax, my0 + 8, 1, 26, MEM, cs=9, fn=lambda i, j: (BAD, 1) if j == 25 else .55, gap_c=20)
    f.text(ax, my0 + 46, "4토큰마다 1행 추가", 12, "start", 700, BAD)
    wx_ = 860
    f.text(wx_, my0 - 6, "최근 창 [128 × 584 B] (돌려 씀)", 13, weight=700, color=MEM)
    cells(f, wx_, my0 + 8, 1, 16, MEM, cs=9, fn=lambda i, j: (BAD, 1) if j == 5 else .55)
    f.text(wx_, my0 + 46, "토큰마다 가장 오래된 1행을 덮어씀", 12, "start", 700, BAD)
    ix = 1170
    f.text(ix, my0 - 6, "색인 키 [T/4 × 132 B]", 13, weight=700, color=IDX)
    cells(f, ix, my0 + 8, 1, 22, IDX, cs=9, a=.6, gap_c=16)
    f.text(ix, my0 + 46, "색인 키도 4토큰 → 1행", 12, "start", 400, MUTED)
    f.text(ix, my0 + 62, "(state [8 × 256] · 16 KiB)", 12, "start", 400, MUTED)
    # 칩 위: ⓪ 압축
    top = cy + 56
    tag(f, 60, top, "0", "저장할 때 — 토큰마다 state 1행 쓰기 · 4토큰마다 8행을 1행으로", 14.5)
    y = top + 60
    x = 70
    cells(f, x, y - 5, 1, 10, WG, cs=9)
    f.text(x + 45, y + 22, "x [4,096]", 12, "middle", 700, WG)
    x += 100
    arrow(f, x, y, x + 18, y, INK, 1.5)
    x += 22
    x += wbox(f, x, y, "W_cmp [4,096 × 2 × 1,024]") + 8
    arrow(f, x, y, x + 18, y, INK, 1.5)
    x += 22
    cells(f, x, y - 12, 1, 16, IDX, cs=8, a=.8)
    cells(f, x, y + 2, 1, 16, IDX, cs=8, a=.5)
    f.text(x + 64, y + 30, "kv · score 행 [1,024] + 위치 bias", 12, "middle", 400, MUTED)
    memtag(f, x, y + 58, "▲ 쓰기 8 KiB → state", BAD)
    # 4토큰마다
    gx = 640
    f.rect(gx - 14, top + 20, 800 - 0, 196, WHITE, BOX_E, 12, 1.3)
    f.text(gx, top + 46, "4토큰마다 — 이전 창 4행의 앞 512열 + 현재 창 4행의 뒤 512열 → [8 × 512]", 13, weight=700)
    memtag(f, gx + 784, top + 47, "▼ 읽기 32 KiB", IDX, "end")
    sy0 = top + 64
    cells(f, gx + 40, sy0, 8, 16, IDX, cs=8, fn=lambda i, j: .85 if (i < 4 and j < 8) or (i >= 4 and j >= 8) else .1)
    f.text(gx + 104, sy0 + 82, "state [8 × 1,024]", 12, "middle", 400, MUTED)
    arrow(f, gx + 176, sy0 + 32, gx + 200, sy0 + 32, INK, 1.4)
    cells(f, gx + 206, sy0, 8, 8, IDX, cs=8, a=.85)
    f.text(gx + 238, sy0 + 82, "[8 × 512]", 12, "middle", 400, MUTED)
    arrow(f, gx + 276, sy0 + 32, gx + 296, sy0 + 32, INK, 1.4)
    op(f, gx + 300, sy0 + 20, "score를 8행 방향 softmax", "vec", size=12)
    op(f, gx + 300, sy0 + 54, "kv 8행 가중합 → [512]", "vec", size=12)
    arrow(f, gx + 480, sy0 + 32, gx + 500, sy0 + 32, INK, 1.4)
    op(f, gx + 504, sy0 + 20, "RMSNorm · RoPE (뒤 64)", "vec", size=12)
    op(f, gx + 504, sy0 + 54, "FP8 → 584 B", "cvt", size=12)
    cells(f, gx + 520, sy0 + 82, 1, 16, MEM, cs=8, a=.85)
    memtag(f, gx + 658, sy0 + 92, "▲ 쓰기 584 B", BAD)
    f.text(gx, top + 186, "창 (압축 전): x × W_kv → [512] → RMSNorm · RoPE · FP8 → 최근 창의 가장 오래된 행 자리에 씀 (토큰마다)", 12, color=MUTED)
    f.text(gx, top + 204, "HCA: 128토큰 → 1행 · 겹침 없음 (state [128 × 512] × 2 = 512 KiB) · 고르지 않고 압축 행 T/128개 전부 + 창 128행", 12, color=MUTED)
    # 칩 아래: ⑤
    a_top = top + 250
    tag(f, 60, a_top, "5", "attention — 고른 압축 행 512개 + 최근 창 128행 = 640열 · K = V (512폭)", 14.5)
    y = a_top + 30
    qx = 70
    cells(f, qx, y, 8, 16, CMP, cs=9, div_c=14)
    lab(f, qx + 72, y + 98, "Q [64 × 512] BF16", ["head 64"], color=CMP)
    times(f, qx + 162, y + 32)
    kx = qx + 180
    cells(f, kx, y, 8, 16, MEM, cs=9, div_c=14, fn=lambda i, j: .85 if j < 12 else (MEM, .4))
    lab(f, kx + 72, y + 98, "Kᵀ [512 × 640]", ["고른 512 + 창 128"], color=MEM)
    memtag(f, kx + 72, y + 142, "▼ 읽기 374 KB", MEM, "middle")
    f.text(kx + 150, y + 36, "=", 18, "middle", 700)
    sx = kx + 170
    cells(f, sx, y, 8, 20, CMP, cs=9, fn=lambda i, j: .3 + .5 * (((i * 3 + j * 7) % 9) / 8), div_c=16)
    lab(f, sx + 90, y + 98, "S [64 × 640]", ["softmax → P"], color=CMP)
    times(f, sx + 196, y + 32)
    vx = sx + 214
    cells(f, vx, y - 6, 10, 8, MEM, cs=8, div_r=8)
    lab(f, vx + 32, y + 98, "V = K [640 × 512]", ["같은 행 (읽기 1번)"], color=MEM)
    f.text(vx + 84, y + 36, "=", 18, "middle", 700)
    ox = vx + 104
    cells(f, ox, y, 8, 16, CMP, cs=9)
    lab(f, ox + 72, y + 98, "O [64 × 512]", ["→ 그룹 출력 LoRA"], color=CMP)
    f.rect(1120, y - 14, 330, 110, WHITE, BOX_E, 10, 1.3)
    f.text(1136, y + 10, "DSA와 같은 틀 (②③④⑤)", 13, weight=700)
    f.text(1136, y + 32, "후보 = 압축 행 T/4개 (128K: 32,768)", 12, color=MUTED)
    f.text(1136, y + 52, "고른 행 584 B씩 흩어 읽기 + 창 연속", 12, color=MUTED)
    f.text(1136, y + 72, "640행 × 584 B = 374 KB · 224 FLOP/B", 12, color=MUTED)
    strip(f, sy, [("⓪ 저장", "토큰마다 state 1행 쓰기 8 KiB · 4토큰마다 32 KiB 읽기 → 584 B 쓰기 — 문맥과 관계없음 · 요청마다 state가 메모리에 남음 (CSA 64 + 16 KiB · HCA 512 KiB)"),
                  ("②③⑤ (128K)", "색인 키 32,768행 4.3 MB · 0.54 GFLOP · top-k 후보 32,768개 → 512개 · attention 640행 374 KB · 84 MFLOP")])
    save(f)


# ---------------------------------------------------------------- t10 MSA
def t10_msa():
    f, my, cy, sy = frame("t10-msa", "MSA — 토큰 점수를 128토큰 블록마다 최댓값 1개로 줄이고, KV head마다 블록 16개를 통째로 읽음",
                          "MiniMax-M3 · DSA와 다른 곳만 · q head 64 · KV head 4 (q head 16개가 KV head 1개를 같이 씀) · KV FP8 기준",
                          mem_h=150, chip_h=440, gap=26)
    mx, my0 = 70, my + 58
    f.text(mx, my0 - 6, "색인 키 [T × 128] FP8 — 1개 (KV head 4개가 같이 씀)", 13, weight=700, color=IDX)
    cells(f, mx, my0 + 8, 1, 40, IDX, cs=9, a=.6, gap_c=32)
    f.text(mx, my0 + 46, "128 B/토큰 · 128K = 16.8 MB · 전부 연속 읽기", 12, color=MUTED)
    kx = 560
    f.text(kx, my0 - 6, "K · V cache — KV head마다 [T × 128] · 블록 = 128토큰 = 16 KiB (K 또는 V)", 13, weight=700, color=MEM)
    for h in range(4):
        for b in range(14):
            x = kx + b * 44 + (14 if b >= 11 else 0)
            hi = (h, b) in {(0, 1), (0, 6), (0, 9), (1, 3), (1, 6), (1, 12), (2, 0), (2, 8), (3, 4), (3, 10), (3, 13)}
            f.rect(x, my0 + 8 + h * 18, 40, 14, MEM if hi else MEM_L, rx=2)
        f.text(kx - 8, my0 + 19 + h * 18, f"h{h}", 11, "end", 700, MEM)
    f.text(kx + 11 * 44 + 6, my0 + 40, "…", 13, "middle", 700, MUTED)
    # 칩 위: ②③
    top = cy + 56
    tag(f, 60, top, "2·3", "블록 고르기 — 토큰 점수 → 블록마다 최댓값 → KV head마다 top-16", 14.5)
    y = top + 30
    qx = 70
    cells(f, qx, y + 20, 4, 16, IDX, cs=9)
    lab(f, qx + 72, y + 74, "색인 q [4 × 128]", ["KV head마다 1개"], color=IDX)
    times(f, qx + 162, y + 32)
    kx2 = qx + 182
    cells(f, kx2, y, 8, 30, IDX, cs=8, a=.55, gap_c=22)
    lab(f, kx2 + 123, y + 92, "색인 키ᵀ [128 × T]", None, color=IDX)
    memtag(f, kx2 + 123, y + 118, "▼ 읽기 16.8 MB (128K · 연속)", IDX, "middle")
    f.text(kx2 + 262, y + 36, "=", 18, "middle", 700)
    sx = kx2 + 282
    import random
    rnd = random.Random(7)
    sc = [[rnd.random() ** 2 for _ in range(32)] for _ in range(4)]
    cells(f, sx, y + 20, 4, 32, CMP, cs=8, fn=lambda i, j: .1 + .8 * sc[i][j])
    for b in range(1, 4):
        f.line(sx + b * 64, y + 16, sx + b * 64, y + 56, INK, 1.4)
    lab(f, sx + 128, y + 74, "토큰 점수 [4 × T]", ["128개씩 묶음 (그림은 8칸)"], color=CMP)
    arrow(f, sx + 262, y + 36, sx + 290, y + 36, INK, 1.5)
    op(f, sx + 294, y + 41, "묶음마다 최댓값", "vec", size=12.5)
    bx = sx + 430
    cells(f, bx, y + 20, 4, 4, CMP, cs=14, fn=lambda i, j: (CMP, .9) if (i + j) % 3 == 0 else .3)
    lab(f, bx + 28, y + 96, "블록 점수 [4 × T/128]", ["현재 블록은 +∞"], color=CMP)
    arrow(f, bx + 62, y + 46, bx + 86, y + 46, INK, 1.5)
    op(f, bx + 90, y + 51, "행마다 top-16", "sel", size=12.5)
    ix = bx + 210
    cells(f, ix, y + 20, 4, 8, IDX, cs=10)
    lab(f, ix + 40, y + 96, "블록 번호 [4 × 16]", ["KV head마다 다름"], color=IDX)
    # 칩 아래: ④⑤
    a_top = top + 190
    tag(f, 60, a_top, "4·5", "KV head h마다 — 블록 16개를 통째로 읽어 q head 16개로 attention (h = 0 … 3)", 14.5)
    y = a_top + 30
    qx = 70
    cells(f, qx, y + 30, 8, 16, CMP, cs=9)
    lab(f, qx + 72, y + 120, "Q_h [16 × 128]", ["q head 16개"], color=CMP)
    times(f, qx + 162, y + 62)
    kx3 = qx + 182
    for b in range(4):
        cells(f, kx3 + b * 70, y + 20, 8, 8, MEM, cs=8)
    f.text(kx3 + 4 * 70 + 6, y + 56, "…", 14, "middle", 700, MUTED)
    lab(f, kx3 + 140, y + 120, "K_hᵀ = 블록 16개 [128 × 2,048]", ["블록마다 16 KiB 연속 읽기"], color=MEM)
    memtag(f, kx3 + 140, y + 164, "▼ 읽기 블록 16개 × 32 KiB (K + V) = 512 KiB", MEM, "middle")
    f.text(kx3 + 310, y + 68, "=", 18, "middle", 700)
    sx2 = kx3 + 330
    cells(f, sx2, y + 30, 8, 24, CMP, cs=8, fn=lambda i, j: .25 + .5 * (((i * 3 + j * 5) % 7) / 6))
    lab(f, sx2 + 96, y + 120, "S [16 × 2,048]", ["softmax → P"], color=CMP)
    times(f, sx2 + 214, y + 62)
    vx = sx2 + 232
    cells(f, vx, y + 14, 12, 8, MEM, cs=8)
    lab(f, vx + 32, y + 136, "V_h [2,048 × 128]", None, color=MEM)
    f.text(vx + 84, y + 68, "=", 18, "middle", 700)
    ox = vx + 104
    cells(f, ox, y + 30, 8, 16, CMP, cs=9)
    lab(f, ox + 72, y + 120, "O_h [16 × 128]", ["4개 모아 [64 × 128]"], color=CMP)
    strip(f, sy, [("②③ (128K)", "색인 키 16.8 MB · [4 × 128] × [128 × T] = 134 MFLOP · 8 FLOP/B · top-k 후보 = 블록 1,024개 (KV head마다)"),
                  ("④⑤", "KV head 4개 × 블록 16개 × 32 KiB = 2 MiB · 67 MFLOP · 32 FLOP/B · 읽기 단위 16 KiB 연속 · MSA2: KV 1개 256폭 · 16토큰 블록 4 KiB · top-k 128")])
    save(f)


# ---------------------------------------------------------------- t11 QSA
def t11_qsa():
    f, my, cy, sy = frame("t11-qsa", "QSA — 4토큰 색인 키를 1개로 묶어 블록 512개를 고르고, 고른 토큰을 512 B씩 읽음",
                          "Qwen3.8 · DSA와 다른 곳만 · q head 24 · KV head 2 (q head 12개가 KV head 1개를 같이 씀) · KV BF16",
                          mem_h=150, chip_h=490, gap=26)
    mx, my0 = 70, my + 58
    f.text(mx, my0 - 6, "블록 키 [T/4 × 128] BF16 — 256 B/블록", 13, weight=700, color=IDX)
    cells(f, mx, my0 + 8, 1, 30, IDX, cs=9, fn=lambda i, j: (BAD, 1) if j == 29 else .6, gap_c=24)
    f.text(mx, my0 + 46, "128K = 32,768행 · 8.4 MB · 전부 연속 읽기", 12, color=MUTED)
    kx = 560
    f.text(kx, my0 - 6, "K · V cache — 토큰마다 KV head 2개 × 256 × BF16 (K 또는 V · head 1개 = 512 B)", 13, weight=700, color=MEM)
    for h in range(2):
        for t in range(48):
            x = kx + t * 15 + (14 if t >= 36 else 0)
            blk = t // 4
            hi = blk in (1, 4, 5, 8, 10)
            f.rect(x, my0 + 10 + h * 22, 13, 18, MEM if hi else MEM_L, rx=2)
        f.text(kx - 8, my0 + 24 + h * 22, f"h{h}", 11, "end", 700, MEM)
    for b in range(1, 12):
        xx = kx + b * 60 - 1 + (14 if b * 4 >= 36 else 0)
        f.line(xx, my0 + 6, xx, my0 + 56, INK, 1.1)
    f.text(kx + 36 * 15 + 7, my0 + 36, "…", 13, "middle", 700, MUTED)
    f.text(kx, my0 + 76, "고른 블록(4토큰)의 K · V만 읽음 — 블록 512개 = 토큰 2,048개 + 아직 안 찬 끝 블록 최대 3토큰", 12, color=MUTED)
    # ⓪
    top = cy + 56
    tag(f, 60, top, "0", "4토큰마다 블록 키 1개 — 색인 k 4개 평균 → RMSNorm → 부분 RoPE (학습 없는 묶기)", 14.5)
    y = top + 26
    cells(f, 70, y, 4, 16, IDX, cs=9, a=.6)
    f.text(144, y + 52, "색인 k [4 × 128]", 12, "middle", 700, IDX)
    arrow(f, 222, y + 18, 246, y + 18, INK, 1.5)
    x = 250
    x += op(f, x, y + 23, "평균", "vec", size=12.5) + 6
    arrow(f, x, y + 18, x + 18, y + 18, INK, 1.4)
    x += 22
    x += op(f, x, y + 23, "RMSNorm · 부분 RoPE", "vec", size=12.5) + 6
    arrow(f, x, y + 18, x + 18, y + 18, INK, 1.4)
    x += 22
    cells(f, x, y + 13, 1, 16, IDX, cs=9)
    f.text(x + 72, y + 52, "블록 키 [128] 256 B", 12, "middle", 700, IDX)
    memtag(f, x + 158, y + 23, "▲ 쓰기 256 B", BAD)
    f.text(x + 270, y + 22, "앞 3토큰의 색인 k는 블록이 찰 때까지 따로 둠 (보관 위치는 구현마다 다름)", 12, color=MUTED)
    # ②③
    s_top = top + 112
    tag(f, 60, s_top, "2·3", "블록 고르기 — 블록 점수 → top-512 블록 → 토큰 번호 2,048개 (+ 끝 3토큰)", 14.5)
    y = s_top + 24
    cells(f, 70, y + 10, 4, 16, IDX, cs=9)
    f.text(144, y + 66, "색인 q [4 × 128]", 12, "middle", 700, IDX)
    times(f, 236, y + 22)
    kx2 = 256
    cells(f, kx2, y, 8, 30, IDX, cs=7, a=.55, gap_c=22)
    f.text(kx2 + 108, y + 76, "블록 키ᵀ [128 × T/4]", 12, "middle", 700, IDX)
    memtag(f, kx2 + 108, y + 100, "▼ 읽기 8.4 MB (128K · 연속)", IDX, "middle")
    f.text(kx2 + 236, y + 30, "=", 18, "middle", 700)
    sx = kx2 + 254
    cells(f, sx, y + 10, 4, 24, CMP, cs=9, fn=lambda i, j: .15 + .7 * (((i * 5 + j * 7) % 9) / 8))
    f.text(sx + 108, y + 66, "[4 × T/4]", 12, "middle", 700, CMP)
    arrow(f, sx + 222, y + 28, sx + 244, y + 28, INK, 1.4)
    x = sx + 248
    x += op(f, x, y + 33, "ReLU · head 4개 합", "vec", size=12.5) + 6
    arrow(f, x, y + 28, x + 18, y + 28, INK, 1.4)
    x += 22
    cells(f, x, y + 24, 1, 16, CMP, cs=9, fn=lambda i, j: .2 + .7 * ((j * 5 % 7) / 6))
    f.text(x + 72, y + 66, "블록 점수 [T/4]", 12, "middle", 700, CMP)
    x += 154
    arrow(f, x, y + 28, x + 18, y + 28, INK, 1.4)
    x += 22
    x += op(f, x, y + 33, "top-512", "sel", size=12.5) + 6
    arrow(f, x, y + 28, x + 18, y + 28, INK, 1.4)
    x += 22
    cells(f, x, y + 24, 1, 12, IDX, cs=9)
    f.text(x + 54, y + 66, "토큰 번호 [2,048]", 12, "middle", 700, IDX)
    f.text(x + 54, y + 82, "KV head 2개가 같이 씀", 11.5, "middle", 400, MUTED)
    # ④⑤
    a_top = s_top + 148
    tag(f, 60, a_top, "4·5", "KV head h마다 — 고른 토큰의 K · V를 512 B씩 읽어 q head 12개로 attention (h = 0, 1)", 14.5)
    y = a_top + 24
    cells(f, 70, y + 20, 6, 16, CMP, cs=9)
    f.text(144, y + 90, "Q_h [12 × 256]", 12, "middle", 700, CMP)
    times(f, 236, y + 44)
    kx3 = 256
    cells(f, kx3, y + 6, 8, 32, MEM, cs=8, gap_c=24)
    for b in range(1, 6):
        f.line(kx3 + b * 32, y + 3, kx3 + b * 32, y + 73, WHITE, 1.6)
    f.text(kx3 + 132, y + 98, "K_hᵀ [256 × 2,051]", 12, "middle", 700, MEM)
    f.text(kx3 + 132, y + 114, "토큰 1개 = 512 B · 4토큰 블록 단위로 고름", 11.5, "middle", 400, MUTED)
    memtag(f, kx3 + 132, y + 140, "▼ 읽기 2,051 × (K + V) 512 B = 2.1 MB (head마다)", MEM, "middle")
    f.text(kx3 + 286, y + 46, "=", 18, "middle", 700)
    sx2 = kx3 + 304
    cells(f, sx2, y + 20, 6, 24, CMP, cs=9, fn=lambda i, j: .25 + .5 * (((i * 3 + j * 5) % 7) / 6))
    f.text(sx2 + 108, y + 90, "S [12 × 2,051]", 12, "middle", 700, CMP)
    times(f, sx2 + 236, y + 44)
    vx = sx2 + 254
    cells(f, vx, y + 2, 12, 8, MEM, cs=7)
    f.text(vx + 28, y + 108, "V_h [2,051 × 256]", 12, "middle", 700, MEM)
    f.text(vx + 76, y + 46, "=", 18, "middle", 700)
    ox = vx + 94
    cells(f, ox, y + 20, 6, 16, CMP, cs=9)
    f.text(ox + 72, y + 90, "O_h [12 × 256]", 12, "middle", 700, CMP)
    arrow(f, ox + 150, y + 46, ox + 172, y + 46, INK, 1.4)
    op(f, ox + 176, y + 51, "× sigmoid(gate)", "vec", size=12.5)
    strip(f, sy, [("②③ (128K)", "블록 키 8.4 MB · [4 × 128] × [128 × T/4] = 34 MFLOP · 4 FLOP/B · top-k 후보 = 블록 32,768개 → 512개"),
                  ("④⑤", "토큰 2,051개 × KV head 2개 × (K + V) 512 B = 4.2 MB · 50 MFLOP · 12 FLOP/B · 읽기 단위 512 B")])
    save(f)


ALL = [t01_map, t02_layout, t03_project, t04_index, t05_topk, t06_gather, t07_attn, t08_combine, t09_csa, t10_msa, t11_qsa]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(w in fn.__name__ for w in want):
            fn()
