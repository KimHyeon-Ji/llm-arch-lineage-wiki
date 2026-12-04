"""sparse attention을 roofline 식에 넣는 과정 — 같은 틀(위 HBM · 아래 SM · 화살표 = 읽는 양)로 이어 그림.
그림에는 데이터 · op · 읽는 양만 넣고, 식과 설명은 본문(guide-roofline.md)에 씀.

  <venv python> tools/make_sparse_frames.py [s0 s1 ...]   → figures/s*.svg · *.png

s0-full       기준: Full — 읽기 = 저장 = T·r
s1-store      저장량 ≠ 읽기량 — 저장은 전부, 읽기는 색인 키 + 고른 줄
s2-scatter    연속 vs 흩어진 읽기 — 색인 키는 이어 읽고, KV는 656 B씩 흩어 읽음
s2b-chunk     덩어리마다 붙는 비용 — 연속 · 토큰 단위 · 블록 단위 (시간 막대)
s3b-block     토큰 vs 블록 — 색인 키 수와 KV를 가져오는 모양
s4-topk       top-k가 하는 일 — 점수 T개 중 큰 k개의 위치를 골라 골라 읽기에 넘김
s4b-topk      top-k — 행 수가 SM을 얼마나 채우나
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import make_roofline_figs as rf   # noqa: E402

st, mr = rf.st, rf.mr
INK, MU = rf.INK, rf.MU
READ_C, KV_L, PINK, TEAL = rf.READ_C, rf.KV_L, rf.PINK, rf.TEAL
HBM_BG, SM_BG, DONE_C, MISS_C = rf.HBM_BG, rf.SM_BG, rf.DONE_C, rf.MISS_C
arrow, kb, CropFig = rf.arrow, rf.kb, rf.CropFig
HL, HL_S = "#fff4d1", "#f2c14e"           # 이번 절에서 바뀐 곳
SEL_TOK = (2, 7, 11, 14)
SEL_BLK = (8, 9, 10, 11)
IDX_C, IDX_L = "#f6b08f", "#fde3d6"
LIGHT = "#eceef4"
WASTE_C = "#f2a7a0"
DASH_C = "#8a90a2"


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


def op_card(f, x0, x1, title, unit, ucol, hl=False):
    y, h = 432, 100
    fill, stroke = (HL, HL_S) if hl else ("#ffffff", "#b8c7e0")
    f.rect(x0, y, x1 - x0, h, fill, stroke, 12, 2 if hl else 1.6)
    f.text((x0 + x1) / 2, y + 40, title, 17, "middle", 800)
    pw = mr.text_w(unit, 12.5) + 20
    f.rect((x0 + x1) / 2 - pw / 2, y + 58, pw, 24, ucol, "none", 12)
    f.text((x0 + x1) / 2, y + 75, unit, 12.5, "middle", 800, "#ffffff")


def frame(name, h=460):
    """HBM 띠 + SM 띠만 그린 틀 (x 30 ~ 1020, y 106 ~ 106 + h로 잘라 저장)."""
    f = CropFig(name, 30, 106, 990, h)
    f.rect(40, 116, 970, 176, HBM_BG, "none", 12)
    f.text(60, 144, "HBM", 16, weight=800)
    f.text(108, 144, "저장", 13, color=MU)
    f.rect(40, 404, 970, 150, SM_BG, "none", 12)
    f.text(60, 426, "SM", 16, weight=800)
    f.text(96, 426, "계산", 13, color=MU)
    return f


def store_box(f, text):
    """저장되는 범위 — 초록 점선 + 라벨."""
    f.raw(f'<rect x="60" y="158" width="930" height="116" rx="14" fill="none" stroke="{mr.GREEN}" '
          f'stroke-width="2.6" stroke-dasharray="8 5"/>')
    tag(f, 986, 150, text, mr.GREEN, "end", 13)


def sparse_left(f, mode, hl_op=None):
    blk = mode == "block"
    data_card(f, 70, 168, 270, "색인 키 · " + ("T ÷ b개" if blk else "T개"), mr.ORANGE, 4 if blk else 12,
              sel=tuple(range(12)), light="#fde3d6", dark="#f6b08f")
    data_card(f, 370, 168, 610, "KV cache · T줄", mr.BLUE, 16, sel=SEL_BLK if blk else SEL_TOK, blocks=4 if blk else 0)
    boxes = [(70, 300, "색인 점수", "tensor core", TEAL), (336, 536, "top-k", "비교 · 선택", PINK),
             (572, 800, "골라 읽기", "tensor core", TEAL)]
    hls = hl_op if isinstance(hl_op, (tuple, list)) else (hl_op,)
    for i, (x0, x1, t, u, c) in enumerate(boxes):
        op_card(f, x0, x1, t, u, c, hl=(t in hls))
        if i < len(boxes) - 1:
            rf.dash_arrow(f, x1 + 6, 482, boxes[i + 1][0] - 4)
    arrow(f, 185, 266, 185, 428, READ_C, 4 if blk else 9)
    if blk:
        arrow(f, 690, 266, 690, 428, READ_C, 6)
    else:
        for i in SEL_TOK:
            x = 392 + i * (570 / 16) + 15
            arrow(f, x, 266, 690 + (x - 690) * 0.45, 428, READ_C, 2.4)


# ------------------------------------------------------------------ s0 Full
def s0():
    f = frame("s0-full")
    data_card(f, 70, 168, 910, "KV cache · T줄", mr.BLUE, 24, sel=tuple(range(24)))
    store_box(f, "저장 = T·r")
    op_card(f, 330, 710, "attention", "tensor core", TEAL)
    arrow(f, 520, 266, 520, 428, READ_C, 14)
    tag(f, 548, 356, "읽기 = T·r (전부)", READ_C)
    mr.save(f)


# ------------------------------------------------------------------ s1 저장량 vs 읽기량
def s1():
    f = frame("s1-store")
    sparse_left(f, "store")
    store_box(f, "저장 = 색인 키 + KV 전부")
    tag(f, 204, 352, "읽기 T·r_I", READ_C)
    tag(f, 860, 352, "읽기 k·r", READ_C)
    mr.save(f)


# ------------------------------------------------------------------ s2 연속 vs 흩어짐
def s2():
    f = frame("s2-scatter")
    sparse_left(f, "scatter")
    f.raw(f'<rect x="364" y="162" width="622" height="108" rx="12" fill="none" stroke="{HL_S}" stroke-width="2.6"/>')
    tag(f, 204, 352, "연속 읽기", READ_C)
    tag(f, 752, 352, "흩어진 읽기 · 656 B씩", MISS_C)
    mr.save(f)


# ------------------------------------------------------------------ s2b 덩어리마다 붙는 비용 (시간 막대)
def s2b():
    f = mr.Fig("s2b-chunk", 980, 300)
    x = 20
    for lab, col in (("데이터 전송", READ_C), ("덩어리마다 붙는 비용", WASTE_C)):
        f.rect(x, 22, 18, 18, col, "none", 3)
        f.text(x + 26, 37, lab, 14.5, color=MU)
        x += 26 + mr.text_w(lab, 14.5) + 34
    X0, OV, DU = 280, 16, 44                      # 막대 시작 · 비용 폭 · 데이터 1덩어리(656 B) 폭
    rows = [("연속 읽기 (Full · 색인 키)", [8], "비용 1번"),
            ("흩어진 읽기 · 토큰 단위", [1] * 8, "비용 8번"),
            ("흩어진 읽기 · 블록 단위", [4] * 2, "비용 2번")]
    for i, (lab, chunks, note) in enumerate(rows):
        y = 70 + i * 66
        f.text(20, y + 22, lab, 15, weight=800)
        xx = X0
        for n in chunks:
            f.rect(xx, y, OV, 32, WASTE_C, "none", 3)
            xx += OV
            for j in range(n):
                f.rect(xx + 1, y, DU - 2, 32, READ_C, "none", 3)
                xx += DU
            xx += 3
        f.text(xx + 14, y + 22, note, 15, weight=800, color=MISS_C if len(chunks) > 2 else DONE_C)
    arrow(f, X0, 284, 940, 284, MU, 1.6)
    f.text(944, 289, "시간", 13, color=MU)
    mr.save(f)



# ------------------------------------------------------------------ s3b 토큰 vs 블록
def s3b():
    f = mr.Fig("s3b-block", 980, 350)
    x = 20
    for lab, col in (("색인 키", IDX_C), ("고른 KV", READ_C), ("안 읽는 KV", LIGHT)):
        f.rect(x, 22, 18, 18, col, "#c9ccd6" if col == LIGHT else "none", 3, 1)
        f.text(x + 26, 37, lab, 14.5, color=MU)
        x += 26 + mr.text_w(lab, 14.5) + 34
    n, w, h, cx = 32, 22, 26, 110

    def cells(y, k, fill_fn, block=0):
        for i in range(k):
            f.rect(cx + i * w + 1, y, w - 2, h, fill_fn(i), "none", 3)
        if block:
            for bi in range(k // block):
                f.raw(f'<rect x="{cx + bi * block * w - 1.5:.1f}" y="{y - 3}" width="{block * w + 3:.1f}" '
                      f'height="{h + 6}" rx="5" fill="none" stroke="#8a90a2" stroke-width="1.4"/>')

    tok_sel, blk_sel = (1, 5, 6, 11, 17, 22, 26, 30), (1, 5)
    groups = [("토큰 단위 (DSA)", 32, "T개", lambda i: READ_C if i in tok_sel else LIGHT, 0, "1줄씩 8번"),
              ("블록 단위 (QSA · b = 4)", 8, "T/4개", lambda i: READ_C if i // 4 in blk_sel else LIGHT, 4, "4줄씩 2번")]
    for g, (name, nkey, klab, kv_fill, blk, rlab) in enumerate(groups):
        y = 78 + g * 140
        f.text(20, y, name, 15.5, weight=800)
        f.text(20, y + 36, "색인 키", 14, weight=700, color=MU)
        cells(y + 16, nkey, lambda i: IDX_C)
        f.text(cx + nkey * w + 12, y + 35, klab, 14.5, weight=800, color=INK)
        f.text(20, y + 80, "KV", 14, weight=700, color=MU)
        cells(y + 60, n, kv_fill, blk)
        f.text(cx + n * w + 14, y + 79, rlab, 14.5, weight=800, color=MISS_C if g == 0 else DONE_C)
    mr.save(f)


# ------------------------------------------------------------------ s4 top-k가 하는 일
def s4():
    f = mr.Fig("s4-topk", 1000, 250)
    sc = [0.30, 0.45, 0.25, 0.92, 0.40, 0.35, 0.55, 0.20, 0.38, 0.85, 0.42, 0.30,
          0.50, 0.28, 0.95, 0.33, 0.47, 0.26, 0.36, 0.44, 0.80, 0.31, 0.52, 0.29]
    thr = 0.67
    top = [i for i, v in enumerate(sc) if v > thr]
    base, hmax, x0, step, bw = 214, 150, 20, 20, 15
    f.text(x0, 36, "색인 점수 · T개", 15, weight=800)
    for i, v in enumerate(sc):
        f.rect(x0 + i * step, base - v * hmax, bw, v * hmax, PINK if i in top else "#f9dbe7", "none", 2)
    f.line(x0 - 6, base, x0 + len(sc) * step, base, "#c9ccd6", 1.4)
    ty = base - thr * hmax
    f.raw(f'<line x1="{x0 - 6}" y1="{ty:.1f}" x2="{x0 + len(sc) * step}" y2="{ty:.1f}" stroke="{MISS_C}" '
          f'stroke-width="1.8" stroke-dasharray="6 4"/>')
    f.text(x0 + len(sc) * step + 8, ty + 5, "경계값", 13.5, weight=800, color=MISS_C)
    arrow(f, 572, 140, 636, 140, MU, 2.4)
    px = 650
    f.text(px, 106, "위치 k개", 15, weight=800)
    for j, i in enumerate(top):
        f.rect(px + j * 38, 122, 34, 36, PINK, "none", 6)
        f.text(px + j * 38 + 17, 146, str(i), 14, "middle", 800, "#ffffff")
    arrow(f, 806, 140, 866, 140, MU, 2.4)
    f.rect(878, 112, 110, 56, "#ffffff", "#b8c7e0", 10, 1.6)
    f.text(933, 146, "골라 읽기", 15, "middle", 800)
    mr.save(f)


# ------------------------------------------------------------------ s4b top-k: 행 수가 SM을 얼마나 채우나
def sm_grid(f, x0, y0, busy, color, cols=22, rows=6, s=17, gap=2):
    for i in range(cols * rows):
        r_, c_ = divmod(i, cols)
        f.rect(x0 + c_ * (s + gap), y0 + r_ * (s + gap), s, s, color if i < busy else LIGHT, "none", 3)


def s4b():
    f = mr.Fig("s4b-topk", 960, 250)
    for x0, head, busy, lab in ((20, "요청 1개 → 행 1개", 4, "SM 몇 개만 일함 → 지연이 시간을 정함"),
                                (500, "요청 64개 → 행 64개", 132, "SM이 다 참 → 처리량이 시간을 정함")):
        f.text(x0, 34, head, 15.5, weight=800)
        sm_grid(f, x0, 50, busy, PINK)
        f.text(x0, 196, lab, 14.5, weight=800, color=DONE_C)
    f.text(20, 232, "칸 하나 = SM 1개 (H200 132개)", 13, color=MU)
    mr.save(f)


ALL = (s0, s1, s2, s2b, s3b, s4, s4b)

if __name__ == "__main__":
    only = sys.argv[1:]
    for g in ALL:
        if not only or g.__name__ in only:
            g()
