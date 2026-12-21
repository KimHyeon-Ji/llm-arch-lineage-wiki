"""kernel-compare-claude 그림 공통 도구.

양식은 ../../figures-claude/의 간결판 그림(make_read_brief_figures.py)과 같음 — 같은 도구를 불러 씀.
그림은 이 폴더에 *.svg · *.png로 저장 (PNG는 headless Chrome 2배).
"""
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "figures-claude"))

from make_figures import (Fig, card, pill, arrow, title, text_w, BROWSER, FONT,  # noqa: E402,F401
                          INK, MUTED, AXIS, GRID, BOX, BOX_E, MEM, MEM_L, CMP, CMP_L,
                          IDX, IDX_L, CVT, CVT_L, GRAY_L, GRAY_M)
from make_deepdive_figures import HL, HL_E, brace  # noqa: E402,F401
from make_report_figures import (TOK, XIN, NT, GAPR, CELL, GAP, SEL, LOW, PROB,  # noqa: E402,F401
                                 grid, dim, junc, wbox, tag, tagc, route, rich, row_y)

WHITE = "#ffffff"
WIN, WIN_L = "#8a63d2", "#ece4fa"     # 최근 창 (CSA · HCA의 원본 128행)

# ---------------------------------------------------------------- GPU 수치 (모든 그림 공통)
# H800: 간결판과 같음 (FlashMLA dense 문서: BF16 실용 최대 865 TFLOPS · HBM 3,350 GB/s)
# B200: NVIDIA 스펙 (BF16 dense 2,250 TFLOPS · FP8 4,500 TFLOPS · HBM 8,000 GB/s)
H800 = dict(bf16=865e12, bw=3350e9)
B200 = dict(bf16=2250e12, fp8=4500e12, bw=8000e9)


def ns(x):
    return x * 1e9


def kib(b):
    return b / 1024


def pct(v):
    """12.5 → '12.5%' · 100 → '100%' · 0.195 → '0.2%'."""
    return f"{round(v)}%" if abs(v - round(v)) < 0.05 and v >= 1 else f"{v:.1f}%"


def bytes_bars(name, ttl, sub, legend_items, ctxs, dense_lab, segs, h=530, note=None):
    """s02-read-bytes와 같은 모양. ctxs = [(T, 이름)]. segs(T) = [(비율 %, 색)] (아래에서 위로)."""
    f = Fig(name, 1500, h)
    title(f, ttl, sub)
    legend(f, 40, 127, legend_items, 15.5, 40)
    PX0, PX1, Y100, Y0 = 100, 1460, 180, h - 60
    pp = (Y0 - Y100) / 100
    for g in (0, 50, 100):
        f.line(PX0, Y0 - g * pp, PX1, Y0 - g * pp, GRID, 1.5)
        f.text(PX0 - 12, Y0 - g * pp + 5, f"{g}%", 14, "end", color=MUTED)
    gw, bw = (PX1 - PX0) / len(ctxs), 60
    for i, (t, lab) in enumerate(ctxs):
        gx = PX0 + i * gw
        b1, b2 = gx + 30, gx + 30 + bw + 12
        f.rect(b1, Y100, bw, Y0 - Y100, MEM, rx=4)
        f.text(b1 + bw / 2, Y100 + 22, "100%", 14, "middle", 700, WHITE)
        y = Y0
        tot = 0
        for k, (v, col) in enumerate(segs(t)):
            hh = max(v * pp, 3)
            f.rect(b2, y - hh, bw, hh, col, rx=3)
            if hh > 22:
                f.text(b2 + bw / 2, y - hh / 2 + 5, pct(v), 13, "middle", 700, WHITE)
            elif k == len(segs(t)) - 1:
                f.text(b2 + bw + 6, y - hh / 2 + 5, pct(v), 13, weight=700, color=col)
            y -= hh
            tot += v
        f.text(b2 + bw / 2, y - 10, pct(tot), 19, "middle", 700)
        f.text((b1 + b2 + bw) / 2, h - 30, f"문맥 {lab}", 16.5, "middle", 700)
    if note:
        f.text(1460, 160, note, 13.5, "end", color=MUTED)
    save(f)


def hbars(name, ttl, sub, rows, vmax, ticks, fmt, lab_w=420, h_row=64, legend_items=None, unit_lab=""):
    """가로 막대. rows = [(이름, 부제, [(값, 색)], 끝 글자, 강조)]  값은 쌓음."""
    top = 150 if legend_items else 118
    H = top + len(rows) * h_row + 60
    f = Fig(name, 1500, H)
    title(f, ttl, sub)
    if legend_items:
        legend(f, 40, 125, legend_items)
    X0, X1 = 40 + lab_w, 1300
    px = (X1 - X0) / vmax
    for t in ticks:
        f.line(X0 + t * px, top - 6, X0 + t * px, top + len(rows) * h_row, GRID, 1.2)
        f.text(X0 + t * px, top + len(rows) * h_row + 24, fmt(t), 13.5, "middle", color=MUTED)
    if unit_lab:
        f.text(X1, top + len(rows) * h_row + 48, unit_lab, 13.5, "end", 600, MUTED)
    for i, (nm, sb, segs, end, hl) in enumerate(rows):
        y = top + i * h_row
        if hl:
            f.rect(40, y + 2, 1420, h_row - 6, HL, HL_E, 10, 1.2)
        f.text(56, y + (26 if sb else 38), nm, 16.5, weight=700)
        if sb:
            f.text(56, y + 48, sb, 13, color=MUTED)
        x = X0
        for v, col in segs:
            f.rect(x, y + 14, max(v * px, 2), h_row - 30, col, rx=4)
            x += max(v * px, 2)
        f.text(x + 10, y + h_row / 2 + 4, end, 15, weight=700)
    f.line(X0, top - 6, X0, top + len(rows) * h_row, AXIS, 1.5)
    save(f)


def save(f):
    with open(os.path.join(HERE, f.name + ".svg"), "w", encoding="utf-8") as fh:
        fh.write(f.svg())
    if BROWSER:
        with tempfile.TemporaryDirectory() as td:
            html = os.path.join(td, "fig.html")
            with open(html, "w", encoding="utf-8") as fh:
                fh.write(f'<html><body style="margin:0;background:#fff">{f.svg()}</body></html>')
            subprocess.run([BROWSER, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                            "--force-device-scale-factor=2", f"--window-size={f.w},{f.h}",
                            f"--screenshot={os.path.join(HERE, f.name + '.png')}", "file:///" + html.replace("\\", "/")],
                           check=False, capture_output=True, timeout=120)
    print("ok", f.name)


def legend(f, x, y, items, size=15, gap=36):
    """items = [(색, 글자)] 또는 [(색, 테두리, 점선, 글자)] — 작은 네모 + 글자."""
    for it in items:
        if len(it) == 2:
            c, lab = it
            f.rect(x, y - 15, 18, 18, c, rx=3)
        else:
            c, e, dash, lab = it
            f.rect(x, y - 15, 18, 18, c, e, 3, 1.4, dash)
        f.text(x + 26, y, lab, size)
        x += 26 + text_w(lab, size) + gap
    return x


# ---------------------------------------------------------------- 행렬로 본 attention 연산 (종류마다)
PHS = 556            # 패널 1개 높이
BR = 4               # 블록 선택 그림에서 블록 1개 = 4칸
BSEL = [1, 4]        # 블록 선택 그림에서 선택한 블록 (24칸 = 블록 6개 · 4번째 블록 앞에 줄임표)
ESEL = [2, 7, 13, 19]  # 엔트리 선택 그림에서 선택한 행


def _block_keys(f, x, top, cols, color, sel=None, base=.8, low=.15):
    """블록마다 1칸 (세로로 4칸 높이). 반환 = 블록 가운데 y 목록."""
    nb = NT // BR
    f.rect(x - 3, top - 3, cols * CELL + 6, NT * CELL + GAP + 6, WHITE, GRAY_M, 4, 1.2)
    ys = []
    for b in range(nb):
        y0 = top + b * BR * CELL + (GAP if b * BR >= GAPR else 0)
        a = base if sel is None else (.92 if b in sel else low)
        for j in range(cols):
            f.rect(x + j * CELL + .5, y0 + .5, CELL - 1, BR * CELL - 1, color, rx=1.5)
            f.raw(f'<rect x="{x + j * CELL + .5:.1f}" y="{y0 + .5:.1f}" width="{CELL - 1}" height="{BR * CELL - 1}" '
                  f'rx="1.5" fill="{WHITE}" fill-opacity="{1 - a:.2f}"/>')
        ys.append(y0 + BR * CELL / 2)
    f.text(x + cols * CELL / 2, top + GAPR * CELL + GAP / 2 + 4.5, "⋮", 12, "middle", 700, MUTED)
    return ys


def matrix_panel(f, py, c):
    """종류 1개의 attention 연산을 행렬로 그림 (s01-matrix와 같은 배치).

    c 키:
      name, q_dim, q_label, q_div, heads, out_label, proj_label
      mode: "dense" | "token" | "block"           선택 방식 (dense = 선택하지 않음)
      idx: {keys, keys_shape, rows, score, topk, topk_shape, q_note}   (mode != dense)
      kv: {label, rows, dim, div, kv_split}       kv_split = (K 폭, V 폭) 글자 → GQA처럼 K · V가 따로일 때
      idx["tok_keys"]: block 모드에서 색인 키를 토큰 칸으로 그림 (점수만 블록마다)
      sel_shape: [(글자, 색, 굵기)]               선택한 KV 모양
      read_pill, cols_label, kcol                 읽기 방식 · 점수 열 수
      window: 글자 또는 None                       최근 창 (원본 행을 항상 연속으로 읽음)
      none_note: dense 패널에서 ②·③ 자리에 쓸 글
      hl_kv: 읽는 방식이 바뀐 단계면 True
    """
    mode = c["mode"]
    sparse = mode != "dense"
    yq, RT, TT = py + 104, py + 146, py + 204
    TM, BOT, P2 = TT + 126, py + 540, py + 196
    XKV, XJ, XS, XA, XT = 626, 825, 900, 925, 1176
    f.rect(40, py, 1420, PHS, BOX, BOX_E, 14, 1.5)
    f.text(60, py + 40, c["name"], 23, weight=700)
    if c.get("sub"):
        f.text(60 + text_w(c["name"], 23) + 16, py + 40, c["sub"], 15, color=MUTED)

    # ① 쿼리
    f.text(60, yq - 13, "입력 x", 13, weight=600, color=MUTED)
    grid(f, 60, yq - 5, 1, 7, XIN)
    arrow(f, 136, yq, 196, yq, INK, 1.8)
    wbox(f, 200, yq)
    arrow(f, 249, yq, 271, yq, INK, 1.8)
    grid(f, 276, yq - 30, 6, 9, CMP, div_c=c.get("q_div"))
    dim(f, 276, yq - 41, 366, yq - 41, c["q_dim"])
    tag(f, 378, yq - 12, 1, c["q_label"], 15)
    route(f, [(371, yq), (XJ - 13, yq)])

    # ② 색인 점수 · ③ top-k
    if sparse:
        ix = c["idx"]
        f.rect(54, RT, 528, BOT - RT, IDX_L, IDX, 12, 1.8)
        tag(f, 110, RT + 28, 2, ix.get("title", "색인 점수"))
        route(f, [(95, yq + 9), (95, TM), (116, TM)])
        wbox(f, 120, TM)
        arrow(f, 169, TM, 191, TM, INK, 1.8)
        grid(f, 196, TM - 15, 3, 2, IDX)
        f.text(206, TM + 34, ix.get("q_note", "색인 q"), 12.5, "middle", 600, MUTED)
        f.text(236, TM + 7, "×", 20, "middle", 700)
        dim(f, 276, TT, 276, TT + 252, ix["rows"], TOK, 700)
        if mode == "block":
            if ix.get("tok_keys"):                          # 색인 키는 토큰(또는 몇 토큰)마다, 점수는 블록마다
                grid(f, 288, TT, NT, 2, IDX, gap_r=GAPR)
            else:
                _block_keys(f, 288, TT, 2, IDX)
            arrow(f, 315, TM, 388, TM, INK, 1.8)
            bys = _block_keys(f, 394, TT, 1, IDX, sel=BSEL)
        else:
            sel = c.get("sel_rows", SEL)
            grid(f, 288, TT, NT, 2, IDX, gap_r=GAPR)
            arrow(f, 315, TM, 388, TM, INK, 1.8)
            grid(f, 394, TT, NT, 1, IDX, ra=[1 if i in sel else LOW[i] for i in range(NT)], gap_r=GAPR)
        tag(f, 448, RT + 28, 3, "top-k")
        f.rect(452, TT - 3, 28, 258, INK, rx=8)
        f.raw(f'<text transform="rotate(-90 471 {TM:.1f})" x="471" y="{TM:.1f}" font-family="{FONT}" font-size="14" '
              f'text-anchor="middle" font-weight="700" fill="#ffffff">top-k</text>')
        if mode == "block":
            for b in BSEL:
                f.line(409, bys[b], 450, bys[b], INK, 1.4)
                y0 = row_y(TT, b * BR) - CELL / 2
                f.raw(f'<path d="M482,{bys[b]:.1f} L{XKV - 18},{bys[b]:.1f}" stroke="{INK}" stroke-width="1.4" fill="none"/>')
                f.raw(f'<path d="M{XKV - 8},{y0 + 1:.1f} h-6 v{BR * CELL - 2} h6" stroke="{INK}" stroke-width="1.6" fill="none"/>')
                arrow(f, XKV - 18, bys[b], XKV - 13, bys[b], INK, 1.4)
        else:
            for i in c.get("sel_rows", SEL):
                f.line(409, row_y(TT, i), 450, row_y(TT, i), INK, 1.4)
                arrow(f, 482, row_y(TT, i), XKV - 6, row_y(TT, i), INK, 1.4)
        for cx, i, nm, shp in ((298, 2, ix["keys"], ix["keys_shape"]), (399, 2, ix["score"], ix["score_shape"]),
                               (524, 3, ix["topk"], ix["topk_shape"])):
            tagc(f, cx, TT + 274, i, nm)
            f.text(cx, TT + 291, shp, 12.5, "middle", color=MUTED)
        pill(f, 180, TT + 320, ix.get("read", "연속 읽기"), MEM_L, size=13)
    else:
        f.rect(54, RT, 528, BOT - RT, WHITE, GRAY_M, 12, 1.4, "6 5")
        for k, line in enumerate(c.get("none_note", ["② 색인 점수 · ③ top-k 없음"])):
            f.text(318, TM + 6 + k * 26, line, 16 if k == 0 else 14, "middle", 700 if k == 0 else 400,
                   AXIS if k == 0 else MUTED)

    # ④ KV 읽기
    kv = c["kv"]
    hl = c.get("hl_kv", sparse)
    f.rect(590, RT, 296, BOT - RT, HL if hl else WHITE, HL_E if hl else BOX_E, 12, 2.4 if hl else 1.5)
    tag(f, 728, RT + 28, 4, "KV 읽기")
    ncol = 9
    if kv.get("kv_split"):
        dim(f, XKV, TT - 11, XKV + 40, TT - 11, kv["kv_split"][0], size=11.5)
        dim(f, XKV + 50, TT - 11, XKV + 90, TT - 11, kv["kv_split"][1], size=11.5)
        div = 5
        ncol = 10
    else:
        dim(f, XKV, TT - 11, XKV + 90, TT - 11, kv["dim"])
        div = kv.get("div")
    if mode == "token":
        sel = c.get("sel_rows", SEL)
        grid(f, XKV, TT, NT, ncol, MEM, ra=[.92 if i in sel else .13 for i in range(NT)], gap_r=GAPR, div_c=div)
        for k, i in enumerate(sel):
            arrow(f, XKV + ncol * CELL + 5, row_y(TT, i), 775, TM - 20 + k * 10 * 5 / max(len(sel), 5), MEM, 1.3)
        gh = len(sel)
        grid(f, 780, TM - 25, gh, ncol, MEM, base=.92, div_c=div)
        sel_y = TM - 25 + gh * CELL
    elif mode == "block":
        rows_sel = [b * BR + r for b in BSEL for r in range(BR)]
        grid(f, XKV, TT, NT, ncol, MEM, ra=[.92 if i in rows_sel else .13 for i in range(NT)], gap_r=GAPR, div_c=div)
        gh = len(rows_sel)
        g0 = TM - 40
        for k, b in enumerate(BSEL):
            ya, yb = row_y(TT, b * BR) - 4, row_y(TT, b * BR + BR - 1) + 4
            ta = g0 + k * BR * CELL + 4
            arrow(f, XKV + ncol * CELL + 5, (ya + yb) / 2, 775, ta + BR * CELL / 2 - 4, MEM, 1.6)
        grid(f, 780, g0, gh, ncol, MEM, base=.92, div_c=div)
        f.line(777, g0 + BR * CELL, 780 + ncol * CELL + 3, g0 + BR * CELL, INK, 1.2)
        sel_y = g0 + gh * CELL
    else:
        dim(f, XKV - 14, TT, XKV - 14, TT + 252, kv["rows"], TOK, 700)
        grid(f, XKV, TT, NT, ncol, MEM, gap_r=GAPR, base=.85, div_c=div)
        sel_y = None
    if sparse:
        tagc(f, XJ, sel_y + 22, 4, c.get("sel_name", "선택한 KV"))
        rich(f, XJ, sel_y + 40, c["sel_shape"], 12.5, "middle")
        route(f, [(XJ, TM - 45 if mode == "block" else TM - 30), (XJ, yq + 13)], MEM, 2)
        arrow(f, 780 + ncol * CELL + 4, TM, XA - 13, TM, MEM, 2)
    else:
        f.line(XKV + ncol * CELL + 5, TM, XJ, TM, MEM, 5)
        route(f, [(XJ, TM), (XJ, yq + 13)], MEM, 5)
        arrow(f, XJ, TM, XA - 13, TM, MEM, 5)
        f.raw(f'<circle cx="{XJ}" cy="{TM:.1f}" r="5.5" fill="{MEM}"/>')
    if c.get("window"):                                     # 최근 창: 원본 행을 항상 연속으로 읽음
        wy = TT + 196 if sparse else TT + 168
        wx = 780 if sparse else 740
        grid(f, wx, wy, 3, ncol, WIN, base=.85, div_c=div)
        f.text(wx + ncol * CELL / 2, wy + 50, c["window"], 12.5, "middle", 700, WIN)
        route(f, [(wx + ncol * CELL + 4, wy + 15), (893 if sparse else XJ + 40, wy + 15),
                  (893 if sparse else XJ + 40, TM + 6)], WIN, 1.6)
    tag(f, 604, TT + 278, 4, kv["label"], 14.5)
    pill(f, 604, TT + 320, c["read_pill"], CMP_L if sparse else MEM_L, size=13)

    # ⑤ attention
    tag(f, XS, py + 34, 5, "attention — QK → softmax → PV")
    junc(f, XJ, yq)
    f.text(XJ, yq - 21, "QK", 15.5, "middle", 700)
    arrow(f, XJ + 13, yq, XS - 6, yq, INK, 1.8)
    f.text(XS - 8, yq - 21, c["heads"], 12, "end", 600, MUTED)
    narrow = sparse or c.get("narrow")
    nc = 5 if narrow else NT
    for top, ca, base in ((yq - 30, None, .6), (P2, [.3, .45, .6, .5, .95] if narrow else PROB, None)):
        if narrow:
            f.rect(XS - 3, top - 3, 258, 66, "none", GRAY_M, 4, 1.2, "5 4")
            f.text(XS + 156, top + 35, c.get("dense_note", "dense는 T열"), 12.5, "middle", color=AXIS)
        grid(f, XS, top, 6, nc, CMP, ca=ca, base=base or .8, gap_c=None if narrow else GAPR)
    if narrow:
        dim(f, XS, yq - 41, XS + 50, yq - 41, c["cols_label"], TOK, 700)
    else:
        dim(f, XS, yq - 41, XS + 252, yq - 41, c["cols_label"], TOK, 700)
    kcol = c["kcol"]
    rich(f, XT, yq + 6, [(f"점수 [{c['heads']} × ", INK, 700), (kcol, TOK, 700), ("]", INK, 700)], 15)
    arrow(f, XA, yq + 33, XA, py + 150, INK, 1.8)
    pill(f, XA, py + 170, "softmax", INK, WHITE, size=14, anchor="middle")
    arrow(f, XA, py + 180, XA, P2 - 4, INK, 1.8)
    rich(f, XT, P2 + 36, [(f"확률 [{c['heads']} × ", INK, 700), (kcol, TOK, 700), ("]", INK, 700)], 15)
    arrow(f, XA, P2 + 63, XA, TM - 13, INK, 1.8)
    junc(f, XA, TM)
    f.text(XA + 22, TM + 5.5, "PV", 15.5, weight=700)
    arrow(f, XA, TM + 13, XA, py + 372, INK, 1.8)
    grid(f, XS, py + 376, 6, 8, CMP)
    f.text(XS + 104, py + 412, c["out_label"], 15, weight=700)
    arrow(f, XA, py + 440, XA, py + 466, INK, 1.8)
    tag(f, XS, py + 490, 6, c["proj_label"], 14.5)


def matrix_fig(name, ttl, sub, panels, added="sparse가 더한 단계", extra_legend=()):
    py0 = 140
    f = Fig(name, 1500, py0 + len(panels) * (PHS + 18) + 24)
    title(f, ttl, sub)
    y, x = 118, 42
    for a in (.9, .13):
        f.raw(f'<rect x="{x}" y="{y - 12}" width="13" height="13" rx="2" fill="{MEM}" fill-opacity="{a}"/>')
        x += 17
    f.text(x + 4, y, "진한 칸 = 읽음 · 옅은 칸 = 읽지 않음", 14, color=MUTED)
    x += 4 + text_w("진한 칸 = 읽음 · 옅은 칸 = 읽지 않음", 14) + 30
    for col, lab in ((MEM, "KV"), (IDX, "색인"), (CMP, "쿼리 · 점수 · 출력")) + tuple(extra_legend):
        f.raw(f'<rect x="{x}" y="{y - 12}" width="13" height="13" rx="2" fill="{col}" fill-opacity=".85"/>')
        f.text(x + 19, y, lab, 14, color=MUTED)
        x += 19 + text_w(lab, 14) + 20
    x += 8
    for fill, edge, lab in ((IDX_L, IDX, added), (HL, HL_E, "읽는 방식이 바뀐 단계")):
        f.rect(x, y - 15, 22, 20, fill, edge, 5, 1.5)
        f.text(x + 30, y, lab, 14, color=MUTED)
        x += 30 + text_w(lab, 14) + 24
    py = py0
    for p in panels:
        matrix_panel(f, py, p)
        py += PHS + 18
    save(f)


# ---------------------------------------------------------------- 판정 카드 (s03-verdicts와 같은 모양)
def verdict_cards(name, ttl, sub, items, h=332):
    """items = [(머리, 이름, 막대색, [예상 줄], [결과 줄], 판정, 판정색)]"""
    n = len(items)
    W, G = (1420 - (n - 1) * 30) / n, 30
    f = Fig(name, 1500, 108 + h + 30)
    title(f, ttl, sub)
    for i, (head, nm, bar, exp, res, verdict, vc) in enumerate(items):
        x, y = 40 + i * (W + G), 108
        card(f, x, y, W, h, WHITE, BOX_E, bar)
        f.text(x + 26, y + 48, head, 14, weight=600, color=MUTED)
        f.text(x + 26, y + 84, nm, 22 if text_w(nm, 22) < W - 40 else 19, weight=700)
        f.text(x + 26, y + 126, "구조", 13.5, weight=600, color=MUTED)
        f.lines(x + 26, y + 152, exp, 15.5, gap=24)
        f.line(x + 26, y + 192, x + W - 26, y + 192, GRID, 1.5)
        f.text(x + 26, y + 220, "기준 커널", 13.5, weight=600, color=MUTED)
        f.lines(x + 26, y + 246, res, 15.5, gap=24, weight=700)
        pill(f, x + 26, y + 310, verdict, vc, size=15)
    save(f)


# ---------------------------------------------------------------- 계산 vs 읽기 (s07-hbm과 같은 모양)
def tval(t, unit):
    """0.0073 → '0.007 ns' · 0.128 → '0.128 ns' · 3.4 → '3.40 µs' · 91 → '91 µs'."""
    s = f"{t:.3f}" if t < 1 else f"{t:.2f}" if t < 10 else f"{t:.0f}"
    return f"{s} {unit}"


def time_rows(name, ttl, sub, rows, tmax, ticks, unit="ns", legend_items=None, head_x=1120, label_w=None):
    """rows = [(이름, 부제, [(시간, 색, 글자)], 읽기 시간, 판정 글, 설명 글, 모양)]  모양 = solid | hl | dash"""
    H = 146 + len(rows) * 132 + 54
    f = Fig(name, 1500, H)
    title(f, ttl, sub)
    legend(f, 40, 123, legend_items or [(CMP, "행렬곱"), (CVT, "변환 등 나머지 계산"), (MEM, "HBM 읽기"),
                                        (WHITE, AXIS, "5 4", "HBM 미사용 시간")])
    TX0 = 440
    PX = 640 / tmax
    tx = lambda t: TX0 + t * PX
    for r, (nm, sb, comp, rd_t, head, note, style) in enumerate(rows):
        y = 146 + r * 132
        if style == "hl":
            f.rect(40, y, 1420, 118, HL, HL_E, 14, 1.6)
        elif style == "dash":
            f.rect(40, y, 1420, 118, WHITE, GRAY_M, 14, 1.5, "7 5")
        else:
            card(f, 40, y, 1420, 118, WHITE, BOX_E)
        f.text(64, y + 50, nm, 19, weight=700)
        f.text(64, y + 78, sb, 14, color=MUTED)
        f.text(428, y + 45, "계산", 13.5, "end", 600, MUTED)
        f.text(428, y + 87, "읽기", 13.5, "end", 600, MUTED)
        t0 = 0
        for t, col, lab in comp:
            f.rect(tx(t0), y + 24, max(t * PX - 1, 2), 30, col, rx=4)
            if lab and t * PX > text_w(lab, 13) + 8:
                f.text(tx(t0 + t / 2), y + 44, lab, 13, "middle", 700, WHITE)
            t0 += t
        f.text(tx(t0) + 10, y + 45, tval(t0, unit), 14, weight=700)
        f.rect(tx(0), y + 66, max(rd_t * PX, 2), 30, MEM, rx=4)
        if rd_t < t0 * 0.93:
            f.rect(tx(rd_t) + 4, y + 66, (t0 - rd_t) * PX - 4, 30, WHITE, AXIS, 4, 1.3, "5 4")
            lab = f"HBM 사용률 {rd_t / t0 * 100:.0f}%"
            if (t0 - rd_t) * PX > text_w(lab, 13) + 10:
                f.text(tx((rd_t + t0) / 2), y + 86, lab, 13, "middle", 600, MUTED)
            if rd_t * PX > 70:
                f.text(tx(rd_t) - 10, y + 87, tval(rd_t, unit), 14, "end", 700, WHITE)
            else:
                f.text(tx(t0) + 10, y + 87, tval(rd_t, unit), 14, weight=700)
        else:
            f.text(tx(rd_t) + 10, y + 87, tval(rd_t, unit), 14, weight=700)
        f.text(head_x, y + 50, head, 17, weight=700, color=CMP if style == "hl" else INK)
        f.text(head_x, y + 78, note, 14, color=MUTED)
    yb = 146 + len(rows) * 132 + 4
    for t in ticks:
        f.line(tx(t), yb, tx(t), yb + 6, AXIS, 1.5)
        f.text(tx(t), yb + 26, f"{t:g} {unit}" if t else "0", 13.5, "middle", color=MUTED)
    f.line(tx(0), yb, tx(tmax), yb, AXIS, 1.5)
    save(f)


# ---------------------------------------------------------------- dense 대비 시간 추정 (c06 · m07 · q07)
# B200 · decode 1스텝 · attention 층 1개 · 요청마다 쿼리 토큰 1개 · GPU 1장이 층 전체를 처리 (TP 없음).
# 시간 = 커널마다 max(계산, 읽기)를 더함. 커널 실행 고정 시간 · 점수 배열 쓰기 · HBM 용량은 따지지 않음.
EFF_SEQ = 0.90       # 연속 읽기 HBM 효율: H800 FlashMLA dense 커널 3,000 ÷ 3,350 GB/s를 B200에도 씀
NSM = 148            # B200 SM 수 = 쿼리마다 CTA 1개인 top-k가 한 번에 처리하는 쿼리 수
TOPK_COL = WIN       # top-k 막대 색


def seq_us(b, eff=EFF_SEQ):
    """b 바이트를 HBM 스펙 × eff로 읽는 시간 (µs)."""
    return b / (B200["bw"] * eff) * 1e6


def topk_us(n, k):
    """쿼리 1개의 top-k (CTA 1개). GVR 논문 Table 6 (B200 · radix · 후보 8K ~ 128K)에 맞춘 직선
    14.3 µs + 0.472 ns × n. 후보 8K 아래는 8K 실측(11.2 µs)에 비례해 줄임. 후보가 k개 이하면 고를 필요가 없음."""
    if n <= k:
        return 0.0
    return min(14.3 + 0.472e-3 * n, 11.2 * n / 8192)


def topk_rows_us(rows, n, k):
    """top-k rows번 (쿼리 수 × KV head마다 따로 고르면 그 수). SM 수만큼 나란히 실행."""
    return math.ceil(rows / NSM) * topk_us(n, k)


def breakeven(dense, sparse, lo=256, hi=2 ** 21, step=128):
    """sparse 합계가 dense보다 짧아지는 첫 문맥 (그 뒤로 hi까지 계속 짧음). 없으면 None."""
    win = None
    for t in range(lo, hi + 1, step):
        if sum(v for v, _ in sparse(t)) < dense(t):
            win = win or t
        else:
            win = None
    return win


def tok_lab(t):
    return f"{t / 2 ** 20:g}M" if t >= 2 ** 20 else f"{round(t / 1024):,}K"


def be_lab(t):
    """손익 분기 글자: 10K 아래는 0.5K 단위, 그 위는 두 자리로 반올림 (197K → 200K)."""
    k = t / 1024
    if k < 10:
        return f"{max(0.5, round(k * 2) / 2):g}K"
    d = 10 ** (len(str(int(k))) - 2)
    return f"{round(k / d) * d:,.0f}K"


def us_lab(v):
    return f"{v:,.0f} µs" if v >= 100 else (f"{v:.0f} µs" if v >= 10 else f"{v:.1f} µs")


def latency_fig(name, ttl, sub, panels, ctxs, cap=250):
    """dense 대비 sparse 시간 (dense = 100%). panels = [(제목, 바닥 글, rows)].
    rows(t) = (dense µs, [(막대 이름 또는 "", [(µs, 색)])]) — 막대 이름이 있으면 문맥마다 막대 여러 개."""
    n_bar = len(panels[0][2](ctxs[0])[1])
    row_h = 70 if n_bar == 1 else 104
    top = 214
    H = top + len(ctxs) * row_h + 92
    f = Fig(name, 1500, H)
    title(f, ttl, sub)
    legend(f, 40, 127, [(CMP, "attention (선택한 KV)"), (IDX, "색인 점수 (색인 키 전부 읽기)"), (TOPK_COL, "top-k")])
    f.line(1080, 120, 1112, 120, INK, 1.6, "5 4")
    f.text(1122, 127, "dense = 100%", 15)
    PW, GAPX = 700, 20
    for p, (ptitle, foot, rows) in enumerate(panels):
        cx = 40 + p * (PW + GAPX)
        card(f, cx, 150, PW, H - 170, BOX, BOX_E)
        f.text(cx + 24, 188, ptitle, 19, weight=700)
        LX = cx + (190 if n_bar > 1 else 130)
        S = 120 / 100                                       # 100% = 120 px
        f.line(LX + 100 * S, top - 6, LX + 100 * S, top + len(ctxs) * row_h - 8, INK, 1.4, "5 4")
        for i, t in enumerate(ctxs):
            dense, bars = rows(t)
            y = top + i * row_h
            f.text(cx + 24, y + 26, tok_lab(t), 17, weight=700)
            f.text(cx + 24, y + 47, "dense " + us_lab(dense), 12.5, color=MUTED)
            for j, (blab, segs) in enumerate(bars):
                by = y + 6 + j * 40
                if blab:
                    f.text(LX - 10, by + 20, blab, 13, "end", 600, MUTED)
                x = LX
                tot = sum(v for v, _ in segs) / dense * 100
                scale = min(1, cap / tot)
                for v, col in segs:
                    w = v / dense * 100 * S * scale
                    if w <= 0:
                        continue
                    f.rect(x, by, max(w, 2), 28, col, rx=3)
                    x += max(w, 2)
                if tot > cap:
                    f.text(x + 4, by + 21, "≫", 16, weight=700, color=MUTED)
                    x += 18
                lab = f"{tot:.0f}%" if tot >= 10 else f"{tot:.1f}%"
                lab += f" · {dense / (sum(v for v, _ in segs)):.1f}배 빠름" if tot < 100 else " · dense가 빠름"
                f.rect(x + 5, by + 2, text_w(lab, 15) + 10, 24, BOX, rx=4)
                f.text(x + 10, by + 21, lab, 15, weight=700, color=INK if tot < 100 else CMP)
        f.text(cx + 24, H - 44, foot, 15.5, weight=700)
    save(f)
