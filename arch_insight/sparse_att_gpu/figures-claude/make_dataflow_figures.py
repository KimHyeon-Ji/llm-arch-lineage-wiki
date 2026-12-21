"""dataflow-claude.md 그림 — 종류별 읽기 형태(z01)와 행렬로 본 attention 연산(c01 · m01 · q01).

  python make_dataflow_figures.py          → 이 폴더에 z01 · c01 · m01 · q01 (*.svg · *.png, PNG는 headless Chrome 2배)
  python make_dataflow_figures.py c01      → 이름에 c01이 들어간 그림만

DSA 행렬 그림(s01-matrix)은 make_read_brief_figures.py에 있음 (같은 배치 · 같은 표시).
이전 kernel-compare-claude/figures의 common.py · make_csa/msa/qsa/synthesis_figures.py에서 이 네 그림만 옮김.

수치:
  CSA · HCA — DeepSeek-V4-Flash config (head 64 × 512 · KV head 1 · 색인 64 × 128 · top-k 512 · 창 128 · CSA m=4 · HCA m=128),
    압축 = 토큰마다 투영 1번 + m토큰마다 가중합 (V4 참조 코드), FlashMLA 98cea92 (V4.1 형식 FP8 528 B · FP4 288 B), V4.1은 HCA 없음.
  MSA — MiniMax-M3 config (q head 64 · KV head 4 · head 128 · 블록 128토큰 · top-k 16 · 색인 키 토큰마다 FP8 128 B · 블록 안 최댓값),
    M3.1 NVFP4 (K 또는 V 타일 9,216 B / 128토큰).
  MSA2 — MiniMax-M4 (q head 128 · KV 1개 · 256폭 · K = V · V는 RoPE 뺀 192폭 · 블록 16토큰 = 4 KiB · top-k 128 · 색인 키 4토큰 → 1 · FP4).
  QSA — Qwen3.8-Flash-Next config (q head 24 · KV head 2 · head 256 · 색인 4 × 128 · 4토큰 키 평균 → 정규화 → 위치 회전 = 색인 키 1개 ·
    블록 512개 = 2,048토큰 + 끝 3토큰 = 2,051), SGLang 9aa213f (KV BF16 · 색인 키 BF16 64 B/토큰).
  z01 — DSA (H800 · 410 TFLOPS · 656 B), CSA (B200 · 1,024 TFLOPS · 평균 336 B), MSA2 (B200 FP8 스펙 · 256 B),
    MSA (B200 FP8 스펙 · 1,024 B), QSA (B200 BF16 스펙 · 2,048 B).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_figures import (Fig, card, pill, arrow, title, save, text_w, FONT,  # noqa: E402
                          INK, MUTED, AXIS, GRID, BOX, BOX_E, MEM, MEM_L, CMP, CMP_L,
                          IDX, IDX_L, CVT, CVT_L, GRAY_M)
from make_deepdive_figures import HL, HL_E  # noqa: E402
from make_report_figures import (TOK, XIN, NT, GAPR, CELL, GAP, SEL, LOW, PROB,  # noqa: E402
                                 grid, dim, junc, wbox, tag, tagc, route, rich, row_y)

WHITE = "#ffffff"
WIN = "#8a63d2"      # 최근 창 (CSA · HCA의 원본 128행)
CVT_T = "#8a5d00"    # 변환 표시 글자


def legend(f, x, y, items, size=15, gap=36):
    """items = [(색, 글자)] — 작은 네모 + 글자."""
    for c, lab in items:
        f.rect(x, y - 15, 18, 18, c, rx=3)
        f.text(x + 26, y, lab, size)
        x += 26 + text_w(lab, size) + gap
    return x


# ---------------------------------------------------------------- 행렬로 본 attention 연산 (종류마다)
PHS = 556            # 패널 1개 높이
WS = 96              # ⓪ 압축 줄을 더할 때 늘어나는 높이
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


def convert_chip(f, cx, top, lines):
    """FP8 · FP4 → BF16 변환 표시 (top = 위 끝). lines = 글자 줄 목록."""
    w = max(text_w(s, 12.5) for s in lines) + 18
    f.rect(cx - w / 2, top, w, 8 + 16 * len(lines), WHITE, CVT, 8, 1.6)
    for k, s in enumerate(lines):
        f.text(cx, top + 17 + 16 * k, s, 12.5, "middle", 700, CVT_T)


def write_strip(f, y0, w):
    """⓪ 저장할 때의 압축 (별도 커널) — KV 읽기 영역 아래 한 줄.

    w 키: title, lines (설명 2줄), n_in (입력 글자), op (연산 글자), out (출력 글자), in_c · out_c (색)
    """
    f.rect(54, y0, 832, 80, IDX_L, IDX, 12, 1.8)
    tag(f, 70, y0 + 28, 0, w["title"], 15)
    for k, line in enumerate(w["lines"]):
        f.text(72, y0 + 51 + k * 19, line, 13, color=INK if k == 0 else MUTED)
    x0, gy = 624, y0 + 12
    grid(f, x0, gy, 4, 6, w.get("in_c", MEM), base=.85)
    f.text(x0 + 30, y0 + 72, w["n_in"], 12, "middle", 700, MUTED)
    arrow(f, x0 + 66, gy + 20, x0 + 86, gy + 20, INK, 1.6)
    ow = pill(f, x0 + 90, gy + 25, w["op"], WHITE, INK, size=12.5, pad=8)
    ox = x0 + 90 + ow + 22
    arrow(f, x0 + 90 + ow + 4, gy + 20, ox - 4, gy + 20, INK, 1.6)
    grid(f, ox, gy + 15, 1, 6, w.get("out_c", MEM), base=.92)
    f.text(ox + 30, y0 + 72, w["out"], 12, "middle", 700, MUTED)


def matrix_panel(f, py, c):
    """종류 1개의 attention 연산을 행렬로 그림 (s01-matrix와 같은 배치).

    c 키:
      name, sub, q_dim, q_label, q_div, heads, out_label, proj_label
      mode: "dense" | "token" | "block"           선택 방식 (dense = 선택하지 않음)
      idx: {keys, keys_shape, rows, score, score_shape, topk, topk_shape, q_note, read, tok_keys, pool}
           pool = 색인 키 → 블록 점수 화살표 위 글자 2줄 (블록 점수를 만드는 방법)
      kv: {label, rows, dim, div, kv_split}       kv_split = (K 폭, V 폭) 글자 → GQA처럼 K · V가 따로일 때
      sel_name, sel_shape                         선택한 KV 이름 · 모양 [(글자, 색, 굵기)]
      read_pill, cols_label, kcol, dense_note     읽기 방식 · 점수 열 수
      window: 최근 창 글자 (원본 행을 항상 읽음 · 점수 · PV 둘 다에 들어감)
      convert: 선택한 KV 아래 변환 표시 글자 (예: FP8 → BF16 변환)
      write: write_strip 키 (저장할 때의 압축)
      none_note: dense 패널에서 ②·③ 자리에 쓸 글
      hl_kv: 읽는 방식이 바뀐 단계면 True
    """
    mode = c["mode"]
    sparse = mode != "dense"
    yq, RT, TT = py + 104, py + 146, py + 204
    TM, BOT, P2 = TT + 126, py + 540, py + 196
    XKV, XJ, XS, XA, XT = 626, 825, 900, 925, 1176
    f.rect(40, py, 1420, PHS + (WS if c.get("write") else 0), BOX, BOX_E, 14, 1.5)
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
            if ix.get("pool"):                              # 블록 점수를 만드는 방법
                for k, line in enumerate(ix["pool"]):
                    f.text(351, TM - 26 + k * 15, line, 11.5, "middle", 700, AXIS)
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
        if c.get("window"):                                 # 최근 창: 선택한 KV 바로 아래에 붙여 한 행렬로 씀
            grid(f, 780, sel_y + 7, 3, ncol, WIN, base=.85, div_c=div)
            sel_y += 7 + 3 * CELL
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
        rich(f, XJ, sel_y + 39, c["sel_shape"], 12.5, "middle")
        if c.get("convert"):
            convert_chip(f, 832, sel_y + 47, c["convert"])
        route(f, [(XJ, TM - 45 if mode == "block" else TM - 30), (XJ, yq + 13)], MEM, 2)
        arrow(f, 780 + ncol * CELL + 4, TM, XA - 13, TM, MEM, 2)
    else:
        f.line(XKV + ncol * CELL + 5, TM, XJ, TM, MEM, 5)
        route(f, [(XJ, TM), (XJ, yq + 13)], MEM, 5)
        arrow(f, XJ, TM, XA - 13, TM, MEM, 5)
        f.raw(f'<circle cx="{XJ}" cy="{TM:.1f}" r="5.5" fill="{MEM}"/>')
        if c.get("window"):                                 # 최근 창: QK 갈림길 앞에서 합쳐 점수 · PV 둘 다에 들어감
            wx, wy = 730, TT + 168
            grid(f, wx, wy, 3, ncol, WIN, base=.85, div_c=div)
            f.text(wx + ncol * CELL / 2, wy + 50, c["window"], 12.5, "middle", 700, WIN)
            arrow(f, wx + 45, wy - 4, wx + 45, TM + 5, WIN, 1.8)
            f.raw(f'<circle cx="{wx + 45}" cy="{TM:.1f}" r="4.5" fill="{WIN}"/>')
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

    # ⓪ 저장할 때의 압축
    if c.get("write"):
        write_strip(f, py + 552, c["write"])


def matrix_fig(name, ttl, sub, panels, added="sparse가 더한 단계", extra_legend=()):
    py0 = 140
    hs = [PHS + (WS if p.get("write") else 0) for p in panels]
    f = Fig(name, 1500, py0 + sum(h + 18 for h in hs) + 24)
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
    for p, h in zip(panels, hs):
        matrix_panel(f, py, p)
        py += h + 18
    save(f)


NO_T = "스텝마다 새 토큰 1개분이라 문맥과 관계없음"


def c01_matrix():
    q = dict(q_dim="512", q_label="쿼리 q [64 × 512]", q_div=8, heads="64",
             out_label="출력 [64 × 512]", proj_label="출력 투영 → y [1 × 4,096]")
    full = dict(q, name="Full MLA", sub="비교 기준 · 같은 차원 · 압축 · 선택 없음", mode="dense",
                kv=dict(label="KV cache [T × 512]", rows="T행", dim="512", div=8),
                read_pill="연속 읽기 · T행 전부", cols_label="T열", kcol="T")
    hca = dict(q, name="HCA", sub="128토큰 → 엔트리 1개로 압축해 저장 · 선택하지 않음 · V4.0에만 있음", mode="dense",
               narrow=True, dense_note="Full은 T열", hl_kv=False,
               none_note=["② 색인 점수 · ③ top-k 없음", "압축 엔트리를 전부 읽음"],
               kv=dict(label="압축 KV [T/128 × 512]", rows="T/128행", dim="512", div=8),
               window="창 128행 (원본)", read_pill="연속 읽기 · T/128행 + 창 128행",
               cols_label="T/128 + 128열", kcol="T/128 + 128",
               write=dict(title="KV 압축 — 저장할 때 (별도 커널)",
                          lines=["토큰마다 투영 1번 + 128토큰마다 가중합 → 압축 KV에 1행 추가", NO_T],
                          n_in="128토큰", op="가중합", out="엔트리 1개"))
    csa = dict(q, name="CSA", sub="4토큰 → 엔트리 1개로 압축해 저장 · 512개만 선택함", mode="token", sel_rows=ESEL,
               dense_note="Full은 T열",
               idx=dict(keys="색인 키", keys_shape="[T/4 × 128]", rows="T/4행", score="점수", score_shape="[T/4]",
                        topk="top-k 인덱스", topk_shape="[512]", q_note="색인 q (head 64)", read="연속 읽기 · T/4행"),
               kv=dict(label="압축 KV [T/4 × 512]", rows="T/4행", dim="512", div=8),
               sel_name="선택한 KV + 창", sel_shape=[("[", MUTED, 400), ("512 + 128", TOK, 700), (" × 512]", MUTED, 400)],
               convert=["FP8 · FP4 →", "BF16 변환"],
               window="창 128행 (원본)", read_pill="흩어 읽기 · 512행 + 창 128행", cols_label="640열", kcol="640",
               write=dict(title="KV · 색인 키 압축 — 저장할 때 (별도 커널)",
                          lines=["토큰마다 투영 1번 + 4토큰마다 가중합 → 압축 KV에 1행 추가 (색인 키도 따로)", NO_T],
                          n_in="4토큰", op="가중합", out="엔트리 1개"))
    matrix_fig("c01-matrix", "행렬로 본 attention 연산 — Full MLA · HCA · CSA",
               "DeepSeek-V4-Flash 차원 · 층 1개 · decode 1스텝 · T = 지난 토큰 수 · 칸 수는 줄여 그림 · 512 중 마지막 64 = RoPE",
               [full, hca, csa], added="CSA · HCA가 더한 단계", extra_legend=((WIN, "최근 창 (원본)"),))


def m01_matrix():
    gqa = dict(name="GQA (dense)", sub="비교 기준 · MiniMax-M3 차원 · KV head 1개 몫 (4개 중)", mode="dense",
               q_dim="128", q_label="쿼리 q [16 × 128]", heads="16",
               out_label="출력 [16 × 128]", proj_label="KV head 4개 몫을 모아 출력 투영 → y",
               kv=dict(label="K · V cache [T × 256]", rows="T행", kv_split=("K 128", "V 128")),
               read_pill="연속 읽기 · T행 전부", cols_label="T열", kcol="T")
    msa = dict(name="MSA", sub="MiniMax-M3 · KV head마다 128토큰 블록 16개를 선택함", mode="block",
               q_dim="128", q_label="쿼리 q [16 × 128]", heads="16",
               out_label="출력 [16 × 128]", proj_label="KV head 4개 몫을 모아 출력 투영 → y",
               idx=dict(keys="색인 키", keys_shape="[T × 128]", rows="T행", score="블록 점수",
                        score_shape="[T/128]", topk="top-k 블록", topk_shape="[16]", q_note="색인 q",
                        read="연속 읽기 · T행", tok_keys=True, pool=["블록 안", "최댓값"]),
               kv=dict(label="K · V cache [T × 256]", rows="T행", kv_split=("K 128", "V 128")),
               sel_name="선택 블록 16개", sel_shape=[("[", MUTED, 400), ("2,048", TOK, 700), (" × 256]", MUTED, 400)],
               read_pill="블록 단위 읽기 · 2,048행", cols_label="2,048열", kcol="2,048", dense_note="dense는 T열")
    msa2 = dict(name="MSA2", sub="MiniMax-M4 · head 128개가 KV 1개를 같이 씀 · 16토큰 블록 128개를 선택함", mode="block",
                q_dim="256", q_label="쿼리 q [128 × 256]", q_div=7, heads="128",
                out_label="출력 [128 × 192]", proj_label="출력 투영 → y",
                idx=dict(keys="색인 키", keys_shape="[T/4 × 128]", rows="T/4행", score="블록 점수",
                         score_shape="[T/16]", topk="top-k 블록", topk_shape="[128]", q_note="색인 q (head 16)",
                         read="연속 읽기 · T/4행 (FP4)", tok_keys=True, pool=["키 4개", "→ 블록 1개"]),
                kv=dict(label="KV cache [T × 256] · K = V", rows="T행", dim="256", div=7),
                sel_name="선택 블록 128개", sel_shape=[("[", MUTED, 400), ("2,048", TOK, 700), (" × 256]", MUTED, 400)],
                read_pill="블록 단위 읽기 · 2,048행", cols_label="2,048열", kcol="2,048", dense_note="dense는 T열",
                write=dict(title="색인 키 압축 — 저장할 때",
                           lines=["4토큰 → 색인 키 1행 (FP4) 추가 · KV는 압축하지 않음", NO_T],
                           n_in="4토큰", op="4 → 1", out="색인 키 1개", out_c=IDX))
    matrix_fig("m01-matrix", "행렬로 본 attention 연산 — GQA (dense) · MSA · MSA2",
               "층 1개 · decode 1스텝 · 쿼리 토큰 1개 · T = 지난 토큰 수 · GQA · MSA는 KV head 1개 몫 · 블록 1개 = 4칸"
               " · MSA2의 256 중 앞 192 = V (끝 64 = RoPE)",
               [gqa, msa, msa2], added="MSA · MSA2가 더한 단계")


def q01_matrix():
    gqa = dict(name="GQA (dense)", sub="비교 기준 · Qwen3.8 차원 · KV head 1개 몫 (2개 중)", mode="dense",
               q_dim="256", q_label="쿼리 q [12 × 256]", heads="12",
               out_label="출력 [12 × 256]", proj_label="KV head 2개 몫을 모아 출력 투영 → y",
               kv=dict(label="K · V cache [T × 512]", rows="T행", kv_split=("K 256", "V 256")),
               read_pill="연속 읽기 · T행 전부", cols_label="T열", kcol="T")
    qsa = dict(name="QSA", sub="Qwen3.8-Flash-Next · 4토큰 블록 512개를 선택함 · 선택 결과를 q head 24개 · KV head 2개가 같이 씀",
               mode="block", q_dim="256", q_label="쿼리 q [12 × 256]", heads="12",
               out_label="출력 [12 × 256]", proj_label="KV head 2개 몫을 모아 출력 투영 → y",
               idx=dict(keys="색인 키", keys_shape="[T/4 × 128]", rows="T/4행", score="점수",
                        score_shape="[T/4]", topk="top-k 블록", topk_shape="[512]", q_note="색인 q (head 4)",
                        read="연속 읽기 · T/4행"),
               kv=dict(label="K · V cache [T × 512]", rows="T행", kv_split=("K 256", "V 256")),
               sel_name="선택 블록 512개", sel_shape=[("[", MUTED, 400), ("2,051", TOK, 700), (" × 512]", MUTED, 400)],
               read_pill="토큰 단위 읽기 · 2,051행", cols_label="2,051열", kcol="2,051", dense_note="dense는 T열",
               write=dict(title="색인 키 압축 — 저장할 때 (별도 커널)",
                          lines=["4토큰 키의 평균 → 정규화 → 위치 회전 → 색인 키 1행 추가 · KV는 압축하지 않음", NO_T],
                          n_in="4토큰의 K", op="평균", out="색인 키 1개", out_c=IDX))
    matrix_fig("q01-matrix", "행렬로 본 attention 연산 — GQA (dense) · QSA",
               "층 1개 · decode 1스텝 · 쿼리 토큰 1개 · T = 지난 토큰 수 · KV head 1개 몫 · 블록 1개 = 4토큰 = 4칸 · 2,051 = 2,048 + 끝 3토큰",
               [gqa, qsa], added="QSA가 더한 단계")


# ---------------------------------------------------------------- 종류별 읽기 형태
PANELS = [
    dict(name="DSA", sub="DeepSeek-V3.2 · H800", idx="T행", mode="token", sel=[1, 5, 9, 14, 19, 22], heads=128,
         chunk="656 B", unit="토큰 1개 · FP8", n="2,048개", ratio="계산이 읽기의 3.5배", verdict=("compute-bound", IDX_L)),
    dict(name="CSA", sub="DeepSeek-V4 · V4.1 형식 · B200", idx="T/4행", mode="token", sel=[2, 7, 13, 19], window=True,
         heads=64, kv_head="압축 KV", kv_rows="T/4행",
         chunk="288 · 528 B", unit="압축 엔트리 1개 · FP4 · FP8", n="512개 + 창 128", ratio="계산이 읽기의 3.0배",
         verdict=("compute-bound", IDX_L)),
    dict(name="MSA2", sub="MiniMax-M4 · 논문만", idx="T/4행", mode="block", heads=128,
         chunk="4 KiB", unit="16토큰 블록 · FP8", n="128블록", ratio="계산 ≈ 읽기 (스펙 기준)", verdict=("균형", CVT_L)),
    dict(name="MSA", sub="MiniMax-M3 · B200", idx="T행", mode="block", heads=16,
         chunk="9 ~ 16 KiB", unit="128토큰의 K 또는 V · NVFP4 · FP8", n="KV head마다 16블록", ratio="읽기가 계산의 18배",
         verdict=("memory-bound", CMP_L)),
    dict(name="QSA", sub="Qwen3.8 · B200", idx="T/4행", mode="token", sel=[0, 3, 6, 8, 11, 15, 17, 20, 23], heads=12,
         chunk="512 B", unit="토큰 1개의 K 또는 V · BF16", n="2,051개", ratio="읽기가 계산의 23배",
         verdict=("memory-bound", CMP_L)),
]


def z01_shapes():
    W, G = 268, 20
    f = Fig("z01-shapes", 1500, 815)
    title(f, "종류별 읽기 형태 — 읽기 단위 크기와 KV를 같이 쓰는 q head 수가 다름",
          "decode 1스텝 · 층 1개 · 쿼리 토큰 1개 · 칸 수는 줄여 그림 · 왼쪽일수록 compute-bound, 오른쪽일수록 memory-bound"
          " · HCA는 고르지 않아 뺌")
    legend(f, 40, 125, [(IDX, "색인 키 (전부 · 연속 읽기)"), (MEM, "선택한 KV (진한 칸만 읽음)"), (WIN, "최근 창 (원본)"),
                        (CMP, "KV 1행을 같이 쓰는 q head")], 15, 34)
    for i, p in enumerate(PANELS):
        x, y = 40 + i * (W + G), 150
        card(f, x, y, W, 645, WHITE, BOX_E)
        f.text(x + 22, y + 40, p["name"], 24, weight=700)
        f.text(x + 22, y + 64, p["sub"], 13.5, color=MUTED)
        gt = y + 112
        f.text(x + 34, gt - 14, "색인 키", 12.5, "middle", 600, MUTED)
        grid(f, x + 24, gt, NT, 2, IDX, gap_r=GAPR, base=.85)
        f.text(x + 34, gt + NT * CELL + GAP + 20, p["idx"], 12.5, "middle", 700, TOK)
        kx = x + 68
        f.text(kx + 40, gt - 14, p.get("kv_head", "KV cache"), 12.5, "middle", 600, MUTED)
        if p["mode"] == "block":
            rows = [r for b in BSEL for r in range(b * BR, b * BR + BR)]
        else:
            rows = p["sel"]
        grid(f, kx, gt, NT, 8, MEM, ra=[.92 if r in rows else .12 for r in range(NT)], gap_r=GAPR)
        if p["mode"] == "block":
            for b in BSEL:
                y0 = row_y(gt, b * BR) - CELL / 2
                f.raw(f'<path d="M{kx + 86},{y0 + 1:.1f} h5 v{BR * CELL - 2} h-5" stroke="{INK}" stroke-width="1.6" fill="none"/>')
        f.text(kx + 40, gt + NT * CELL + GAP + 20, p.get("kv_rows", "T행"), 12.5, "middle", 700, TOK)
        if p.get("window"):                                 # 창: 압축 KV 아래 · 이름은 오른쪽에
            wy = gt + NT * CELL + GAP + 30
            grid(f, kx, wy, 2, 8, WIN, base=.85)
            f.text(kx + 90, wy + 15, "창 128행", 12.5, weight=700, color=WIN)
        # q head 막대
        hx = x + 176
        hw = 10 + p["heads"] / 128 * 70
        f.text(hx + 40, gt - 14, "q head", 12.5, "middle", 600, MUTED)
        arrow(f, kx + 96, gt + 130, hx - 4, gt + 130, INK, 1.6)
        f.rect(hx, gt + 100, hw, 60, CMP, rx=4)
        f.text(hx + 40, gt + 190, f"{p['heads']}개", 22, "middle", 700, CMP)
        # 아래 설명
        by = gt + 334
        f.line(x + 22, by - 20, x + W - 22, by - 20, GRID, 1.5)
        f.text(x + 22, by, "읽기 단위", 13, weight=600, color=MUTED)
        f.text(x + 22, by + 28, p["chunk"], 21, weight=700)
        f.text(x + 22, by + 50, p["unit"], 13, color=MUTED)
        f.text(x + 22, by + 82, "읽는 수", 13, weight=600, color=MUTED)
        f.text(x + 22, by + 106, p["n"], 16, weight=700)
        f.text(x + 22, by + 130, p["ratio"], 14, weight=600, color=AXIS)
        pill(f, x + 22, by + 174, p["verdict"][0], p["verdict"][1], size=15)
    save(f)


ALL = [z01_shapes, c01_matrix, m01_matrix, q01_matrix]

if __name__ == "__main__":
    keys = sys.argv[1:]
    for fn in ALL:
        if not keys or any(k in fn.__name__ for k in keys):
            fn()
