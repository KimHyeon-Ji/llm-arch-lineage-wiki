"""sparse-kv-read-brief-claude.md 그림 (이름이 s로 시작). 상세판 그림(r*)을 글자를 줄여 다시 그림.

  python make_read_brief_figures.py          → 이 폴더에 s*.svg · s*.png (PNG는 headless Chrome 2배)
  python make_read_brief_figures.py s01 s07  → 이름에 s01 · s07이 들어간 그림만

양식 · 수치는 make_figures.py · make_report_figures.py에서 가져옴 (algo.yaml · FlashMLA 문서 값).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_figures import (Fig, card, pill, arrow, title, save, text_w,  # noqa: E402
                          INK, MUTED, AXIS, GRID, BOX, BOX_E, MEM, MEM_L, CMP, CMP_L,
                          IDX, IDX_L, CVT, CVT_L, GRAY_L, GRAY_M)
from make_deepdive_figures import HL, HL_E, brace  # noqa: E402
from make_figures import FONT  # noqa: E402
from make_report_figures import (CTX, read_bytes, kv_need, FLOP_ROW, H800_BW, H800_TF_REAL,  # noqa: E402
                                 T, NT, GAPR, SEL, LOW, PROB, TOK, XIN,
                                 grid, dim, junc, wbox, tag, tagc, route, rich, row_y)
from make_dataflow_figures import convert_chip  # noqa: E402

WHITE = "#ffffff"
D_IDX = 132                              # 색인 키 행 바이트 (FP8 128 + scale 4)


def cells(f, x, y, n, w, h, gap, fill_of, rx=2):
    for i in range(n):
        f.rect(x + i * (w + gap), y, w, h, fill_of(i), rx=rx)


# ---------------------------------------------------------------- 2. 구조 차이 (상세판 r06을 글자를 줄여 다시 그림)
PHS = 556        # 패널 1개의 높이


def _panel_s(f, py, sparse):
    """구조 1개의 attention 연산을 행렬로 그림. 이름 · 크기만 적고 설명 글은 뺌."""
    yq, RT, TT = py + 104, py + 146, py + 204                     # 쿼리 줄 · 영역 위 · 긴 행렬 위
    TM, BOT, P2 = TT + 126, py + 540, py + 196                     # 긴 행렬 가운데 · 영역 아래 · 확률 행렬 위
    XKV, XJ, XS, XA, XT = 626, 825, 900, 925, 1176
    f.rect(40, py, 1420, PHS, BOX, BOX_E, 14, 1.5)
    f.text(60, py + 40, "DSA (sparse)" if sparse else "Full MLA (dense)", 23, weight=700)

    # ① 쿼리 (두 구조가 같음)
    f.text(60, yq - 13, "입력 x", 13, weight=600, color=MUTED)
    grid(f, 60, yq - 5, 1, 7, XIN)
    arrow(f, 136, yq, 196, yq, INK, 1.8)
    wbox(f, 200, yq)
    arrow(f, 249, yq, 271, yq, INK, 1.8)
    grid(f, 276, yq - 30, 6, 9, CMP, div_c=8)
    dim(f, 276, yq - 41, 366, yq - 41, "576")
    tag(f, 378, yq - 12, 1, "쿼리 q [128 × 576]", 15)
    route(f, [(371, yq), (XJ - 13, yq)])

    # ② 색인 점수 · ③ top-k
    if sparse:
        f.rect(54, RT, 528, BOT - RT, IDX_L, IDX, 12, 1.8)
        tag(f, 110, RT + 28, 2, "색인 점수")
        route(f, [(95, yq + 9), (95, TM), (116, TM)])
        wbox(f, 120, TM)
        arrow(f, 169, TM, 191, TM, INK, 1.8)
        grid(f, 196, TM - 15, 3, 2, IDX)
        f.text(206, TM + 34, "색인 q (head 64)", 12.5, "middle", 600, MUTED)
        f.text(236, TM + 7, "×", 20, "middle", 700)
        dim(f, 276, TT, 276, TT + 252, "T행", TOK, 700)
        grid(f, 288, TT, NT, 2, IDX, gap_r=GAPR)
        arrow(f, 315, TM, 388, TM, INK, 1.8)
        grid(f, 394, TT, NT, 1, IDX, ra=[1 if i in SEL else LOW[i] for i in range(NT)], gap_r=GAPR)
        tag(f, 448, RT + 28, 3, "top-k")
        f.rect(452, TT - 3, 28, 258, INK, rx=8)
        f.raw(f'<text transform="rotate(-90 471 {TM:.1f})" x="471" y="{TM:.1f}" font-family="{FONT}" font-size="14" '
              f'text-anchor="middle" font-weight="700" fill="#ffffff">top-k</text>')
        for i in SEL:
            f.line(409, row_y(TT, i), 450, row_y(TT, i), INK, 1.4)
            arrow(f, 482, row_y(TT, i), XKV - 6, row_y(TT, i), INK, 1.4)
        for cx, i, nm, shp in ((298, 2, "색인 키", "[T × 128]"), (399, 2, "점수", "[T]"),
                               (524, 3, "top-k 인덱스", "[2,048]")):
            tagc(f, cx, TT + 274, i, nm)
            f.text(cx, TT + 291, shp, 12.5, "middle", color=MUTED)
        pill(f, 180, TT + 320, "연속 읽기 · T행", MEM_L, size=13)
    else:
        f.rect(54, RT, 528, BOT - RT, "#ffffff", GRAY_M, 12, 1.4, "6 5")
        f.text(318, TM + 6, "② 색인 점수 · ③ top-k 없음", 16, "middle", 700, AXIS)

    # ④ KV 읽기
    f.rect(590, RT, 296, BOT - RT, HL if sparse else "#ffffff", HL_E if sparse else BOX_E, 12, 2.4 if sparse else 1.5)
    tag(f, 728, RT + 28, 4, "KV 읽기")
    dim(f, XKV, TT - 11, XKV + 90, TT - 11, "576")
    if sparse:
        grid(f, XKV, TT, NT, 9, MEM, ra=[.92 if i in SEL else .13 for i in range(NT)], gap_r=GAPR, div_c=8)
        for k, i in enumerate(SEL):
            arrow(f, XKV + 95, row_y(TT, i), 775, TM - 20 + k * 10, MEM, 1.3)
        grid(f, 780, TM - 25, 5, 9, MEM, base=.92, div_c=8)
        tagc(f, XJ, TM + 48, 4, "고른 KV")
        rich(f, XJ, TM + 66, [("[", MUTED, 400), ("2,048", TOK, 700), (" × 576]", MUTED, 400)], 12.5, "middle")
        convert_chip(f, 832, TM + 74, ["FP8 →", "BF16 변환"])          # 행 656 B를 계산 전에 BF16으로 바꿈
        route(f, [(XJ, TM - 30), (XJ, yq + 13)], MEM, 2)
        arrow(f, 875, TM, XA - 13, TM, MEM, 2)
    else:
        dim(f, XKV - 14, TT, XKV - 14, TT + 252, "T행", TOK, 700)
        grid(f, XKV, TT, NT, 9, MEM, gap_r=GAPR, base=.85, div_c=8)
        f.line(XKV + 95, TM, XJ, TM, MEM, 5)
        route(f, [(XJ, TM), (XJ, yq + 13)], MEM, 5)
        arrow(f, XJ, TM, XA - 13, TM, MEM, 5)
        f.raw(f'<circle cx="{XJ}" cy="{TM:.1f}" r="5.5" fill="{MEM}"/>')
    tag(f, 604, TT + 278, 4, "KV cache [T × 576]", 14.5)
    pill(f, 604, TT + 320, "흩어 읽기 · 2,048행" if sparse else "연속 읽기 · T행 전부",
         CMP_L if sparse else MEM_L, size=13)

    # ⑤ attention (식은 같고 열 수만 다름)
    tag(f, XS, py + 34, 5, "attention — QK → softmax → PV")
    junc(f, XJ, yq)
    f.text(XJ, yq - 21, "QK", 15.5, "middle", 700)
    arrow(f, XJ + 13, yq, XS - 6, yq, INK, 1.8)
    f.text(XS - 8, yq - 21, "128", 12, "end", 600, MUTED)
    nc = 5 if sparse else NT
    for top, ca, base in ((yq - 30, None, .6), (P2, [.3, .45, .6, .5, .95] if sparse else PROB, None)):
        if sparse:
            f.rect(XS - 3, top - 3, 258, 66, "none", GRAY_M, 4, 1.2, "5 4")
            f.text(XS + 156, top + 35, "dense는 T열", 12.5, "middle", color=AXIS)
        grid(f, XS, top, 6, nc, CMP, ca=ca, base=base or .8, gap_c=None if sparse else GAPR)
    if sparse:
        dim(f, XS, yq - 41, XS + 50, yq - 41, "2,048열", TOK, 700)
    else:
        dim(f, XS, yq - 41, XS + 252, yq - 41, "T열", TOK, 700)
    kcol = "2,048" if sparse else "T"
    rich(f, XT, yq + 6, [("점수 [128 × ", INK, 700), (kcol, TOK, 700), ("]", INK, 700)], 15)
    arrow(f, XA, yq + 33, XA, py + 150, INK, 1.8)
    pill(f, XA, py + 170, "softmax", INK, "#ffffff", size=14, anchor="middle")
    arrow(f, XA, py + 180, XA, P2 - 4, INK, 1.8)
    rich(f, XT, P2 + 36, [("확률 [128 × ", INK, 700), (kcol, TOK, 700), ("]", INK, 700)], 15)
    arrow(f, XA, P2 + 63, XA, TM - 13, INK, 1.8)
    junc(f, XA, TM)
    f.text(XA + 22, TM + 5.5, "PV", 15.5, weight=700)
    arrow(f, XA, TM + 13, XA, py + 372, INK, 1.8)
    grid(f, XS, py + 376, 6, 8, CMP)
    f.text(XS + 104, py + 412, "출력 [128 × 512]", 15, weight=700)
    arrow(f, XA, py + 440, XA, py + 466, INK, 1.8)
    tag(f, XS, py + 490, 6, "출력 투영 → y [1 × 7,168]", 14.5)


def s01_matrix():
    py0 = 140
    f = Fig("s01-matrix", 1500, py0 + 2 * PHS + 18 + 24)
    title(f, "행렬로 본 attention 연산 — Full MLA와 DSA",
          f"층 1개 · decode 1스텝 · T = 지난 토큰 수 (문맥 128K면 {T:,}) · 칸 수는 줄여 그림 · 576 중 마지막 64 = RoPE")
    y, x = 118, 42
    for a in (.9, .13):                                           # 읽는 법 (한 줄)
        f.raw(f'<rect x="{x}" y="{y - 12}" width="13" height="13" rx="2" fill="{MEM}" fill-opacity="{a}"/>')
        x += 17
    f.text(x + 4, y, "진한 칸 = 읽음 · 옅은 칸 = 읽지 않음", 14, color=MUTED)
    x += 4 + text_w("진한 칸 = 읽음 · 옅은 칸 = 읽지 않음", 14) + 34
    for c, lab in ((MEM, "KV"), (IDX, "색인"), (CMP, "쿼리 · 점수 · 출력")):
        f.raw(f'<rect x="{x}" y="{y - 12}" width="13" height="13" rx="2" fill="{c}" fill-opacity=".85"/>')
        f.text(x + 19, y, lab, 14, color=MUTED)
        x += 19 + text_w(lab, 14) + 22
    x += 12
    for fill, edge, lab in ((IDX_L, IDX, "DSA가 더한 단계"), (HL, HL_E, "읽는 방식이 바뀐 단계")):
        f.rect(x, y - 15, 22, 20, fill, edge, 5, 1.5)
        f.text(x + 30, y, lab, 14, color=MUTED)
        x += 30 + text_w(lab, 14) + 26
    py = py0
    for sp in (False, True):
        _panel_s(f, py, sp)
        py += PHS + 18
    save(f)


def s02_bytes():
    f = Fig("s02-read-bytes", 1500, 530)
    title(f, "스텝마다 읽는 캐시 양 — 같은 문맥의 Full MLA = 100%",
          "층 1개 · decode 1스텝 · 요청 수가 달라도 비율은 같음")
    lx = 40
    for c, lab in ((MEM, "Full MLA · KV cache 전부 (연속)"), (IDX, "DSA · 색인 키 (연속)"),
                   (CMP, "DSA · 고른 KV (흩어 읽기)")):
        f.rect(lx, 112, 18, 18, c, rx=3)
        f.text(lx + 26, 127, lab, 15.5)
        lx += 26 + text_w(lab, 15.5) + 40
    PX0, PX1, Y100, Y0 = 100, 1460, 180, 470
    pp = (Y0 - Y100) / 100
    for g in (0, 50, 100):
        f.line(PX0, Y0 - g * pp, PX1, Y0 - g * pp, GRID, 1.5)
        f.text(PX0 - 12, Y0 - g * pp + 5, f"{g}%", 14, "end", color=MUTED)
    gw, bw = (PX1 - PX0) / len(CTX), 60
    for i, (t, lab) in enumerate(CTX):
        full, idx, sel = read_bytes(t)
        gx = PX0 + i * gw
        b1, b2 = gx + 36, gx + 36 + bw + 12
        f.rect(b1, Y100, bw, Y0 - Y100, MEM, rx=4)
        f.text(b1 + bw / 2, Y100 + 22, "100%", 14, "middle", 700, WHITE)
        hi, hs = idx / full * 100 * pp, max(sel / full * 100 * pp, 3)
        f.rect(b2, Y0 - hi, bw, hi, IDX, rx=3)
        f.text(b2 + bw / 2, Y0 - hi / 2 + 5, f"{idx / full * 100:.0f}%", 13.5, "middle", 700, WHITE)
        f.rect(b2, Y0 - hi - hs, bw, hs, CMP, rx=3)
        v = sel / full * 100
        f.text(b2 + bw + 8, Y0 - hi - hs / 2 + 5, f"{v:.0f}%" if v >= 3 else f"{v:.1f}%", 14, weight=700, color=CMP)
        f.text(b2 + bw / 2, Y0 - hi - hs - 10, f"{(idx + sel) / full * 100:.0f}%", 20, "middle", 700)
        f.text((b1 + b2 + bw) / 2, 500, f"문맥 {lab}", 17, "middle", 700)
    save(f)


# ---------------------------------------------------------------- 3. 가설과 판정
HYP = [("바이트 낭비", MEM, ["32 B 단위로 와서", "필요보다 많이 가져옴"], ["흩어진 조각 = 행 656 B", "버리는 양 2.4%"],
        "해당 없음", IDX_L),
       ("주소 대기", IDX, ["인덱스 → 행 순서로", "HBM을 두 번 기다림"], ["다음 블록 인덱스를", "미리 읽어 겹침"],
        "구현으로 해소", IDX_L),
       ("옮기는 방법", CVT, ["TMA를 못 써서", "스레드가 직접 옮김"], ["일은 늘지만", "계산과 겹쳐 숨음"],
        "손해 작음", CVT_L),
       ("HBM 대역폭", CMP, ["흩어 읽으면", "HBM 속도가 떨어짐"], ["사용률 29% 이하", "계산이 속도를 정함"],
        "병목 아님 (실측 전)", IDX_L)]


def s03_verdicts():
    f = Fig("s03-verdicts", 1500, 470)
    title(f, "가설 4가지 — 검증 결과", "기준: FlashMLA FP8 sparse decode 커널 · H800 · decode")
    for i, (name, bar, exp, res, verdict, vc) in enumerate(HYP):
        x, y, w = 45 + i * 360, 108, 330
        card(f, x, y, w, 332, WHITE, BOX_E, bar)
        f.text(x + 28, y + 48, f"가설 {i + 1}", 14, weight=600, color=MUTED)
        f.text(x + 28, y + 84, name, 24, weight=700)
        f.text(x + 28, y + 126, "예상", 13.5, weight=600, color=MUTED)
        f.lines(x + 28, y + 152, exp, 16, gap=25)
        f.line(x + 28, y + 192, x + w - 28, y + 192, GRID, 1.5)
        f.text(x + 28, y + 220, "결과", 13.5, weight=600, color=MUTED)
        f.lines(x + 28, y + 246, res, 16, gap=25, weight=700)
        pill(f, x + 28, y + 310, verdict, vc, size=16)
    save(f)


def s04_sector():
    f = Fig("s04-sector", 1500, 452)
    title(f, "흩어진 조각의 크기와 낭비 — HBM은 32 B(섹터) 단위로 가져옴",
          "1칸 = 섹터 32 B · 진한 부분 = 필요한 바이트 · 칸 사이 … = 서로 떨어진 위치")
    f.text(1440, 116, "가져온 바이트 중 버리는 비율", 14, "end", 600, MUTED)
    SX, CW, CG = 360, 20, 2

    # 가설: 흩어진 조각이 4 B
    y = 128
    card(f, 40, y, 1420, 120, WHITE, BOX_E)
    f.text(68, y + 50, "흩어진 조각이 4 B일 때", 19, weight=700)
    f.text(68, y + 80, "가설이 가정한 경우", 14.5, color=MUTED)
    for k in range(8):
        x = SX + k * 62
        f.rect(x, y + 30, CW, 40, MEM_L, rx=3)
        f.rect(x, y + 30, CW * 4 / 32, 40, MEM, rx=1)
        if k < 7:
            f.text(x + CW + 21, y + 56, "…", 14, "middle", 700, AXIS)
    f.text(SX, y + 100, "섹터 1개(32 B) 중 4 B만 쓰고 28 B를 버림", 15, weight=600)
    f.text(1440, y + 70, "87.5%", 30, "end", 700, CMP)

    # 기준 커널: 흩어진 조각이 656 B (KV 행 1개)
    y = 268
    card(f, 40, y, 1420, 162, HL, HL_E)
    f.text(68, y + 56, "흩어진 조각이 656 B일 때", 19, weight=700)
    f.text(68, y + 86, "기준 커널 · 조각 = 토큰 1개의 KV 행", 14.5, color=MUTED)
    run = 21 * (CW + CG) - CG
    for r in range(2):
        x0 = SX + r * (run + 40)
        cells(f, x0, y + 30, 21, CW, 40, CG, lambda i: MEM if i < 20 else MEM_L, 3)
        f.rect(x0 + 20 * (CW + CG), y + 30, CW / 2, 40, MEM, rx=2)
    f.text(SX + run + 20, y + 56, "…", 14, "middle", 700, AXIS)
    brace(f, SX, SX + run, y + 78, "조각 1개 = 섹터 21개 (672 B)", size=14.5, color=INK)
    f.text(SX, y + 146, "조각마다 마지막 섹터의 16 B만 버림", 15, weight=600)
    f.text(1440, y + 82, "2.4%", 30, "end", 700)
    save(f)


def s05_prefetch():
    f = Fig("s05-prefetch", 1500, 592)
    title(f, "top-k 인덱스 대기 — 다음 블록 인덱스를 미리 읽어 겹침",
          "decode 1스텝 · 요청 1개 · 블록 = KV 64행")
    # 위: 블록 1개를 처리하는 순서
    card(f, 40, 108, 1420, 152, WHITE, BOX_E)
    f.text(64, 142, "블록 1개를 처리하는 순서", 18, weight=700)
    cy, BW, BG = 198, 230, 54
    steps = [("top-k 인덱스 읽기", "행 번호 64개", IDX_L, IDX, True),
             ("주소 계산", "곱셈 · 나눗셈", WHITE, GRAY_M, False),
             ("KV 64행 읽기", "행마다 656 B", MEM_L, MEM, True),
             ("계산", "QK · softmax · PV", CMP_L, CMP, False)]
    for i, (nm, sub, fill, edge, hbm) in enumerate(steps):
        x = 64 + i * (BW + BG)
        f.rect(x, cy - 30, BW, 60, fill, edge, 10, 1.6)
        f.text(x + BW / 2, cy - 4, nm, 16, "middle", 700)
        f.text(x + BW / 2, cy + 18, sub, 13, "middle", color=MUTED)
        if hbm:
            f.text(x + BW / 2, cy + 50, "HBM을 다녀옴 (대기)", 13.5, "middle", 700, MEM)
        arrow(f, x + BW + 6, cy, x + BW + BG - 6, cy, INK, 2)
    xr = 64 + 4 * (BW + BG) - BG
    pill(f, xr + 48, cy + 6, "× 32 블록 반복", INK, WHITE, size=16)
    f.text(xr + 48, cy + 50, "2,048행 = 64행 × 32", 13.5, weight=600, color=MUTED)

    # 아래: 시간 순서
    lanes = [("인덱스 읽기", IDX_L, IDX), ("KV 읽기", MEM_L, MEM), ("계산", CMP_L, CMP)]
    seq = [(0, 0, 45, "n"), (1, 45, 140, "n"), (2, 140, 200, "n"),
           (0, 200, 245, "n+1"), (1, 245, 340, "n+1"), (2, 340, 400, "n+1")]
    pipe = [(0, 0, 45, "n"), (1, 45, 140, "n"), (0, 50, 95, "n+1"), (1, 140, 235, "n+1"), (2, 140, 200, "n"),
            (0, 145, 190, "n+2"), (1, 235, 330, "n+2"), (2, 235, 295, "n+1"), (0, 240, 285, "n+3"),
            (1, 330, 425, "n+3"), (2, 330, 390, "n+2")]
    panels = [("예상 — 블록마다 차례로 기다림", seq, "KV 읽기가 블록마다 끊김", GRAY_L),
              ("기준 커널 — 미리 읽고 겹침", pipe, "인덱스 대기가 KV 읽기 뒤에 숨음", HL)]
    for p, (head, boxes, note, nc) in enumerate(panels):
        x0, y0 = 40 + p * 730, 282
        card(f, x0, y0, 690, 284, BOX, BOX_E)
        f.text(x0 + 24, y0 + 40, head, 18, weight=700)
        tx, sc = x0 + 150, 500 / 425
        for li, (lab, _, _) in enumerate(lanes):
            f.text(x0 + 24, y0 + 92 + li * 52 + 5, lab, 15, weight=600)
        for li, a, b, lab in boxes:
            _, fill, edge = lanes[li]
            by = y0 + 73 + li * 52
            f.rect(tx + a * sc + 1, by, (b - a) * sc - 2, 38, fill, edge, 7, 1.4)
            f.text(tx + (a + b) / 2 * sc, by + 25, lab, 14, "middle", 700)
        f.text(x0 + 666, y0 + 238, "시간 →", 13.5, "end", color=MUTED)
        pill(f, x0 + 24, y0 + 262, note, nc, size=15)
    save(f)


def s06_copy():
    f = Fig("s06-copy", 1500, 440)
    title(f, "KV를 옮기는 방법 — dense는 복사 장치(TMA), sparse는 스레드가 직접",
          "블록 1개(KV 64행)를 HBM에서 shared memory로 옮길 때 · CTA 1개 기준")
    for r, sparse in enumerate((False, True)):
        y = 108 + r * 160
        card(f, 40, y, 1420, 144, WHITE, BOX_E)
        f.text(68, y + 66, "sparse" if sparse else "dense", 22, weight=700)
        f.text(68, y + 94, "DSA" if sparse else "Full MLA", 15, color=MUTED)
        cy = y + 72
        pick = {1, 4, 6}
        for i in range(8):                                        # HBM의 KV 행
            f.rect(236, cy - 44 + i * 10, 140, 8, (MEM if i in pick else GRAY_L) if sparse else MEM, rx=2)
        f.text(306, cy + 60, "HBM", 14, "middle", 600, MUTED)
        arrow(f, 384, cy, 432, cy, MEM, 3)
        if sparse:
            f.rect(440, cy - 40, 220, 80, MEM_L, MEM, 12, 1.6)
            f.text(550, cy - 4, "스레드 128개", 19, "middle", 700)
            f.text(550, cy + 22, "주소 계산 · load", 13.5, "middle", color=MUTED)
        else:
            f.rect(440, cy - 40, 220, 80, GRAY_L, GRAY_M, 12, 1.6)
            f.text(550, cy - 4, "TMA", 19, "middle", 700)
            f.text(550, cy + 22, "타일째 복사", 13.5, "middle", color=MUTED)
        arrow(f, 664, cy, 712, cy, MEM, 3)
        if sparse:
            f.rect(720, cy - 40, 220, 80, CVT_L, CVT, 12, 1.6)
            f.text(830, cy - 4, "FP8 → BF16 변환", 17, "middle", 700)
            f.text(830, cy + 22, "레지스터에서", 13.5, "middle", color=MUTED)
        else:
            f.rect(720, cy - 40, 220, 80, "none", GRAY_M, 12, 1.5, "6 5")
            f.text(830, cy + 6, "변환 없음 (BF16 저장)", 14.5, "middle", color=MUTED)
        arrow(f, 944, cy, 992, cy, MEM, 3)
        f.rect(1000, cy - 40, 200, 80, BOX, BOX_E, 12, 1.6)
        f.text(1100, cy - 4, "shared memory", 17, "middle", 700)
        f.text(1100, cy + 22, "SM 안", 13.5, "middle", color=MUTED)
        f.text(1330, cy + 2, "명령 44번" if sparse else "명령 9개", 26, "middle", 700, CMP if sparse else INK)
        f.text(1330, cy + 30, "warp load · 스레드 128개" if sparse else "TMA 명령 · 스레드 1개", 14, "middle", color=MUTED)
    save(f)


def s07_hbm():
    """행 1개(요청 1개 · head 128개)를 처리하는 시간: 계산 vs HBM 읽기. GPU 전체 속도로 나눈 값."""
    t_mma = FLOP_ROW / (H800_TF_REAL * 1e12) * 1e9           # 0.32 ns (실용 최대)
    t_dsa = FLOP_ROW / 410e12 * 1e9                          # 0.68 ns (공개 성능)
    rd = lambda b: b / (H800_BW * 1e9) * 1e9                 # ns
    r_bf16, r_fp8 = rd(1152), rd(656)
    f = Fig("s07-hbm", 1500, 590)
    title(f, "행 1개를 처리하는 시간 — 계산과 읽기 중 긴 쪽이 속도를 정함",
          "H800 · 요청 1개 · head 128개 · query 1개 · 계산: 실용 최대 865 TFLOPS (DSA는 공개 성능 410) · 읽기: HBM 최대 3,350 GB/s")
    lx = 40
    for fill, edge, dash, lab in ((CMP, "none", None, "행렬곱"), (CVT, "none", None, "FP8 변환 등"),
                                  (MEM, "none", None, "HBM 읽기"), (WHITE, AXIS, "5 4", "여유 (HBM 쉬는 시간)")):
        f.rect(lx, 108, 18, 18, fill, edge, 3, 1.4, dash)
        f.text(lx + 26, 123, lab, 15)
        lx += 26 + text_w(lab, 15) + 36
    TX0, PX = 440, 640 / 0.75
    tx = lambda t: TX0 + t * PX
    rows = [("Full MLA (dense)", "BF16 · 행 1,152 B", [(t_mma, CMP, "행렬곱")], r_bf16,
             "읽기 ≥ 계산 · 여유 없음", "HBM이 느려지면 커널도 바로 느려짐", "solid"),
            ("DSA (sparse)", "FP8 · 행 656 B", [(t_mma, CMP, "행렬곱"), (t_dsa - t_mma, CVT, "FP8 변환 등")], r_fp8,
             f"계산 > 읽기 ({t_dsa / r_fp8:.1f}배)", f"읽기가 {t_dsa / r_fp8:.1f}배 느려져도 속도 그대로", "hl"),
            ("(가정) DSA를 BF16으로 저장", "BF16 · 행 1,152 B · 흩어 읽기", [(t_mma, CMP, "행렬곱")], r_bf16,
             "dense와 같음 · 여유 없음", "흩어 읽기 효율이 곧 속도", "dash")]
    for r, (name, sub, comp, rd_t, head, note, style) in enumerate(rows):
        y = 146 + r * 132
        if style == "hl":
            f.rect(40, y, 1420, 118, HL, HL_E, 14, 1.6)
        elif style == "dash":
            f.rect(40, y, 1420, 118, WHITE, GRAY_M, 14, 1.5, "7 5")
        else:
            card(f, 40, y, 1420, 118, WHITE, BOX_E)
        f.text(64, y + 50, name, 19, weight=700)
        f.text(64, y + 78, sub, 14.5, color=MUTED)
        f.text(428, y + 45, "계산", 13.5, "end", 600, MUTED)
        f.text(428, y + 87, "읽기", 13.5, "end", 600, MUTED)
        t0 = 0
        for t, c, lab in comp:
            f.rect(tx(t0), y + 24, t * PX - 1, 30, c, rx=4)
            f.text(tx(t0 + t / 2), y + 44, lab, 13, "middle", 700, WHITE)
            t0 += t
        f.text(tx(t0) + 10, y + 45, f"{t0:.2f} ns", 14, weight=700)
        f.rect(tx(0), y + 66, rd_t * PX, 30, MEM, rx=4)
        if rd_t < t0 - 0.05:
            f.rect(tx(rd_t) + 4, y + 66, (t0 - rd_t) * PX - 4, 30, WHITE, AXIS, 4, 1.3, "5 4")
            f.text(tx((rd_t + t0) / 2), y + 86, f"여유 — HBM이 {rd_t / t0 * 100:.0f}%만 일함", 13, "middle", 600, MUTED)
            f.text(tx(rd_t) - 10, y + 87, f"{rd_t:.2f} ns", 14, "end", 700, WHITE)
        else:
            f.text(tx(rd_t) + 10, y + 87, f"{rd_t:.2f} ns", 14, weight=700)
        f.text(1120, y + 50, head, 17, weight=700, color=CMP if style == "hl" else INK)
        f.text(1120, y + 78, note, 14.5, color=MUTED)
    for t in (0, 0.2, 0.4, 0.6):
        f.line(tx(t), 540, tx(t), 546, AXIS, 1.5)
        f.text(tx(t), 566, f"{t:.1f} ns" if t else "0", 13.5, "middle", color=MUTED)
    f.line(tx(0), 540, tx(0.75), 540, AXIS, 1.5)
    save(f)


# ---------------------------------------------------------------- 4. 결론
def s08_total():
    """문맥 길이별 시간 (요청 1개 · 층 1개 · decode 1스텝 · 공개 측정 조건: 배치 128 · head 128 · query 2개).
    단위 = dense가 행 1개를 처리하는 시간 (이 조건에서 dense도 계산이 정함: 2 × 278,528 FLOP ÷ 650 TFLOPS = 0.86 ns).
    dense 커널 = T. DSA 커널 = min(T, 2,048) × 1.46 (설계 문서: 문맥 약 3,000에서 dense와 실행 시간이 비슷함).
    색인 키 읽기 (추정) = 행마다 132 B ÷ 3,000 GB/s = 0.044 ns → dense 행 1개 시간의 약 5%. top-k 시간은 제외."""
    cost = 3000 / 2048
    idx = (D_IDX / 3000e9) / (2 * FLOP_ROW / 650e12)
    dense = lambda t: t
    ker = lambda t: min(t, 2048) * cost
    tot = lambda t: ker(t) + idx * t
    BE = 3000                                             # 커널만 볼 때 손익 분기
    f = Fig("s08-total", 1500, 590)
    title(f, "문맥 길이에 따른 attention 시간 — 약 3,000토큰부터 DSA가 빠름",
          "H800 · 요청 1개 기준 (공개 측정 조건: 배치 128 · query 2개) · 색인 키 읽기는 읽는 양으로 추정 · top-k 시간은 제외")
    lx = 40
    for c, dash, lab in ((MEM, None, "Full MLA (dense) 커널"), (CMP, None, "DSA 커널 (흩어진 KV 읽기)"),
                         (IDX, "7 5", "DSA 커널 + 색인 키 읽기")):
        f.line(lx, 118, lx + 34, 118, c, 4, dash)
        f.text(lx + 44, 124, lab, 15)
        lx += 44 + text_w(lab, 15) + 40
    # 왼쪽: 선 그래프 (0 ~ 16K, 선형)
    card(f, 40, 148, 820, 410, WHITE, BOX_E)
    X0, X1, Y0, Y1, XM = 130, 820, 490, 196, 16384
    px = lambda t: X0 + t / XM * (X1 - X0)
    py = lambda v: Y0 - v / XM * (Y0 - Y1)
    f.rect(X0, Y1, px(BE) - X0, Y0 - Y1, "#f2f3f7", rx=0)
    f.text((X0 + px(BE)) / 2, Y1 + 24, "dense가", 14, "middle", 700, MUTED)
    f.text((X0 + px(BE)) / 2, Y1 + 42, "빠름", 14, "middle", 700, MUTED)
    f.text(px(BE) + 18, Y1 + 32, "DSA가 빠름 →", 15, "start", 700, CMP)
    for t in (4096, 8192, 12288, 16384):
        f.line(px(t), Y1, px(t), Y0, GRID, 1)
    f.line(X0, Y0, X1, Y0, AXIS, 1.5)
    f.line(X0, Y1, X0, Y0, AXIS, 1.5)
    for t, lab in ((0, "0"), (4096, "4K"), (8192, "8K"), (12288, "12K"), (16384, "16K")):
        f.text(px(t), Y0 + 24, lab, 14, "middle", color=MUTED)
    f.text((X0 + X1) / 2, Y0 + 52, "문맥 길이 (토큰)", 14.5, "middle", 600, MUTED)
    f.text(X0 - 14, Y1 + 6, "시간", 14, "end", 600, MUTED)

    def pl(pts, c, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        f.raw('<polyline points="' + " ".join(f"{px(t):.1f},{py(v):.1f}" for t, v in pts)
              + f'" fill="none" stroke="{c}" stroke-width="4" stroke-linejoin="round"{d}/>')
    pl([(0, 0), (XM, dense(XM))], MEM)
    pl([(0, 0), (2048, ker(2048)), (XM, ker(XM))], CMP)
    pl([(0, 0), (2048, tot(2048)), (XM, tot(XM))], IDX, "9 6")
    f.line(px(BE), py(BE), px(BE), Y0, INK, 1.4, "5 4")
    f.raw(f'<circle cx="{px(BE):.1f}" cy="{py(BE):.1f}" r="7" fill="{WHITE}" stroke="{INK}" stroke-width="2.5"/>')
    f.text(px(BE) - 12, py(BE) - 14, "약 3,000토큰", 15, "end", 700)
    f.text(px(10200), py(10200) - 18, "모든 토큰을 읽음", 15, "end", 700, MEM)
    f.text(px(XM) - 4, py(ker(XM)) + 30, "2,048행만 읽어 고정", 15, "end", 700, CMP)
    f.text(px(XM) - 4, py(tot(XM)) - 14, "색인 키는 모든 토큰을 읽음", 15, "end", 700, IDX)
    # 오른쪽: dense 대비 DSA 시간 (쌓은 막대)
    RX = 900
    card(f, RX, 148, 560, 410, BOX, BOX_E)
    f.text(RX + 28, 190, "dense 대비 DSA 시간", 19, weight=700)
    lx = RX + 260
    for c, lab in ((CMP, "커널"), (IDX, "색인 키 읽기")):
        f.rect(lx, 176, 16, 16, c, rx=3)
        f.text(lx + 24, 190, lab, 14.5)
        lx += 24 + text_w(lab, 14.5) + 24
    BX, S = RX + 96, 200 / 100                             # 100% = 200 px
    f.line(BX + 100 * S, 212, BX + 100 * S, 512, INK, 1.4, "5 4")
    rows = [(2048, "2K"), (4096, "4K"), (8192, "8K"), (32768, "32K"), (131072, "128K")]
    for i, (t, lab) in enumerate(rows):
        y = 214 + i * 60
        a, b = ker(t) / dense(t) * 100, idx * 100
        f.text(BX - 16, y + 27, lab, 16, "end", 700)
        f.rect(BX, y + 6, max(a * S, 4), 30, CMP, rx=3)
        f.rect(BX + max(a * S, 4), y + 6, b * S, 30, IDX, rx=3)
        v = f"{a + b:.0f}%"
        if t == 131072:
            v += f"  (약 {100 / (a + b):.0f}배 빠름)"
        vx = BX + max(a * S, 4) + b * S + 10
        f.rect(vx - 4, y + 10, text_w(v, 16) + 8, 24, BOX, rx=4)
        f.text(vx, y + 28, v, 16, weight=700)
    f.text(BX + 100 * S, 536, "dense = 100%", 14, "middle", 600, MUTED)
    f.text(BX - 16, 536, "문맥", 14, "end", 600, MUTED)
    save(f)


ALL = [s01_matrix, s02_bytes, s03_verdicts, s04_sector, s05_prefetch, s06_copy, s07_hbm, s08_total]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(w in fn.__name__ for w in want):
            fn()
