"""sparse-kv-hbm-bandwidth-basics-claude.md 그림 (이름이 h로 시작).

  python make_hbm_figures.py          → 이 폴더에 h*.svg · h*.png (PNG는 headless Chrome 2배)
  python make_hbm_figures.py h03 h09  → 이름에 h03 · h09가 들어간 그림만

양식과 도구는 make_figures.py · make_deepdive_figures.py에서 가져옴 (SVG 직접 작성, 둥근 카드).
수치의 출처:
  - HBM 소자: Shuhai (FCCM 2020, arXiv 2005.04324) — FPGA Alveo U280의 HBM2 채널 1개를 직접 잰 값
  - GPU 전체: Walker (arXiv 2405.11425, A100) · Jain 외 (MICRO 2024, A100) · Spatter (arXiv 1811.03743, P100)
  - 기준 커널: FlashMLA ba89a34의 README · 설계 문서 · tests/lib.py의 FLOP 식
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_figures import (Fig, card, pill, arrow, title, takeaway, save, text_w,  # noqa: E402
                          INK, MUTED, AXIS, GRID, BOX, BOX_E, MEM, MEM_L, CMP, CMP_L,
                          IDX, IDX_L, CVT, CVT_L, GRAY_L, GRAY_M)
from make_deepdive_figures import HL, HL_E, num, brace  # noqa: E402

# ---------------------------------------------------------------- 공통 수치
H800_BW, H800_TF = 3350.0, 865.0                  # GB/s · TFLOPS (throttling 뒤 실용 최대)
A100_BW, A100_NS, A100_SM = 1900.0, 466.3 / 1.41, 108   # GB/s · HBM 왕복 ns · SM 수
FLOP_ROW = 2 * 128 * (576 + 512)                  # KV 행 1개 · 요청 1개의 행렬곱 = 278,528 FLOP
FPGA = 13.27                                      # HBM2 채널 1개의 최대 GB/s (Shuhai)
# Shuhai Fig. 6 (기본 주소 배치 · W=256 MB) — 간격 16 KB 이상 / 8 KB / 4 KB = bank 1 / 2 / 4개를 번갈아 읽음
SHUHAI = {32: (0.6, 1.2, 2.4), 64: (1.2, 2.4, 4.8), 128: (2.4, 4.7, 8.8), 256: (4.6, 6.7, 13.2)}
WALKER = {128: 1240.0, 256: 1400.0, 512: 1600.0}  # A100 무작위 읽기 GB/s (128 B는 그림에서 읽음)


def kv_need(tflops, row_bytes=656):
    return tflops * 1e12 / FLOP_ROW * row_bytes / 1e9


def _chk(rows, size, maxw, where):
    for t in rows:
        if text_w(t, size) > maxw:
            print(f"  [넘침] {where}: {text_w(t, size):.0f} > {maxw:.0f} · {t}")


PATH = [("SM · warp", "읽기 요청을 냄"), ("TLB", "주소를 바꿈"), ("L2 cache", "32 B 섹터 단위로 요청"), ("HBM", "채널 · bank · row")]


def path_strip(f, y, hi=None):
    """읽기 경로 4칸. hi가 있으면 그 칸만 노랗게 강조하고 나머지는 흐리게 그림."""
    PW_, PG, PX = 262, 100, 76
    for i, (a, b) in enumerate(PATH):
        x, on, dim = PX + i * (PW_ + PG), i == hi, hi is not None and i != hi
        f.rect(x, y, PW_, 62, HL if on else "#ffffff", HL_E if on else (GRAY_M if dim else INK), 10, 2.4 if on else 1.6)
        num(f, x + 30, y + 31, i + 1, GRAY_M if dim else INK)
        f.text(x + 54, y + 26, a, 16.5, weight=700, color=MUTED if dim else INK)
        f.text(x + 54, y + 47, b, 13, color=MUTED)
        if i < 3:
            arrow(f, x + PW_ + 8, y + 21, x + PW_ + PG - 8, y + 21, AXIS if hi is not None else INK, 1.8)
            arrow(f, x + PW_ + PG - 8, y + 42, x + PW_ + 8, y + 42, MEM_L if hi is not None else MEM, 3.5)


# ---------------------------------------------------------------- 0. 질문
def h00_question():
    f = Fig("h00-question", 1500, 600)
    title(f, "이 문서의 질문 — HBM 대역폭 사용률이 낮으면 읽기가 느린 것인가",
          "기준: FlashMLA FP8 sparse decode 커널 (DeepSeek-V3.2 DSA · H800) · 보고서 4.4절의 가설 4를 둘로 나눔")
    card(f, 40, 110, 430, 300, "#ffffff", BOX_E, bar=CMP)
    f.text(64, 160, "가설 4", 14, weight=700, color=MUTED)
    f.text(64, 194, "HBM 대역폭", 24, weight=700)
    f.lines(64, 240, ["KV 행을 흩어 읽으면", "HBM이 최대 대역폭을 내지 못함", "→ KV 읽기가 느려져", "    커널 속도를 정할 것임"], 16.5, gap=30)
    f.text(64, 384, "이 예상을 두 질문으로 나눔", 13.5, color=MUTED)
    for j, (k, head, rows, where, c, cl) in enumerate((
            ("ⓐ", "흩어 읽으면 HBM이 낼 수 있는 속도가 얼마나 줄어드나",
             ["HBM이 낼 수 있는 양 = 요청을 아무리 많이 내도 넘지 못하는 속도", "읽는 모양(크기 · 범위 · 겹침)에 따라 달라짐"], "2 · 3장", MEM, MEM_L),
            ("ⓑ", "기준 커널은 그 속도를 다 쓰는가",
             ["커널이 쓰는 양 = 커널이 실제로 요청하는 속도", "계산이 느리면 요청도 느려짐"], "4장", CVT, CVT_L))):
        y = 110 + j * 156
        arrow(f, 478, 260, 540, y + 72, AXIS, 2.2)
        card(f, 548, y, 912, 144, "#ffffff", BOX_E)
        f.rect(572, y + 26, 44, 44, cl, c, 22, 1.6)
        f.text(594, y + 56, k, 21, "middle", 700)
        f.text(632, y + 56, head, 20, weight=700)
        f.lines(632, y + 90, rows, 15, gap=24, color=MUTED)
        pill(f, 1436, y + 55, where, GRAY_L, size=14.5, anchor="end")
    card(f, 40, 432, 1420, 96, BOX)
    f.text(64, 470, "판정하는 법", 14, weight=700, color=MUTED)
    f.text(64, 502, "ⓑ 쓰는 양  <  ⓐ 낼 수 있는 양", 18, weight=700)
    f.text(372, 502, "→ HBM이 남음 · 읽기는 병목이 아님", 16.5)
    f.text(772, 502, "ⓑ  ≈  ⓐ", 18, weight=700)
    f.text(872, 502, "→ HBM이 꽉 참 · 읽기가 속도를 정함", 16.5)
    takeaway(f, 566, "사용률이 낮다는 사실만으로는 답이 나오지 않음 → 낼 수 있는 양과 쓰는 양을 따로 구해 비교함")
    save(f)


# ---------------------------------------------------------------- 1. 대역폭 · 사용률
def h01_bandwidth():
    f = Fig("h01-bandwidth-util", 1500, 560)
    title(f, "대역폭과 사용률 — 1초에 읽을 수 있는 양과 실제로 읽은 양",
          "H800의 HBM 기준 · 막대 길이 = 읽기 속도 (GB/s)")
    BX, BW = 430, 760
    rows = [("HBM 최대 대역폭", "HBM이 1초에 내줄 수 있는 가장 많은 양", H800_BW, GRAY_M, "3,350 GB/s · 100%"),
            ("dense 커널이 읽은 속도", "FlashMLA dense · 공개 수치", 3000.0, MEM, "3,000 GB/s · 사용률 90%"),
            ("기준 커널이 읽은 속도", "FlashMLA sparse · 4장에서 구함", kv_need(410), CMP, "약 970 GB/s · 사용률 29%")]
    for i, (nm, sub, g, c, lab) in enumerate(rows):
        y = 128 + i * 82
        f.text(40, y + 22, nm, 18, weight=700)
        f.text(40, y + 45, sub, 13.5, color=MUTED)
        f.rect(BX, y, BW, 40, "#ffffff", GRAY_M, 6, 1.2, "5 4")
        f.rect(BX, y, g / H800_BW * BW, 40, c, "none", 6)
        f.text(BX + BW + 14, y + 27, lab, 16, weight=700)
    for x0, head, body in ((40, "대역폭 (GB/s)", ["1초에 읽을 수 있는 데이터 양", f"3,350 GB/s = 1초에 KV 행(656 B) 약 {H800_BW * 1e9 / 656 / 1e8:.0f}억 개"]),
                           (760, "사용률 (%)", ["실제로 읽은 속도 ÷ 최대 대역폭", "Nsight Compute가 재는 값도 이것임"])):
        card(f, x0, 388, 700, 104, BOX)
        f.text(x0 + 24, 426, head, 18, weight=700)
        f.lines(x0 + 24, 454, body, 15, gap=24, color=MUTED)
    takeaway(f, 530, "사용률 = 실제로 읽은 속도 ÷ 최대 대역폭 · 높으면 HBM이 바쁘다는 뜻이고, 낮으면 HBM이 쉬는 시간이 많다는 뜻임")
    save(f)


def h02_two_reasons():
    f = Fig("h02-two-reasons", 1500, 600)
    title(f, "사용률이 낮은 이유는 두 가지 — 같은 30%라도 뜻이 다름",
          "데이터는 HBM → 읽기 → 계산 순서로 흐름 · 노란 칸 = 속도를 정하는 곳(가장 느린 곳)")

    def panel(x, head, sub, slow, hbm, calc, verdict, vc, fix):
        card(f, x, 108, 700, 392, "#ffffff", BOX_E)
        f.text(x + 24, 150, head, 21, weight=700)
        f.text(x + 24, 176, sub, 14.5, color=MUTED)
        for j, (nm, note) in enumerate((("HBM", hbm), ("계산 (SM)", calc))):
            bx = x + 40 + j * 350
            on = j == slow
            f.rect(bx, 206, 270, 112, HL if on else "#ffffff", HL_E if on else GRAY_M, 12, 2.4 if on else 1.5)
            f.text(bx + 135, 240, nm, 19, "middle", 700)
            f.lines(bx + 135, 268, note, 14.5, gap=22, anchor="middle")
        arrow(f, x + 316, 262, x + 384, 262, MEM, 6 if slow == 1 else 2.2)
        f.text(x + 350, 246, "KV 데이터", 12, "middle", color=MUTED)
        # 사용률 눈금
        f.text(x + 40, 356, "HBM 대역폭 사용률", 13.5, weight=700, color=MUTED)
        f.rect(x + 40, 366, 620, 22, "#ffffff", GRAY_M, 5, 1.2)
        f.rect(x + 40, 366, 620 * 0.30, 22, CMP, "none", 5)
        f.text(x + 40 + 620 * 0.30 + 10, 383, "30%", 14.5, weight=700)
        pill(f, x + 40, 434, verdict, vc, size=16)
        f.text(x + 40, 476, fix, 15)

    panel(40, "(가) HBM이 못 내줌", "요청은 계속 가는데 데이터가 늦게 옴", 0,
          ["요청이 쌓여 있음", "낼 수 있는 만큼 다 내는 중"], ["데이터를 기다리며", "쉬는 시간이 많음"],
          "읽기가 병목 (memory-bound)", CMP_L, "→ 읽기를 빠르게 하면 커널이 빨라짐")
    panel(760, "(나) 프로그램이 덜 달라고 함", "받은 데이터를 계산하느라 다음 요청이 늦음", 1,
          ["더 줄 수 있는데", "요청이 오지 않아 쉼"], ["받은 데이터를 계산하느라", "쉴 틈이 없음"],
          "계산이 병목 (compute-bound)", IDX_L, "→ 읽기를 빠르게 해도 커널 속도는 그대로임")
    takeaway(f, 552, "사용률 30%만 보고는 (가)인지 (나)인지 알 수 없음 → HBM이 낼 수 있는 양과 커널이 쓰는 양을 따로 봐야 함")
    save(f)


# ---------------------------------------------------------------- 2. HBM은 어떻게 읽히나
def h03_structure():
    f = Fig("h03-hbm-structure", 1500, 590)
    title(f, "HBM의 구조 — 채널 · bank · row",
          "수는 FPGA 보드(Alveo U280)의 HBM2 8 GB 예 · 구조는 HBM 공통 · H800(HBM3)의 세부 배치는 공개되지 않음")
    Y0, H = 120, 300
    # ① 채널
    card(f, 40, Y0, 330, H, "#ffffff", BOX_E)
    f.text(64, Y0 + 38, "HBM", 18, weight=700)
    for k in range(32):
        f.rect(64 + k * 8.8, Y0 + 62, 7, 196, MEM if k == 9 else MEM_L, "none", 2)
    # ② bank
    card(f, 430, Y0, 290, H, "#ffffff", BOX_E)
    f.text(454, Y0 + 38, "채널 1개", 18, weight=700)
    for r in range(4):
        for c in range(4):
            on = (r, c) == (1, 2)
            f.rect(462 + c * 58, Y0 + 62 + r * 50, 50, 42, MEM if on else MEM_L, "none", 6)
    # ③ row
    card(f, 780, Y0, 290, H, "#ffffff", BOX_E)
    f.text(804, Y0 + 38, "bank 1개", 18, weight=700)
    for r in range(11):
        yy = Y0 + 62 + r * 18
        if r == 8:
            f.text(925, yy + 12, "⋮", 15, "middle", 700, MUTED)
            continue
        on = r == 3
        f.rect(804, yy, 242, 13, HL if on else MEM_L, HL_E if on else "none", 3, 1.4)
    f.text(925, Y0 + 62 + 3 * 18 + 11, "열린 row", 11.5, "middle", 700)
    # ④ row 안
    card(f, 1130, Y0, 330, H, "#ffffff", BOX_E)
    f.text(1154, Y0 + 38, "row 1개 = 1 KB", 18, weight=700)
    for r in range(4):
        for c in range(8):
            on = (r, c) == (0, 0)
            f.rect(1154 + c * 35.5, Y0 + 62 + r * 38, 31, 31, MEM if on else MEM_L, "none", 4)
    f.text(1154, Y0 + 236, "칸 1개 = 32 B · 한 번에 꺼내는 최소 단위", 13, color=MUTED)
    f.text(1154, Y0 + 256, "(GPU의 섹터 32 B와 같은 크기)", 13, color=MUTED)
    for x1, x2 in ((372, 428), (722, 778), (1072, 1128)):
        arrow(f, x1, Y0 + 160, x2, Y0 + 160, AXIS, 2.2)
        f.text((x1 + x2) / 2, Y0 + 146, "확대", 12, "middle", color=MUTED)
    caps = [(205, "채널 32개", ["서로 독립된 통로 · 동시에 읽음", "(스택 2 × 채널 8 × 가상 채널 2)"]), (575, "채널마다 bank 16개", ["bank끼리도", "따로 움직임"]),
            (925, "bank마다 row 16,384개", ["한 번에 row 1개만", "열 수 있음"]), (1295, "row마다 32 B × 32칸", ["열린 row에서만", "데이터를 꺼낼 수 있음"])]
    for cx, a, b in caps:
        f.text(cx, Y0 + H + 34, a, 17, "middle", 700)
        f.lines(cx, Y0 + H + 58, b, 14, gap=21, anchor="middle", color=MUTED)
    takeaway(f, 556, "HBM = 채널 여러 개 · 채널 = bank 여러 개 · bank는 한 번에 row 1개만 열 수 있음 → 읽으려는 데이터의 row가 열려 있어야 함")
    save(f)


def h04_row_open():
    f = Fig("h04-row-open", 1500, 590)
    title(f, "row를 열어야 읽을 수 있음 — 읽기 요청 1개의 순서와 지연",
          "FPGA에서 HBM2 채널 1개를 직접 잰 값 (Shuhai) · 요청을 하나씩 낼 때 · 막대 길이 = 시간")
    X0, S = 470, 6.0
    cases = [("읽을 row가 이미 열려 있음", "가장 빠름", [("전달 + 32 B 꺼내기", 106.7, MEM_L, MEM)], "106.7 ns"),
             ("bank가 닫혀 있음", "row를 먼저 열어야 함", [("row 열기", 15.5, CVT_L, CVT), ("전달 + 32 B 꺼내기", 106.7, MEM_L, MEM)], "122.2 ns"),
             ("다른 row가 열려 있음", "그 row를 닫고 새 row를 엶", [("닫기", 15.6, CMP_L, CMP), ("row 열기", 15.5, CVT_L, CVT),
                                                      ("전달 + 32 B 꺼내기", 106.7, MEM_L, MEM)], "137.8 ns  (+29%)")]
    for i, (nm, sub, segs, tot) in enumerate(cases):
        y = 124 + i * 92
        num(f, 58, y + 26, i + 1)
        f.text(84, y + 24, nm, 18, weight=700)
        f.text(84, y + 47, sub, 14, color=MUTED)
        x = X0
        for lab, ns, fill, edge in segs:
            w = ns * S
            f.rect(x, y, w - 3, 48, fill, edge, 6, 1.5)
            if w > 200:
                f.text(x + w / 2, y + 30, lab, 14.5, "middle", 600)
            else:
                f.text(x + w / 2, y - 8, lab, 12.5, "middle", 700)
            x += w
        f.text(x + 12, y + 31, tot, 17, weight=700)
    card(f, 40, 412, 1420, 104, BOX)
    f.text(64, 450, "요청 1개의 지연은 조금만 늘어남 (최대 +29%)", 17, weight=700)
    f.lines(64, 478, ["진짜 문제는 그 bank가 row를 닫고 여는 동안 다음 요청을 받지 못한다는 점임 → 같은 bank에 요청이 몰리면 줄을 서게 됨 (3.4절)"],
            15, gap=24, color=MUTED)
    takeaway(f, 556, "읽기 = (닫기) → row 열기 → 32 B씩 꺼내기 · 연속 읽기는 한 번 열고 계속 꺼내지만, 흩어 읽기는 매번 새로 엶")
    save(f)


def h05_in_flight():
    f = Fig("h05-in-flight", 1500, 620)
    ns = A100_NS
    fill_kb = A100_BW * ns / 1e3                       # GB/s × ns = B → KB
    n128 = A100_BW * ns / 128
    title(f, "대역폭 = 나가 있는 요청의 양 ÷ 왕복 시간",
          f"A100의 예 · HBM까지 다녀오는 시간 약 {ns:.0f} ns (실측 466 cycle) · 네모 1개 = 다녀오는 중인 요청 1개")
    card(f, 40, 108, 860, 420, "#ffffff", BOX_E)

    def track(y, head, n, note, c):
        f.text(64, y, head, 18, weight=700)
        f.rect(64, y + 16, 812, 46, "#ffffff", GRAY_M, 23, 1.5)
        step = 760 / max(n, 1)
        for k in range(n):
            f.rect(90 + k * step, y + 27, min(step - 4, 22), 24, c, "none", 4)
        brace(f, 64, 876, y + 68, f"왕복 약 {ns:.0f} ns", 13)
        f.text(64, y + 122, note, 15)

    track(156, "요청이 덜 겹침 — 나가 있는 요청 3개", 3, "→ HBM은 대부분의 시간을 쉼 · 대역폭 사용률이 낮음", CMP)
    track(330, "요청이 가득 겹침 — 통로가 꽉 참", 30, "→ 데이터가 끊임없이 돌아옴 · 대역폭을 다 씀", MEM)
    card(f, 930, 108, 530, 420, "#ffffff", BOX_E)
    f.text(954, 150, "A100으로 계산해 보면", 17, weight=700, color=MUTED)
    f.text(954, 196, "요청 1개(128 B)만 나가 있을 때", 16.5, weight=700)
    f.text(954, 224, f"128 B ÷ {ns:.0f} ns = {128 / ns:.2f} GB/s", 15.5)
    f.text(954, 276, "최대 1,900 GB/s를 채우려면", 16.5, weight=700)
    f.lines(954, 304, [f"1,900 GB/s × {ns:.0f} ns = 약 {fill_kb:.0f} KB가", "항상 나가 있어야 함"], 15.5, gap=25)
    f.rect(946, 372, 498, 132, HL, "none", 10)
    f.lines(962, 406, [f"= 128 B 요청 약 {round(n128, -2):,.0f}개", f"= SM {A100_SM}개마다 약 {n128 / A100_SM:.0f}개",
                       "한 번에 읽는 양이 4배면 요청은 1/4"], 16.5, gap=30, weight=700)
    takeaway(f, 584, "HBM이 빠르다고 대역폭이 저절로 나오지 않음 → 요청을 충분히 겹쳐 내야 하고, 한 번에 읽는 양이 클수록 채우기 쉬움")
    save(f)


# ---------------------------------------------------------------- 3. 낮아지는 원인 4곳 (같은 틀)
def _cause(name, hi, ttl, sub, ltitle, rtitle, dl, dr, meas, ker, take, meas_draw=None, reserve=0):
    f = Fig(name, 1500, 668)
    title(f, ttl, sub)
    path_strip(f, 104, hi)
    Y, H = 186, 264
    for x, head, pl, pc, fn in ((40, ltitle, "대역폭이 유지됨", IDX_L, dl), (760, rtitle, "대역폭이 낮아짐", CMP_L, dr)):
        card(f, x, Y, 700, H, "#ffffff", BOX_E)
        f.text(x + 24, Y + 40, head, 18, weight=700)
        pill(f, x + 676, Y + 39, pl, pc, size=14, anchor="end")
        fn(f, x, Y)
    Y2 = Y + H + 14
    for x, lab, rows, w, res in ((40, "실측", meas, 600, reserve), (760, "기준 커널", ker, 400, 0)):
        card(f, x, Y2, 700, 112, BOX)
        f.text(x + 24, Y2 + 34, lab, 14, weight=700, color=MUTED)
        f.lines(x + 24, Y2 + 62, rows, 14.5, gap=25, weight=w)
        _chk(rows, 14.5, 700 - 44 - res, name)
    if meas_draw:
        meas_draw(f, 40, Y2)
    takeaway(f, Y2 + 112 + 44, take)
    save(f)


def h06_cause_overlap():
    def lanes(f, x, Y, n, cap, strip):
        f.text(x + 24, Y + 70, "warp마다: 요청(진한 칸) → 기다림(점선) → 도착(연한 칸)", 12.5, color=MUTED)
        REQ, LAT, ARR, CY = 8, 78, 22, 118
        for i in range(n):
            y = Y + 84 + i * (17 if n > 3 else 26)
            for c in range(4):
                xx = x + 40 + i * (CY / n) + c * CY
                if xx + REQ + LAT + ARR > x + 560:
                    break
                f.rect(xx, y, REQ, 11, MEM, "none", 2)
                f.line(xx + REQ + 3, y + 5.5, xx + REQ + LAT - 3, y + 5.5, AXIS, 1.2, "4 3")
                f.rect(xx + REQ + LAT, y, ARR, 11, MEM_L, MEM, 2, 1)
        f.text(x + 24, Y + 206, "HBM이 데이터를 보내는 시간", 12.5, weight=700, color=MUTED)
        f.rect(x + 210, Y + 194, 466, 16, "#ffffff", GRAY_M, 4, 1.1)
        for a, b in strip:
            f.rect(x + 210 + a * 466, Y + 194, (b - a) * 466, 16, MEM, "none", 3)
        f.text(x + 24, Y + 240, cap, 14.5, weight=600)

    def dl(f, x, Y):
        lanes(f, x, Y, 6, "기다리는 동안 다른 warp의 요청이 이어짐 → HBM이 쉬지 않음", [(0.14, 1.0)])

    def dr(f, x, Y):
        lanes(f, x, Y, 2, "warp가 모두 기다리는 동안 새 요청이 없음 → HBM이 쉼",
              [(0.14, 0.19), (0.27, 0.32), (0.39, 0.44), (0.52, 0.57), (0.64, 0.69), (0.77, 0.82), (0.89, 0.94)])

    _cause("h06-cause-overlap", 0, "원인 ① 요청이 덜 겹침 — HBM이 할 일이 없어 쉼",
           "warp는 load 결과가 필요한 명령에서 멈춤 · 나가 있는 요청의 양이 대역폭을 정함 (2.3절)",
           "요청을 낸 warp가 많음", "요청을 낸 warp가 적음", dl, dr,
           ["A100 · PyTorch embedding 조회: 레지스터를 많이 써서 SM에 warp 24개만 올라감",
            "→ 329.5 GB/s (16.5%) · warp 수 조정 + 미리 읽기를 넣으면 약 700 GB/s (35%)"],
           ["SM마다 읽기 전담 스레드 128개 · top-k 인덱스를 한 블록 앞서 읽음",
            "load 명령의 256 B 미리 가져오기 힌트 · KV 버퍼 2개 (남은 대기는 미측정)"],
           "흩어 읽기 자체보다 '요청을 얼마나 겹쳐 내는가'가 대역폭을 정함 · 실제 프로그램의 낮은 값은 대부분 이 원인임")


def h07_cause_tlb():
    def bar(f, x, Y, ticks, cap):
        bx, bw = x + 40, 620
        f.text(bx, Y + 82, "HBM 전체 (A100 80 GB)", 12.5, color=MUTED)
        f.rect(bx, Y + 92, bw, 40, MEM_L, "none", 6)
        cov = bw * 64 / 80
        f.rect(bx, Y + 92, cov, 40, "none", IDX, 6, 2.2)
        brace(f, bx, bx + cov, Y + 138, "TLB가 주소를 기억하는 범위 64 GB", 13.5)
        for t in ticks:
            out = t > 64 / 80
            f.rect(bx + t * bw - 2.5, Y + 96, 5, 32, CMP if out else MEM, "none", 2)
        f.text(x + 24, Y + 216, cap[0], 14.5, weight=600)
        f.text(x + 24, Y + 240, cap[1], 14, color=MUTED)

    def dl(f, x, Y):
        bar(f, x, Y, [0.05, 0.09, 0.16, 0.2, 0.27, 0.33, 0.41, 0.46, 0.52, 0.6, 0.66, 0.73],
            ["읽는 곳이 모두 기억하는 범위 안 → 주소가 바로 나옴", "아무리 흩어져 있어도 범위만 안이면 됨"])

    def dr(f, x, Y):
        bar(f, x, Y, [0.04, 0.12, 0.19, 0.28, 0.36, 0.45, 0.55, 0.63, 0.72, 0.83, 0.9, 0.96],
            ["범위 밖을 읽을 때마다 주소를 다시 찾음 (page walk)", "그동안 기억하던 주소가 밀려나, 다른 읽기도 함께 느려짐"])

    def chart(f, x, Y2):
        pts = [(50, 1240), (64, 1240), (66, 1200), (68, 780), (70, 580), (72, 450), (74, 320), (76, 240), (78, 200)]
        cx, cy, cw, ch = x + 452, Y2 + 16, 220, 66
        sx = lambda g: cx + (g - 50) / 28 * cw
        sy = lambda v: cy + ch - v / 1300 * ch
        f.line(cx, cy + ch, cx + cw, cy + ch, AXIS, 1.2)
        f.line(sx(64), cy - 2, sx(64), cy + ch, IDX, 1.4, "4 3")
        f.raw('<polyline fill="none" stroke="%s" stroke-width="2.6" points="%s"/>' % (CMP, " ".join(f"{sx(g):.1f},{sy(v):.1f}" for g, v in pts)))
        for g in (50, 64, 78):
            f.text(sx(g), cy + ch + 15, f"{g} GB", 11, "middle", color=MUTED)
        f.text(cx, cy - 4, "1,240 GB/s", 11, weight=700)
        f.text(cx + cw, sy(200) - 7, "200", 11, "end", 700)

    _cause("h07-cause-tlb", 1, "원인 ② TLB가 덮는 범위를 넘음 — 주소를 다시 찾느라 느려짐",
           "TLB = 프로그램이 쓰는 주소를 실제 메모리 위치로 바꾼 결과를 기억해 두는 표 · 기억할 수 있는 범위에 한도가 있음",
           "읽는 범위가 좁음", "읽는 범위가 넓음", dl, dr,
           ["A100 · 무작위 위치를 128 B씩 읽기", "범위 64 GB까지 약 1,240 GB/s → 78 GB는 약 200 GB/s"],
           ["커널 호출 1번이 읽는 범위 = 층 1개의 KV cache = 약 1.3 GB 이하 (HBM 80 GB ÷ 61층)",
            "A100의 64 GB보다 훨씬 좁음 · H800의 TLB 범위는 공개되지 않음"],
           "얼마나 흩어졌는가가 아니라 '흩어 읽는 범위가 얼마나 넓은가'가 문제임 · 기준 커널은 층 1개 범위만 읽음",
           meas_draw=chart, reserve=236)


def h08_cause_sector():
    def dl(f, x, Y):
        f.text(x + 40, Y + 84, "필요한 128 B가 한 곳에 이어져 있음", 13, color=MUTED)
        for k in range(4):
            f.rect(x + 40 + k * 152, Y + 96, 146, 54, MEM, "none", 6)
            f.text(x + 40 + k * 152 + 73, Y + 129, "섹터 32 B", 14, "middle", 700, "#ffffff")
        f.text(x + 24, Y + 196, "섹터 4개 = 128 B를 가져와 128 B를 모두 씀", 14.5, weight=600)
        f.text(x + 24, Y + 222, "낭비 없음", 14, color=MUTED)

    def dr(f, x, Y):
        f.text(x + 40, Y + 84, "필요한 128 B가 4 B씩 32곳에 흩어져 있음 (8곳만 그림)", 13, color=MUTED)
        for k in range(8):
            bx = x + 40 + k * 77
            f.rect(bx, Y + 96, 71, 54, CMP_L, CMP, 6, 1.2)
            f.rect(bx + 4, Y + 100, 9, 46, CMP, "none", 2)
        f.text(x + 24, Y + 196, "섹터 32개 = 1,024 B를 가져와 128 B만 씀 (진한 부분)", 14.5, weight=600)
        f.text(x + 24, Y + 222, "가져온 양의 1/8만 쓸모 있음 → 쓸모 있는 대역폭이 1/8", 14, color=MUTED)

    _cause("h08-cause-sector", 2, "원인 ③ 섹터 32 B의 일부만 씀 — 가져온 데이터를 버림",
           "HBM의 데이터는 32 B 단위(섹터)로 옴 · 4 B만 필요해도 그 4 B가 든 32 B를 통째로 가져옴",
           "한 곳에서 이어 읽음", "잘게 띄엄띄엄 읽음", dl, dr,
           ["P100 · 8 B 값을 32 ~ 64 B 간격으로 읽기 (Spatter)", "→ 쓸모 있는 대역폭이 연속 읽기의 1/4 (섹터 32 B마다 8 B만 씀)"],
           ["KV 행 656 B가 이어져 있음 → 섹터 21개(672 B) 중 16 B만 버림", "낭비 2.4% (보고서 4.1절)"],
           "HBM은 최대 속도로 일하지만 가져온 데이터의 일부만 쓰는 경우임 · 한 곳에서 읽는 양이 32 B보다 충분히 크면 사라짐")


def h09_cause_row():
    SLOT = 118                                           # 요청 1개 약 54 ns를 이 폭으로 그림

    def dl(f, x, Y):
        f.text(x + 40, Y + 84, "같은 row 안에서 이어 읽음 · 시간은 왼쪽에서 오른쪽", 13, color=MUTED)
        f.rect(x + 40, Y + 98, 74, 44, CVT_L, CVT, 6, 1.5)
        f.text(x + 77, Y + 125, "row 열기", 13, "middle", 700)
        for k in range(8):
            f.rect(x + 118 + k * 68, Y + 98, 64, 44, MEM, "none", 4)
        f.text(x + 118 + 4 * 68, Y + 160, "32 B씩 계속 꺼냄 — 데이터가 끊기지 않음", 13.5, "middle", color=MUTED)
        f.text(x + 24, Y + 216, "한 번 열고 여러 번 꺼냄 → 여는 시간이 묻힘", 14.5, weight=600)
        f.text(x + 24, Y + 240, "dense 커널의 KV 읽기가 이 경우임", 14, color=MUTED)

    def dr(f, x, Y):
        f.text(x + 40, Y + 84, "요청마다 같은 bank의 다른 row · 요청 1개 약 54 ns", 13, color=MUTED)
        for r, (b, lab) in enumerate(((32, "32 B씩"), (256, "256 B씩"))):
            y = Y + 96 + r * 54
            f.text(x + 40, y + 27, lab, 14, weight=700)
            dw = SLOT * (SHUHAI[b][0] / FPGA)
            for k in range(4):
                bx = x + 124 + k * (SLOT + 4)
                f.rect(bx, y, SLOT - dw, 40, CVT_L, CVT, 5, 1.2)
                f.rect(bx + SLOT - dw, y, dw, 40, MEM, "none", 3)
                if k == 0:
                    f.text(bx + (SLOT - dw) / 2, y + 25, "닫고 열기", 12, "middle", 700)
            e = SHUHAI[b][0] / FPGA * 100
            f.text(x + 124 + 4 * (SLOT + 4) + 6, y + 26, f"{e:.1f}%" if e < 5 else f"{e:.0f}%", 14.5, weight=700)
        f.text(x + 24, Y + 240, "꺼낼 때마다 닫고 다시 엶 → 파란 부분(데이터)만 대역폭임", 14.5, weight=600)

    def bars(f, x, Y2):
        cx, by = x + 430, Y2 + 84
        f.text(cx, Y2 + 22, "한 번에 읽는 양별 (최대 대비)", 11.5, weight=700, color=MUTED)
        for k, b in enumerate((32, 64, 128, 256)):
            e = SHUHAI[b][0] / FPGA
            bx = cx + k * 62
            f.rect(bx, by - e * 120, 40, e * 120, CMP, "none", 3)
            f.text(bx + 20, by - e * 120 - 5, f"{e * 100:.1f}%" if b == 32 else f"{e * 100:.0f}%", 12, "middle", 700)
            f.text(bx + 20, by + 15, f"{b} B", 11.5, "middle", color=MUTED)
        f.line(cx - 6, by, cx + 236, by, AXIS, 1.2)

    _cause("h09-cause-row", 3, "원인 ④ row를 매번 새로 엶 — 여는 시간 동안 데이터가 나오지 않음",
           "bank는 한 번에 row 1개만 열 수 있음 (2.2절) · 흩어 읽으면 요청마다 다른 row를 열어야 함",
           "열린 row에서 이어 읽음", "매번 다른 row를 엶", dl, dr,
           ["FPGA · HBM2 채널 1개 · 가장 나쁜 경우", "요청 1개에 약 54 ns → 읽는 양에 비례"],
           ["KV 행 1개 656 B를 한 곳에서 읽음 → 한 번 열어 많이 읽는 쪽임",
            "요청이 여러 bank로 퍼짐 → 여는 시간이 겹침 (다음 그림)"],
           "여는 시간은 읽는 양과 무관한 고정 비용임 → 한 번 열어 많이 읽을수록 손해가 줆 (32 B 4.5% → 256 B 35%)",
           meas_draw=bars, reserve=260)


def h10_bank_overlap():
    f = Fig("h10-bank-overlap", 1500, 760)
    title(f, "bank를 번갈아 쓰면 row를 여는 시간이 겹침 — HBM 소자 측정과 GPU 측정이 다른 이유",
          "위: 개념 (시간은 왼쪽에서 오른쪽 · 주황 = 닫고 열기 · 파랑 = 데이터) · 아래: 실측")
    card(f, 40, 108, 1420, 286, "#ffffff", BOX_E)
    SL, DW, X0 = 150, 50, 330

    def lane(y, off, n):
        for k in range(n):
            bx = X0 + off + k * SL
            if bx + SL > 1420:
                break
            f.rect(bx, y, SL - DW - 3, 22, CVT_L, CVT, 4, 1.1)
            f.rect(bx + SL - DW, y, DW - 3, 22, MEM, "none", 3)

    def bus(y, segs, lab):
        f.text(64, y + 16, lab, 13, weight=700, color=MUTED)
        f.rect(X0, y, 1090, 20, "#ffffff", GRAY_M, 4, 1.1)
        for a, b in segs:
            f.rect(a, y, b - a, 20, MEM, "none", 3)

    f.text(64, 150, "bank 1개만 씀", 18, weight=700)
    f.text(64, 174, "요청이 차례로 줄을 섬", 13.5, color=MUTED)
    lane(138, 0, 7)
    bus(172, [(X0 + k * SL + SL - DW, X0 + k * SL + SL - 3) for k in range(7)], "")
    f.text(64, 200, "→ 데이터 통로가 1/3만 참", 13.5, weight=700)
    f.line(64, 224, 1436, 224, BOX_E, 1.5)
    f.text(64, 258, "bank 4개를 번갈아 씀", 18, weight=700)
    f.text(64, 282, "한 bank가 여는 동안", 13.5, color=MUTED)
    f.text(64, 301, "다른 bank가 데이터를 보냄", 13.5, color=MUTED)
    for i in range(4):
        lane(240 + i * 26, i * DW, 7)
    bus(350, [(X0 + SL - DW, X0 + 1090)], "")
    f.text(64, 366, "→ 데이터 통로가 꽉 참", 13.5, weight=700)
    # 실측 — 소자
    card(f, 40, 410, 860, 268, "#ffffff", BOX_E)
    f.text(64, 448, "실측 ① HBM 소자 — FPGA · HBM2 채널 1개 (최대 13.27 GB/s 대비)", 16, weight=700)
    f.text(64, 472, "요청마다 다른 row를 열 때 · 번갈아 쓰는 bank 수는 주소 배치 표로 계산함", 12.5, color=MUTED)
    cx, by, CH = 150, 636, 130
    for k, b in enumerate((32, 64, 128, 256)):
        for j, (g, c) in enumerate(zip(SHUHAI[b], (CMP, CVT, MEM))):
            e = min(g / FPGA, 1.0)
            bx = cx + k * 178 + j * 46
            f.rect(bx, by - e * CH, 40, e * CH, c, "none", 3)
            f.text(bx + 20, by - e * CH - 5, f"{e * 100:.1f}".rstrip("0").rstrip(".") + "%" if e < 0.05 else f"{e * 100:.0f}%", 12, "middle", 700)
        f.text(cx + k * 178 + 66, by + 20, f"{b} B씩", 13.5, "middle", 700)
    f.line(cx - 20, by, cx + 700, by, AXIS, 1.2)
    lx = 64
    for nm, c in (("bank 1개", CMP), ("bank 2개", CVT), ("bank 4개", MEM)):
        f.rect(lx, 486, 16, 12, c, "none", 3)
        f.text(lx + 22, 497, nm, 12.5)
        lx += 22 + text_w(nm, 12.5) + 20
    # 실측 — GPU
    card(f, 930, 410, 530, 268, "#ffffff", BOX_E)
    f.text(954, 448, "실측 ② GPU 전체 — A100 (최대 약 1,900 GB/s 대비)", 16, weight=700)
    f.text(954, 472, "모든 warp가 무작위 위치를 읽음 · 요청이 여러 채널 · bank로 퍼짐", 12.5, color=MUTED)
    for k, b in enumerate((128, 256, 512)):
        e = WALKER[b] / A100_BW
        y = 498 + k * 54
        f.text(954, y + 24, f"{b} B씩", 14.5, weight=700)
        f.rect(1040, y + 4, 330 * e, 30, MEM, "none", 4)
        f.text(1040 + 330 * e + 8, y + 25, f"{e * 100:.0f}%", 15, weight=700)
    takeaway(f, 724, "row를 여는 시간은 bank마다 따로 흐름 → 요청이 여러 bank로 퍼지면 겹쳐서 가려짐 · bank 수가 2배면 대역폭도 거의 2배 (실측)")
    save(f)


# ---------------------------------------------------------------- 4. 기준 커널
def h11_flop_per_byte():
    fb, fb_d, cap = FLOP_ROW / 656, FLOP_ROW / 1152, H800_TF * 1e3 / H800_BW
    f = Fig("h11-flop-per-byte", 1500, 650)
    title(f, "계산이 정하나, 메모리가 정하나 — KV 1 B를 읽을 때 따라오는 계산량으로 판별",
          "FlashMLA dense 설계 문서의 판별법 · decode · head 128개 · H800")
    for x, head, sub, rows, res, c in (
            (40, "커널이 필요로 하는 비율", "KV 1 B를 읽으면 계산을 얼마나 해야 하나",
             ["KV 행 1개를 읽으면 head 128개가 그 행으로 행렬곱을 함",
              f"행렬곱 = 2 × 128 × (576 + 512) = {FLOP_ROW:,} FLOP",
              f"DSA: 행이 656 B → {FLOP_ROW:,} ÷ 656 = 1 B당 {fb:.0f} FLOP",
              f"Full MLA: 행이 1,152 B → 1 B당 {fb_d:.0f} FLOP"], "DSA 425 · Full MLA 242", CMP_L),
            (760, "GPU가 낼 수 있는 비율", "계산과 읽기를 둘 다 최대로 하면 1 B당 얼마인가",
             ["H800의 행렬곱 최대: 약 865 TFLOPS (throttling 뒤)",
              "H800의 HBM 최대: 3,350 GB/s",
              f"865 TFLOPS ÷ 3,350 GB/s = 1 B당 {cap:.0f} FLOP",
              "이 비율이 계산과 메모리가 동시에 꽉 차는 점임"], f"H800 {cap:.0f}", MEM_L)):
        card(f, x, 108, 700, 212, "#ffffff", BOX_E)
        f.text(x + 24, 148, head, 20, weight=700)
        f.text(x + 24, 173, sub, 14, color=MUTED)
        f.lines(x + 24, 210, rows, 15, gap=28)
        _chk(rows, 15, 652, "h11")
        pill(f, x + 676, 147, res, c, size=15, anchor="end")
    card(f, 40, 336, 1420, 236, BOX)
    f.text(64, 374, "비교 — KV 1 B당 행렬곱 (FLOP)", 17, weight=700)
    BX, BW = 250, 760
    sx = lambda v: BX + v / 500 * BW
    for j, (nm, v, c) in enumerate((("Full MLA", fb_d, MEM), ("DSA", fb, CMP))):
        y = 400 + j * 56
        f.text(BX - 16, y + 27, nm, 16, "end", 700)
        f.rect(BX, y, v / 500 * BW, 40, c, "none", 5)
        f.text(sx(v) - 12, y + 27, f"{v:.0f}", 17, "end", 700, "#ffffff")
    f.line(sx(cap), 388, sx(cap), 522, INK, 2.2, "7 5")
    f.text(sx(cap), 544, f"H800이 낼 수 있는 비율 {cap:.0f}", 14, "middle", 700)
    f.lines(1060, 422, ["선보다 길면 → 계산이 먼저 꽉 참", "    (compute-bound · HBM이 남음)", "선보다 짧으면 → HBM이 먼저 꽉 참",
                        "    (memory-bound · 계산이 남음)"], 15, gap=26, weight=600)
    takeaway(f, 614, f"DSA는 {fb:.0f} > {cap:.0f} → 계산이 먼저 꽉 차서 HBM이 남음 · Full MLA는 {fb_d:.0f} ≈ {cap:.0f} → HBM도 거의 다 씀")
    save(f)


def h12_convert():
    need, rows_s = kv_need(410), 410e12 / FLOP_ROW
    f = Fig("h12-convert", 1500, 560)
    title(f, "공개 성능을 HBM 읽기 속도로 바꾸기 — 410 TFLOPS는 대역폭의 약 29%",
          "기준 커널 · H800 · batch 128 · top-k 2,048 · 개발사가 compute-bound 설정이라고 적은 값")
    steps = [("공개 성능", "410 TFLOPS", "1초에 한 행렬곱", MEM_L, MEM),
             ("1초에 처리한 KV 행", f"약 {rows_s / 1e8:.1f}억 행", f"행 1개에 {FLOP_ROW:,} FLOP", "#ffffff", GRAY_M),
             ("1초에 읽은 KV", f"약 {round(need, -1):,.0f} GB/s", "행 1개 = 656 B", CMP_L, CMP),
             ("HBM 대역폭 사용률", f"약 {need / H800_BW * 100:.0f}%", "H800 최대 3,350 GB/s", HL, HL_E)]
    ops = [f"÷ {FLOP_ROW:,}", "× 656 B", "÷ 3,350"]
    W, G, X0, Y0 = 290, 86, 40, 132
    for i, (lab, val, sub, fill, edge) in enumerate(steps):
        x = X0 + i * (W + G)
        f.rect(x, Y0, W, 150, fill, edge, 12, 1.8)
        f.text(x + W / 2, Y0 + 40, lab, 15, "middle", 700, MUTED)
        f.text(x + W / 2, Y0 + 88, val, 27, "middle", 700)
        f.text(x + W / 2, Y0 + 122, sub, 13.5, "middle", color=MUTED)
        if i < 3:
            arrow(f, x + W + 8, Y0 + 75, x + W + G - 8, Y0 + 75, INK, 2.2)
            f.text(x + W + G / 2, Y0 + 60, ops[i], 13.5, "middle", 700)
    card(f, 40, 318, 1420, 156, BOX)
    f.text(64, 356, "같은 방법으로 본 다른 경우", 15, weight=700, color=MUTED)
    cmp_rows = [("dense 커널 (Full MLA) · memory-bound 설정", "3,000 GB/s", "90%", "개발사 공개 수치 (환산 없음)"),
                ("기준 커널 · 계산이 실용 최대 865 TFLOPS로 돌 때", f"약 {round(kv_need(H800_TF), -1):,.0f} GB/s", f"{kv_need(H800_TF) / H800_BW * 100:.0f}%", "계산값 · 지금보다 2.1배 빠른 경우"),
                ("기준 커널 · top-k 32,768일 때 460 TFLOPS", f"약 {round(kv_need(460), -1):,.0f} GB/s", f"{kv_need(460) / H800_BW * 100:.0f}%", "문서 값으로 환산")]
    for i, (a, b, c, d) in enumerate(cmp_rows):
        y = 388 + i * 28
        f.text(64, y, a, 15)
        f.text(660, y, b, 15, weight=700)
        f.text(830, y, c, 15, weight=700)
        f.text(910, y, d, 13.5, color=MUTED)
    takeaway(f, 520, "계산량은 읽은 행 수에 비례함 → 공개된 TFLOPS만 있으면 읽기 속도를 알 수 있음 · 단, 행을 모두 HBM에서 읽는다고 본 상한임")
    save(f)


def h13_estimate():
    c_a = 512 * (1 - WALKER[512] / A100_BW) / (WALKER[512] / A100_BW)      # 512 B 측정에 맞춘 고정 비용 (B)
    c_h = c_a * H800_BW / A100_BW
    need = kv_need(410) / H800_BW
    f = Fig("h13-estimate", 1500, 650)
    title(f, "KV 행 656 B를 흩어 읽을 때의 추정 — A100 실측 3점에서 옮김",
          "가로 = 한 곳에서 이어 읽는 양 · 세로 = 최대 대역폭 대비 · 점 = A100 실측 (Walker) · 곡선 = 고정 비용 모형")
    X0, Y0, PW_, PH = 110, 500, 820, 360
    sx = lambda b: X0 + b / 720 * PW_
    sy = lambda e: Y0 - e * PH
    for e in (0, 0.25, 0.5, 0.75, 1.0):
        f.line(X0, sy(e), X0 + PW_, sy(e), GRID, 1.4)
        f.text(X0 - 10, sy(e) + 5, f"{e * 100:.0f}%", 13, "end", color=MUTED)
    for b in (0, 128, 256, 512, 656):
        f.text(sx(b), Y0 + 22, f"{b} B", 13, "middle", weight=700 if b == 656 else 400, color=INK if b == 656 else MUTED)
    for c, col, dash in ((c_a, MEM, None), (c_h, CMP, "7 5")):
        pts = " ".join(f"{sx(b):.1f},{sy(b / (b + c)):.1f}" for b in range(0, 721, 8))
        f.raw(f'<polyline fill="none" stroke="{col}" stroke-width="2.6" points="{pts}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
    for b, g in WALKER.items():
        e = g / A100_BW
        f.raw(f'<circle cx="{sx(b):.1f}" cy="{sy(e):.1f}" r="7" fill="{MEM}" stroke="#ffffff" stroke-width="2"/>')
        f.text(sx(b), sy(e) - 14, f"{e * 100:.0f}%", 14.5, "middle", 700)
    f.line(sx(656), sy(1.0), sx(656), Y0, INK, 1.6, "5 4")
    ea, eh = 656 / (656 + c_a), 656 / (656 + c_h)
    for e, col in ((ea, MEM), (eh, CMP)):
        f.raw(f'<circle cx="{sx(656):.1f}" cy="{sy(e):.1f}" r="7" fill="#ffffff" stroke="{col}" stroke-width="3"/>')
    f.text(sx(656) + 14, sy(ea) - 4, f"{ea * 100:.0f}%", 15, weight=700, color=MEM)
    f.text(sx(656) + 14, sy(eh) + 14, "약 80%", 15, weight=700, color=CMP)
    f.rect(X0, sy(need), PW_, need * PH, CMP_L, "none", 0)
    f.line(X0, sy(need), X0 + PW_, sy(need), CMP, 2)
    f.text(X0 + 12, sy(need) + 22, f"기준 커널이 쓰는 양 약 {need * 100:.0f}% — 이 아래로 떨어져야 읽기가 병목", 14, weight=700)
    card(f, 980, 132, 480, 370, "#ffffff", BOX_E)
    f.text(1004, 172, "추정 방법", 15, weight=700, color=MUTED)
    f.lines(1004, 204, ["요청 1개의 시간", "= 고정 시간 + 읽는 양 ÷ 속도", "", f"512 B 측정(84%)에 맞추면", f"고정 시간 = {c_a:.0f} B를 읽는 시간"], 15.5, gap=26)
    f.rect(1004, 336, 22, 4, MEM, "none", 2)
    f.text(1034, 344, f"A100 곡선 → 656 B에서 {ea * 100:.0f}%", 14.5, weight=700)
    f.raw(f'<line x1="1004" y1="372" x2="1026" y2="372" stroke="{CMP}" stroke-width="4" stroke-dasharray="6 4"/>')
    f.text(1034, 378, f"H800으로 옮김 → 약 80% ({eh * 100:.1f}%)", 14.5, weight=700)
    f.lines(1004, 412, ["H800은 HBM이 1.76배 빨라서, 같은 고정", f"시간이 {c_h:.0f} B에 해당한다고 보수적으로 둠", "→ 80%대 (추정)"], 14, gap=23, color=MUTED)
    takeaway(f, 606, f"측정된 크기(128 ~ 512 B)에서는 읽는 양이 클수록 높아짐 → 656 B 행은 약 80 ~ {ea * 100:.0f}%로 추정 · H800에서 직접 잰 값은 아님")
    save(f)


ALL = [h00_question, h01_bandwidth, h02_two_reasons, h03_structure, h04_row_open, h05_in_flight,
       h06_cause_overlap, h07_cause_tlb, h08_cause_sector, h09_cause_row, h10_bank_overlap,
       h11_flop_per_byte, h12_convert, h13_estimate]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(w in fn.__name__ for w in want):
            fn()
