"""sparse-kv-gpu-basics-claude.md 그림 (이름이 b로 시작).

  python make_basics_figures.py          → 이 폴더에 b*.svg · b*.png (PNG는 headless Chrome 2배)
  python make_basics_figures.py b05 b08  → 이름에 b05 · b08이 들어간 그림만

양식과 도구는 make_figures.py · make_deepdive_figures.py에서 가져옴 (SVG 직접 작성, 둥근 카드).
수치는 sparse-kv-gpu-study-claude.md와 같음 (FlashMLA 문서 · 코드 ba89a34, FlashInfer 논문).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_figures import (Fig, card, pill, arrow, title, takeaway, save,  # noqa: E402
                          INK, MUTED, AXIS, GRID, BOX, BOX_E, MEM, MEM_L, CMP, CMP_L,
                          IDX, IDX_L, CVT, CVT_L, GRAY_L, GRAY_M)
from make_deepdive_figures import HL, HL_E, num, brace  # noqa: E402

W4, G4, X4 = 330, 30, 45        # 카드 4장을 나란히 놓는 그림의 공통 격자


# ---------------------------------------------------------------- 0. 질문
def b00_row():
    f = Fig("b00-kv-row", 1500, 600)
    title(f, "KV 행이란 — 토큰 1개의 KV 데이터 한 줄",
          "DeepSeek-V3.2 MLA 기준 · 같은 것을 세 가지로 본 그림 · 진한 파랑 = 같은 행 1개")
    CW, G, X0, Y0, H = 450, 35, 40, 110, 400
    heads = ["표로 보면 — 토큰마다 한 줄", "계산에서 — K 행렬의 가로 한 줄", "메모리에서 — 이어진 656 B"]
    for i, h in enumerate(heads):
        x = X0 + i * (CW + G)
        card(f, x, Y0, CW, H, "#ffffff", BOX_E)
        num(f, x + 36, Y0 + 46, i + 1, INK)
        f.text(x + 60, Y0 + 53, h, 20, weight=700)
    names = ["토큰 0", "토큰 1", "토큰 2", None, "토큰 N−1"]
    ys = [Y0 + 122 + i * 42 for i in range(5)]

    def rows(x0, w, label):
        for nm, y in zip(names, ys):
            if nm is None:
                f.text(x0 + w / 2, y + 24, "⋮", 20, "middle", 700, MUTED)
                continue
            hl = nm == "토큰 2"
            f.rect(x0, y, w, 34, MEM if hl else MEM_L, "none", 6)
            if hl:
                f.text(x0 + w / 2, y + 23, label, 15, "middle", 700, "#ffffff")

    # ① 표
    x = X0
    f.text(x + 262, Y0 + 106, "값 576개 (latent 512개 + RoPE 64개)", 13.5, "middle", color=MUTED)
    for nm, y in zip(names, ys):
        if nm:
            f.text(x + 28, y + 23, nm, 15, weight=700 if nm == "토큰 2" else 400)
    rows(x + 112, 300, "행 1개 = 토큰 1개")
    f.text(x + 28, Y0 + 356, "layer 1개 · 요청 1개의 KV cache임", 14, color=MUTED)
    f.text(x + 28, Y0 + 378, "토큰이 1개 늘면 줄이 1개 늘어남", 14, color=MUTED)

    # ② 계산
    x = X0 + CW + G
    f.text(x + 28, Y0 + 106, "K 행렬 (토큰 수 × 576)", 13.5, color=MUTED)
    f.text(x + 391, Y0 + 106, "토큰별 점수", 13.5, "middle", color=MUTED)
    rows(x + 28, 206, "행 1개")
    for nm, y in zip(names, ys):
        if nm is None:
            f.text(x + 391, y + 24, "⋮", 20, "middle", 700, MUTED)
            continue
        hl = nm == "토큰 2"
        f.text(x + 246, y + 23, "× query", 14, color=INK if hl else MUTED, weight=700 if hl else 400)
        arrow(f, x + 314, y + 17, x + 350, y + 17, INK if hl else AXIS, 2)
        f.rect(x + 360, y, 62, 34, CMP if hl else CMP_L, "none", 6)
        if hl:
            f.text(x + 391, y + 23, "점수", 14, "middle", 700, "#ffffff")
    f.text(x + 28, Y0 + 356, "행 1개 × query = 그 토큰의 점수 1개", 14, color=MUTED)
    f.text(x + 28, Y0 + 378, "점수만큼 V(같은 행의 앞 512개)를 더해 출력을 만듦", 14, color=MUTED)

    # ③ 메모리
    x = X0 + 2 * (CW + G)
    sx, sy, sh = x + 24, Y0 + 128, 54
    f.text(sx, Y0 + 112, "HBM 안에 저장된 모습 (주소 →)", 13.5, color=MUTED)
    segs = [(40, GRAY_L, "none", "행 1", MUTED), (250, MEM, "none", "FP8 512 B", "#ffffff"), (12, CVT, "none", "", INK),
            (66, IDX_L, IDX, "128 B", INK), (34, GRAY_L, "none", "행 3", MUTED)]
    cx = sx
    for w, fill, st, lab, col in segs:
        f.rect(cx + 1, sy, w - 2, sh, fill, st, 5, 1.5)
        if lab:
            f.text(cx + w / 2, sy + 33, lab, 14 if w > 60 else 12.5, "middle", 700, col)
        cx += w
    brace(f, sx + 40, sx + 368, sy + sh + 8, "행 2 = 656 B · 끊기지 않고 이어짐", 15, INK, 700)
    for i, (c, st, t) in enumerate([(MEM, "none", "latent 512개 → FP8 512 B"), (CVT, "none", "scale 4개 → 16 B"),
                                    (IDX_L, IDX, "RoPE 64개 → BF16 128 B")]):
        yy = Y0 + 258 + i * 28
        f.rect(sx, yy - 13, 16, 16, c, st, 4, 1.5)
        f.text(sx + 26, yy, t, 14.5)
    f.text(x + 24, Y0 + 356, "값 576개가 656 B로 저장됨", 14, color=MUTED)
    f.text(x + 24, Y0 + 378, "다음 토큰의 행이 바로 뒤에 옴", 14, color=MUTED)
    takeaway(f, 560, "행 = 토큰 1개의 KV 데이터 · 계산에서는 K · V 행렬의 가로 한 줄 · 메모리에서는 이어진 656 B")
    save(f)


def b01_question():
    f = Fig("b01-question", 1500, 570)
    title(f, "이 문서의 질문 — 흩어진 KV 행을 읽는 일은 GPU에서 비효율적인가",
          "decode 한 step에서 attention이 HBM의 KV cache를 읽는 모습 · 칸 1개 = 토큰 1개의 KV 행")
    sel = {3, 9, 14, 22, 27, 35}
    panels = [(40, "dense attention", ["지난 토큰의 행을 전부 읽음", "행들이 이어져 있어 한 덩어리로 옮김"],
               ["위치: 연속", "읽는 행 수: 문맥 전체"]),
              (760, "sparse attention (DSA)", ["indexer가 고른 2,048개 행만 읽음", "고른 행은 메모리 곳곳에 흩어져 있음"],
               ["위치: 흩어짐", "읽는 행 수: 2,048개 고정"])]
    for k, (x, head, rows, tags) in enumerate(panels):
        card(f, x, 110, 700, 250, BOX, BOX_E)
        f.text(x + 24, 150, head, 22, weight=700)
        for i in range(40):
            on = k == 0 or i in sel
            f.rect(x + 24 + i * 16.3, 170, 13.3, 40, MEM if on else "#ffffff", MEM if on else GRAY_M, 3, 1)
        f.lines(x + 24, 246, rows, 16.5, gap=28)
        px = x + 24
        for t in tags:
            px += pill(f, px, 330, t, "#ffffff", size=15) + 10
    card(f, 40, 385, 1420, 100, "#ffffff", BOX_E)
    f.text(70, 444, "읽기 시간", 24, weight=700)
    f.text(196, 444, "=", 24, weight=700)
    f.rect(240, 405, 330, 60, MEM_L, "none", 10)
    f.text(405, 431, "읽는 행 수", 19, "middle", 700)
    f.text(405, 454, "sparse가 훨씬 적음", 14, "middle", color=MUTED)
    f.text(600, 444, "×", 24, "middle", 700)
    f.rect(630, 405, 380, 60, HL, HL_E, 10, 1.5)
    f.text(820, 431, "행 1개를 읽는 비용", 19, "middle", 700)
    f.text(820, 454, "흩어지면 얼마나 비싸지나", 14, "middle")
    arrow(f, 1130, 435, 1022, 435, HL_E, 2.4)
    f.text(1142, 442, "이 문서가 따져 보는 것", 18, weight=700)
    takeaway(f, 540, "읽는 양은 sparse가 확실히 적음 → 따져 볼 것은 '흩어진 행 1개를 읽는 비용'")
    save(f)


# ---------------------------------------------------------------- 1. 구조
def b02_places():
    f = Fig("b02-places", 1500, 600)
    title(f, "GPU 안의 장소 — 데이터가 있는 곳과 계산하는 곳",
          "H800 기준 · 왼쪽일수록 크고 멀고 느림 · 오른쪽일수록 작고 가깝고 빠름")
    card(f, 40, 120, 270, 340, MEM_L, "#b9d3f3")
    f.text(175, 172, "HBM", 30, "middle", 700)
    f.text(175, 198, "global memory", 15, "middle", color=MUTED)
    pill(f, 175, 248, "큰 창고", "#ffffff", anchor="middle", size=17)
    f.lines(175, 298, ["KV cache · 모델 가중치가", "여기에 있음"], 16, anchor="middle", gap=25)
    pill(f, 175, 384, "80 GB", "#ffffff", anchor="middle")
    f.text(175, 430, "모든 SM이 볼 수 있음", 14, "middle", color=MUTED)
    card(f, 390, 165, 230, 250, BOX, BOX_E)
    f.text(505, 215, "L2 캐시", 26, "middle", 700)
    pill(f, 505, 262, "공용 선반", "#ffffff", anchor="middle", size=17)
    f.lines(505, 310, ["방금 읽은 데이터를", "잠깐 남겨 둠"], 16, anchor="middle", gap=25)
    pill(f, 505, 388, "50 MB", "#ffffff", anchor="middle")
    arrow(f, 316, 290, 384, 290, MEM, 3)
    arrow(f, 626, 290, 694, 290, MEM, 3)
    f.text(350, 272, "읽기", 14, "middle", color=MEM, weight=600)
    f.text(660, 272, "읽기", 14, "middle", color=MEM, weight=600)
    card(f, 700, 110, 760, 360, "#ffffff", "#c9ccd6")
    f.text(724, 150, "SM 1개", 24, weight=700)
    f.text(814, 150, "GPU에 132개 · 계산은 SM 안에서만 함", 16, color=MUTED)
    boxes = [(724, 172, "shared memory", "작업대", MEM_L, ["CTA 안의 스레드가 같이 쓰는 공간", "계산할 데이터를 여기에 모아 둠"]),
             (724, 318, "레지스터", "손", MEM_L, ["스레드마다 따로 가진 값", "주소 · 계산 중인 숫자를 둠"]),
             (1098, 172, "CUDA core", "일반 일꾼", CVT_L, ["주소 계산 · load 명령 · 변환 같은", "일반 연산을 함"]),
             (1098, 318, "Tensor Core", "행렬곱 전용 일꾼", CMP_L, ["행렬곱만 아주 빠르게 함", "입력은 shared memory에서 가져옴"])]
    for x, y, h, tag, fill, rows in boxes:
        f.rect(x, y, 350, 130, fill, "none", 10)
        f.text(x + 20, y + 40, h, 20, weight=700)
        pill(f, x + 334, y + 39, tag, "#ffffff", anchor="end", size=14)
        f.lines(x + 20, y + 78, rows, 15, gap=24)
    f.line(52, 512, 1448, 512, AXIS, 1.5)
    arrow(f, 80, 512, 42, 512, AXIS, 1.5)
    arrow(f, 1420, 512, 1458, 512, AXIS, 1.5)
    f.text(60, 500, "크다 · 멀다 · 느리다", 14, color=MUTED)
    f.text(1440, 500, "작다 · 가깝다 · 빠르다", 14, "end", color=MUTED)
    takeaway(f, 566, "계산은 SM 안에서만 함 → HBM에 있는 KV를 SM 안으로 가져오는 일이 '읽기'")
    save(f)


def b03_units():
    f = Fig("b03-units", 1500, 600)
    title(f, "일하는 단위 — 커널 → CTA → warp → 스레드",
          "큰 단위가 작은 단위를 담음 · 숫자는 FlashMLA sparse decode 커널의 예")
    Y0, H = 115, 400
    cols = [("커널", AXIS, ["GPU에서 도는 함수 1개", "예: attention 1번 계산"], "칸 1개 = CTA 1개 · 모두 수백 개"),
            ("CTA (thread block)", CMP, ["커널을 나눠 맡는 작업 조", "SM 1개에 올라가 끝까지 거기서 돎"], "막대 1개 = warp 1개 · 모두 12개"),
            ("warp", MEM, ["스레드 32개 묶음", "같은 명령을 같은 순간에 실행"], "칸 1개 = 스레드 1개 · lane 0~31"),
            ("스레드 (lane)", IDX, ["자기 번호와 자기 레지스터를 가짐", "→ 자기 몫의 주소를 계산함"], "레지스터 = 스레드가 들고 있는 값")]
    for i, (head, c, rows, cap) in enumerate(cols):
        x = X4 + i * (W4 + G4)
        card(f, x, Y0, W4, H, "#ffffff", BOX_E, bar=c)
        f.text(x + 22, Y0 + 58, head, 22, weight=700)
        f.lines(x + 22, Y0 + 92, rows, 15.5, gap=25)
        f.text(x + 22, Y0 + 374, cap, 13.5, color=MUTED)
        if i < 3:
            arrow(f, x + W4 + 3, Y0 + 245, x + W4 + G4 - 3, Y0 + 245, AXIS, 2.2)
    dy = Y0 + 160
    # 커널 안의 CTA
    x = X4 + 22
    for r in range(4):
        for c in range(7):
            hl = (r, c) == (1, 6)
            f.rect(x + c * 41, dy + r * 44, 35, 38, CMP if hl else CMP_L, "none", 5)
    # CTA 안의 warp 12개 (warpgroup 3개)
    x = X4 + (W4 + G4) + 22
    for g, (nm, cl, c) in enumerate([("계산 담당", CMP_L, CMP), ("계산 담당", CMP_L, CMP), ("읽기 담당", MEM_L, MEM)]):
        for k in range(4):
            hl = g == 2 and k == 0
            f.rect(x, dy + g * 62 + k * 13, 196, 10, c if hl else cl, "none", 3)
        f.text(x + 208, dy + g * 62 + 30, nm, 13.5, color=MUTED, weight=600)
    # warp 안의 스레드 32개
    x = X4 + 2 * (W4 + G4) + 22
    for r in range(4):
        for c in range(8):
            hl = (r, c) == (0, 5)
            f.rect(x + c * 36, dy + r * 44, 30, 38, IDX if hl else "#ffffff", IDX if hl else MEM, 5, 1.2)
    # 스레드의 레지스터
    x = X4 + 3 * (W4 + G4) + 22
    for k, s in enumerate(["내 번호 = 5", "주소 = 시작 + 5 × 16", "읽어 온 값"]):
        f.rect(x, dy + k * 58, 286, 46, IDX_L, "none", 8)
        f.text(x + 18, dy + k * 58 + 29, s, 16, weight=600)
    takeaway(f, 566, "명령은 warp(스레드 32개) 단위로 실행됨 → 메모리 읽기도 'warp의 명령 1번'으로 셈")
    save(f)


def b04_order():
    f = Fig("b04-run-order", 1500, 480)
    title(f, "커널 1번이 도는 순서", "CPU가 시키고, GPU가 CTA를 SM에 나눠 올리고, SM 안에서 warp가 명령을 실행함")
    steps = [("CPU", "커널 실행 요청", ["'attention 커널을 돌려라'", "입력이 있는 주소(KV 시작 ·", "인덱스 위치)를 같이 넘김"], AXIS, GRAY_L),
             ("GPU", "CTA를 SM에 올림", ["빈 SM마다 CTA를 배치함", "남은 CTA는 SM이 비기를", "기다림"], CMP, CMP_L),
             ("SM", "warp가 명령을 실행", ["주소 계산 → load → 계산을", "반복함 · 기다리는 warp가", "있으면 다른 warp를 실행함"], MEM, MEM_L),
             ("SM", "결과를 쓰고 끝냄", ["결과를 HBM에 씀", "CTA가 끝나면 그 SM에", "다음 CTA가 올라감"], IDX, IDX_L)]
    Y0, H = 115, 275
    for i, (who, head, rows, c, cl) in enumerate(steps):
        x = X4 + i * (W4 + G4)
        card(f, x, Y0, W4, H, "#ffffff", BOX_E, bar=c)
        num(f, x + 36, Y0 + 54, i + 1, INK)
        pill(f, x + W4 - 22, Y0 + 60, who, cl, anchor="end", size=14)
        f.text(x + 22, Y0 + 116, head, 22, weight=700)
        f.lines(x + 22, Y0 + 160, rows, 16, gap=28)
        if i < 3:
            arrow(f, x + W4 + 3, Y0 + H / 2, x + W4 + G4 - 3, Y0 + H / 2, AXIS, 2.2)
    takeaway(f, 444, "커널 1번 = 같은 코드를 CTA 수백 개가 나눠 실행 · 이 문서가 들여다보는 곳은 ③의 load")
    save(f)


# ---------------------------------------------------------------- 2. 메모리 읽기
def b05_warp_instr():
    f = Fig("b05-warp-instruction", 1500, 580)
    title(f, "warp의 명령 1개 — 명령은 같고, 스레드마다 주소가 다름",
          "예: 스레드마다 4 B씩 읽는 load 명령 1번")
    card(f, 40, 115, 430, 375, BOX, BOX_E)
    f.text(64, 158, "명령", 21, weight=700)
    f.text(118, 158, "스레드 32개가 모두 같음", 15, color=MUTED)
    f.rect(64, 182, 382, 64, "#ffffff", GRAY_M, 10, 1.2)
    f.text(255, 222, "값 = 메모리[ 시작 + 내 번호 × 4 ]", 18, "middle", 700)
    f.lines(64, 296, ["· 명령은 1개임", "· '내 번호'가 스레드마다 다름", "· 그래서 읽는 주소가 스레드마다 다름",
                      "· 32개가 같은 순간에 요청을 냄"], 16, gap=34)
    LX, LW, MX, MW = 540, 330, 1000, 290
    f.text(LX, 138, "warp의 스레드 (lane)", 16, weight=700)
    f.text(MX, 138, "메모리 (HBM)", 16, weight=700)
    for r, k in enumerate([0, 1, 2, 3, None, 31]):
        y = 156 + r * 56
        if k is None:
            f.text(LX + LW / 2, y + 30, "⋮", 22, "middle", color=MUTED)
            f.text(MX + MW / 2, y + 30, "⋮", 22, "middle", color=MUTED)
            continue
        f.rect(LX, y, LW, 44, MEM_L, "none", 8)
        f.text(LX + 18, y + 28, f"lane {k}", 16, weight=700)
        f.text(LX + LW - 18, y + 28, f"주소 = 시작 + {4 * k}", 15, "end")
        arrow(f, LX + LW + 6, y + 22, MX - 6, y + 22, MEM, 2)
        f.rect(MX, y, MW, 44, "#ffffff", MEM, 6, 1.4)
        f.text(MX + 18, y + 28, f"시작 + {4 * k}", 15, color=MUTED)
        f.text(MX + MW - 18, y + 28, "4 B", 16, "end", 700)
    f.raw(f'<path d="M{MX + MW + 14},156 h10 V480 h-10" fill="none" stroke="{AXIS}" stroke-width="1.6"/>')
    f.lines(MX + MW + 36, 308, ["32개 × 4 B", "= 이어진 128 B"], 15, gap=24, weight=600)
    takeaway(f, 546, "warp의 load 명령 1번 = 주소 32개를 한꺼번에 냄 · 주소를 붙여 낼지 흩어 낼지는 프로그램이 정함")
    save(f)


def b06_address():
    f = Fig("b06-address", 1500, 640)
    title(f, "주소 — 메모리에서 '앞에서부터 몇 번째 바이트'인지",
          "KV cache 예: 토큰 1개 = 656 B 행 · page 1개 = 행 64개")
    card(f, 40, 110, 1420, 225, BOX, BOX_E)
    f.text(64, 148, "① 행의 주소", 19, weight=700)
    f.text(186, 148, "메모리는 바이트가 한 줄로 늘어선 것 · 같은 크기의 행이 줄지어 있음", 15, color=MUTED)
    x0, y0, rw = 64, 206, 150
    f.rect(x0, y0, 180, 50, GRAY_L, "none", 4)
    f.text(x0 + 90, y0 + 31, "다른 데이터", 14, "middle", color=MUTED)
    kx = x0 + 184
    for i in range(6):
        x = kx + i * rw
        hl = i == 3
        f.rect(x, y0, rw - 4, 50, MEM if hl else "#ffffff", MEM, 4, 1.2)
        f.text(x + (rw - 4) / 2, y0 + 31, f"행 {i}", 16, "middle", 700, "#ffffff" if hl else INK)
    f.text(kx + 6 * rw + 12, y0 + 32, "…", 20, color=MUTED)
    arrow(f, kx, y0 - 28, kx, y0 - 4, INK, 1.8)
    f.text(kx + 10, y0 - 14, "KV 시작", 14, weight=700)
    brace(f, kx, kx + rw - 4, y0 + 56, "656 B")
    hx = kx + 3 * rw
    arrow(f, hx, y0 + 96, hx, y0 + 56, MEM, 2)
    f.text(hx + 12, y0 + 98, "행 3의 주소 = KV 시작 + 3 × 656 B", 17, weight=700)
    pill(f, 1436, y0 + 98, "행의 주소 = 시작 주소 + 행 번호 × 행 크기", HL, anchor="end", size=16)
    card(f, 40, 355, 1420, 215, BOX, BOX_E)
    f.text(64, 393, "② page 안의 행", 19, weight=700)
    f.text(214, 393, "KV cache는 page(행 64개 = 41,984 B) 단위로 나뉘어 있음", 15, color=MUTED)
    px, py, pw = 64, 428, 200
    for lab in ["page 0", "page 1", "…", "page 65", "page 66"]:
        if lab == "…":
            f.text(px + 27, py + 32, "…", 20, "middle", color=MUTED)
            px += 60
            continue
        hl = lab == "page 65"
        f.rect(px, py, pw - 6, 50, "#ffffff", MEM if hl else GRAY_M, 6, 1.6 if hl else 1.2)
        if hl:
            for r in range(8):
                f.rect(px + 9 + r * 22.3, py + 7, 18.3, 36, MEM if r == 3 else MEM_L, "none", 2)
            f.text(px + (pw - 6) / 2, py - 9, lab, 14, "middle", 700)
            arrow(f, px + 9 + 3 * 22.3 + 9, py + 80, px + 9 + 3 * 22.3 + 9, py + 54, MEM, 1.8)
            f.text(px + 9 + 3 * 22.3 + 20, py + 82, "행 3", 14, weight=700)
        else:
            f.text(px + (pw - 6) / 2, py + 31, lab, 15, "middle", 600, MUTED)
        px += pw
    f.text(64, 548, "page 65 안의 작은 칸 = 행 (64개 중 8개만 그림)", 13.5, color=MUTED)
    f.lines(960, 436, ["인덱스 4,163 = 65 × 64 + 3"], 18, weight=700)
    f.text(960, 468, "→ page 65의 행 3", 16)
    f.rect(948, 488, 496, 46, HL, "none", 8)
    f.text(960, 518, "주소 = KV 시작 + 65 × 41,984 B + 3 × 656 B", 16.5, weight=700)
    takeaway(f, 608, "주소 계산 = 곱셈 · 덧셈 몇 번 (CUDA core가 레지스터에서 함) · 번호만 알면 메모리를 읽지 않고도 주소가 나옴")
    save(f)


def b07_block_table():
    f = Fig("b07-block-table", 1500, 620)
    title(f, "주소 매핑 — 요청의 토큰이 실제로 어느 page에 있나",
          "KV cache는 page(토큰 64개) 단위로 빌려 씀 → 한 요청의 page가 메모리 곳곳에 놓임")
    card(f, 40, 115, 300, 300, BOX, BOX_E)
    f.text(64, 154, "요청 A의 토큰", 19, weight=700)
    f.text(64, 178, "생긴 순서대로 64개씩 묶음", 14, color=MUTED)
    card(f, 420, 115, 320, 300, IDX_L, "#a9e3cc")
    f.text(444, 154, "block table", 19, weight=700)
    f.text(444, 178, "요청 A의 묶음 → page 번호", 14, color=MUTED)
    card(f, 820, 115, 640, 300, BOX, BOX_E)
    f.text(844, 154, "KV 버퍼 (HBM)", 19, weight=700)
    f.text(844, 178, "page 12개만 그림 · 여러 요청의 page가 섞여 있음", 14, color=MUTED)
    owner = {7: 0, 2: 1, 9: 2}
    for r, (lab, pg) in enumerate([("토큰 0~63", 7), ("토큰 64~127", 2), ("토큰 128~191", 9)]):
        y = 204 + r * 66
        f.rect(64, y, 252, 50, "#ffffff", GRAY_M, 8, 1.2)
        f.text(190, y + 31, lab, 16, "middle", 600)
        f.rect(444, y, 272, 50, "#ffffff", IDX, 8, 1.5)
        f.text(580, y + 31, f"{r}번째 묶음 → page {pg}", 16, "middle", 700)
        arrow(f, 322, y + 25, 438, y + 25, AXIS, 2)
    arrow(f, 746, 295, 814, 295, IDX, 3)
    gx, gy, cw, ch = 844, 204, 150, 66
    for p in range(12):
        cx, cy = gx + (p % 4) * cw, gy + (p // 4) * ch
        mine = p in owner
        f.rect(cx, cy, cw - 10, ch - 8, MEM if mine else "#ffffff", MEM if mine else GRAY_M, 8, 1.2)
        f.text(cx + (cw - 10) / 2, cy + 25, f"page {p}", 15, "middle", 700, "#ffffff" if mine else MUTED)
        f.text(cx + (cw - 10) / 2, cy + 46, f"A의 {owner[p]}번째 묶음" if mine else "다른 요청", 13, "middle",
               color="#ffffff" if mine else MUTED)
    for k, (tag, tc, s) in enumerate([
            ("dense 커널", MEM_L, "블록(64토큰)마다 block table에서 page 번호 1개를 읽고, 곱셈 · 덧셈으로 주소를 계산함"),
            ("sparse 커널", CMP_L, "인덱스에 page 번호가 이미 들어 있음 (page 번호 × 64 + page 안 위치) → 커널 안에서는 block table을 찾지 않음")]):
        y = 436 + k * 60
        f.rect(40, y, 1420, 50, "#ffffff", BOX_E, 10, 1.5)
        pill(f, 58, y + 32, tag, tc, size=15)
        f.text(190, y + 32, s, 16)
    takeaway(f, 590, "주소 매핑 = '몇 번째 토큰'을 '실제 page 위치'로 바꾸는 일 · 표를 1번 읽고 곱셈 · 덧셈을 하면 끝남")
    save(f)


def b08_load_life():
    f = Fig("b08-load-lifecycle", 1500, 610)
    title(f, "load 명령 1번의 일생 — 주소를 내고, 기다리고, 받음",
          "warp 1개가 HBM에 있는 데이터를 읽을 때 · 시간은 왼쪽에서 오른쪽으로 흐름")
    for y, h, s in [(120, "warp", "SM 안"), (250, "캐시", "L1 · L2"), (380, "HBM", "global memory")]:
        f.rect(40, y, 1420, 104, BOX, BOX_E, 12, 1.2)
        f.text(64, y + 48, h, 21, weight=700)
        f.text(64, y + 72, s, 14, color=MUTED)

    def box(x, y, w, s1, s2, fill, stroke, tc=INK, dash=None):
        f.rect(x, y, w, 68, fill, stroke, 10, 1.4, dash)
        f.text(x + w / 2, y + 30, s1, 16, "middle", 700, tc)
        f.text(x + w / 2, y + 53, s2, 13.5, "middle", color=tc if tc != INK else MUTED)

    yw, yc, yh = 138, 268, 398
    box(196, yw, 196, "① 주소 계산", "레지스터에서 곱셈 · 덧셈", CVT_L, CVT)
    box(404, yw, 150, "② load 명령", "주소 32개를 냄", MEM, MEM, "#ffffff")
    box(566, yw, 494, "기다림", "값이 필요한 명령에 이르면 이 warp는 멈춤", "#ffffff", AXIS, dash="6 5")
    box(1072, yw, 170, "⑥ 값 도착", "레지스터에 들어옴", MEM_L, MEM)
    box(1254, yw, 186, "⑦ 다음 명령", "변환 · 계산 등", CMP_L, CMP)
    box(404, yc, 250, "③ 캐시에 있나 확인", "없으면 HBM에 요청함", "#ffffff", GRAY_M)
    box(880, yc, 250, "⑤ L2에 남겨 둠", "곧 다시 읽으면 여기서 줌", "#ffffff", GRAY_M)
    box(600, yh, 330, "④ 32 B 섹터들을 꺼내 보냄", "가장 오래 걸리는 구간", MEM_L, MEM)
    arrow(f, 479, yw + 70, 479, yc - 3, MEM, 2.4)
    arrow(f, 627, yc + 70, 627, yh - 3, MEM, 2.4)
    arrow(f, 905, yh - 2, 905, yc + 71, MEM, 2.4)
    arrow(f, 1101, yc - 2, 1101, yw + 71, MEM, 2.4)
    f.text(40, 522, "캐시에 있으면 ④ · ⑤ 없이 바로 값을 줌 · KV 행은 step마다 한 번씩만 읽어서 대부분 HBM까지 다녀옴", 15, color=MUTED)
    takeaway(f, 574, "load 1번은 계산 명령보다 훨씬 오래 걸림 → 이 기다림을 어떻게 메우느냐가 읽기 성능을 정함")
    save(f)


def b09_overlap():
    f = Fig("b09-latency-bandwidth", 1500, 650)
    title(f, "기다림은 겹쳐서 숨김 — 그러면 남는 한계는 대역폭",
          "진한 칸 = 요청을 냄 · 점선 = 기다림 · 연한 칸 = 데이터 도착 · 시간은 왼쪽에서 오른쪽")
    REQ, LAT, ARR = 26, 230, 44

    def one(x, y, h=22):
        f.rect(x, y, REQ, h, MEM, "none", 4)
        f.line(x + REQ + 5, y + h / 2, x + REQ + LAT - 5, y + h / 2, AXIS, 1.6, "5 4")
        f.rect(x + REQ + LAT, y, ARR, h, MEM_L, MEM, 4, 1.2)

    card(f, 40, 110, 1060, 170, BOX, BOX_E)
    f.text(64, 150, "하나씩", 20, weight=700)
    f.text(136, 150, "받은 뒤에 다음 요청을 냄", 15, color=MUTED)
    for i in range(3):
        one(70 + i * (REQ + LAT + ARR + 12), 182)
    pill(f, 1076, 254, "이 시간 동안 3번 도착 · 대부분 기다림", "#ffffff", anchor="end", size=15)
    card(f, 40, 300, 1060, 270, BOX, BOX_E)
    f.text(64, 340, "겹쳐서", 20, weight=700)
    f.text(136, 340, "기다리는 동안 다음 요청을 계속 냄", 15, color=MUTED)
    for i in range(12):
        one(70 + i * 62, 364 + (i % 6) * 27)
    pill(f, 1076, 550, "같은 시간 동안 12번 도착 · 첫 도착 뒤로는 끊임없이 들어옴", "#ffffff", anchor="end", size=15)
    card(f, 1140, 110, 320, 460, "#ffffff", BOX_E)
    f.text(1164, 152, "숫자 두 개", 17, weight=700, color=MUTED)
    f.text(1164, 202, "지연", 23, weight=700)
    f.lines(1164, 232, ["요청 1개가 다녀오는 데", "걸리는 시간"], 15.5, gap=24)
    f.text(1164, 318, "대역폭", 23, weight=700)
    f.lines(1164, 348, ["1초에 가져올 수 있는 양", "H800의 HBM: 3.35 TB/s"], 15.5, gap=24)
    f.rect(1156, 414, 288, 132, HL, "none", 10)
    f.lines(1172, 450, ["겹쳐 내면", "지연은 가려지고", "대역폭이 한계가 됨"], 18, gap=32, weight=700)
    takeaway(f, 616, "GPU는 warp 수백 개가 요청을 겹쳐 냄 → 읽기 속도는 보통 지연이 아니라 HBM 대역폭이 정함")
    save(f)


# ---------------------------------------------------------------- 4. dense · sparse
def b10_indirect():
    f = Fig("b10-index-then-row", 1500, 670)
    title(f, "흩어 읽기의 특징 — 인덱스를 읽어야 행의 주소가 나옴",
          "sparse attention: 어느 행을 읽을지는 인덱스 목록(HBM에 있음)에 적혀 있음")
    card(f, 40, 110, 1420, 190, BOX, BOX_E)
    f.text(64, 148, "행 1개를 읽기까지", 19, weight=700)
    f.text(226, 148, "HBM을 두 번 다녀옴 — 인덱스 1번 + 행 1번", 15, color=MUTED)
    nodes = [("인덱스 목록", "HBM", IDX_L, IDX), ("인덱스 = 4,163", "레지스터", "#ffffff", GRAY_M),
             ("행의 주소", "레지스터", "#ffffff", GRAY_M), ("KV 행 656 B", "HBM에서 읽어 옴", MEM_L, MEM),
             ("shared memory", "SM 안", "#ffffff", MEM)]
    steps = [("① load", "HBM까지 다녀옴", MEM), ("② 곱셈 · 덧셈", "빠름", MUTED), ("③ load", "HBM까지 다녀옴", MEM),
             ("④ 쓰기", "빠름", MUTED)]
    NW, NG = 206, 85
    for i, (s1, s2, fill, st) in enumerate(nodes):
        x = 64 + i * (NW + NG)
        f.rect(x, 196, NW, 64, fill, st, 10, 1.4)
        f.text(x + NW / 2, 224, s1, 16.5, "middle", 700)
        f.text(x + NW / 2, 246, s2, 13.5, "middle", color=MUTED)
        if i < 4:
            lab, sub, c = steps[i]
            arrow(f, x + NW + 5, 228, x + NW + NG - 5, 228, MEM if c == MEM else AXIS, 2.6 if c == MEM else 2)
            f.text(x + NW + NG / 2, 186, lab, 13.5, "middle", 700)
            f.text(x + NW + NG / 2, 282, sub, 13, "middle", 600, c)

    def seg(x, y, w, s, fill, st):
        f.rect(x, y, w - 6, 40, fill, st, 7, 1.3)
        f.text(x + (w - 6) / 2, y + 26, s, 14.5, "middle", 700)

    for k, (x, head, sub) in enumerate([(40, "그대로 하면", "인덱스 → 행 → 다음 인덱스 → 행 순서로 하나씩 읽음"),
                                        (760, "인덱스 미리 읽기 (FlashMLA)", "행을 읽는 동안 다음 블록의 인덱스를 미리 읽어 둠")]):
        card(f, x, 320, 700, 250, BOX, BOX_E)
        f.text(x + 24, 358, head, 19, weight=700)
        f.text(x + 24, 384, sub, 14.5, color=MUTED)
        f.text(x + 24, 432, "인덱스 읽기", 15, weight=600)
        f.text(x + 24, 486, "행 읽기", 15, weight=600)
        bx = x + 130
        if k == 0:
            seg(bx, 406, 96, "블록 n", IDX_L, IDX)
            seg(bx + 96, 460, 170, "블록 n", MEM_L, MEM)
            seg(bx + 266, 406, 96, "블록 n+1", IDX_L, IDX)
            seg(bx + 362, 460, 170, "블록 n+1", MEM_L, MEM)
            pill(f, x + 676, 546, "행 읽기 사이마다 인덱스를 기다림", "#ffffff", anchor="end", size=15)
        else:
            seg(bx, 406, 96, "블록 n", IDX_L, IDX)
            seg(bx + 96, 406, 96, "블록 n+1", IDX_L, IDX)
            seg(bx + 266, 406, 96, "블록 n+2", IDX_L, IDX)
            seg(bx + 96, 460, 170, "블록 n", MEM_L, MEM)
            seg(bx + 266, 460, 170, "블록 n+1", MEM_L, MEM)
            pill(f, x + 676, 546, "행 읽기가 끊기지 않음 · 인덱스 기다림이 숨음", HL, anchor="end", size=15)
    takeaway(f, 636, "흩어 읽기는 HBM을 두 번 다녀와야 함 → 다음 블록의 인덱스를 미리 읽어 두면 그 기다림이 행 읽기 뒤에 숨음")
    save(f)


def b11_same_frame():
    f = Fig("b11-dense-vs-sparse-steps", 1500, 650)
    title(f, "같은 틀로 본 KV 읽기 — dense와 sparse",
          "CTA 1개가 64토큰 블록 1개를 준비하는 과정 · 노란 칸 = dense와 달라진 곳")
    heads = ["① 읽을 곳 알아내기", "② 주소 계산", "③ HBM에서 가져오기", "④ 가공", "⑤ shared memory"]
    CX, CW, CG = 246, 226, 16
    for i, h in enumerate(heads):
        f.text(CX + i * (CW + CG) + CW / 2, 140, h, 16, "middle", 700, MUTED)
    rows = [("dense", "BF16 · 행 1,152 B", "연속 page", MEM_L, 160, False,
             [("page 번호 1개", ["block table에서 읽음"]), ("주소 1개", ["page의 시작 주소"]),
              ("TMA 명령 9개", ["스레드 1개가 명령을 냄", "복사는 하드웨어가 함"]), ("없음", ["BF16 그대로 씀"]),
              ("BF16 64행", ["바로 행렬곱에 씀"])]),
            ("sparse", "FP8 · 행 656 B", "흩어진 행", CMP_L, 375, True,
             [("인덱스 32개", ["다음 블록 것을 미리 읽음"]), ("주소 32개", ["행마다 따로 계산함"]),
              ("warp load 명령 44번", ["스레드 128개가", "16 B씩 직접 읽음"]), ("FP8 → BF16 변환", ["CUDA core가 함"]),
              ("BF16 64행", ["32행은 직접 만들고", "32행은 짝 CTA에게서 받음"])])]
    for name, sub, tag, tc, y, hl, cells in rows:
        f.rect(40, y, 1420, 195, BOX, BOX_E, 14, 1.5)
        f.text(64, y + 58, name, 25, weight=700)
        f.text(64, y + 86, sub, 14, color=MUTED)
        pill(f, 64, y + 136, tag, tc, size=15)
        for i, (s1, ss) in enumerate(cells):
            x = CX + i * (CW + CG)
            mark = hl and i < 4
            f.rect(x, y + 22, CW, 150, HL if mark else "#ffffff", HL_E if mark else BOX_E, 10, 1.4)
            f.text(x + CW / 2, y + 76, s1, 17.5, "middle", 700)
            f.lines(x + CW / 2, y + 108, ss, 14.5, gap=23, anchor="middle", color=INK if mark else MUTED)
            if i < 4:
                arrow(f, x + CW + 1, y + 97, x + CW + CG - 1, y + 97, AXIS, 1.8)
    takeaway(f, 616, "달라지는 것은 '누가 옮기나'임 — dense는 하드웨어(TMA)가 통째로, sparse는 스레드가 주소를 계산해 행마다 읽음")
    save(f)


# ---------------------------------------------------------------- 5. 결론
def b12_worries():
    f = Fig("b12-worries", 1500, 590)
    title(f, "흩어 읽기의 걱정 4가지와 실제 크기",
          "FlashMLA sparse decode(H800) · FlashInfer 측정 기준 · 위 = 걱정, 아래 = 실제")
    cards = [("바이트 낭비", MEM, ["섹터(32 B)마다 조금만 쓰고", "나머지를 버리지 않나"],
              ["행 1개(656 B) 안은 연속임", "섹터 21개 중 16 B만 낭비"], "낭비 2.4% · 작음", IDX_L),
             ("주소를 찾는 기다림", IDX, ["인덱스를 읽어야 주소가 나옴", "기다림이 두 번 이어지지 않나"],
              ["다음 블록 인덱스를 미리 읽음", "버퍼 2개로 계산과 겹침"], "계산 뒤에 숨음", IDX_L),
             ("한 번에 못 옮김", CVT, ["TMA를 못 써서 스레드가", "주소 계산 · load를 직접 함"],
              ["FlashInfer 측정 (dense 대비)", "decode 1% 이내 · prefill 약 10%"], "decode에서는 작음", IDX_L),
             ("HBM 대역폭", CMP, ["흩어진 주소로는 HBM 속도를", "다 못 낼 수 있지 않나"],
              ["직접 잰 공개 값은 없음", "비슷한 측정으로는 80%대 (추정)"], "문턱 70%보다 높음 (추정)", HL)]
    Y0, H = 115, 380
    for i, (head, c, worry, real, res, rc) in enumerate(cards):
        x = X4 + i * (W4 + G4)
        card(f, x, Y0, W4, H, "#ffffff", BOX_E, bar=c)
        num(f, x + 36, Y0 + 54, i + 1, INK)
        f.text(x + 60, Y0 + 62, head, 22, weight=700)
        f.text(x + 22, Y0 + 108, "걱정", 13.5, weight=700, color=MUTED)
        f.lines(x + 22, Y0 + 136, worry, 15.5, gap=26)
        f.line(x + 22, Y0 + 188, x + W4 - 22, Y0 + 188, BOX_E, 1.5)
        f.text(x + 22, Y0 + 220, "실제", 13.5, weight=700, color=MUTED)
        f.lines(x + 22, Y0 + 248, real, 15.5, gap=26, weight=600)
        pill(f, x + 22, Y0 + 342, res, rc, size=16)
    takeaway(f, 554, "공개 자료로 확인된 손해는 모두 작음 · HBM 효율만 직접 잰 값이 없어 실측으로 확인할 대상")
    save(f)


def b13_total():
    f = Fig("b13-total-cost", 1500, 580)
    title(f, "dense와 비교 — 토큰 1개는 더 비싸지만, 읽는 토큰이 훨씬 적음",
          "FlashMLA attention 커널 · H800 · 문맥 128K일 때 · 막대 길이 = 두 커널의 상대 크기")
    panels = [("토큰 1개를 처리하는 시간", 1, 3000 / 2048, "1", "약 1.5", "sparse가 약 1.5배 (변환 · 흩어 읽기 · 고정 비용)"),
              ("읽는 토큰 수", 131072, 2048, "131,072개", "2,048개", "sparse는 dense의 64분의 1"),
              ("attention 커널 시간", 131072 / 3000, 1, "약 44", "1", "sparse는 dense의 약 44분의 1")]
    PW, PG, X0, Y0, PH = 420, 80, 40, 115, 330
    for i, (head, dv, sv, dl, sl, note) in enumerate(panels):
        x = X0 + i * (PW + PG)
        card(f, x, Y0, PW, PH, "#ffffff", BOX_E)
        f.text(x + 24, Y0 + 46, head, 20, weight=700)
        mx, full = max(dv, sv), PW - 48 - 130
        for r, (nm, v, lab, c) in enumerate([("dense", dv, dl, MEM), ("sparse", sv, sl, CMP)]):
            y = Y0 + 84 + r * 90
            w = max(v / mx * full, 4)
            f.text(x + 24, y + 12, nm, 15, weight=700)
            f.rect(x + 24, y + 24, w, 36, c, "none", min(4, w / 2))
            f.text(x + 24 + w + 12, y + 49, lab, 19, weight=700)
        f.text(x + 24, Y0 + PH - 26, note, 14, color=MUTED)
        if i < 2:
            f.text(x + PW + PG / 2, Y0 + PH / 2 + 14, "×" if i == 0 else "=", 40, "middle", 700)
    f.text(40, 488, "문맥이 약 3,000토큰이면 두 커널의 시간이 같아짐 · indexer(토큰 고르기) 시간은 이 비교에 빠져 있음", 15, color=MUTED)
    takeaway(f, 540, "토큰 1개당 약 1.5배 비싼 것을, 64분의 1로 줄어든 토큰 수가 덮고도 남음")
    save(f)


def bw_calc():
    """A100 실측 두 점(256 B → 약 1,400, 512 B → 약 1,600, 이론 약 1,900 GB/s)으로 656 B 행을 추정."""
    d = 1900 / 1400 - 1900 / 1600
    c0 = 1900 / 1600 - d                 # 덩어리가 아주 클 때의 1 ÷ 효율
    k = d * 512                          # 위치 1곳마다 붙는 고정 비용 (바이트로 환산, A100)
    hi = 1 / (c0 + k / 656)              # A100과 같은 비율이라고 볼 때
    lo = 1 / (c0 + k * 3350 / 2039 / 656)   # 고정 비용의 시간이 그대로라고 볼 때 (H800은 HBM이 더 빠름)
    return dict(e256=1400 / 1900, e512=1600 / 1900, k=k, hi=hi, lo=lo, emb=329.5 / 2000, emb_opt=699.4 / 2000)


def b14_bandwidth():
    v = bw_calc()
    f = Fig("b14-hbm-bandwidth", 1500, 730)
    title(f, "흩어 읽을 때 HBM 대역폭을 얼마나 쓰나 — 공개 측정값",
          "막대 = HBM 최대 대역폭 대비 실제로 읽은 속도 · GPU와 커널이 서로 다른 측정을 모은 것")
    BX, BW, BH, PITCH = 640, 660, 30, 58
    px = lambda e: BX + e * BW
    # 범례
    lx = 1010
    for nm, fill, stroke, dash in [("연속 읽기", MEM, "none", None), ("흩어 읽기", CMP, "none", None), ("추정", CMP_L, CMP, "5 4")]:
        f.rect(lx, 66, 22, 16, fill, stroke, 4, 1.5, dash)
        f.text(lx + 30, 80, nm, 15, color=INK)
        lx += 30 + len(nm) * 15 + 34
    top, bot = 150, 628
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        f.line(px(t), top, px(t), bot, GRID, 1.5)
        f.text(px(t), bot + 24, f"{t * 100:.0f}%", 14, "middle", color=MUTED)
    groups = [("요청을 충분히 겹쳐 낸 측정 — HBM이 낼 수 있는 값",
               [("연속 읽기 (dense 커널)", "H800 · FlashMLA 공개 수치", 0.90, "약 90%", MEM, None),
                ("KV 행 656 B를 흩어 읽기", "추정 · 아래 두 측정값으로 계산", v["hi"], "80%대 (추정)", CMP, v["lo"]),
                ("무작위 위치에서 512 B씩 읽기", "A100 · 실측 (Walker 2024)", v["e512"], f"약 {v['e512'] * 100:.0f}%", CMP, None),
                ("무작위 위치에서 256 B씩 읽기", "A100 · 실측 (Walker 2024)", v["e256"], f"약 {v['e256'] * 100:.0f}%", CMP, None)]),
              ("요청이 덜 겹친 범용 구현 — 실제로 나온 값",
               [("embedding 행 512 B 조회 · 미리 읽기 추가", "A100 · 실측 (MICRO 2024) · 699 GB/s를 환산", v["emb_opt"], f"약 {v['emb_opt'] * 100:.0f}%", CMP, None),
                ("embedding 행 512 B 조회 · PyTorch 기본", "A100 · 실측 (MICRO 2024)", v["emb"], "16.5%", CMP, None),
                ("gather() 후 attention · 단순 구현", "H200 · 실측 (Intel 2026)", 0.073, "7.3%", CMP, None)])]
    y = 150
    for head, rows in groups:
        f.text(40, y + 16, head, 16.5, weight=700, color=MUTED)
        y += 34
        for nm, src, e, lab, c, lo in rows:
            f.text(40, y + 15, nm, 17, weight=700)
            f.text(40, y + 37, src, 13.5, color=MUTED)
            if lo is None:
                f.rect(BX, y + 6, e * BW, BH, c, "none", 4)
            else:
                f.rect(BX, y + 6, e * BW, BH, CMP_L, c, 4, 1.6, "6 4")
                f.line(px(lo), y + 21, px(e), y + 21, c, 3)
                for xx in (px(lo), px(e)):
                    f.line(xx, y + 13, xx, y + 29, c, 3)
            f.text(px(e) + 12, y + 28, lab, 18, weight=700)
            y += PITCH
        y += 16
    # 문턱
    f.line(px(0.7), 128, px(0.7), bot, INK, 2, "7 5")
    f.text(px(0.7), 118, "문턱 약 70% — 이 아래면 읽기가 병목 (H800 계산값)", 14.5, "middle", 600)
    takeaway(f, 700, "요청을 충분히 겹쳐 내면 흩어 읽기도 80%대(추정) · 낮은 값은 흩어짐보다 요청을 덜 겹쳐 낸 구현에서 나옴")
    save(f)


ALL = [b00_row, b01_question, b02_places, b03_units, b04_order, b05_warp_instr, b06_address, b07_block_table,
       b08_load_life, b09_overlap, b10_indirect, b11_same_frame, b12_worries, b13_total,
       b14_bandwidth]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(w in fn.__name__ for w in want):
            fn()
