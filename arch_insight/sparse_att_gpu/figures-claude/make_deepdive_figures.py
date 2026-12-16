"""flashmla-sparse-deep-dive-study-claude.md 그림 (이름이 d로 시작).

  python make_deepdive_figures.py          → 이 폴더에 d*.svg · d*.png (PNG는 headless Chrome 2배)
  python make_deepdive_figures.py d07 d12  → 이름에 d07 · d12가 들어간 그림만
  python make_deepdive_figures.py print    → 계산값만 출력

양식과 도구는 make_figures.py에서 가져옴 (SVG 직접 작성, Noto Sans KR, 둥근 카드).
수치 출처는 원문(FlashMLA Hopper FP8 sparse deep dive, 2025-09-29). 원문에 없는 값은 calc()에서 계산함.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_figures import (Fig, card, pill, arrow, title, takeaway, save, text_w,  # noqa: E402
                          INK, MUTED, AXIS, GRID, BOX, BOX_E, MEM, MEM_L, CMP, CMP_L,
                          IDX, IDX_L, CVT, CVT_L, GRAY_L, GRAY_M)

HL, HL_E = "#fff2a8", "#d9b400"     # 바뀐 부분 강조 (노랑)
CMP_2 = "#f39a72"                   # 같은 커널의 두 번째 막대


# ---------------------------------------------------------------- 수치
def calc():
    gib = 2 ** 30
    toks = 128 * 1024
    mma = 64 * (576 + 512) * 2 / 4096                       # 원문: 약 34 cycle
    steps = [("FP8 → half", 64), ("half → FP32", 64), ("FP32 → BF16", 16), ("scale 곱하기", 256)]
    deq = sum(512 / t for _, t in steps)                    # 원문: 약 50 cycle
    # 성능 두 점(410 @ 2,048 · 460 @ 32,768)에 "시간 = 고정 + 토큰당 × k"를 맞춤 (단위: 1/TFLOPS)
    t1, t2 = 2048 / 410, 32768 / 460
    per_tok = (t2 - t1) / (32768 - 2048)
    fixed = t1 - 2048 * per_tok
    return dict(
        per_sm_flop=989e12 / 1.83e9 / 132,                  # SM 1개 cycle당 행렬곱 FLOP (≈ 4,096)
        mma=mma, deq=deq, deq2=deq / 2, steps=steps,
        kv_bf16=576 * 2 * 62 * toks / gib,                  # 8.72 GiB
        kv_bf16_64k=576 * 2 * 62 * toks / 2 / gib,          # 4.36 GiB
        kv_fp8=656 * 62 * toks / gib,                       # 4.97 GiB
        fixed_tokens=fixed / per_tok,                       # 고정 비용 = 토큰 몇 개 분량
        main_rate=1 / per_tok,                              # 고정 비용을 뺀 본 계산 TFLOPS
        share_2k=fixed / t1, share_32k=fixed / t2,
        intensity=128 * 1088 * 2 / 656,                     # KV 1 B당 행렬곱 FLOP
        ridge=989 / 3.35,                                   # H800이 1 B 읽는 동안 할 수 있는 FLOP
        dense_128k=131072 / 3000,                           # 128K에서 dense ÷ sparse 시간
        kernel_ms=128 * 2 * 128 * 2048 * 1088 * 2 / 410e12 * 1e3,
    )


C = calc()


# ---------------------------------------------------------------- 작은 도구
def num(f, x, y, n, color=INK, r=13):
    f.raw(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}"/>')
    f.text(x, y + 5.5, str(n), 15, "middle", 700, "#ffffff")


def brace(f, x1, x2, y, label, size=15, color=MUTED, weight=600):
    f.raw(f'<path d="M{x1:.1f},{y:.1f} v8 H{x2:.1f} v-8" fill="none" stroke="{AXIS}" stroke-width="1.6"/>')
    f.text((x1 + x2) / 2, y + 8 + size + 8, label, size, "middle", weight, color)


def pill_row(f, x, y, items, size=16, gap=50):
    """(글자, 바탕) 목록을 화살표로 이어 한 줄에 그림."""
    for i, (s, fill) in enumerate(items):
        w = pill(f, x, y, s, fill, size=size)
        if i < len(items) - 1:
            arrow(f, x + w + 8, y - size / 2 + 2, x + w + gap - 8, y - size / 2 + 2, AXIS, 2)
        x += w + gap


# ---------------------------------------------------------------- 0. 한눈에
def d01_big():
    f = Fig("d01-big-picture", 1500, 480)
    title(f, "한눈에 보기 — 원문의 이야기 흐름", "문제 → 해결 → 새 문제 → 해결 → 결과 순서로 읽으면 됨")
    cards = [("문제", MEM, MEM_L, "KV cache가 큼", ["문맥 64K → 128K", "요청 1개에 8.72 GiB", "(BF16로 저장할 때)"]),
             ("해결 ①", MEM, MEM_L, "FP8로 저장", ["토큰 1개 행", "1,152 B → 656 B", "약 43% 줄어듦"]),
             ("새 문제", CVT, CVT_L, "변환이 느림", ["FP8→BF16 변환 50 cycle", "행렬곱 34 cycle", "→ 변환이 병목"]),
             ("해결 ②", IDX, IDX_L, "crossover", ["CTA 2개가 변환을", "반씩 맡고 결과를 나눔", "→ 변환 25 cycle"]),
             ("결과", CMP, CMP_L, "410 TFLOPS", ["이전 커널 250 TFLOPS", "약 1.6배 (H800)"])]
    w, gap, x0, y0, h = 248, 45, 40, 120, 280
    for i, (tag, c, cl, head, rows) in enumerate(cards):
        x = x0 + i * (w + gap)
        card(f, x, y0, w, h, "#ffffff", BOX_E, bar=c)
        pill(f, x + 20, y0 + 62, tag, cl, size=15)
        f.text(x + 20, y0 + 116, head, 24, weight=700)
        f.lines(x + 20, y0 + 166, rows, 16, gap=30)
        if i < len(cards) - 1:
            arrow(f, x + w + 6, y0 + h / 2, x + w + gap - 6, y0 + h / 2, AXIS, 2.4)
    takeaway(f, 450, "KV를 줄이려고 FP8을 쓰자 변환이 병목이 됨 → 같은 KV 행을 쓰는 CTA 2개가 변환을 나눠 해결")
    save(f)


# ---------------------------------------------------------------- 1. 기본 개념
def d02_decode():
    f = Fig("d02-decode-kvcache", 1500, 610)
    title(f, "decode 한 step — 새 토큰 1개가 지난 토큰들의 KV를 읽음",
          "토큰을 하나 만들 때마다 반복됨 · KV cache는 요청마다, layer마다 따로 쌓임")
    names = ["토큰 1", "토큰 2", "토큰 3", "토큰 4", "…", "토큰 N"]
    W = 120
    card(f, 40, 185, 1060, 150, MEM_L, "#b9d3f3")
    f.text(60, 214, "KV cache · HBM", 17, weight=700)
    for i, n in enumerate(names):
        x = 70 + i * 140
        if n == "…":
            f.text(x + W / 2, 150, "…", 22, "middle", 700, MUTED)
            f.text(x + W / 2, 283, "…", 22, "middle", 700, MUTED)
            continue
        f.rect(x, 120, W, 44, "#ffffff", GRAY_M, 8, 1.2)
        f.text(x + W / 2, 149, n, 17, "middle", 600)
        f.rect(x, 250, W, 50, "#ffffff", MEM, 8, 1.5)
        f.text(x + W / 2, 281, "KV 행", 16, "middle", 600)
    nx = 930
    f.rect(nx, 120, 140, 44, CMP_L, CMP, 8, 1.5)
    f.text(nx + 70, 149, "새 토큰", 17, "middle", 700)
    f.rect(nx, 250, 140, 50, "#ffffff", MEM, 8, 1.5, dash="5 4")
    f.text(nx + 70, 281, "새 KV 행", 16, "middle", 600)
    arrow(f, nx + 70, 168, nx + 70, 244, CMP, 2)
    f.text(nx + 82, 226, "추가", 14, weight=600, color=MUTED)
    # query
    card(f, 1180, 120, 280, 215, CMP_L, "#f6c3ad")
    f.text(1320, 168, "새 토큰의 query", 18, "middle", 700)
    f.lines(1320, 202, ["head 128개", "각각 값 576개"], 15, anchor="middle", color=MUTED, gap=24)
    pill(f, 1320, 300, "attention 계산", "#ffffff", anchor="middle", size=15)
    arrow(f, 1104, 275, 1174, 275, MEM, 3)
    f.text(1139, 258, "읽어 옴", 14, "middle", 600)
    # dense · sparse
    sel = {2, 7, 9, 15, 21, 26}
    for k, (x, head, sub) in enumerate([(40, "dense attention", "지난 토큰 N개를 전부 읽음 → 문맥이 길수록 읽는 양이 늘어남"),
                                        (760, "DSA sparse attention", "indexer가 고른 2,048개만 읽음 → 읽는 양 고정 · 위치는 흩어져 있음")]):
        card(f, x, 370, 700, 160, BOX, BOX_E)
        f.text(x + 22, 404, head, 18, weight=700)
        for i in range(30):
            on = k == 0 or i in sel
            f.rect(x + 22 + i * 22, 422, 18, 26, MEM if on else "#ffffff", MEM if on else GRAY_M, 3, 1)
        f.text(x + 22, 492, sub, 15.5)
    takeaway(f, 580, "decode는 토큰을 하나 만들 때마다 KV cache를 다시 읽음 → KV가 크면 메모리도 많이 차지하고 읽기도 많아짐")
    save(f)


def d03_mqa():
    f = Fig("d03-mla-mqa", 1500, 610)
    title(f, "MLA decode는 MQA 모양 — query head 128개가 KV 행 1개를 같이 씀",
          "토큰 1개의 KV 행 = 값 576개 (앞 512개 latent + 뒤 64개 RoPE)")
    for y, lab, hs in [(125, "CTA 0", ["head 0", "head 1", "⋯", "head 63"]),
                       (335, "CTA 1", ["head 64", "head 65", "⋯", "head 127"])]:
        card(f, 40, y, 300, 190, BOX, BOX_E)
        f.text(60, y + 32, lab, 19, weight=700)
        f.text(320, y + 32, "query head 64개", 15, "end", color=MUTED)
        for i, h in enumerate(hs):
            yy = y + 50 + i * 33
            if h == "⋯":
                f.text(190, yy + 21, "⋮", 18, "middle", color=MUTED)
                continue
            f.rect(60, yy, 260, 28, CMP_L, "none", 6)
            f.text(72, yy + 20, h, 14, weight=600)
            f.text(308, yy + 20, "q 576개", 13, "end", color=MUTED)
    # KV 행
    X, LAT, ROPE = 470, 498, 62
    f.text(750, 250, "KV 행 1개 (key · value head 1개)", 19, "middle", 700)
    f.text(750, 276, "모든 query head가 이 행을 같이 읽음", 15, "middle", color=MUTED)
    f.rect(X, 300, LAT - 2, 50, MEM_L, MEM, 6, 1.5)
    f.text(X + LAT / 2, 331, "latent 512개", 17, "middle", 700)
    f.rect(X + LAT, 300, ROPE, 50, IDX_L, IDX, 6, 1.5)
    f.text(X + LAT + ROPE / 2, 330, "RoPE", 13, "middle", 700)
    f.text(X + LAT + ROPE / 2, 292, "64개", 13, "middle", color=MUTED)
    arrow(f, 344, 220, 464, 312, AXIS, 2.4)
    arrow(f, 344, 430, 464, 340, AXIS, 2.4)
    brace(f, X, X + LAT + ROPE, 360, "K로 쓸 때: 576개 전부 → QKᵀ", 15, INK)
    brace(f, X, X + LAT - 2, 420, "V로 쓸 때: 앞 512개만 → PV", 15, INK)
    # 연산
    card(f, 1070, 125, 390, 400, "#ffffff", BOX_E)
    f.text(1092, 160, "head 1개 · 토큰 1개에서 하는 일", 17, weight=700)
    f.text(1092, 205, "QKᵀ", 20, weight=700, color=CMP)
    f.lines(1092, 233, ["q 576개와 K 576개를 내적 → 점수 1개", "곱셈-덧셈 576번"], 15, gap=24)
    f.text(1092, 318, "softmax", 20, weight=700, color=CVT)
    f.lines(1092, 346, ["점수들을 가중치(합 1)로 바꿈"], 15, gap=24)
    f.text(1092, 410, "PV", 20, weight=700, color=CMP)
    f.lines(1092, 438, ["가중치 × V 512개 → 출력 512개에 더함", "곱셈-덧셈 512번"], 15, gap=24)
    takeaway(f, 580, "head 128개가 같은 행을 보므로, 이 행을 BF16으로 바꾸는 일은 한 번이면 충분함 → crossover의 출발점")
    save(f)


def d04_formats():
    f = Fig("d04-number-formats", 1500, 590)
    title(f, "숫자 형식 — 비트를 어디에 쓰나",
          "지수 비트가 많으면 표현 범위가 넓고, 가수 비트가 많으면 자릿수(정밀도)가 많음")
    rows = [("FP32", "4 B", 1, 8, 23, "최대 약 3.4 × 10³⁸", "행렬곱 결과를 더해 가는 값"),
            ("BF16", "2 B", 1, 8, 7, "최대 약 3.4 × 10³⁸", "행렬곱 입력"),
            ("FP16 (half)", "2 B", 1, 5, 10, "최대 65,504", "변환 중간 단계"),
            ("FP8 e4m3", "1 B", 1, 4, 3, "최대 448", "KV cache 저장")]
    X, BW = 290, 21
    for i, (nm, b, s, e, m, rng, use) in enumerate(rows):
        y = 120 + i * 90
        f.text(40, y + 36, nm, 21, weight=700)
        f.text(205, y + 36, b, 18, color=MUTED)
        x = X
        for n, fill, stroke, lab in [(s, GRAY_L, GRAY_M, "±"), (e, MEM_L, MEM, f"지수 {e}"), (m, CVT_L, CVT, f"가수 {m}")]:
            w = n * BW
            f.rect(x, y + 8, w - 2, 44, fill, stroke, 6, 1.2)
            if text_w(lab, 14) + 6 < w:
                f.text(x + w / 2 - 1, y + 36, lab, 14, "middle", 600)
            x += w
        f.text(1010, y + 27, rng, 17, weight=700)
        f.text(1010, y + 52, use, 15, color=MUTED)
    # 범례
    y = 500
    for x, fill, stroke, s in [(290, GRAY_L, GRAY_M, "± 부호 1비트"), (470, MEM_L, MEM, "지수: 표현 범위를 정함"),
                               (740, CVT_L, CVT, "가수: 자릿수(정밀도)를 정함")]:
        f.rect(x, y - 15, 20, 20, fill, stroke, 4, 1.2)
        f.text(x + 30, y, s, 15)
    takeaway(f, 560, "FP8 e4m3는 1 B라 작지만 최대 448까지 · 가수 3비트 → scale로 범위를 맞춰 넣어야 함")
    save(f)


def d05_quant():
    f = Fig("d05-tile-quant", 1500, 590)
    title(f, "타일 단위 양자화 — 값 128개마다 scale 1개", "숫자는 이해를 돕는 예시 값")
    w, gap, y0, h = 330, 33, 120, 360
    cards = [("① 타일 = 값 128개", "BF16 그대로", MEM_L,
              ["0.012", "−2.4   ← 가장 큰 절댓값", "0.75", "⋯ (128개)"]),
             ("② scale 구하기", "가장 큰 절댓값 ÷ 448", CVT_L,
              ["2.4 ÷ 448", "≈ 0.00536", "", "FP32로 저장 (4 B)"]),
             ("③ 나누고 FP8로 반올림", "값 ÷ scale", MEM_L,
              ["0.012 → 2.24 → 2.25", "−2.4 → −448 → −448", "0.75 → 140 → 144", "값 1개 = 1 B"]),
             ("④ 쓸 때: FP8 × scale", "역양자화", CVT_L,
              ["2.25 × 0.00536 ≈ 0.0121", "−448 × 0.00536 = −2.4", "144 × 0.00536 ≈ 0.771", "0.75 → 0.771 (약 3% 오차)"])]
    for i, (head, sub, cl, rows) in enumerate(cards):
        x = 40 + i * (w + gap)
        card(f, x, y0, w, h, "#ffffff", BOX_E)
        f.text(x + 20, y0 + 40, head, 19, weight=700)
        pill(f, x + 20, y0 + 84, sub, cl, size=15)
        for j, r in enumerate(rows):
            big = i == 1 and j < 2
            f.text(x + 22, y0 + 150 + j * 46, r, 24 if big else 17, weight=700 if big else 400,
                   color=MUTED if (i == 3 and j == 3) else INK)
        if i < 3:
            arrow(f, x + w + 4, y0 + h / 2, x + w + gap - 4, y0 + h / 2, AXIS, 2.2)
    f.text(40, 520, "※ ③에서 140 근처의 FP8 값은 128과 144뿐이라 144가 됨 (가수 3비트: 128~256 사이를 8칸으로만 나눔)",
           15, color=MUTED)
    takeaway(f, 565, "scale로 값을 FP8 범위에 맞춰 넣고, 쓸 때 다시 곱해 되돌림 — 가수가 3비트라 약간의 오차가 생김")
    save(f)


def d06_gpu():
    f = Fig("d06-gpu-units", 1500, 640)
    title(f, "GPU 안의 일꾼과 작업 공간 (H800)", "이 커널에서는 CTA 1개가 SM 1개를 통째로 씀")
    card(f, 40, 115, 390, 460, BOX, BOX_E)
    f.text(60, 152, "GPU", 22, weight=700)
    f.text(118, 152, "SM 132개", 17, color=MUTED)
    for r in range(11):
        for c in range(12):
            hi = r == 0 and c in (0, 1)
            f.rect(70 + c * 28, 178 + r * 28, 24, 24, CMP if hi else "#ffffff", CMP if hi else GRAY_M, 4, 1.1)
    f.text(60, 518, "주황 2칸 = cluster 1개", 15, weight=600)
    f.text(60, 543, "(CTA 2개가 SM 2개에 하나씩)", 14, color=MUTED)
    # SM
    card(f, 470, 115, 560, 460, "#ffffff", GRAY_M)
    f.text(490, 152, "SM 1개", 22, weight=700)
    f.text(572, 152, "= 이 커널의 CTA 1개", 17, color=MUTED)
    arrow(f, 128, 173, 464, 166, CMP, 2.2, dash="6 5")
    boxes = [(490, 175, 250, 180, CVT_L, "CUDA core", ["일반 연산", "FP8→BF16 변환", "softmax · 주소 계산"], None),
             (760, 175, 250, 180, CMP_L, "Tensor Core", ["행렬곱(MMA) 전용", "아주 빠름"], "4,096 FLOP/cycle"),
             (490, 375, 250, 180, MEM_L, "레지스터", ["스레드마다 따로 가짐", "SM당 256 KB"], "출력 누적값을 들고 있음"),
             (760, 375, 250, 180, MEM_L, "shared memory", ["CTA 안 스레드가 같이 씀", "SM당 최대 228 KB"], "변환한 KV 행을 모아 둠")]
    for x, y, w, h, fill, head, rows, tag in boxes:
        f.rect(x, y, w, h, fill, "none", 10)
        f.text(x + 18, y + 36, head, 19, weight=700)
        f.lines(x + 18, y + 68, rows, 15, gap=24)
        if tag:
            pill(f, x + 18, y + h - 22, tag, "#ffffff", size=14)
    # 스레드 계층
    f.rect(1070, 115, 390, 460, BOX, BOX_E, 14, 1.5)
    f.text(1090, 150, "CTA (thread block)", 19, weight=700)
    f.text(1090, 176, "스레드 384개 = warpgroup 3개", 15, color=MUTED)
    f.rect(1090, 195, 350, 360, "#ffffff", GRAY_M, 12, 1.3)
    f.text(1110, 226, "warpgroup = warp 4개", 17, weight=700)
    f.text(1110, 250, "스레드 128개 · 행렬곱 명령의 단위", 14, color=MUTED)
    f.rect(1110, 268, 310, 270, "#f6f7fb", BOX_E, 10, 1.2)
    f.text(1128, 298, "warp = 스레드 32개", 17, weight=700)
    f.text(1128, 321, "같은 명령을 함께 실행", 14, color=MUTED)
    for r in range(4):
        for c in range(8):
            f.rect(1128 + c * 35, 340 + r * 35, 28, 28, "#ffffff", MEM, 5, 1.2)
    f.text(1128, 503, "작은 칸 1개 = 스레드 1개", 14, color=MUTED)
    takeaway(f, 615, "행렬곱은 Tensor Core, FP8→BF16 변환은 CUDA core — 서로 다른 일꾼이라 동시에 일할 수 있음")
    save(f)


# ---------------------------------------------------------------- cycle 예산 (같은 틀 3장)
def _budget(name, step):
    D = {"a": 0, "b": 50, "c": 25}[step]
    M, END = 34, 150
    heads = {"a": "토큰 1개당 cycle 예산 ① 행렬곱만 있을 때",
             "b": "토큰 1개당 cycle 예산 ② FP8 변환이 붙으면 — 변환 병목",
             "c": "토큰 1개당 cycle 예산 ③ crossover 후 — 변환이 행렬곱 뒤에 숨음"}
    f = Fig(name, 1500, 560)
    title(f, heads[step], "SM 1개가 토큰을 차례로 처리 · 두 일꾼이 동시에 일함 (원문의 단순 모델)")
    card(f, 40, 115, 960, 335, BOX, BOX_E)
    X0, S, BH = 265, 4.6, 58
    LY = {"cvt": 150, "mma": 255}
    f.text(64, LY["cvt"] + 27, "CUDA core", 19, weight=700)
    f.text(64, LY["cvt"] + 51, "FP8→BF16 변환", 15, color=MUTED)
    f.text(64, LY["mma"] + 27, "Tensor Core", 19, weight=700)
    f.text(64, LY["mma"] + 51, "행렬곱", 15, color=MUTED)
    for k in LY:
        f.rect(X0, LY[k], END * S, BH, "#ffffff", BOX_E, 8, 1)

    def seg(lane, a, b, fill, stroke, label, dash=None, tc="#ffffff"):
        a2, b2 = max(a, 0), min(b, END)
        if b2 <= a2:
            return
        f.rect(X0 + a2 * S + 1, LY[lane] + 5, (b2 - a2) * S - 2, BH - 10, fill, stroke, 6, 1.4, dash)
        if label and (b2 - a2) * S > text_w(label, 14) + 8:
            f.text(X0 + (a2 + b2) / 2 * S, LY[lane] + BH / 2 + 5, label, 14, "middle", 600, tc)

    if D == 0:
        for i in range(5):
            seg("mma", i * M, (i + 1) * M, CMP, "none", f"토큰 {i + 1}")
        seg("cvt", 0, END, "#ffffff", GRAY_M, "할 일 없음 — BF16 KV라면 변환이 없음", dash="5 4", tc=MUTED)
    else:
        de_prev = ms_prev = me_prev = 0
        for i in range(6):
            ds = 0 if i == 0 else max(de_prev, ms_prev)      # 다음 토큰 변환은 앞 토큰 행렬곱이 시작되면 시작 (버퍼 2개)
            de = ds + D
            ms = max(de, me_prev)
            me = ms + M
            if step == "b" and i > 0 and ms > me_prev:
                seg("mma", me_prev, ms, HL, HL_E, "쉼", dash="4 3", tc=INK)
            if step == "c" and i > 1 and ds > de_prev:
                seg("cvt", de_prev, ds, HL, HL_E, "쉼", dash="4 3", tc=INK)
            seg("cvt", ds, de, CVT, "none", f"토큰 {i + 1}")
            seg("mma", ms, me, CMP, "none", f"토큰 {i + 1}")
            de_prev, ms_prev, me_prev = de, ms, me
    # 축
    ya = 345
    f.line(X0, ya, X0 + END * S, ya, AXIS, 1.5)
    for t in range(0, END + 1, 25):
        f.line(X0 + t * S, ya, X0 + t * S, ya + 6, AXIS, 1.5)
        if t % 50 == 0:
            f.text(X0 + t * S, ya + 26, str(t), 14, "middle", color=MUTED)
    f.text(X0 + END * S, ya + 50, "cycle", 14, "end", color=MUTED)
    note = {"a": "BF16 KV처럼 변환이 없으면 Tensor Core는 토큰을 34 cycle마다 하나씩 끝냄",
            "b": "노란 칸: Tensor Core가 다음 토큰의 변환을 기다리는 시간 (토큰마다 16 cycle)",
            "c": "노란 칸: CUDA core가 쉬는 시간 (토큰마다 9 cycle) · Tensor Core는 쉬지 않음"}[step]
    f.text(64, 425, note, 15, color=MUTED)
    # 식 카드
    T = max(M, D)
    card(f, 1030, 115, 430, 335, "#ffffff", BOX_E)
    f.text(1054, 156, "토큰 1개 시간", 17, weight=700, color=MUTED)
    f.text(1054, 196, "= max(행렬곱, 변환)", 22, weight=700)
    if step != "a":
        f.rect(1044, 214, 402, 92, HL, "none", 8)
        f.rect(1044, 344, 402, 64, HL, "none", 8)
    f.text(1054, 246, f"= max(34, {D})", 22, weight=700)
    f.text(1054, 290, f"= {T} cycle", 22, weight=700)
    f.line(1054, 322, 1436, 322, GRID, 1.5)
    f.text(1054, 366, "Tensor Core가 일하는 비율", 15, color=MUTED)
    f.text(1054, 396, f"34 ÷ {T} = {34 / T:.0%}", 22, weight=700)
    f.text(1054, 434, "(단순 모델의 상한)", 14, color=MUTED)
    ans = {"a": "변환이 없으면 Tensor Core가 쉬지 않음 → 토큰 1개에 34 cycle",
           "b": "변환 50 > 행렬곱 34 → Tensor Core가 토큰마다 16 cycle 쉼 = 변환 병목",
           "c": "변환 25 < 행렬곱 34 → 변환이 숨고, 행렬곱이 다시 속도를 정함"}[step]
    pill(f, 750, 505, ans, GRAY_L if step == "a" else HL, size=19, anchor="middle", pad=20)
    save(f)


def d07a():
    _budget("d07a-budget-mma-only", "a")


def d07b():
    _budget("d07b-budget-dequant", "b")


def d07c():
    _budget("d07c-budget-crossover", "c")


# ---------------------------------------------------------------- 2. 원문 따라 읽기
def d08_size():
    f = Fig("d08-kv-size", 1500, 570)
    title(f, "요청 1개의 KV cache 크기", "원문 식: 576 × 2 × 62 × 128 × 1024 B = 8.72 GiB")
    chips = [("576", "토큰 1개 행의 값 수"), ("× 2 B", "BF16 값 1개"), ("× 62", "layer 수 (추정: 61 + MTP 1)"),
             ("× 131,072", "토큰 수 (128 × 1024)"), ("= 8.72 GiB", "요청 1개")]
    for i, (big, small) in enumerate(chips):
        x = 40 + i * 290
        last = i == len(chips) - 1
        card(f, x, 115, 260, 100, MEM_L if last else BOX, "#b9d3f3" if last else BOX_E)
        f.text(x + 130, 160, big, 26, "middle", 700)
        f.text(x + 130, 192, small, 14, "middle", color=MUTED)
    X, S = 400, 820 / C["kv_bf16"]
    rows = [("문맥 64K · BF16", "1,152 B/토큰", C["kv_bf16_64k"], GRAY_L, GRAY_M, f"{C['kv_bf16_64k']:.2f} GiB"),
            ("문맥 128K · BF16", "1,152 B/토큰", C["kv_bf16"], GRAY_M, "none", f"{C['kv_bf16']:.2f} GiB"),
            ("문맥 128K · FP8 형식", "656 B/토큰", C["kv_fp8"], MEM, "none",
             f"{C['kv_fp8']:.2f} GiB  (−{1 - 656 / 1152:.0%})")]
    for i, (a, b, v, fill, stroke, lab) in enumerate(rows):
        y = 262 + i * 78
        f.text(X - 24, y + 22, a, 18, "end", 700)
        f.text(X - 24, y + 45, b, 14, "end", color=MUTED)
        f.rect(X, y, v * S, 50, fill, stroke, 4, 1.2)
        f.text(X + v * S + 14, y + 32, lab, 18, weight=700)
    takeaway(f, 535, f"FP8 형식으로 바꾸면 128K 요청도 64K · BF16 때와 비슷한 크기 ({C['kv_fp8']:.2f} vs {C['kv_bf16_64k']:.2f} GiB)")
    save(f)


def d09_row():
    f = Fig("d09-kv-row", 1500, 650)
    title(f, "FP8 KV 행 — 토큰 1개의 값 576개가 656 B가 됨", "가로 길이 = 바이트 수 (위아래 같은 축척)")
    X = 230
    yT, yB = 165, 335
    f.text(40, yT + 26, "BF16 그대로", 18, weight=700)
    f.text(40, yT + 50, "1,152 B", 16, color=MUTED)
    f.text(X + 512, yT - 14, "latent 512개 = 타일 4개", 15, "middle", 600, MUTED)
    for k in range(4):
        x = X + k * 256
        f.rect(x + 1, yT, 254, 56, MEM_L, MEM, 6, 1.2)
        f.text(x + 128, yT + 34, f"타일 {k + 1} · 값 128개 · 256 B", 14, "middle", 600)
    xr = X + 1024
    f.rect(xr + 1, yT, 126, 56, IDX_L, IDX, 6, 1.2)
    f.text(xr + 64, yT + 34, "RoPE 64개", 14, "middle", 600)
    f.text(xr + 64, yT - 14, "128 B", 14, "middle", color=MUTED)
    f.text(40, yB + 26, "FP8 형식", 18, weight=700)
    f.text(40, yB + 50, "656 B", 16, color=MUTED)
    for k in range(4):
        x = X + k * 128
        f.rect(x + 1, yB, 126, 56, MEM, "none", 6)
        f.text(x + 64, yB + 34, "FP8 128 B", 14, "middle", 700, "#ffffff")
        arrow(f, X + k * 256 + 128, yT + 60, x + 64, yB - 5, MEM, 1.8)
    xs = X + 512
    f.rect(xs + 1, yB, 14, 56, CVT, "none", 3)
    xr2 = xs + 16
    f.rect(xr2 + 1, yB, 126, 56, IDX_L, IDX, 6, 1.2)
    f.text(xr2 + 64, yB + 34, "BF16 128 B", 14, "middle", 600)
    arrow(f, xr + 64, yT + 60, xr2 + 64, yB - 5, IDX, 1.8)
    f.line(xs + 8, yB + 60, xs + 8, yB + 80, AXIS, 1.4)
    f.text(xs + 8, yB + 100, "scale 4개 · FP32 4 B × 4 = 16 B", 14, "middle", 600)
    f.lines(40, 268, ["타일마다", "FP8 128 B + scale 4 B"], 14, gap=21, color=MUTED)
    f.text(1000, 320, "RoPE는 양자화하지 않음 (BF16 그대로)", 15, weight=600, color=MUTED)
    card(f, 980, 336, 480, 92, "#ffffff", BOX_E)
    f.text(1000, 374, "512 B + 16 B + 128 B = 656 B", 20, weight=700)
    f.text(1000, 406, "BF16 행(1,152 B)의 57%", 15, color=MUTED)
    f.text(40, 498, "커널 안에서", 17, weight=700)
    pill_row(f, 40, 548, [("FP8 512개", MEM_L), ("× scale → BF16 512개", CVT_L),
                          ("+ RoPE 64개 → BF16 576개", IDX_L), ("Tensor Core 행렬곱 · 입력 BF16 · 결과 FP32", CMP_L)])
    takeaway(f, 620, "저장은 FP8로 작게, 계산은 BF16으로 — 그래서 커널 안에서 매번 변환(역양자화)이 필요함")
    save(f)


def d10_mma():
    f = Fig("d10-mma-flops", 1500, 540)
    title(f, "행렬곱 34 cycle은 어디서 나오나", "CTA 1개(head 64개)가 KV 토큰 1개를 처리할 때")
    # QK
    card(f, 40, 115, 470, 345, BOX, BOX_E)
    f.text(62, 150, "① QKᵀ — 점수 구하기", 19, weight=700)
    f.rect(70, 182, 260, 28, MEM_L, MEM, 5, 1.3)
    f.text(200, 202, "K 행 · 576개", 14, "middle", 700)
    f.rect(70, 222, 260, 140, CMP_L, CMP, 6, 1.3)
    f.text(200, 290, "Q", 24, "middle", 700)
    f.text(200, 318, "head 64개 × 576", 14, "middle", color=MUTED)
    arrow(f, 338, 292, 388, 292, AXIS, 2)
    f.rect(396, 222, 30, 140, GRAY_L, GRAY_M, 5, 1.2)
    f.text(411, 386, "점수 64개", 14, "middle", color=MUTED)
    f.text(62, 430, "곱셈-덧셈 64 × 576 = 36,864번", 17, weight=700)
    # PV
    card(f, 530, 115, 470, 345, BOX, BOX_E)
    f.text(552, 150, "② PV — 출력에 더하기", 19, weight=700)
    f.rect(620, 182, 260, 28, MEM_L, MEM, 5, 1.3)
    f.text(750, 202, "V 행 · 앞 512개", 14, "middle", 700)
    f.rect(576, 222, 30, 140, GRAY_L, GRAY_M, 5, 1.2)
    f.text(591, 386, "가중치 64개", 14, "middle", color=MUTED)
    f.rect(620, 222, 260, 140, CMP_L, CMP, 6, 1.3)
    f.text(750, 290, "출력 O", 22, "middle", 700)
    f.text(750, 318, "head 64개 × 512 (FP32 누적)", 14, "middle", color=MUTED)
    f.text(552, 430, "곱셈-덧셈 64 × 512 = 32,768번", 17, weight=700)
    # 식
    card(f, 1020, 115, 440, 345, "#ffffff", BOX_E)
    rows = [("합계 (곱셈-덧셈)", "64 × (576 + 512) = 69,632번"),
            ("FLOP으로 세면 × 2 (곱셈 1 + 덧셈 1)", "= 139,264 FLOP"),
            ("SM 1개의 행렬곱 속도", "4,096 FLOP/cycle")]
    for i, (a, b) in enumerate(rows):
        f.text(1042, 152 + i * 74, a, 15, color=MUTED)
        f.text(1042, 182 + i * 74, b, 20, weight=700)
    f.text(1042, 380, "(989 TFLOPS ÷ 1.83 GHz ÷ 132 SM)", 14, color=MUTED)
    f.rect(1032, 396, 416, 50, HL, "none", 8)
    f.text(1042, 429, "139,264 ÷ 4,096 ≈ 34 cycle", 21, weight=700)
    takeaway(f, 510, "Tensor Core가 쉬지 않고 일하면 토큰 1개를 34 cycle에 끝냄 — 이것이 비교 기준")
    save(f)


def d11_dequant():
    f = Fig("d11-dequant-steps", 1500, 610)
    title(f, "변환 50 cycle은 어디서 나오나",
          "토큰 1개 = FP8 값 512개 · H800에는 FP8→BF16 직접 변환 명령이 없어 4단계를 거침")
    X, S = 760, 11
    f.text(60, 146, "단계", 15, color=MUTED)
    f.text(420, 146, "SM이 cycle당 처리하는 값", 15, color=MUTED)
    f.text(X, 146, "값 512개에 드는 cycle (누적)", 15, color=MUTED)
    names = ["① FP8 → half", "② half → FP32", "③ FP32 → BF16", "④ scale 곱하기"]
    cum = 0
    for i, ((_, t), nm) in enumerate(zip(C["steps"], names)):
        y = 165 + i * 70
        cyc = 512 / t
        big = i == 2
        f.text(60, y + 31, nm, 19, weight=700)
        f.text(420, y + 31, f"{t}개", 20, weight=700)
        f.text(480, y + 31, f"(값 1개에 1/{t} cycle)", 14, color=MUTED)
        f.rect(X + cum * S, y + 4, cyc * S - 2, 42, CVT if big else CVT_L, "none" if big else CVT, 4, 1.2)
        lab = f"512 ÷ {t} = {cyc:.0f}"
        if big:
            f.text(X + cum * S + 18, y + 31, lab, 16, weight=700, color="#ffffff")
        else:
            f.text(X + (cum + cyc) * S + 10, y + 31, lab, 16, weight=600)
        cum += cyc
    y = 470
    f.line(40, y - 20, 1460, y - 20, GRID, 1.5)
    f.text(60, y + 31, "합계", 19, weight=700)
    f.text(420, y + 31, f"{C['deq']:.0f} cycle", 20, weight=700)
    cum = 0
    for i, (_, t) in enumerate(C["steps"]):
        cyc = 512 / t
        f.rect(X + cum * S, y + 4, cyc * S - 2, 42, CVT if i == 2 else CVT_L, "none" if i == 2 else CVT, 4, 1.2)
        cum += cyc
    xm = X + 34 * S
    f.line(xm, 128, xm, y + 56, INK, 1.6, dash="6 5")
    f.text(xm + 8, 126, "행렬곱 34", 15, weight=700)
    f.text(X + cum * S + 10, y + 31, "50", 18, weight=700)
    takeaway(f, 585, "4단계 합 50 cycle > 행렬곱 34 cycle — 가장 큰 몫은 FP32→BF16 변환(32 cycle)")
    save(f)


def d12_dsm():
    f = Fig("d12-dsm-steps", 1500, 680)
    title(f, "cluster와 분산 shared memory(DSM)로 crossover 구현",
          "Hopper부터 같은 cluster 안의 CTA는 서로의 shared memory에 직접 쓸 수 있음")
    card(f, 40, 120, 250, 480, MEM_L, "#b9d3f3")
    f.text(165, 160, "HBM", 24, "middle", 700)
    f.text(165, 188, "KV cache (FP8)", 15, "middle", color=MUTED)
    f.text(165, 222, "64토큰 블록", 15, "middle", weight=600)
    for r in range(16):
        top = r < 8
        f.rect(70, 238 + r * 21, 190, 17, MEM_L if top else IDX_L, MEM if top else IDX, 4, 1.3)
    f.text(165, 238 + 3 * 21 + 13, "토큰 0~31 → CTA 0", 13, "middle", 700, MEM)
    f.text(165, 238 + 11 * 21 + 13, "토큰 32~63 → CTA 1", 13, "middle", 700, IDX)
    # cluster
    f.rect(330, 110, 745, 500, "none", GRAY_M, 16, 1.6, dash="7 5")
    f.text(350, 138, "cluster = CTA 2개 (SM 2개)", 17, weight=700)
    for k, y0 in enumerate([152, 400]):
        f.rect(350, y0, 705, 200, "#ffffff", BOX_E, 12, 1.4)
        f.text(370, y0 + 30, f"CTA {k} · head {'0~63' if k == 0 else '64~127'}", 17, weight=700)
        f.rect(370, y0 + 48, 190, 132, CVT_L, CVT, 10, 1.3)
        f.text(465, y0 + 92, "CUDA core", 17, "middle", 700)
        f.text(465, y0 + 120, "FP8 → BF16", 15, "middle")
        f.text(465, y0 + 144, "변환", 15, "middle")
        num(f, 548, y0 + 62, 2, CVT)
        f.rect(760, y0 + 40, 275, 148, "#ffffff", MEM, 10, 1.3)
        f.text(778, y0 + 66, "shared memory", 16, weight=700)
        own = k == 0
        f.rect(775, y0 + 80, 245, 40, MEM_L, MEM, 6, 1.2, None if own else "4 3")
        f.text(787, y0 + 106, "토큰 0~31 · " + ("직접 변환" if own else "CTA 0이 보냄"), 14, weight=600)
        f.rect(775, y0 + 132, 245, 40, IDX_L, IDX, 6, 1.2, "4 3" if own else None)
        f.text(787, y0 + 158, "토큰 32~63 · " + ("CTA 1이 보냄" if own else "직접 변환"), 14, weight=600)
        num(f, 1020, y0 + 60, 5, INK)
    # ① 읽기
    arrow(f, 262, 238 + 4 * 21, 364, 152 + 110, MEM, 2.6)
    arrow(f, 262, 238 + 12 * 21, 364, 400 + 120, IDX, 2.6)
    num(f, 312, 252, 1, MEM)
    num(f, 312, 500, 1, IDX)
    # ③ 자기 것
    arrow(f, 562, 252, 769, 252, MEM, 2.4)
    num(f, 668, 252, 3, MEM)
    arrow(f, 562, 552, 769, 552, IDX, 2.4)
    num(f, 668, 552, 3, IDX)
    # ④ 상대 것 (X자)
    arrow(f, 562, 300, 769, 500, CVT, 2.4)
    arrow(f, 562, 452, 769, 304, CVT, 2.4)
    num(f, 603, 340, 4, CVT)
    num(f, 603, 423, 4, CVT)
    f.text(695, 386, "st.async", 15, weight=700, color=INK)
    # 단계 목록
    card(f, 1095, 110, 365, 500, "#ffffff", BOX_E)
    f.text(1115, 146, "CTA마다 하는 일", 19, weight=700)
    steps = [(1, MEM, "HBM에서 절반(32토큰)만 읽음", "__ldg · 128-bit 넓은 load"),
             (2, CVT, "CUDA core로 FP8 → BF16 변환", "CTA마다 변환량이 절반"),
             (3, MEM, "자기 shared memory에 저장", ""),
             (4, CVT, "같은 값을 상대 CTA의", "shared memory에도 씀 (st.async)"),
             (5, INK, "cluster transaction barrier로", "상대 몫이 다 올 때까지 기다림"),
             (6, CMP, "64토큰 전체로 행렬곱", "Tensor Core · BF16 입력")]
    for i, (n, c, a, b) in enumerate(steps):
        y = 190 + i * 68
        num(f, 1128, y, n, c)
        f.text(1152, y + 6, a, 15, weight=600)
        if b:
            f.text(1152, y + 29, b, 14, color=MUTED)
    takeaway(f, 650, "각 CTA는 절반만 읽고 바꾸지만, 끝나면 둘 다 BF16 64토큰 전체를 가짐 → CTA마다 변환 50 → 25 cycle")
    save(f)


def d13_perf():
    f = Fig("d13-perf", 1500, 545)
    title(f, "성능 — 원문 수치 (H800 SXM5)", "설정: batch 128 · query head 128 · s_q 2 · 행렬곱 FLOP 기준 TFLOPS")
    X, S = 600, 0.8
    rows = [("이전 FP8 sparse 커널", "crossover 없음 · top-k 2,048", 250, GRAY_M, "250"),
            ("새 FP8 sparse 커널", "crossover · top-k 2,048", 410, CMP, "410   (250의 1.64배)"),
            ("새 FP8 sparse 커널", "crossover · top-k 32,768", 460, CMP_2, "460"),
            ("BF16 dense 커널 (참고)", "이전 dense 커널의 최고치", 640, MEM, "640")]
    for i, (a, b, v, c, lab) in enumerate(rows):
        y = 140 + i * 72
        f.text(X - 20, y + 20, a, 18, "end", 700)
        f.text(X - 20, y + 42, b, 14, "end", color=MUTED)
        f.rect(X, y, v * S, 44, c, "none", 4)
        f.text(X + v * S + 12, y + 29, lab, 18, weight=700)
    ya = 430
    f.line(X, ya, X + 1000 * S, ya, AXIS, 1.5)
    for t in range(0, 1001, 200):
        f.line(X + t * S, ya, X + t * S, ya + 6, AXIS, 1.5)
        f.text(X + t * S, ya + 26, str(t), 14, "middle", color=MUTED)
    f.text(X + 1000 * S, ya + 50, "TFLOPS", 14, "end", color=MUTED)
    xp = X + 989 * S
    f.line(xp, 126, xp, ya, INK, 1.6, dash="6 5")
    f.text(xp - 8, 122, "H800 행렬곱 최대 989", 15, "end", 700)
    takeaway(f, 522, "crossover로 250 → 410 TFLOPS. top-k를 키우면 460까지 오르지만 dense 640보다는 낮음")
    save(f)


def d14_overhead():
    f = Fig("d14-overhead", 1500, 500)
    title(f, "top-k가 작으면 시작 · 마무리의 비중이 커짐",
          "단순 모델로 거꾸로 계산 (추정): 커널 시간 = 고정 비용 + 토큰당 비용 × top-k → 410 · 460 두 수치에 맞춤")
    X, W = 330, 1000
    for i, (a, b, share, k) in enumerate([("top-k 2,048", "410 TFLOPS", C["share_2k"], 2048),
                                          ("top-k 32,768", "460 TFLOPS", C["share_32k"], 32768)]):
        y = 170 + i * 115
        f.text(X - 22, y + 28, a, 20, "end", 700)
        f.text(X - 22, y + 52, b, 15, "end", color=MUTED)
        wf = W * share
        f.rect(X, y, wf, 62, GRAY_M, "none", 4)
        f.rect(X + wf + 2, y, W - wf - 2, 62, CMP, "none", 4)
        f.text(X + wf + (W - wf) / 2, y + 38, f"본 계산 (토큰 {k:,}개) · {1 - share:.0%}", 17, "middle", 700, "#ffffff")
        f.text(X, y - 12, f"시작 · 마무리 (고정 비용) · 약 {share:.0%}", 15, weight=600)
    f.text(X, 425, f"고정 비용 ≈ 토큰 약 {round(C['fixed_tokens'], -1):.0f}개를 처리하는 시간 · "
                   f"고정 비용을 뺀 본 계산 속도 ≈ {C['main_rate']:.0f} TFLOPS (추정)", 15, color=MUTED)
    takeaway(f, 475, "top-k 2,048은 본 계산이 짧아 고정 비용이 약 12% — top-k를 키우면 고정 비용이 묻혀 460까지 오름")
    save(f)


def d15_dense_sparse():
    f = Fig("d15-dense-vs-sparse", 1500, 560)
    title(f, "attention 커널 시간 — dense는 문맥 길이에 비례, sparse는 고정",
          "원문: top-k 2,048 sparse 커널 시간 ≈ 문맥 약 3,000토큰 dense 커널 시간 (H800)")
    x0, x1, yb, yt, LX, LY = 150, 960, 440, 150, 16384, 6

    def px(v):
        return x0 + v / LX * (x1 - x0)

    def py(v):
        return yb - v / LY * (yb - yt)
    f.text(x0, 128, "커널 시간 (dense 3,000토큰 = 1)", 15, color=MUTED)
    for v in range(1, LY + 1):
        f.line(x0, py(v), x1, py(v), GRID, 1)
        f.text(x0 - 12, py(v) + 5, str(v), 14, "end", color=MUTED)
    f.line(x0, yb, x1, yb, AXIS, 1.5)
    f.text(x0 - 12, yb + 5, "0", 14, "end", color=MUTED)
    for t, lab in [(0, "0"), (4096, "4K"), (8192, "8K"), (12288, "12K"), (16384, "16K")]:
        f.line(px(t), yb, px(t), yb + 6, AXIS, 1.5)
        f.text(px(t), yb + 26, lab, 14, "middle", color=MUTED)
    f.text(x1, yb + 50, "문맥 길이 (토큰)", 14, "end", color=MUTED)
    dv = LX / 3000
    f.line(px(0), py(0), px(LX), py(dv), MEM, 3)
    f.line(px(2048), py(1), px(LX), py(1), CMP, 3)
    f.raw(f'<circle cx="{px(3000):.1f}" cy="{py(1):.1f}" r="7" fill="#ffffff" stroke="{INK}" stroke-width="2"/>')
    f.text(px(3000) + 14, py(1) + 30, "약 3,000토큰에서 같아짐", 15, weight=700)
    f.text(px(2048) - 6, py(1) - 14, "top-k 2,048부터", 13, color=MUTED)
    for y, c, s in [(py(dv), MEM, "dense"), (py(1), CMP, "sparse (top-k 2,048)")]:
        f.line(x1 + 10, y, x1 + 30, y, c, 3)
        f.text(x1 + 38, y + 6, s, 16, weight=700)
    card(f, 1180, 150, 280, 290, "#ffffff", BOX_E)
    f.text(1200, 188, "128K 문맥이면", 18, weight=700)
    f.lines(1200, 226, [f"dense: 131,072 ÷ 3,000 ≈ {C['dense_128k']:.0f}", "sparse: 1"], 15, gap=32)
    f.rect(1192, 306, 256, 44, HL, "none", 8)
    f.text(1200, 335, f"→ dense가 약 {C['dense_128k']:.0f}배 김", 17, weight=700)
    f.lines(1200, 384, ["indexer(토큰 고르기) 시간은", "이 비교에 빠져 있음"], 14, gap=22, color=MUTED)
    takeaway(f, 530, "문맥이 약 3,000토큰보다 길면 sparse 커널이 빠르고, 길수록 차이가 커짐")
    save(f)


ALL = [d01_big, d02_decode, d03_mqa, d04_formats, d05_quant, d06_gpu, d07a, d07b, d07c,
       d08_size, d09_row, d10_mma, d11_dequant, d12_dsm, d13_perf, d14_overhead, d15_dense_sparse]

if __name__ == "__main__":
    want = sys.argv[1:]
    if want == ["print"]:
        for k, v in C.items():
            print(f"{k:14s} {v if isinstance(v, list) else f'{v:.4g}'}")
        sys.exit()
    for fn in ALL:
        if not want or any(w in fn.__name__ or w in fn.__name__.replace("_", "-") for w in want):
            fn()
