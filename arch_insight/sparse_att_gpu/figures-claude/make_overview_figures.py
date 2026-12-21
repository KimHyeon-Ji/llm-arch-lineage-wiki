"""sparse-attention-overview-claude.md 그림 (이름이 o로 시작).

  python make_overview_figures.py        → 이 폴더에 o*.svg · o*.png (PNG는 headless Chrome 2배)
  python make_overview_figures.py o03    → 이름에 o03이 들어간 그림만

양식은 make_figures.py와 같음 (SVG 직접 작성, Noto Sans KR, 둥근 카드).
수치 출처:
  o02 흩어 읽기 효율: FlashMLA dense 문서 (H800 3,000 GB/s = 90%) · Walker 2024 (A100 무작위 읽기 512 · 256 · 128 B)
      · SGLang PR #51976 (B200 QSA 쿼리 64 · 256개 32 · 91 µs) · AMD aiter PR #6670 · SGLang PR #45196 (MI355X QSA)
      → 고정 시간 + 바이트 ÷ 대역폭 직선의 기울기 (B200 85% · MI355X 78 ~ 97%)
      · Jain 외 2024 (A100 embedding 조회 기본 구현 16.5%) · 4 B 원소는 섹터 32 B 중 4 B = 12.5% (계산)
  o03 병목: KV 1행의 계산 FLOP ÷ 행 크기 B, GPU 기준선 = BF16 행렬곱 스펙 ÷ HBM 대역폭
      (H100 · H800 989 TFLOPS · 3.35 TB/s, H200 989 · 4.8, B200 2,250 · 8.0)
      · 실제 커널: DSA 410 TFLOPS (H800 · FlashMLA) · CSA 1,024 TFLOPS (B200 · FlashMLA)
      · MSA는 행렬곱이 FP8 (쿼리 FP8 · KV NVFP4 → FP8, MSA nv_dev 커널 README)이라 FP8 스펙 (H100 · H200 1,979 · B200 4,500 TFLOPS)
  o04 선택 단계 비중: LongCat 논문 Table 1 (decode · 배치 4 · 선택 단계 0.034 ~ 0.930 ms · attention 약 0.10 ms)
  o05 소배치: AMD aiter PR #6670 (MI355X · QSA · 쿼리 1 · 4 · 16 · 64 · 128개 → 19.0 · 19.4 · 26.9 · 56.3 · 86.6 µs)
      · 쿼리 1개 = 선택한 KV 2,051개 × 2,048 B · 읽기 시간 = 바이트 ÷ (8 TB/s × 90%) — 90%는 H800 dense 커널 값을 빌려 쓴 가정
"""
import sys

from make_figures import (Fig, card, pill, arrow, title, text_w, save, INK, MUTED, AXIS, GRID, BOX, BOX_E,
                          MEM, MEM_L, CMP, CMP_L, IDX, IDX_L, CVT, CVT_L, GRAY_L, GRAY_M)

WHITE = "#ffffff"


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


def cells(f, x, y, w, h, n, fill, empty=None, on=None, gap=3):
    """칸 n개를 가로로 그림. on = 채울 칸 번호 (None이면 전부)."""
    cw = (w - gap * (n - 1)) / n
    for i in range(n):
        filled = on is None or i in on
        f.rect(x + i * (cw + gap), y, cw, h, fill if filled else (empty or WHITE), "none" if filled else GRAY_M,
               2, 1)


# ---------------------------------------------------------------- 1. 구조
def o01_flow():
    f = Fig("o01-flow", 1500, 630)
    title(f, "decode attention 1스텝 — dense는 KV를 전부 읽고, sparse는 고른 k개만 읽음",
          "요청 1개 · 층 1개 · 쿼리 토큰 1개 · T = 지난 토큰 수 (문맥 길이) · k = 고르는 수 (예: 2,048)")
    X0, BW, G = 74, 236, 46

    def bx(i):
        return X0 + i * (BW + G)

    def box(i, y, h, fill, edge, head, sub, span=1):
        w = BW * span + G * (span - 1)
        f.rect(bx(i), y, w, h, fill, edge, 12, 1.6)
        f.text(bx(i) + 18, y + 34, head, 19, weight=700)
        f.text(bx(i) + 18, y + 60, sub, 15, color=MUTED)
        return w

    def store(y, sub, note=None):
        """새 토큰 저장 (점선) — 스텝마다 새 토큰 1개분이라 문맥과 관계없음."""
        f.rect(bx(0), y, BW, 116, WHITE, AXIS, 12, 1.6, "6 4")
        f.text(bx(0) + 18, y + 34, "새 토큰 저장", 19, weight=700)
        f.text(bx(0) + 18, y + 60, sub, 15, color=MUTED)
        if note:
            f.text(bx(0) + 18, y + 88, note, 14, weight=700, color=IDX)

    # dense
    card(f, 40, 108, 1420, 206, BOX, BOX_E)
    f.text(64, 142, "dense (GQA · MLA)", 19, weight=700)
    y = 160
    store(y, "KV 1행 추가")
    arrow(f, bx(0) + BW + 6, y + 58, bx(1) - 6, y + 58, AXIS, 2.4)
    w = box(1, y, 116, MEM_L, "#b9d3f3", "KV cache 전부 읽기", "T행 · 연속 읽기", span=3)
    cells(f, bx(1) + 18, y + 78, w - 36, 22, 36, MEM)
    arrow(f, bx(1) + w + 6, y + 58, bx(4) - 6, y + 58, AXIS, 2.4)
    box(4, y, 116, CMP_L, "#f6c3ad", "attention", "q · K → softmax → V")
    pill(f, bx(1) + w / 2, y + 144, "시간이 문맥 T에 비례", "#ffffff", INK, 15, "middle")

    # sparse
    card(f, 40, 334, 1420, 276, BOX, BOX_E)
    f.text(64, 368, "sparse", 19, weight=700)
    y = 386
    store(y, "KV · 색인 키 1행 추가", "CSA · QSA는 4토큰마다 압축")
    box(1, y, 116, IDX_L, "#a6e3cb", "색인 점수", "색인 키 전부 읽고 곱함")
    cells(f, bx(1) + 18, y + 84, BW - 36, 12, 16, IDX)
    box(2, y, 116, CVT_L, "#f3d58a", "top-k", "점수 상위 k개 고름")
    box(3, y, 116, MEM_L, "#b9d3f3", "고른 KV만 읽기", "k행 · 흩어 읽기")
    cells(f, bx(3) + 18, y + 78, BW - 36, 22, 12, MEM, on={1, 4, 5, 9})
    box(4, y, 116, CMP_L, "#f6c3ad", "attention", "dense와 같은 식 · 폭 k")
    for i in range(4):
        arrow(f, bx(i) + BW + 6, y + 58, bx(i + 1) - 6, y + 58, AXIS, 2.4)
    # 묶음 표시
    yb = y + 136
    for i0, i1, col, lab in ((0, 0, AXIS, "저장 — 문맥과 관계없음"), (1, 2, IDX, "선택 단계 — 시간이 문맥 T에 비례"),
                             (3, 4, MEM, "attention — 시간이 k로 고정")):
        xa, xb = bx(i0) + 4, bx(i1) + BW - 4
        f.line(xa, yb, xb, yb, col, 3)
        f.line(xa, yb - 10, xa, yb, col, 3)
        f.line(xb, yb - 10, xb, yb, col, 3)
        f.text((xa + xb) / 2, yb + 30, lab, 16.5, "middle", 700, col)
    f.text(64, 592, "색인 키 = 고르는 데만 쓰는 작은 키 · 토큰 1개의 KV보다 훨씬 작음 (DSA 132 B vs 656 B)"
                    " · CSA · QSA는 4토큰마다 1행이라 T/4행", 14, color=MUTED)
    save(f)


# ---------------------------------------------------------------- 2. 흩어 읽기 효율 — 단위 크기별
def o02_scatter():
    f = Fig("o02-scatter-read", 1500, 660)
    title(f, "흩어 읽는 단위가 클수록 HBM 효율이 연속 읽기에 가까워짐",
          "막대 = HBM 스펙 대비 실제 읽기 속도 · 무작위 읽기 = A100 측정 프로그램 (Walker 2024) · 연속 = H800 dense 커널")
    legend(f, 40, 132, [(CMP, "무작위 위치에서 같은 크기씩 읽음 (A100)"),
                        (CMP_L, CMP, None, "QSA decode 커널 (B200 · 고정 시간을 뺀 읽기 속도)"),
                        (MEM, "연속 읽기 (H800 · dense attention 커널)")], 15, 30)
    PX0, PX1, PY0, PY1 = 110, 1450, 190, 500
    YM = 100

    def Y(v):
        return PY1 - v / YM * (PY1 - PY0)

    for t in (0, 25, 50, 75, 100):
        f.line(PX0, Y(t), PX1, Y(t), GRID if t else AXIS, 1.2)
        f.text(PX0 - 12, Y(t) + 5, f"{t}%", 14, "end", color=MUTED)
    groups = [
        ("128 B씩", "", [(65, CMP, None)]),
        ("256 B씩", "CSA FP4 (288 B)", [(74, CMP, None)]),
        ("512 B씩", "QSA · CSA FP8 · DSA (512 ~ 656 B)", [(84, CMP, None), (85, CMP_L, CMP)]),
        ("연속 읽기", "MSA 블록 9 ~ 16 KiB (추정)", [(90, MEM, None)]),
    ]
    gw = (PX1 - PX0) / len(groups)
    bw = 110
    for i, (lab, kinds, bars) in enumerate(groups):
        cx = PX0 + (i + 0.5) * gw
        x = cx - (len(bars) * bw + (len(bars) - 1) * 14) / 2
        for v, col, edge in bars:
            f.rect(x, Y(v), bw, Y(0) - Y(v), col, edge or "none", 4, 2)
            f.text(x + bw / 2, Y(v) - 12, f"{v}%", 20, "middle", 700, CMP if edge else INK)
            x += bw + 14
        f.text(cx, PY1 + 36, lab, 19, "middle", 700)
        if kinds:
            pill(f, cx, PY1 + 82, kinds, GRAY_L, INK, 14.5, "middle", 600)
    f.text(PX0, PY1 + 140, "회색 칸 = 흩어 읽는 단위가 그 크기 근처인 sparse attention 종류"
                           " · 막대마다 GPU가 달라(A100 · B200 · H800) 스펙 대비 비율로만 비교함", 14, color=MUTED)
    save(f)


# ---------------------------------------------------------------- 3. 병목 — GPU별 계산 ÷ 읽기
GPUS = [("H100 · H800", 989e12, 3.35e12, MEM), ("H200", 989e12, 4.8e12, IDX), ("B200", 2250e12, 8.0e12, CVT)]
FP8 = {"H100 · H800": 1979e12, "H200": 1979e12, "B200": 4500e12}   # FP8 행렬곱 스펙 (dense)
# (이름, 모델, KV 1행 설명, FLOP, 바이트, 묶음, 참고, 행렬곱 형식)
# MSA 커널은 쿼리 FP8 · KV NVFP4 → FP8로 바꿔 FP8로 곱함 (MSA nv_dev 커널 README) → FP8 스펙으로 나눔
KINDS = [
    ("DSA", "DeepSeek-V3.2", "KV 1개를 q head 128개가 씀", 128 * 2 * (576 + 512), 656, "mla", False, "bf16"),
    ("CSA", "DeepSeek-V4.1", "KV 1개를 q head 64개가 씀", 64 * 2 * (512 + 512), 336, "mla", False, "bf16"),
    ("MSA", "MiniMax-M3", "KV 1개를 q head 16개가 씀", 16 * 2 * 256, 256, "gqa", False, "fp8"),
    ("QSA", "Qwen3.8", "KV 1개를 q head 12개가 씀", 12 * 2 * 512, 1024, "gqa", False, "bf16"),
    ("dense GQA", "일반 모델 (BF16)", "KV 1개를 q head 8개가 씀", 8 * 2 * 128, 256, "ref", True, "bf16"),
]
# 실제 커널 (공개 성능으로 환산한 계산 시간 ÷ HBM 스펙 읽기 시간)
REAL = {"DSA": ("H100 · H800", 410e12, 3.35e12), "CSA": ("B200", 1024e12, 8.0e12)}


def ratio(flop, b, peak, bw):
    return (flop / peak) / (b / bw) * 100


def o03_balance():
    f = Fig("o03-balance-gpu", 1500, 760)
    title(f, "계산 시간 ÷ 읽기 시간 — MLA 방식은 100% 위, GQA 방식은 한참 아래 (GPU를 바꿔도 그대로)",
          "= KV 1 B당 계산 ÷ GPU가 1 B 읽는 동안 할 수 있는 계산 (BF16 스펙 ÷ HBM 대역폭 = 200 ~ 300 FLOP · MSA는 FP8 스펙) · 쿼리 토큰 1개 · 100% 위 = compute-bound")
    items = [(c, lab) for lab, _, _, c in GPUS]
    x = legend(f, 40, 132, items, 15, 30)
    f.raw(f'<circle cx="{x + 9:.1f}" cy="126" r="8" fill="#ffffff" stroke="{INK}" stroke-width="2.4"/>')
    f.text(x + 26, 132, "실제 커널 (공개 성능 · FP8 · FP4 → BF16 변환 포함)", 15)

    PX0, PX1, PY0, PY1 = 150, 1450, 190, 610
    YM = 400

    def Y(v):
        return PY1 - min(v, YM) / YM * (PY1 - PY0)

    # 묶음 배경
    n = len(KINDS)
    cw = (PX1 - PX0) / n
    for grp, lab, col in (("mla", "KV 1개를 q head 전부가 같이 씀 (MLA 방식)", CMP_L),
                          ("gqa", "KV head마다 q head 일부만 씀 (GQA 방식)", MEM_L),
                          ("ref", "참고", GRAY_L)):
        idx = [i for i, k in enumerate(KINDS) if k[5] == grp]
        xa, xb = PX0 + idx[0] * cw + 8, PX0 + (idx[-1] + 1) * cw - 8
        f.rect(xa, PY0 - 34, xb - xa, PY1 - PY0 + 34, col, rx=12)
        f.text((xa + xb) / 2, PY0 - 10, lab, 15.5, "middle", 700)
    for t in (0, 100, 200, 300, 400):
        f.line(PX0, Y(t), PX1, Y(t), GRID if t else AXIS, 1.2)
        f.text(PX0 - 12, Y(t) + 5, f"{t}%", 14, "end", color=MUTED)
    f.line(PX0, Y(100), PX1, Y(100), INK, 2.2, "8 5")
    f.text(PX0 - 12, Y(100) - 22, "compute-bound ↑", 13, "end", 700, CMP)
    f.text(PX0 - 12, Y(100) + 30, "memory-bound ↓", 13, "end", 700, MEM)

    for i, (name, model, row, flop, b, grp, ref, mm) in enumerate(KINDS):
        cx = PX0 + (i + 0.5) * cw
        vals = [ratio(flop, b, FP8[g] if mm == "fp8" else pk, bw) for g, pk, bw, _ in GPUS]
        for j, ((_, pk, bw, col), v) in enumerate(zip(GPUS, vals)):
            px = cx + (j - 1) * 34
            f.raw(f'<circle cx="{px:.1f}" cy="{Y(v):.1f}" r="9" fill="{col}" stroke="#ffffff" stroke-width="2"/>')
        lo, hi = min(vals), max(vals)
        rng = f"{lo:.0f} ~ {hi:.0f}%"
        if hi >= 100:
            f.text(cx + 62, Y((lo + hi) / 2) + 6, rng, 16, weight=700, color=MUTED if ref else INK)
        else:                                               # 0% 축에 붙은 점: 글자를 점 위로 올리고 읽기 ÷ 계산도 적음
            f.text(cx, Y(hi) - 52, rng, 16, "middle", 700, MUTED if ref else INK)
            f.text(cx, Y(hi) - 30, f"읽기가 계산의 {100 / hi:.0f} ~ {100 / lo:.0f}배", 13.5, "middle", 600, MUTED)
        if name in REAL:
            g, pk, bw = REAL[name]
            v = ratio(flop, b, pk, bw)
            j = [k for k, gg in enumerate(GPUS) if gg[0] == g][0]
            px = cx + (j - 1) * 34
            f.raw(f'<circle cx="{px:.1f}" cy="{Y(v):.1f}" r="10" fill="#ffffff" stroke="{GPUS[j][3]}" stroke-width="3"/>')
            f.line(px, Y(v) + 12, px, Y(vals[j]) - 12, GPUS[j][3], 1.6, "4 4")
            f.text(px + 18, Y(v) + 6, f"{v:.0f}% ({g.split(' ')[-1]})", 14.5, weight=700, color=GPUS[j][3])
        # 축 아래 이름
        f.text(cx, PY1 + 36, name, 20, "middle", 700)
        f.text(cx, PY1 + 62, model, 14.5, "middle", color=MUTED)
        f.text(cx, PY1 + 88, row, 15, "middle", 600)
        f.text(cx, PY1 + 114, f"KV 1 B당 {flop / b:.0f} FLOP" + (" · 행렬곱 FP8" if mm == "fp8" else ""), 15, "middle", 700,
               CMP if grp == "mla" else MEM if grp == "gqa" else MUTED)
    save(f)


# ---------------------------------------------------------------- 5. 소배치 — 고정 시간
SB_Q = [1, 4, 16, 64, 128]
SB_T = [19.0, 19.4, 26.9, 56.3, 86.6]
SB_MB = 2051 * 2048 / 1e6           # 쿼리 1개가 읽는 KV (MB)


def o05_small_batch():
    f = Fig("o05-small-batch", 1500, 640)
    title(f, "쿼리 수에 따른 커널 시간 — 쿼리가 적으면 대부분이 고정 시간임",
          "MI355X · QSA decode attention 커널 공개 실측 · 쿼리 1개가 읽는 KV 4.2 MB")
    legend(f, 40, 132, [(MEM, "읽기 시간 (읽은 바이트 ÷ 7.2 TB/s = 8 TB/s × 90% 가정)"), (GRAY_M, "나머지 = 고정 시간 (커널 실행 · 합치기 · 대기)")],
           15, 34)
    PX0, PX1, PY0, PY1 = 120, 1450, 190, 520
    YM = 100

    def Y(v):
        return PY1 - v / YM * (PY1 - PY0)

    for t in (0, 25, 50, 75, 100):
        f.line(PX0, Y(t), PX1, Y(t), GRID if t else AXIS, 1.2)
        f.text(PX0 - 12, Y(t) + 5, f"{t}", 14, "end", color=MUTED)
    f.text(PX0 - 12, PY0 - 22, "µs", 14, "end", 600, MUTED)
    n = len(SB_Q)
    gw = (PX1 - PX0) / n
    bw = 120
    for i, (q, t) in enumerate(zip(SB_Q, SB_T)):
        x = PX0 + (i + 0.5) * gw - bw / 2
        rd = q * SB_MB / 7.2            # MB ÷ (TB/s) = µs
        rest = t - rd
        f.rect(x, Y(rd), bw, Y(0) - Y(rd), MEM, rx=3)
        f.rect(x, Y(t), bw, Y(rd) - Y(t) - 2, GRAY_M, rx=3)
        f.text(x + bw / 2, Y(t) - 12, f"{t:.1f} µs", 18, "middle", 700)
        f.text(x + bw / 2, (Y(t) + Y(rd)) / 2 + 6, f"{rest:.0f}", 16, "middle", 700, INK)
        if Y(0) - Y(rd) > 26:
            f.text(x + bw / 2, (Y(rd) + Y(0)) / 2 + 6, f"{rd:.1f}", 15, "middle", 700, WHITE)
        else:
            f.text(x + bw + 8, Y(rd / 2) + 5, f"{rd:.1f}", 14, weight=700, color=MEM)
        eff = q * SB_MB / (t * 8) * 100
        f.text(x + bw / 2, PY1 + 34, f"쿼리 {q}개", 18, "middle", 700)
        f.text(x + bw / 2, PY1 + 60, f"효율로 환산하면 {eff:.0f}%", 14.5, "middle", color=MUTED)
    f.text(PX0, 624, "효율로 환산 = 읽은 바이트 ÷ (커널 시간 × 8 TB/s) · 쿼리 수 ≈ 배치 크기 (decode에서 요청마다 쿼리 1개)",
           13.5, color=MUTED)
    save(f)


# ---------------------------------------------------------------- 4. 선택 단계 — 비중 (LongCat 실측)
def o04_share():
    ctx = ["4K", "32K", "64K", "128K", "256K", "1M"]
    sel = [0.034, 0.053, 0.078, 0.154, 0.302, 0.930]
    share = [26, 35, 45, 61, 75, 90]
    f = Fig("o04-select-share", 1500, 590)
    title(f, "decode 층 1개의 실측 latency — 문맥 128K부터 선택 단계가 attention보다 김",
          "LongCat Sparse Attention 논문 Table 1 실측 · decode · 배치 4 · BF16 · 층 1개 · 가속기 종류는 논문에 없음"
          " · 이 문서의 4종류 밖의 모델이라 경향만 봄")
    legend(f, 40, 132, [(IDX, "선택 단계 (색인 점수 + top-k · 둘을 나눈 값은 없음)"),
                        (MEM, "sparse attention (문맥과 관계없이 약 0.10 ms)")], 15, 36)
    PX0, PX1, Y100, Y0 = 100, 1460, 185, 490
    pp = (Y0 - Y100) / 100
    for g in (0, 50, 100):
        f.line(PX0, Y0 - g * pp, PX1, Y0 - g * pp, GRID, 1.5)
        f.text(PX0 - 12, Y0 - g * pp + 5, f"{g}%", 14, "end", color=MUTED)
    gw, bw = (PX1 - PX0) / len(ctx), 110
    for i, (c, ms, sh) in enumerate(zip(ctx, sel, share)):
        x = PX0 + i * gw + (gw - bw) / 2
        f.rect(x, Y0 - sh * pp, bw, sh * pp, IDX, rx=4)
        f.rect(x, Y100, bw, (100 - sh) * pp - 2, MEM, rx=4)
        f.text(x + bw / 2, Y0 - sh * pp / 2 + 7, f"{sh}%", 20, "middle", 700, WHITE)
        if 100 - sh >= 8:
            f.text(x + bw / 2, Y100 + (100 - sh) * pp / 2 + 6, f"{100 - sh}%", 16, "middle", 700, WHITE)
        f.text(x + bw / 2, Y0 + 28, f"문맥 {c}", 17, "middle", 700)
        f.text(x + bw / 2, Y0 + 54, f"선택 단계 {ms:.3f} ms", 14, "middle", color=MUTED)
    f.text(PX0, 576, "막대 = 선택 단계 ÷ (선택 단계 + sparse attention)", 13.5, color=MUTED)
    save(f)


ALL = [o01_flow, o02_scatter, o03_balance, o04_share, o05_small_batch]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(w in fn.__name__ for w in want):
            fn()
