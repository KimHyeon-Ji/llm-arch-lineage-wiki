"""select-claude.md 그림 (이름이 k로 시작).

  python make_select_figures.py       → 이 폴더에 k*.svg · k*.png
  python make_select_figures.py k03   → 이름에 k03이 들어간 그림만

수치: LongCat Sparse Attention 논문 Table 1 (decode · 배치 4 · BF16 · 층 1개),
GVR 논문 Table 6 (B200 · top-k 2,048 · 쿼리 1개 · L2 비움), TensorRT-LLM blog29 (스텝 사이 겹침),
GLM-5.2 config · LongCat · IndexCache · DeepSeek-V4.1 논문 (층 사이 재사용).
"""
import sys

from common import *  # noqa: F401,F403


def k01_pipeline():
    f = Fig("k01-pipeline", 1500, 380)
    title(f, "선택 단계의 흐름 — 색인 점수는 행렬곱, top-k는 같은 배열을 여러 번 훑는 일",
          "decode 1스텝 · 층 1개 · 요청 1개 · N = 후보 수 (DSA: 지난 토큰 수 · CSA · QSA: T/4 · MSA: 토큰 수, 점수는 블록마다)")
    y, h = 120, 96
    boxes = [(40, 200, "색인 키", "HBM · N줄", MEM_L, MEM),
             (300, 230, "① 색인 점수", "행렬곱 (색인 q × 키)", IDX_L, IDX),
             (590, 200, "점수 배열", "N개 · HBM 또는 L2", GRAY_L, GRAY_M),
             (850, 230, "② top-k", "상위 k개 선택", IDX_L, IDX),
             (1140, 140, "인덱스", "k개", GRAY_L, GRAY_M),
             (1340, 120, "attention", "", CMP_L, CMP)]
    for k, (x, w, t1, t2, fill, edge) in enumerate(boxes):
        f.rect(x, y, w, h, fill, edge, 12, 1.8)
        f.text(x + w / 2, y + (44 if t2 else 56), t1, 19, "middle", 700)
        if t2:
            f.text(x + w / 2, y + 72, t2, 14, "middle", color=MUTED)
        if k:
            px = boxes[k - 1][0] + boxes[k - 1][1]
            arrow(f, px + 6, y + h / 2, x - 6, y + h / 2, INK, 2)
    notes = [(140, ["연속 읽기", "N에 비례"]),
             (415, ["decode: memory-bound", "prefill: compute-bound"]),
             (690, ["커널을 합치면", "HBM에 쓰지 않음"]),
             (965, ["배열을 약 6번 훑음", "HBM 대역폭의 약 8%만 씀"]),
             (1210, ["k = 16 ~ 2,048", ""])]
    for cx, lines in notes:
        f.lines(cx, y + h + 34, lines, 14.5, gap=22, anchor="middle", color=AXIS)
    # 재사용 괄호
    yb = 305
    f.raw(f'<path d="M300,{yb} v14 h780 v-14" stroke="{IDX}" stroke-width="2" fill="none"/>')
    f.text(690, yb + 40, "재사용하면 ① · ② 를 건너뜀 — 층 사이: 앞 층 인덱스를 그대로 · 스텝 사이: 이전 인덱스를 출발점으로", 15.5,
           "middle", 700, IDX)
    save(f)


def k02_share():
    ctx = ["4K", "32K", "64K", "128K", "256K", "1M"]
    idx_ms = [0.034, 0.053, 0.078, 0.154, 0.302, 0.930]
    share = [26, 35, 45, 61, 75, 90]
    f = Fig("k02-share", 1500, 560)
    title(f, "decode에서 선택 단계가 차지하는 몫 — 문맥 128K부터 attention보다 큼",
          "LongCat Sparse Attention · 층 1개 · decode · 배치 4 · BF16 · 선택 단계 = 색인 점수 + top-k · 가속기 종류는 밝히지 않음")
    legend(f, 40, 127, [(IDX, "선택 단계 (색인 점수 + top-k)"), (MEM, "sparse attention (약 0.10 ms)")])
    PX0, PX1, Y100, Y0 = 100, 1460, 175, 480
    pp = (Y0 - Y100) / 100
    for g in (0, 50, 100):
        f.line(PX0, Y0 - g * pp, PX1, Y0 - g * pp, GRID, 1.5)
        f.text(PX0 - 12, Y0 - g * pp + 5, f"{g}%", 14, "end", color=MUTED)
    gw, bw = (PX1 - PX0) / len(ctx), 110
    for i, (c, ms, s) in enumerate(zip(ctx, idx_ms, share)):
        x = PX0 + i * gw + (gw - bw) / 2
        f.rect(x, Y0 - s * pp, bw, s * pp, IDX, rx=4)
        f.rect(x, Y100, bw, (100 - s) * pp - 2, MEM, rx=4)
        f.text(x + bw / 2, Y0 - s * pp / 2 + 7, f"{s}%", 20, "middle", 700, WHITE)
        if 100 - s >= 12:
            f.text(x + bw / 2, Y100 + (100 - s) * pp / 2 + 6, f"{100 - s}%", 16, "middle", 700, WHITE)
        f.text(x + bw / 2, Y0 + 26, f"문맥 {c}", 16.5, "middle", 700)
        f.text(x + bw / 2, Y0 + 50, f"선택 {ms:.3f} ms", 13.5, "middle", color=MUTED)
    save(f)


def k03_topk():
    n = [8192, 16384, 32768, 65536, 70690, 131072]
    radix = [11.2, 22.0, 32.9, 47.9, 51.2, 76.1]
    gvr = [16.5, 21.9, 26.1, 31.9, 36.9, 43.4]
    f = Fig("k03-topk", 1500, 620)
    title(f, "top-k 시간 — 후보 수에 비례하고, 같은 후보를 HBM에서 읽는 시간보다 30배 김",
          "B200 · 쿼리 1개 · 2,048개 선택 · 점수 FP32 · L2 비움 · GVR 논문 실측 · 직선 = 실측에 맞춘 식")
    legend(f, 40, 127, [(CMP, "radix (TensorRT-LLM 기본)"), (IDX, "GVR (이전 스텝 결과를 출발점으로)"),
                        (MEM, "같은 후보의 색인 키를 HBM에서 한 번 읽는 시간")])
    X0, X1, Y0, Y1 = 140, 1300, 540, 170
    xmax, ymax = 140000, 80
    tx = lambda v: X0 + v / xmax * (X1 - X0)
    ty = lambda v: Y0 - v / ymax * (Y0 - Y1)
    for g in (0, 20, 40, 60, 80):
        f.line(X0, ty(g), X1, ty(g), GRID, 1.2)
        f.text(X0 - 12, ty(g) + 5, f"{g} µs", 14, "end", color=MUTED)
    for g in (0, 32768, 65536, 98304, 131072):
        f.line(tx(g), Y0, tx(g), Y0 + 6, AXIS, 1.5)
        f.text(tx(g), Y0 + 26, "0" if not g else f"{g // 1024}K", 14, "middle", color=MUTED)
    f.text(X1, Y0 + 52, "후보 수 N", 14, "end", 600, MUTED)
    f.line(X0, Y0, X1, Y0, AXIS, 1.5)
    for a, b, col, lab in ((14.3, 0.472e-3, CMP, "≈ 14 µs + 0.47 ns × N"), (18.8, 0.188e-3, IDX, "≈ 19 µs + 0.19 ns × N")):
        f.line(tx(0), ty(a), tx(xmax), ty(a + b * xmax), col, 2, "7 5")
        f.text(tx(xmax) + 10, ty(a + b * xmax) + 5, lab, 14.5, weight=700, color=col)
    for xs, ys, col in ((n, radix, CMP), (n, gvr, IDX)):
        for x, yv in zip(xs, ys):
            f.raw(f'<circle cx="{tx(x):.1f}" cy="{ty(yv):.1f}" r="6.5" fill="{col}" stroke="#fff" stroke-width="1.5"/>')
    f.text(tx(131072), ty(76.1) - 14, "76 µs", 15, "middle", 700, CMP)
    f.text(tx(131072), ty(43.4) - 14, "43 µs", 15, "middle", 700, IDX)
    rd = lambda v: v * 132 / 6.912e12 * 1e6
    f.line(tx(0), ty(0), tx(xmax), ty(rd(xmax)), MEM, 3)
    f.text(tx(131072), ty(rd(131072)) - 12, f"{rd(131072):.1f} µs", 15, "middle", 700, MEM)
    f.text(tx(xmax) + 10, ty(rd(xmax)) + 5, "N × 132 B ÷ 6.9 TB/s", 14.5, weight=700, color=MEM)
    save(f)


def k04_layer():
    rows = [("DeepSeek-V3.2 (DSA)", "모든 층이 새로 선택함", [(100, IDX)], "100%", False),
            ("MSA2 (MiniMax-M4)", "이웃 층이 60% 넘게 겹치지만, 재사용하면 정확도가 떨어져 안 씀", [(100, IDX)], "100%", False),
            ("LongCat Sparse Attention", "2층마다 1번 · 4층마다면 loss가 나빠짐", [(50, IDX)], "50%", True),
            ("GLM-5.2 (IndexShare)", "78층 중 21층 · 나머지는 앞 층 결과를 씀", [(27, IDX)], "27%", True),
            ("IndexCache (실험)", "4층마다 1번 · 긴 문맥 점수 50.2 → 49.9", [(25, IDX)], "25%", True),
            ("DeepSeek-V4.1 (CSA2)", "38층 중 8층 · 나머지는 재사용 또는 후보 안에서 다시 선택함", [(21, IDX)], "21%", True)]
    hbars("k04-layer-reuse", "층마다 새로 선택하는 비율 — 나머지 층은 앞 층의 결과를 다시 씀",
          "sparse attention 층만 셈 · 새로 선택하지 않는 층은 색인 점수 · top-k를 건너뜀 · 각 모델의 config와 논문",
          rows, 100, (0, 25, 50, 75, 100), lambda t: f"{t}%", lab_w=600, h_row=66)


def k05_step():
    rows = [("DeepSeek-V3.2 (DSA)", "평균 · 하위 10% 37.9% · 상위 10% 59.7%", [(47.4, IDX)], "47%", False),
            ("DeepSeek-V4-Flash (CSA)", "평균", [(62.8, IDX)], "63%", False),
            ("MSA2 (MiniMax-M4)", "다음 스텝에 약 2/3를 다시 선택함 (SSD 캐시 논문)", [(66.7, IDX)], "약 67%", False),
            ("DeepSeek-V4-Pro (CSA)", "평균", [(71.5, IDX)], "72%", False)]
    hbars("k05-step-overlap", "이전 스텝과 선택 결과가 겹치는 비율 — 절반 이상이 그대로",
          "decode · 같은 층 · 이웃한 두 스텝의 top-k가 겹친 비율 · TensorRT-LLM GVR 블로그 · MFlashKV 논문",
          rows, 100, (0, 25, 50, 75, 100), lambda t: f"{t}%", lab_w=560, h_row=66)


ALL = [k01_pipeline, k02_share, k03_topk, k04_layer, k05_step]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(w in fn.__name__ for w in want):
            fn()
