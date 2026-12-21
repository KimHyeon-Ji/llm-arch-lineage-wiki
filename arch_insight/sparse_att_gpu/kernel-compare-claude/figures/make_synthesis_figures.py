"""synthesis-claude.md 그림 (이름이 z로 시작).

  python make_synthesis_figures.py      → 이 폴더에 z*.svg · z*.png

수치는 종류별 그림과 같음: DSA (H800 · 410 TFLOPS · 656 B), CSA (B200 · 1,024 TFLOPS · 평균 336 B),
MSA2 (B200 FP8 스펙 · 256 B), MSA (B200 FP8 스펙 · 1,024 B), QSA (B200 BF16 스펙 · 2,048 B).
HBM 효율 요인 (z03): MI355X aiter PR #6670 (쿼리 1개 0.22 → 128개 6.27 TB/s) · SGLang PR #51976 (B200 쿼리 256개 262 → 91 µs, 하한 84 µs)
  · Walker 2024 (A100 무작위 읽기 128 B 65% · 512 B 84% · 범위 78 GB 11%) · FlashMLA dense 문서 (H800 3,000 GB/s = 90%).
동시 읽기 요청량 (z04): 필요량 = HBM 대역폭 × 왕복 330 ~ 600 ns ÷ SM 수 · 커널 버퍼 DSA 64행 × 656 B · CSA 128행 FP8 · MSA 8단 × 9 KiB.
"""
import sys

from common import *  # noqa: F401,F403

PANELS = [
    dict(name="DSA", sub="DeepSeek-V3.2 · H800", idx="T행", mode="token", sel=[1, 5, 9, 14, 19, 22], heads=128,
         chunk="656 B", unit="토큰 1개", n="2,048개", ratio="계산이 읽기의 3.5배", verdict=("계산 병목", IDX_L)),
    dict(name="CSA", sub="DeepSeek-V4.1 · B200", idx="T/4행", mode="token", sel=[2, 7, 13, 19], window=True, heads=64,
         chunk="288 · 528 B", unit="압축 엔트리 1개", n="512개 + 창 128", ratio="계산이 읽기의 3.0배", verdict=("계산 병목", IDX_L)),
    dict(name="MSA2", sub="MiniMax-M4 · 논문만", idx="T/4행", mode="block", heads=128,
         chunk="4 KiB", unit="16토큰 블록", n="128블록", ratio="계산 ≈ 읽기 (스펙 기준)", verdict=("균형", CVT_L)),
    dict(name="MSA", sub="MiniMax-M3 · B200", idx="T행", mode="block", heads=16,
         chunk="9 ~ 16 KiB", unit="128토큰 블록의 K 또는 V", n="KV head마다 16블록", ratio="읽기가 계산의 18배",
         verdict=("읽기 병목", CMP_L)),
    dict(name="QSA", sub="Qwen3.8 · B200", idx="T/4행", mode="token", sel=[0, 3, 6, 8, 11, 15, 17, 20, 23], heads=12,
         chunk="512 B", unit="토큰 1개의 K 또는 V", n="2,051개", ratio="읽기가 계산의 23배", verdict=("읽기 병목", CMP_L)),
]


def z01_shapes():
    W, G = 268, 20
    f = Fig("z01-shapes", 1500, 815)
    title(f, "종류별 읽기 형태 — 읽기 단위 크기와 KV를 같이 쓰는 q head 수가 다름",
          "decode 1스텝 · 층 1개 · 쿼리 토큰 1개 · 칸 수는 줄여 그림 · 왼쪽일수록 계산 병목, 오른쪽일수록 읽기 병목")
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
        f.text(kx + 40, gt - 14, "KV cache", 12.5, "middle", 600, MUTED)
        if p["mode"] == "block":
            rows = [r for b in BSEL for r in range(b * BR, b * BR + BR)]
        else:
            rows = p["sel"]
        grid(f, kx, gt, NT, 8, MEM, ra=[.92 if r in rows else .12 for r in range(NT)], gap_r=GAPR)
        if p["mode"] == "block":
            for b in BSEL:
                y0 = row_y(gt, b * BR) - CELL / 2
                f.raw(f'<path d="M{kx + 86},{y0 + 1:.1f} h5 v{BR * CELL - 2} h-5" stroke="{INK}" stroke-width="1.6" fill="none"/>')
        if p.get("window"):
            grid(f, kx, gt + NT * CELL + GAP + 8, 2, 8, WIN, base=.85)
            f.text(kx + 40, gt + NT * CELL + GAP + 46, "창 128행", 12.5, "middle", 700, WIN)
        else:
            f.text(kx + 40, gt + NT * CELL + GAP + 20, "T행", 12.5, "middle", 700, TOK)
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


def z02_balance():
    rows = [("DSA", "H800 · 실제 성능 410 TFLOPS 기준", 100, 29, "HBM 사용률 29%", "흩어 읽기 효율이 떨어져도 속도 변화 없음"),
            ("CSA", "B200 · 공개 최대 1,024 TFLOPS 기준", 100, 33, "HBM 사용률 33%", "흩어 읽기 효율이 떨어져도 속도 변화 없음"),
            ("MSA2", "B200 · FP8 스펙 기준 (실제 계산은 더 김)", 80, 100, "균형", "HBM 효율만큼 속도가 바뀜"),
            ("MSA", "B200 · FP8 스펙 기준", 6, 100, "읽기 병목", "블록이 커서 흩어 읽기 손실은 작음"),
            ("QSA", "B200 · BF16 스펙 기준", 4, 100, "읽기 병목", "동시에 처리하는 쿼리 수에 따라 효율이 바뀜")]
    H = 150 + len(rows) * 116 + 50
    f = Fig("z02-balance", 1500, H)
    title(f, "읽기 단위 1개의 계산 시간과 읽기 시간 — 긴 쪽 = 100%",
          "요청 1개 · 쿼리 토큰 1개 · 읽기: HBM 스펙 (H800 3,350 GB/s · B200 8,000 GB/s) · MSA · QSA · MSA2의 계산은 스펙 기준 (실제보다 짧음)")
    legend(f, 40, 124, [(CMP, "계산 (행렬곱 · 변환 · softmax)"), (MEM, "HBM 읽기")])
    X0, X1 = 380, 960
    px = (X1 - X0) / 100
    for r, (nm, sb, c, rd, head, note) in enumerate(rows):
        y = 150 + r * 116
        hl = c < 50
        card(f, 40, y, 1420, 104, HL if hl else WHITE, HL_E if hl else BOX_E)
        f.text(64, y + 46, nm, 22, weight=700)
        f.text(64, y + 74, sb, 13.5, color=MUTED)
        for k, (v, col, lab) in enumerate(((c, CMP, "계산"), (rd, MEM, "읽기"))):
            yy = y + 22 + k * 36
            f.text(X0 - 12, yy + 19, lab, 13.5, "end", 600, MUTED)
            f.rect(X0, yy, max(v * px, 3), 26, col, rx=4)
            f.text(X0 + max(v * px, 3) + 10, yy + 19, f"{v}%", 14.5, weight=700)
        f.text(1060, y + 46, head, 18, weight=700, color=CMP if hl else INK)
        f.text(1060, y + 74, note, 14, color=MUTED)
    save(f)


def z03_factors():
    """HBM 효율을 바꾸는 요인 4가지 — 공개 실측에서 요인 하나만 바뀔 때 효율이 바뀐 범위."""
    rows = [("① 동시 읽기 요청량", "쿼리 1개 → 128개 · MI355X · 512 B씩 무작위 위치", (3, "쿼리 1개"), (78, "쿼리 128개"), "가장 큼", True, False),
            ("② 복사 여부", "복사 후 읽기 → 직접 읽기 · B200 QSA 쿼리 256개", (26, "복사 후 읽기"), (74, "직접 읽기"), "시간 약 3배", False, False),
            ("③ 읽기 단위 크기", "128 B → 512 B씩 무작위 위치 · A100", (65, "128 B"), (84, "512 B"), "512 B 이상이면 작음", False, False),
            ("④ 읽는 범위 (TLB)", "78 GB → 64 GB 이하 · A100 · 128 B씩", (11, "78 GB"), (65, "64 GB 이하"), "범위를 넘을 때만", False, True)]
    HR, top = 96, 150
    H = top + len(rows) * HR + 110
    f = Fig("z03-factors", 1500, H)
    title(f, "흩어 읽기의 HBM 효율을 바꾸는 요인 4가지",
          "공개 실측에서 요인 하나만 바뀔 때 효율이 바뀐 범위 · 점 = 그 GPU의 HBM 스펙 대비 실제 읽기 속도")
    X0, X1 = 600, 1200
    px = (X1 - X0) / 100
    bot = top + len(rows) * HR
    for t in (0, 25, 50, 75, 100):
        f.line(X0 + t * px, top, X0 + t * px, bot, GRID, 1.2)
        f.text(X0 + t * px, bot + 24, f"{t}%", 13.5, "middle", color=MUTED)
    f.line(X0 + 90 * px, top - 8, X0 + 90 * px, bot, MEM, 1.6, "6 4")
    f.text(X0 + 90 * px, top - 14, "연속 읽기 90%", 13.5, "middle", 700, MEM)
    for i, (nm, sb, lo, hi, tag_s, hl, cond) in enumerate(rows):
        y = top + i * HR
        if hl:
            f.rect(40, y + 4, 1420, HR - 8, HL, HL_E, 10, 1.2)
        f.text(56, y + 42, nm, 17, weight=700)
        f.text(56, y + 66, sb, 13.5, color=MUTED)
        cy = y + 62
        f.line(X0 + lo[0] * px, cy, X0 + hi[0] * px, cy, CVT_L if not cond else GRAY_M, 9, "10 6" if cond else None)
        for (v, lab), col in ((lo, GRAY_M), (hi, CVT)):
            x = X0 + v * px
            f.raw(f'<circle cx="{x:.1f}" cy="{cy}" r="10" fill="{col}" stroke="{WHITE}" stroke-width="2"/>')
            anc = "start" if v < 8 else "middle"
            s_ = f"{v}% · {lab}"
            tx = x - (8 if anc == "start" else 0)
            w_ = text_w(s_, 14)
            f.rect(tx - (w_ / 2 if anc == "middle" else 0) - 4, cy - 38, w_ + 8, 24, HL if hl else WHITE, rx=4)
            f.text(tx, cy - 20, s_, 14, anc, 700, INK)
        f.text(1240, cy + 5, tag_s, 16, weight=700, color=CMP if hl else INK)
    f.line(X0, top, X0, bot, AXIS, 1.5)
    f.text(X1, bot + 50, "HBM 스펙 대비 실제 읽기 속도", 13.5, "end", 600, MUTED)
    f.text(40, bot + 84, "※ ② = 선택한 KV 바이트 ÷ 걸린 시간 (복사 경로는 같은 KV를 3번 옮김) · ④는 범위가 TLB를 넘는 경우에만 해당 (점선) · GPU가 달라 스펙 대비 %로 비교",
           13, color=MUTED)
    save(f)


def z04_concurrency():
    """동시 읽기 요청량과 HBM 효율 — 왼쪽: 원리 (스펙 환산), 오른쪽: QSA 공개 실측 (쿼리 수별)."""
    f = Fig("z04-concurrency", 1500, 720)
    title(f, "동시 읽기 요청량에 따른 HBM 효율",
          "동시 읽기 요청량 = 응답을 기다리는 HBM 읽기 요청의 바이트 합 · 필요량까지는 비례해 오르고, 그 뒤로는 더 늘려도 같음")
    PY0, PY1 = 260, 600
    py = (PY1 - PY0) / 100

    def Y(v):
        return PY1 - v * py

    # ---- 왼쪽: 원리
    LX0, LX1, KMAX = 120, 700, 80
    lx = (LX1 - LX0) / KMAX
    f.text(40, 140, "원리 — 대역폭 = 동시 읽기 요청량 ÷ 왕복 시간", 18, weight=700)
    f.text(40, 166, "스펙 환산 · 왕복 시간 330 ~ 600 ns 가정 (A100 실측 331 ns + 부하 증가)", 13.5, color=MUTED)
    f.rect(LX0, Y(90), LX1 - LX0, (90 - 84) * py, GRAY_L, rx=0)
    f.text(LX1 - 6, Y(84) + 18, "실제 최고치 84 ~ 90% (HBM 안의 손실)", 13, "end", 600, MUTED)
    for t in (0, 25, 50, 75, 100):
        f.line(LX0, Y(t), LX1, Y(t), GRID, 1.1)
        f.text(LX0 - 10, Y(t) + 5, f"{t}%", 13, "end", color=MUTED)
    for t in (0, 20, 40, 60, 80):
        f.text(LX0 + t * lx, PY1 + 24, f"{t}", 13, "middle", color=MUTED)
    f.text((LX0 + LX1) / 2, PY1 + 50, "SM 1개당 동시 읽기 요청량 (KB)", 14, "middle", 600, MUTED)
    gpus = [("B200", 8000e9, 148, MEM, None), ("H800", 3350e9, 132, INK, "6 4")]
    for nm, bw, nsm, col, dash in gpus:
        n1, n2 = (bw * lat / nsm / 1000 for lat in (330e-9, 600e-9))
        pts = f"{LX0},{Y(0)} {LX0 + n1 * lx:.1f},{Y(100)} {LX0 + n2 * lx:.1f},{Y(100)}"
        f.raw(f'<polygon points="{pts}" fill="{col}" fill-opacity="0.12" stroke="none"/>')
        for n in (n1, n2):
            f.line(LX0, Y(0), LX0 + n * lx, Y(100), col, 2.2, dash)
    f.line(LX0 + 8.4 * lx, Y(100), LX1, Y(100), MEM, 2.2)
    for x, lab in ((42, "DSA 커널 42 KB (H800)"), (70, "CSA 68 KB · MSA 72 KiB")):
        X = LX0 + x * lx
        f.raw(f'<circle cx="{X:.1f}" cy="{Y(100)}" r="7" fill="{CVT}" stroke="{WHITE}" stroke-width="2"/>')
        f.text(X, Y(100) - 16, lab, 13.5, "middle", 700, INK)
    lx_ = 40
    for nm, bw, nsm, col, dash in gpus:
        n1, n2 = (bw * lat / nsm / 1000 for lat in (330e-9, 600e-9))
        f.line(lx_, 200, lx_ + 30, 200, col, 2.6, dash)
        lab = f"{nm} 필요량 {n1:.0f} ~ {n2:.0f} KB"
        f.text(lx_ + 40, 205, lab, 14, weight=700, color=col)
        lx_ += 40 + text_w(lab, 14) + 30
    f.text(LX1 - 6, Y(40), "주황 점 = 커널의 읽기 버퍼", 14.5, "end", 700, CVT)
    f.text(LX1 - 6, Y(40) + 24, "모두 필요량보다 큼", 14.5, "end", 700, CVT)
    f.line(LX0, PY0 - 10, LX0, PY1, AXIS, 1.5)
    f.line(LX0, PY1, LX1, PY1, AXIS, 1.5)

    # ---- 오른쪽: QSA 공개 실측
    RX0, RX1 = 880, 1460
    f.text(800, 140, "공개 실측 — QSA가 선택한 KV (512 B씩) · 쿼리 수별", 18, weight=700)
    f.text(800, 166, "쿼리 수 = 배치 크기 × 요청당 쿼리 토큰 수 · 많을수록 동시 읽기 요청량이 늘어남", 13.5, color=MUTED)
    rx_ = 800
    for col, dash, lab in ((MEM, "6 4", "연속 읽기 90% (H800 dense)"), (CVT, "3 3", "무작위 512 B씩 84% (A100)")):
        f.line(rx_, 200, rx_ + 30, 200, col, 2.6, dash)
        f.text(rx_ + 40, 205, lab, 14, weight=600)
        rx_ += 40 + text_w(lab, 14) + 30
    for t in (0, 25, 50, 75, 100):
        f.line(RX0, Y(t), RX1, Y(t), GRID, 1.1)
        f.text(RX0 - 10, Y(t) + 5, f"{t}%", 13, "end", color=MUTED)
    f.line(RX0, Y(90), RX1, Y(90), MEM, 1.8, "6 4")
    f.line(RX0, Y(84), RX1, Y(84), CVT, 1.8, "3 3")
    bars = [("쿼리 1개", "MI355X", 0.22 / 8 * 100, "3%"), ("쿼리 64개", "B200", 53, "53%"),
            ("쿼리 128개", "MI355X", 6.27 / 8 * 100, "78%"), ("쿼리 256개", "B200", 74, "74%")]
    BW_ = 84
    step = (RX1 - RX0) / len(bars)
    for k, (q, g, v, lab) in enumerate(bars):
        cx = RX0 + step * (k + .5)
        f.rect(cx - BW_ / 2, Y(v), BW_, v * py, CVT if v > 5 else GRAY_M, rx=4)
        if v > 20:
            f.text(cx, Y(v) + 24, lab, 16, "middle", 700, WHITE)
        else:
            f.text(cx, Y(v) - 10, lab, 16, "middle", 700, INK)
        f.text(cx, PY1 + 24, q, 14, "middle", 700)
        f.text(cx, PY1 + 44, g, 13, "middle", color=MUTED)
    f.line(RX0, PY0 - 10, RX0, PY1, AXIS, 1.5)
    f.line(RX0, PY1, RX1, PY1, AXIS, 1.5)
    f.text(800, 680, "※ B200 쿼리 1 ~ 32개는 공개 실측 없음 · MI355X 쿼리 1개는 토큰마다 무작위 위치를 읽는 최악 조건",
           13, color=MUTED)
    f.text(800, 702, "※ B200 값 = 커널 시간과 읽은 바이트로 환산 (층 1개 · 문맥 32K)", 13, color=MUTED)
    save(f)


ALL = [z01_shapes, z02_balance, z03_factors, z04_concurrency]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(w in fn.__name__ for w in want):
            fn()
