"""synthesis-claude.md 그림 (이름이 z로 시작).

  python make_synthesis_figures.py      → 이 폴더에 z*.svg · z*.png

수치는 종류별 그림과 같음: DSA (H800 · 410 TFLOPS · 656 B), CSA (B200 · 1,024 TFLOPS · 평균 336 B),
MSA2 (B200 FP8 스펙 · 256 B), MSA (B200 FP8 스펙 · 1,024 B), QSA (B200 BF16 스펙 · 2,048 B).
HBM 효율 요인 (z03): MI355X aiter PR #6670 (쿼리 1개 0.22 → 128개 6.27 TB/s) · SGLang PR #51976 (B200 쿼리 256개 262 → 91 µs, 하한 84 µs)
  · Walker 2024 (A100 무작위 읽기 128 B 65% · 512 B 84% · 범위 78 GB 11%) · FlashMLA dense 문서 (H800 3,000 GB/s = 90%).
분석 흐름 (z00): 종류별 결과는 본문 3 ~ 5절과 같은 값.
latency 영향 (z10): SGLang PR #51976 (B200 · TP8 · BF16 · 문맥 32K) 쿼리 64 · 256개 직접 읽기 32 · 91 µs · 복사 70 · 262 µs,
  요청 256개 decode 1스텝 직접 읽기 15.44 ms · 복사 17.42 ms · QSA 48층 중 12층. 기준 = 선택한 KV ÷ (8 TB/s × 90%).
동시 읽기 요청량 (z04): 필요량 = HBM 대역폭 × 왕복 330 ~ 600 ns ÷ SM 수 · 커널 버퍼 DSA 64행 × 656 B · CSA 128행 FP8 · MSA 8단 × 9 KiB.
쿼리가 적을 때 (z11): SGLang PR #45196 (MI355X TP1 · 배치 1 ~ 128 · 모은 뒤 읽기 vs 직접 읽기 · split-KV)
  · SGLang PR #51976 (B200 TP8 · 쿼리 64 · 256개). 직선 = 최소제곱 (고정 시간 + 바이트 ÷ 대역폭).
"""
import sys

from common import *  # noqa: F401,F403

PANELS = [
    dict(name="DSA", sub="DeepSeek-V3.2 · H800", idx="T행", mode="token", sel=[1, 5, 9, 14, 19, 22], heads=128,
         chunk="656 B", unit="토큰 1개", n="2,048개", ratio="계산이 읽기의 3.5배", verdict=("compute-bound", IDX_L)),
    dict(name="CSA", sub="DeepSeek-V4.1 · B200", idx="T/4행", mode="token", sel=[2, 7, 13, 19], window=True, heads=64,
         chunk="288 · 528 B", unit="압축 엔트리 1개", n="512개 + 창 128", ratio="계산이 읽기의 3.0배", verdict=("compute-bound", IDX_L)),
    dict(name="MSA2", sub="MiniMax-M4 · 논문만", idx="T/4행", mode="block", heads=128,
         chunk="4 KiB", unit="16토큰 블록", n="128블록", ratio="계산 ≈ 읽기 (스펙 기준)", verdict=("균형", CVT_L)),
    dict(name="MSA", sub="MiniMax-M3 · B200", idx="T행", mode="block", heads=16,
         chunk="9 ~ 16 KiB", unit="128토큰 블록의 K 또는 V", n="KV head마다 16블록", ratio="읽기가 계산의 18배",
         verdict=("memory-bound", CMP_L)),
    dict(name="QSA", sub="Qwen3.8 · B200", idx="T/4행", mode="token", sel=[0, 3, 6, 8, 11, 15, 17, 20, 23], heads=12,
         chunk="512 B", unit="토큰 1개의 K 또는 V", n="2,051개", ratio="읽기가 계산의 23배", verdict=("memory-bound", CMP_L)),
]


def z01_shapes():
    W, G = 268, 20
    f = Fig("z01-shapes", 1500, 815)
    title(f, "종류별 읽기 형태 — 읽기 단위 크기와 KV를 같이 쓰는 q head 수가 다름",
          "decode 1스텝 · 층 1개 · 쿼리 토큰 1개 · 칸 수는 줄여 그림 · 왼쪽일수록 compute-bound, 오른쪽일수록 memory-bound")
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
    rows = [("DSA", "H800 · 실제 성능 410 TFLOPS 기준", 100, 29, "compute-bound", "HBM 사용률 29%"),
            ("CSA", "B200 · 공개 최대 1,024 TFLOPS 기준", 100, 33, "compute-bound", "HBM 사용률 33%"),
            ("MSA2", "B200 · FP8 스펙 기준", 80, 100, "균형 (계산 ≈ 읽기)", ""),
            ("MSA", "B200 · FP8 스펙 기준", 6, 100, "memory-bound", "HBM 효율이 곧 속도"),
            ("QSA", "B200 · BF16 스펙 기준", 4, 100, "memory-bound", "HBM 효율이 곧 속도")]
    H = 150 + len(rows) * 116 + 50
    f = Fig("z02-balance", 1500, H)
    title(f, "읽기 단위 1개의 계산 시간과 읽기 시간 — 긴 쪽 = 100%",
          "요청 1개 · 쿼리 토큰 1개 · 읽기는 HBM 스펙 기준 · MSA · QSA · MSA2의 계산은 스펙 기준")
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


def _unit_strip(f, x, y, nbytes, h=24, cw=18, cg=2, maxc=30):
    """읽기 단위 1개를 섹터(32 B) 칸으로 그림. 마지막 칸은 쓰는 만큼만 진하게. 칸이 maxc보다 많으면 줄임표."""
    full, rem = divmod(nbytes, 32)
    n = full + (1 if rem else 0)
    shown = min(n, maxc)
    for i in range(shown):
        cx = x + i * (cw + cg)
        if i == n - 1 and rem:
            f.rect(cx, y, cw, h, MEM_L, rx=2)
            f.rect(cx, y, cw * rem / 32, h, MEM, rx=1)
        else:
            f.rect(cx, y, cw, h, MEM, rx=2)
    end = x + shown * (cw + cg)
    if n > maxc:
        f.text(end + 4, y + h - 5, "…", 16, weight=700, color=AXIS)
        end += 26
    return end, n


def z03_read_unit():
    """읽기 단위 크기 — 섹터(32 B) 단위로 가져오므로 버리는 바이트는 작음 (개념 3줄). 종류별 값은 본문 표."""
    f = Fig("z03-read-unit", 1500, 470)
    title(f, "읽기 단위 크기 — HBM은 32 B(섹터) 단위로 가져옴",
          "1칸 = 섹터 32 B · 진한 부분 = 필요한 바이트 · … = 서로 떨어진 위치")
    SX = 420
    f.text(40, 132, "흩어 읽어도 읽기 단위 안은 연속임", 18, weight=700)
    f.text(1440, 132, "가져온 바이트 중 버리는 비율", 14, "end", 600, MUTED)
    rows = [("연속 읽기 (dense)", "KV가 이어져 있음", "cont", "0%", INK, False),
            ("흩어 읽기 · 읽기 단위 4 B (예)", "섹터보다 작은 경우", "tiny", "87.5%", CMP, False),
            ("흩어 읽기 · 읽기 단위 656 B", "DSA · 토큰 1개의 KV 행", "dsa", "2.4%", INK, True)]
    y = 150
    for nm, sb, kind, pct, col, hl in rows:
        card(f, 40, y, 1420, 80, HL if hl else WHITE, HL_E if hl else BOX_E)
        f.text(64, y + 36, nm, 17, weight=700)
        f.text(64, y + 60, sb, 13.5, color=MUTED)
        cy = y + 28
        if kind == "cont":
            _unit_strip(f, SX, cy, 32 * 34)
        elif kind == "tiny":
            for k in range(9):
                x = SX + k * 62
                f.rect(x, cy, 18, 24, MEM_L, rx=2)
                f.rect(x, cy, 18 * 4 / 32, 24, MEM, rx=1)
                if k < 8:
                    f.text(x + 40, cy + 18, "…", 14, "middle", 700, AXIS)
        else:
            e, _ = _unit_strip(f, SX, cy, 656)
            f.text(e + 14, cy + 18, "…", 14, "middle", 700, AXIS)
            _unit_strip(f, e + 28, cy, 656, maxc=12)
        f.text(1440, y + 50, pct, 26, "end", 700, col)
        y += 92

    f.text(40, y + 22, "※ 버리는 바이트 = 마지막 섹터에서 쓰지 않는 부분 ÷ 읽기 단위",
           13.5, color=MUTED)
    save(f)


def z04_outstanding():
    """동시 읽기 요청량의 개념 — 요청을 하나씩 보낼 때와 겹쳐 보낼 때의 HBM 사용 (SM 1개 기준 개념도)."""
    f = Fig("z04-outstanding", 1500, 740)
    title(f, "동시 읽기 요청량 — 보내 두고 응답을 기다리는 읽기 요청의 양",
          "SM 1개 기준 개념도 · 막대 1개 = 512 B 읽기 요청 (보낸 뒤 약 400 ns 후 진한 끝에서 도착)")
    T, LAT, XF = 1300, 400, 25
    panels = [(40, "요청을 하나씩 보냄", "앞 요청의 결과(예: 인덱스)를 받아야 다음 주소를 앎", [0, 425, 850],
               "HBM 대부분 쉼", CMP_L, CMP),
              (770, "요청을 겹쳐 보냄", "주소를 미리 알아, 응답을 기다리지 않고 계속 보냄", [i * XF for i in range(32)],
               "HBM이 쉬지 않음", IDX_L, IDX)]
    PW = 690
    for px0, name, sub, sends, verdict, vf, vc in panels:
        card(f, px0, 110, PW, 500, WHITE, BOX_E)
        f.text(px0 + 24, 146, name, 19, weight=700)
        f.text(px0 + 24, 172, sub, 13.5, color=MUTED)
        pill(f, px0 + PW - 24, 148, verdict, vf, vc, 15, "end")
        X0, X1 = px0 + 36, px0 + PW - 36
        sx = (X1 - X0) / T
        top, rh = 196, 8
        for k, t in enumerate(sends):
            yy = top + k * rh
            f.rect(X0 + t * sx, yy + 1, LAT * sx, rh - 2, MEM_L, rx=1)
            f.rect(X0 + (t + LAT) * sx, yy + 1, XF * sx, rh - 2, MEM, rx=1)
        ly = top + 32 * rh + 34
        f.text(X0, ly - 8, "HBM이 데이터를 보내는 시간", 13.5, weight=600, color=MUTED)
        f.rect(X0, ly, X1 - X0, 22, GRAY_L, rx=3)
        for t in sends:
            f.rect(X0 + (t + LAT) * sx, ly, XF * sx, 22, MEM, rx=0)
        for t in (0, 400, 800, 1200):
            f.text(X0 + t * sx, ly + 42, f"{t} ns", 12.5, "middle", color=MUTED)
        xm = X0 + 600 * sx
        f.line(xm, top - 6, xm, ly + 26, INK, 1.4, "5 4")
        nw = sum(1 for t in sends if t <= 600 < t + LAT)
        amt = f"{nw * 512 // 1024} KB" if nw * 512 >= 1024 else f"{nw * 512} B"
        f.text(px0 + 24, 590, f"600 ns 시점의 동시 읽기 요청량 = 요청 {nw}개 × 512 B = {amt}", 16, weight=700, color=MEM)
    card(f, 40, 632, 1420, 88, BOX, BOX_E)
    f.text(64, 672, "실제 대역폭 = 동시 읽기 요청량 ÷ 왕복 시간", 20, weight=700)
    f.text(64, 702, "스펙만큼 읽으려면 SM당 B200 18 ~ 32 KB · H800 8 ~ 15 KB를 늘 보내 둬야 함", 15, weight=600, color=MUTED)
    save(f)


def z08_topk():
    """top-k (radix select) 개념도 — 비트를 나눠 히스토그램으로 k번째 값이 든 칸만 남기며 좁힘 (GVR 논문 §2.2 · vLLM top-k)."""
    f = Fig("z08-topk", 1500, 510)
    title(f, "top-k — 점수 N개 중 큰 k개를 고르는 연산 (radix select)",
          "전체를 정렬하지 않음 · 점수의 비트를 앞에서부터 4번에 나눠 히스토그램을 만들고, k번째 값이 든 칸만 남기며 좁힘")
    stages = [("① 상위 16비트", [9, 7, 12, 15, 22, 30, 38, 44, 52, 58], 3),
              ("② 다음 11비트", [6, 10, 14, 20, 26, 34, 40, 46, 50, 54], 4),
              ("③ 다음 11비트", [8, 12, 18, 22, 30, 36, 44, 48, 52, 56], 5),
              ("④ 마지막 10비트", [10, 14, 20, 26, 32, 38, 42, 48, 52, 56], 6)]
    CW, GAP, X0, Y0, CH = 330, 34, 40, 118, 282
    for i, (name, hs, b) in enumerate(stages):
        x = X0 + i * (CW + GAP)
        card(f, x, Y0, CW, CH, WHITE, BOX_E)
        f.text(x + 22, Y0 + 36, name, 17, weight=700)
        f.text(x + 22, Y0 + 60, "모든 후보 N개 · 왼쪽이 점수 높은 칸" if i == 0 else "앞 단계 주황 칸의 후보만 나눔", 13, color=MUTED)
        bw, bg, base = 22, 7, Y0 + 210
        bx0 = x + (CW - (len(hs) * (bw + bg) - bg)) / 2
        for j, h in enumerate(hs):
            col = IDX if j < b else CVT if j == b else GRAY_M
            f.rect(bx0 + j * (bw + bg), base - h * 2, bw, h * 2, col, rx=2)
        f.line(bx0 - 6, base, bx0 + len(hs) * (bw + bg), base, AXIS, 1.2)
        xb = bx0 + b * (bw + bg) + bw / 2
        f.text(xb, base + 22, "▲ k번째", 12.5, "middle", 700, CVT)
        f.text(x + 22, Y0 + 262, "확정" if i < 3 else "확정 → k개", 13, weight=700, color=IDX)
        f.text(x + CW - 22, Y0 + 262, "버림", 13, "end", 700, MUTED)
        if i < 3:
            arrow(f, x + CW + 4, Y0 + CH / 2, x + CW + GAP - 4, Y0 + CH / 2, INK, 1.8)
    lx = 40
    for col, lab in ((IDX, "상위 k개에 확실히 듦"), (CVT, "k번째 값이 든 칸 → 다음 비트로 다시 나눔"), (GRAY_M, "k개 밖 → 버림")):
        f.rect(lx, 424, 18, 18, col, rx=3)
        f.text(lx + 28, 439, lab, 14.5, weight=600)
        lx += 28 + text_w(lab, 14.5) + 40
    f.text(40, 484, "※ 쿼리 1개를 CTA 1개가 처리 · 단계마다 앞 단계 결과를 기다리고 점수 배열을 다시 훑음 (총 약 6번)", 14, color=MUTED)
    save(f)


def z09_topk_time():
    """top-k 시간 — 왼쪽: 후보 128K에서 실측 vs 바이트로 계산한 시간, 오른쪽: 후보 수에 따른 실측과 직선 (GVR 논문 Table 6, B200)."""
    f = Fig("z09-topk-time", 1500, 600)
    title(f, "top-k 시간 — 읽는 바이트로 계산하면 1 µs도 안 되지만, 실제는 고정 시간 + 후보 수 비례",
          "B200 · 쿼리 1개 · 2,048개 선택 · 점수 FP32 · GVR 논문 실측 (radix select)")
    # 왼쪽: 128K에서 비교
    card(f, 40, 110, 700, 470, WHITE, BOX_E)
    f.text(64, 146, "후보 128K에서의 시간", 18, weight=700)
    rows = [("top-k 실측", 76.1, "76 µs", CMP),
            ("같은 후보의 색인 키를 HBM에서 한 번 읽는 시간", 2.5, "2.5 µs", MEM),
            ("top-k가 읽는 바이트 ÷ HBM 대역폭", 0.46, "0.5 µs", MEM)]
    BX0, BXW, VMAX = 64, 520, 80
    for k, (lab, v, vs, col) in enumerate(rows):
        y = 196 + k * 110
        f.text(BX0, y, lab, 15.5, weight=700)
        f.rect(BX0, y + 14, BXW, 34, GRAY_L, rx=4)
        f.rect(BX0, y + 14, max(BXW * v / VMAX, 4), 34, col, rx=4)
        f.text(BX0 + max(BXW * v / VMAX, 4) + 12, y + 39, vs, 18, weight=700, color=col)
    f.text(64, 530, "읽는 바이트 = 후보당 약 24 B (점수 4 B × 약 6번) · 대역폭 6.9 TB/s (B200 실측)", 13, color=MUTED)
    f.text(64, 552, "→ 읽기 속도로 시간이 정해지지 않음", 14.5, weight=700, color=CMP)
    # 오른쪽: 후보 수에 따른 시간
    RX = 770
    card(f, RX, 110, 690, 470, WHITE, BOX_E)
    f.text(RX + 24, 146, "후보 수에 따른 top-k 시간 (실측)", 18, weight=700)
    X0, X1, Y0, Y1 = RX + 90, RX + 650, 190, 480
    NMAX, TMAX = 131072, 80
    gx, gy = (X1 - X0) / NMAX, (Y1 - Y0) / TMAX

    def P(n, t):
        return X0 + n * gx, Y1 - t * gy

    for t in (0, 20, 40, 60, 80):
        f.line(X0, Y1 - t * gy, X1, Y1 - t * gy, GRID, 1.1)
        f.text(X0 - 10, Y1 - t * gy + 5, f"{t} µs", 13, "end", color=MUTED)
    for n, lab in ((0, "0"), (32768, "32K"), (65536, "64K"), (98304, "96K"), (131072, "128K")):
        f.text(X0 + n * gx, Y1 + 22, lab, 13, "middle", color=MUTED)
    f.text((X0 + X1) / 2, Y1 + 46, "후보 수", 13.5, "middle", 600, MUTED)
    f.line(X0, Y0 - 10, X0, Y1, AXIS, 1.5)
    f.line(X0, Y1, X1, Y1, AXIS, 1.5)
    xa, ya = P(0, 14.3)
    xb, yb = P(131072, 14.3 + 0.472e-3 * 131072)
    f.line(xa, ya, xb, yb, CMP, 2.2, "6 4")
    for n, t in ((8192, 11.2), (16384, 22.0), (32768, 32.9), (65536, 47.9), (131072, 76.1)):
        x, y = P(n, t)
        f.raw(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{CMP}"/>')
    # 고정 시간 표시
    f.raw(f'<circle cx="{xa:.1f}" cy="{ya:.1f}" r="6" fill="white" stroke="{INK}" stroke-width="2"/>')
    yl = P(0, 66)[1]
    f.line(xa + 5, ya - 7, xa + 40, yl + 32, INK, 1.4)
    f.text(xa + 14, yl, "점선을 후보 0개까지 이은 값 약 14 µs", 14.5, weight=700)
    f.text(xa + 14, yl + 24, "= 후보 수와 무관한 고정 시간", 14.5, weight=700)
    f.text(X1, P(0, 36)[1], "기울기: 후보 1만 개당 약 +4.7 µs", 14.5, "end", 700, CMP)
    save(f)


def z00_flow():
    """분석 흐름 — ① 병목 → ② 흩어 읽기의 HBM 효율 → ③ attention 시간, 종류별 결과 + 비교용 선택 단계 열."""
    G_, Y_, O_, N_ = (IDX_L, IDX), (HL, CVT), (CMP_L, CMP), (GRAY_L, MUTED)
    stages = [("① 병목", "HBM 효율이 속도에 반영되는 종류"),
              ("② 흩어 읽기의 HBM 효율", "실제 읽기 속도 ÷ HBM 스펙"),
              ("③ attention 시간", "연속 읽기 효율(90%)로 읽을 때 대비")]
    rows = [("DSA", "H800", [("compute-bound", "계산이 읽기의 3.5배", G_),
                             ("70 ~ 80%대 (추정)", "656 B · 읽기 버퍼 충분", Y_),
                             ("늘지 않음", "효율이 29% 아래면 늘어남", G_)]),
            ("CSA", "B200", [("compute-bound", "계산이 읽기의 3.0배", G_),
                             ("70 ~ 80%대 (추정)", "288 ~ 584 B · 읽기 버퍼 충분", Y_),
                             ("늘지 않음", "효율이 33% 아래면 늘어남", G_)]),
            ("MSA2", "논문만", [("균형 (스펙 기준)", "실제 계산 효율이면 compute-bound", Y_),
                              ("80 ~ 90% (추정)", "4 KiB 블록", G_),
                              ("미확인", "커널 비공개", N_)]),
            ("MSA", "B200", [("memory-bound", "읽기가 계산의 18배", O_),
                             ("연속 읽기 수준 (추정)", "9 ~ 16 KiB · 읽기 버퍼 충분", G_),
                             ("약 1.04배", "1M: 속도 7.6배 · 읽는 양 7.9배", G_)]),
            ("QSA", "B200", [("memory-bound", "읽기가 계산의 23배", O_),
                             ("쿼리 128개 이상 74 ~ 78%", "512 B 토큰 단위 · 읽기 버퍼 충분", Y_),
                             ("1.2 ~ 1.7배", "쿼리 256개 1.2배 · 64개 1.7배", Y_)])]
    NX, NW, CW, CG = 40, 150, 318, 30
    cx = [NX + NW + 14 + i * (CW + CG) for i in range(3)]
    SX = cx[2] + CW + CG
    SW = 1460 - SX
    HY, HH, RY, RH, RG = 150, 84, 248, 84, 10
    BY = RY + len(rows) * (RH + RG) + 6          # 아래 띠: 요청이 적을 때
    H = BY + 76 + 30
    f = Fig("z00-flow", 1500, H)
    title(f, "분석 흐름 — 흩어 읽기가 latency로 이어지는 3단계와 종류별 결과",
          "decode · 층 1개 · 왼쪽에서 오른쪽으로 읽음 · 선택 단계는 비교용 · 아래 띠는 요청이 적을 때")
    f.rect(NX, BY, 1460 - NX, 76, HL, HL_E, 10, 1.5)
    f.text(NX + 20, BY + 32, "요청이 적을 때 (모든 종류)", 17, weight=700, color=CVT)
    f.text(NX + 20, BY + 58, "쿼리 1개의 일이 1 µs 안팎이라, HBM 효율이 아니라 커널마다 남는 고정 시간이 시간을 정함", 14.5)
    f.text(1440, BY + 32, "attention 커널 1번 약 12 ~ 19 µs · top-k 약 14 µs", 16.5, "end", 700, CMP)
    f.text(1440, BY + 58, "QSA 공개 실측 · 다른 종류는 추정", 13.5, "end", color=MUTED)
    legend(f, 40, 124, [(IDX, "영향 작음"), (CVT, "중간"), (CMP, "영향 큼"), (MUTED, "미확인")])
    for i, (nm, sb) in enumerate(stages):
        card(f, cx[i], HY, CW, HH, BOX, BOX_E)
        f.text(cx[i] + 20, HY + 36, nm, 18, weight=700)
        f.text(cx[i] + 20, HY + 62, sb, 13.5, color=MUTED)
        if i < 2:
            arrow(f, cx[i] + CW + 4, HY + HH / 2, cx[i + 1] - 4, HY + HH / 2, INK, 1.8)
    card(f, SX, HY, SW, HH, WHITE, BOX_E)
    f.text(SX + 18, HY + 36, "선택 단계 (비교)", 18, weight=700)
    f.text(SX + 18, HY + 62, "색인 점수 + top-k", 13.5, color=MUTED)
    for r, (nm, gpu, cells) in enumerate(rows):
        y = RY + r * (RH + RG)
        card(f, NX, y, NW, RH, WHITE, BOX_E)
        f.text(NX + 20, y + 38, nm, 22, weight=700)
        f.text(NX + 20, y + 64, gpu, 13.5, color=MUTED)
        for i, (main, sub, (fill, col)) in enumerate(cells):
            f.rect(cx[i], y, CW, RH, fill, rx=10)
            f.text(cx[i] + 20, y + 36, main, 16.5, weight=700, color=col if col != MUTED else INK)
            f.text(cx[i] + 20, y + 62, sub, 13.5, color=INK)
    sy, sh = RY, len(rows) * (RH + RG) - RG
    f.rect(SX, sy, SW, sh, CMP_L, rx=10)
    mid = SX + SW / 2
    f.text(mid, sy + sh / 2 - 62, "모든 종류", 15, "middle", 700, MUTED)
    f.text(mid, sy + sh / 2 - 22, "문맥 128K부터", 18, "middle", 700, CMP)
    f.text(mid, sy + sh / 2 + 6, "attention보다 김", 18, "middle", 700, CMP)
    f.text(mid, sy + sh / 2 + 50, "1M에서", 13.5, "middle", color=INK)
    f.text(mid, sy + sh / 2 + 72, "attention 부분의 90%", 13.5, "middle", color=INK)
    save(f)


# QSA · B200 · TP8 · BF16 · 문맥 32K (SGLang PR #51976): 층 1개 attention 시간과 decode 1스텝 시간 (요청 256개)
QSA_TOK_B = 2051 * 1024              # 쿼리 1개 · 층 1개가 읽는 선택한 KV (GPU 1장 = KV head 1개)
QSA_SEQ_BW = 8000e9 * 0.90           # 기준 = 연속 읽기 효율 90% (H800 dense 커널 3,000 ÷ 3,350 GB/s)
QSA_LAYERS = 12                      # 48층 중 QSA 층
QSA_STEP = dict(direct=15.44, copy=17.42)   # decode 1스텝 (ms) · 직접 읽기 적용 전후


def _qsa_base_us(q, ntok=2051):
    return q * ntok * 1024 / QSA_SEQ_BW * 1e6


def z10_latency():
    """흩어 읽기의 latency 영향 — 왼쪽: 층 1개 attention 시간 (기준 대비 %), 오른쪽: decode 1스텝 구성 (ms)."""
    f = Fig("z10-latency", 1500, 650)
    title(f, "흩어 읽기의 latency 영향 — attention 시간은 1.2 ~ 1.7배, decode 1스텝에서는 1.3%",
          "QSA · B200 · TP8 · KV BF16 · 문맥 32K · SGLang PR 실측 · 기준 = 선택한 KV를 연속 읽기 효율(스펙의 90%)로 읽는 시간")
    # 왼쪽: 층 1개 attention 시간
    card(f, 40, 110, 700, 520, WHITE, BOX_E)
    f.text(64, 146, "attention 시간 (층 1개) — 기준 = 100%", 18, weight=700)
    LX, BX0, PXP = 64, 250, 330 / 400
    y = 196
    for q, eff, meas in ((64, "53%", (32, 70)), (256, "74%", (91, 262))):
        base = _qsa_base_us(q)
        f.text(LX, y, f"쿼리 {q}개", 16, weight=700)
        f.text(LX + text_w(f"쿼리 {q}개", 16) + 12, y, f"(HBM 효율 {eff})", 14, color=MUTED)
        y += 22
        for lab, v, col in (("기준", base, MEM_L), ("직접 읽기", meas[0], MEM), ("복사 후 읽기", meas[1], CMP)):
            p = v / base * 100
            f.text(LX + 8, y + 22, lab, 14.5, weight=600, color=AXIS)
            f.rect(BX0, y + 4, p * PXP, 26, col, rx=4)
            f.text(BX0 + p * PXP + 10, y + 23, f"{p:.0f}% · {v:.0f} µs" if v >= 20 else f"{p:.0f}% · {v:.1f} µs",
                   14.5, weight=700, color=CMP if col == CMP else INK)
            y += 40
        y += 34
    f.text(64, 578, "기준 = 읽는 바이트 ÷ (8 TB/s × 90%) · 쿼리 1개 = 선택한 KV 2,051개 × 1,024 B", 13, color=MUTED)
    f.text(64, 600, "복사 후 읽기 = 선택한 KV를 새 버퍼에 모은 뒤 dense 커널로 읽음 (SGLang B200 기본 경로)", 13, color=MUTED)
    # 오른쪽: decode 1스텝 구성
    RX, RW = 770, 690
    card(f, RX, 110, RW, 520, WHITE, BOX_E)
    f.text(RX + 24, 146, "decode 1스텝 시간 (요청 256개 · 48층 중 QSA 12층)", 18, weight=700)
    legend(f, RX + 24, 186, [(GRAY_M, "다른 연산"), (MEM, "QSA attention (기준)"), (CMP, "흩어 읽기로 늘어난 시간"),
                             (MEM_L, "dense로 읽을 때")], 13.5, 20)
    base_ms = _qsa_base_us(256) * QSA_LAYERS / 1e3
    dense_ms = _qsa_base_us(256, 32768) * QSA_LAYERS / 1e3
    att_d, att_c = 91 * QSA_LAYERS / 1e3, 262 * QSA_LAYERS / 1e3
    other = QSA_STEP["direct"] - att_d
    rows = [("직접 읽기 (실측)", [(other, GRAY_M), (base_ms, MEM), (att_d - base_ms, CMP)], QSA_STEP["direct"]),
            ("복사 후 읽기 (실측)", [(QSA_STEP["copy"] - att_c, GRAY_M), (base_ms, MEM), (att_c - base_ms, CMP)],
             QSA_STEP["copy"]),
            ("dense로 읽을 때 (계산값)", [(other, GRAY_M), (dense_ms, MEM_L)], other + dense_ms)]
    BX, PXM = RX + 24, 560 / 30
    y = 236
    for k, (lab, segs, tot) in enumerate(rows):
        f.text(BX, y, lab, 15.5, weight=700)
        x = BX
        for v, col in segs:
            f.rect(x, y + 14, v * PXM, 36, col, rx=0)
            x += v * PXM
        f.text(x + 10, y + 39, f"{tot:.2f} ms", 15.5, weight=700)
        if k == 0:
            loss = att_d - base_ms
            xl = x - loss * PXM / 2
            f.line(xl, y + 52, xl, y + 78, CMP, 1.6)
            f.text(xl - 6, y + 96, f"효율 손실 {loss:.2f} ms = 1스텝의 {loss / tot * 100:.1f}%", 14.5, "end", 700, CMP)
            y += 40
        elif k == 1:
            f.text(BX, y + 74, f"기준보다 {att_c - base_ms:.2f} ms 김 · 직접 읽기보다 1스텝이 {tot / QSA_STEP['direct'] * 100 - 100:.0f}% 김",
                   14.5, weight=700, color=CMP)
            y += 26
        y += 92
    f.text(RX + 24, 578, f"다른 연산 = 1스텝 − QSA attention 12층 (나머지 36층 · 선택 단계 · 통신 등)", 13, color=MUTED)
    f.text(RX + 24, 600, f"dense = 문맥 32K의 KV 전부를 기준 효율로 읽는 계산값 (층마다 {dense_ms / QSA_LAYERS * 1e3:,.0f} µs)", 13,
           color=MUTED)
    save(f)


# 소배치 (z11): QSA decode attention 커널 · 쿼리 수별 커널 시간 (공개 실측)
SB_ROWS = (1, 4, 16, 64, 128)
SB_OLD = (89.6, 97.6, 112.4, 202.6, 344.4)     # MI355X TP1 · 모은 뒤 읽기 (Triton gather + decode) · SGLang PR #45196
SB_NEW = (16.6, 17.2, 25.3, 59.7, 100.9)       # MI355X TP1 · 직접 읽기 · split-KV (FlyDSL) · 같은 PR
SB_MI_MB = 2051 * 2048 / 1e6                   # MI355X TP1: 쿼리 1개 = 2,051 × (KV head 2개 × 512 B) ≈ 4.2 MB
SB_B200 = ((64, 32), (256, 91))                # B200 TP8 · 직접 읽기 · SGLang PR #51976
SB_B_MB = 2051 * 1024 / 1e6                    # B200 TP8: 쿼리 1개 = 2,051 × 1,024 B ≈ 2.1 MB


def _fit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    k = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - k * mx, k                       # 고정 시간 (µs) · µs/MB


def z11_small_batch():
    """소배치 — 왼쪽: 구현 개선 전후 커널 시간 (MI355X), 오른쪽: 현재 커널 시간 = 고정 시간 + 바이트 ÷ 대역폭."""
    f = Fig("z11-small-batch", 1500, 700)
    title(f, "쿼리가 적을 때 — 구현으로 크게 줄었고, 커널마다 고정 시간이 남음",
          "QSA decode attention 커널 · 공개 실측 · KV BF16 · 쿼리마다 선택한 KV 2,051개 · 쿼리 수 ≈ 배치 크기")
    # 왼쪽: 이전 경로 vs 현재 커널
    card(f, 40, 110, 700, 460, WHITE, BOX_E)
    f.text(64, 146, "커널 시간 — 이전 경로와 현재 커널 (MI355X)", 18, weight=700)
    legend(f, 64, 182, [(GRAY_M, "이전: 모은 뒤 읽기"), (MEM, "현재: 직접 읽기 · split-KV")], 14, 26)
    BX0, PX = 170, 470 / 350
    y = 214
    for r, old, new in zip(SB_ROWS, SB_OLD, SB_NEW):
        f.text(64, y + 32, f"쿼리 {r}개", 15, weight=700)
        f.rect(BX0, y, old * PX, 22, GRAY_M, rx=3)
        f.text(BX0 + old * PX + 8, y + 17, f"{old:.0f} µs", 13.5, color=MUTED)
        f.rect(BX0, y + 26, new * PX, 22, MEM, rx=3)
        f.text(BX0 + new * PX + 8, y + 43, f"{new:.1f} µs · {old / new:.1f}배 빠름", 14, weight=700)
        y += 66
    f.text(64, 556, "SGLang PR 실측 · TP1 · CUDA graph · 캐시에 없는 KV를 읽음", 13, color=MUTED)

    # 오른쪽: 시간 vs 읽은 바이트
    RX, RW = 770, 690
    card(f, RX, 110, RW, 460, WHITE, BOX_E)
    f.text(RX + 24, 146, "현재 커널 — 시간 = 고정 시간 + 읽는 바이트 ÷ 대역폭", 18, weight=700)
    PX0, PX1, PY0, PY1 = RX + 76, RX + RW - 30, 226, 486
    XM, YM = 560, 120

    def X(mb):
        return PX0 + mb / XM * (PX1 - PX0)

    def Y(us):
        return PY1 - us / YM * (PY1 - PY0)

    for t in (0, 30, 60, 90, 120):
        f.line(PX0, Y(t), PX1, Y(t), GRID, 1.1)
        f.text(PX0 - 10, Y(t) + 5, f"{t}", 13, "end", color=MUTED)
    for t in (0, 100, 200, 300, 400, 500):
        f.text(X(t), PY1 + 22, f"{t}", 13, "middle", color=MUTED)
    f.text(PX0 - 10, PY0 - 14, "µs", 13, "end", 600, MUTED)
    f.text(PX1, PY1 + 44, "읽은 KV (MB)", 13, "end", 600, MUTED)
    f.line(PX0, PY0 - 6, PX0, PY1, AXIS, 1.5)
    f.line(PX0, PY1, PX1, PY1, AXIS, 1.5)
    # 고정 시간 없이 90%로 읽을 때
    f.line(X(0), Y(0), X(XM), Y(XM / 7.2), MUTED, 2, "6 4")
    mi = [(r * SB_MI_MB, t) for r, t in zip(SB_ROWS, SB_NEW)]
    b2 = [(q * SB_B_MB, t) for q, t in SB_B200]
    fits = []
    for pts, col in ((mi, CVT), (b2, MEM)):
        c0, k = _fit([p[0] for p in pts], [p[1] for p in pts])
        fits.append((c0, k))
        f.line(X(0), Y(c0), X(XM), Y(c0 + k * XM), col, 2.2)
        for mb, t in pts:
            f.raw(f'<circle cx="{X(mb):.1f}" cy="{Y(t):.1f}" r="7" fill="{col}" stroke="#ffffff" stroke-width="2"/>')
    lx = RX + 24
    for col, dash, lab in ((CVT, None, "MI355X (쿼리 1 ~ 128개)"), (MEM, None, "B200 (쿼리 64 · 256개)"),
                           (MUTED, "6 4", "고정 시간 없이 스펙의 90%")):
        f.line(lx, 177, lx + 26, 177, col, 3 if not dash else 2, dash)
        f.text(lx + 34, 182, lab, 13.5)
        lx += 34 + text_w(lab, 13.5) + 22
    (cm, km), (cb, kb) = fits
    # 절편 설명
    arrow(f, X(40), Y(84), X(4), Y((cm + cb) / 2) - 8, INK, 1.6)
    f.text(X(14), Y(104), f"고정 시간 약 {cb:.0f} ~ {cm:.0f} µs (직선이 0 MB에서 만나는 값)", 15, weight=700)
    f.text(X(14), Y(104) + 22, f"쿼리 1개: 90%로 읽으면 {SB_MI_MB / 7.2:.1f} µs인데 실측 {SB_NEW[0]} µs", 13.5, color=AXIS)
    f.text(RX + 24, 556, f"기울기 = 스펙(8 TB/s)의 MI355X {1 / km / 8 * 100:.0f}% · B200 {1 / kb / 8 * 100:.0f}% · "
           f"쿼리 1개가 읽는 KV: MI355X {SB_MI_MB:.1f} MB · B200 {SB_B_MB:.1f} MB", 13, color=MUTED)

    card(f, 40, 592, 1420, 88, BOX, BOX_E)
    f.text(64, 630, "쿼리가 적으면 커널 시간의 대부분이 고정 시간임 — 읽기 효율이 낮은 것처럼 보이는 이유", 20, weight=700)
    f.text(64, 660, f"쿼리 1개: 읽은 {SB_MI_MB:.1f} MB ÷ ({SB_NEW[0]} µs × 8 TB/s) = 약 {SB_MI_MB / SB_NEW[0] / 8 * 100:.0f}% · "
           "고정 시간은 커널 실행 · 합치기 커널 · 인덱스 → 주소 → KV의 차례 대기로 추정", 15, weight=600, color=MUTED)
    save(f)


ALL = [z00_flow, z01_shapes, z02_balance, z03_read_unit, z04_outstanding, z08_topk, z09_topk_time,
       z10_latency, z11_small_batch]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(w in fn.__name__ for w in want):
            fn()
