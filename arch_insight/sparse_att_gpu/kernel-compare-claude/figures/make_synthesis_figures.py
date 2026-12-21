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
    rows = [("DSA", "H800 · 실제 성능 410 TFLOPS 기준", 100, 29, "compute-bound", "HBM 사용률 29% · 흩어 읽기 효율이 떨어져도 속도 변화 없음"),
            ("CSA", "B200 · 공개 최대 1,024 TFLOPS 기준", 100, 33, "compute-bound", "HBM 사용률 33% · 흩어 읽기 효율이 떨어져도 속도 변화 없음"),
            ("MSA2", "B200 · FP8 스펙 기준 (실제 계산은 더 김)", 80, 100, "균형 (계산 ≈ 읽기)", "HBM 효율만큼 속도가 바뀜"),
            ("MSA", "B200 · FP8 스펙 기준", 6, 100, "memory-bound", "HBM 효율이 곧 속도 · 블록이 커서 흩어 읽기 손실은 작음"),
            ("QSA", "B200 · BF16 스펙 기준", 4, 100, "memory-bound", "HBM 효율이 곧 속도 · 쿼리 수에 따라 효율이 바뀜")]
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

    f.text(40, y + 22, "※ 버리는 바이트 = 마지막 섹터에서 쓰지 않는 부분 ÷ 읽기 단위 · 이와 별도로 흩어 읽으면 row 열기 손실이 있음 (본문)",
           13.5, color=MUTED)
    save(f)


def z04_outstanding():
    """동시 읽기 요청량의 개념 — 요청을 하나씩 보낼 때와 겹쳐 보낼 때의 HBM 사용 (SM 1개 기준 개념도)."""
    f = Fig("z04-outstanding", 1500, 790)
    title(f, "동시 읽기 요청량 — 보내 두고 응답을 기다리는 읽기 요청의 양",
          "SM 1개 기준 개념도 · 막대 1개 = 512 B 읽기 요청 1개 (보낸 뒤 약 400 ns 기다림 → 진한 끝에서 데이터 도착)")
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
    card(f, 40, 632, 1420, 136, BOX, BOX_E)
    f.text(64, 670, "실제 대역폭 = 동시 읽기 요청량 ÷ 왕복 시간", 20, weight=700)
    f.text(64, 704, "B200 스펙 8 TB/s를 내려면 약 3.2 MB(8 TB/s × 400 ns)를 항상 보내 둔 상태여야 함 → SM 148개마다 약 22 KB = 512 B 요청 약 43개",
           15.5, weight=600)
    f.text(64, 736, "왕복 시간은 부하에 따라 330 ~ 600 ns로 가정 (A100 실측 331 ns + 부하 증가) → SM당 18 ~ 32 KB · H800은 SM당 8 ~ 15 KB",
           14, color=MUTED)
    save(f)


def z05_concurrency():
    """QSA 공개 실측 — 쿼리 수(≈ 배치 크기)를 바꿔 잰 흩어 읽기의 HBM 효율 (MI355X aiter PR · B200 SGLang PR)."""
    f = Fig("z05-concurrency", 1500, 665)
    title(f, "QSA 공개 실측 — 동시에 처리하는 쿼리가 많을수록 HBM 효율이 오름",
          "QSA 커널이 쿼리마다 선택한 KV 2,051개를 512 B씩 흩어 읽을 때 · 쿼리 수만 바꿔 잰 읽기 속도 ÷ HBM 스펙")
    PX0, PX1, PY0, PY1 = 120, 880, 200, 540
    py = (PY1 - PY0) / 100

    def Y(v):
        return PY1 - v * py

    rx_ = 40
    for col, dash, lab in ((MEM, "6 4", "연속 읽기 90% (H800 dense 커널)"), (CVT, "3 3", "무작위 512 B씩 84% (A100 실험)")):
        f.line(rx_, 140, rx_ + 30, 140, col, 2.6, dash)
        f.text(rx_ + 40, 145, lab, 14, weight=600)
        rx_ += 40 + text_w(lab, 14) + 30
    for t in (0, 25, 50, 75, 100):
        f.line(PX0, Y(t), PX1, Y(t), GRID, 1.1)
        f.text(PX0 - 10, Y(t) + 5, f"{t}%", 13, "end", color=MUTED)
    f.line(PX0, Y(90), PX1, Y(90), MEM, 1.8, "6 4")
    f.line(PX0, Y(84), PX1, Y(84), CVT, 1.8, "3 3")
    bars = [("쿼리 1개", "MI355X", 0.22 / 8 * 100, "3%"), ("쿼리 64개", "B200", 53, "53%"),
            ("쿼리 128개", "MI355X", 6.27 / 8 * 100, "78%"), ("쿼리 256개", "B200", 74, "74%")]
    BW_ = 96
    step = (PX1 - PX0) / len(bars)
    cxs = []
    for k, (q, g, v, lab) in enumerate(bars):
        cx = PX0 + step * (k + .5)
        cxs.append(cx)
        f.rect(cx - BW_ / 2, Y(v), BW_, v * py, CVT if v > 5 else GRAY_M, rx=4)
        if v > 20:
            f.text(cx, Y(v) + 26, lab, 18, "middle", 700, WHITE)
        else:
            f.text(cx, Y(v) - 10, lab, 18, "middle", 700, INK)
        f.text(cx, PY1 + 26, q, 15, "middle", 700)
        f.text(cx, PY1 + 47, g, 13.5, "middle", color=MUTED)
    f.line(PX0, PY0 - 10, PX0, PY1, AXIS, 1.5)
    f.line(PX0, PY1, PX1, PY1, AXIS, 1.5)
    # 묶음 설명
    for (a, b, s, col) in ((0, 1, "쿼리가 적음 → 보낼 요청이 적어 HBM이 쉼", CMP), (2, 3, "쿼리가 많음 → 74 ~ 78%", CVT)):
        x1, x2 = cxs[a] - BW_ / 2, cxs[b] + BW_ / 2
        yb = PY1 + 64
        f.line(x1, yb, x2, yb, col, 2)
        f.line(x1, yb - 6, x1, yb, col, 2)
        f.line(x2, yb - 6, x2, yb, col, 2)
        f.text((x1 + x2) / 2, yb + 24, s, 14.5, "middle", 700, col)

    # 오른쪽: 그림 읽는 법
    CX, CW = 930, 530
    card(f, CX, 118, CW, 500, WHITE, BOX_E)
    f.text(CX + 24, 154, "그림 읽는 법", 18, weight=700)
    lines = [
        ("막대", "커널의 실제 읽기 속도 ÷ HBM 스펙 (둘 다 8 TB/s)"),
        ("쿼리 수", "커널 1번이 처리한 쿼리 토큰 수"),
        ("", "decode에서는 배치 크기 × 요청당 쿼리 토큰 수"),
        ("쿼리 1개", "층 1개에서 읽을 KV 전체가 2 ~ 4 MB임"),
        ("", "B200은 약 3 MB를 늘 보내 둬야 HBM이 차므로"),
        ("", "전부 한꺼번에 보내도 HBM을 채우기 어려움"),
        ("쿼리가 많음", "요청이 충분해 무작위 512 B 실험(84%)에 가까움"),
        ("", "남는 차이는 row 열기 손실 등 (4.1절)"),
    ]
    y = 196
    for k, (h, s) in enumerate(lines):
        if h:
            y += 12 if k else 0
            f.text(CX + 24, y, h, 14.5, weight=700, color=CVT)
        f.text(CX + 130, y, s, 14.5)
        y += 26
    y += 18
    f.line(CX + 24, y - 14, CX + CW - 24, y - 14, GRID, 1)
    f.text(CX + 24, y + 6, "측정한 곳", 14.5, weight=700)
    for s in ("MI355X: AMD 전용 커널 (aiter PR #6670)",
              "  토큰마다 무작위 위치 · HBM에 캐시 없음 (최악 조건)",
              "B200: SGLang 직접 읽기 커널 (PR #51976)",
              "  층 1개 · 문맥 32K · 커널 시간과 읽은 바이트로 환산",
              "B200 쿼리 1 ~ 32개는 공개 실측 없음"):
        y += 26
        f.text(CX + 24, y + 6, s, 13.5, color=MUTED)
    save(f)


def _kv_box(f, x, y, w, title_s, sub_s, sel, n=12, fill=WHITE, edge=BOX_E):
    """HBM 버퍼 상자: 행 n칸, sel 칸만 진하게."""
    f.rect(x, y, w, 96, fill, edge, 10, 1.5)
    f.text(x + w / 2, y + 28, title_s, 15.5, "middle", 700)
    cw = (w - 36) / n
    for i in range(n):
        f.rect(x + 18 + i * cw + 1, y + 44, cw - 2, 22, MEM if i in sel else MEM_L, rx=2)
    f.text(x + w / 2, y + 86, sub_s, 12.5, "middle", color=MUTED)


def _sm_box(f, x, y, w, title_s, sub_s, fill, edge):
    f.rect(x, y, w, 96, fill, edge, 10, 1.6)
    f.text(x + w / 2, y + 42, title_s, 16, "middle", 700)
    f.text(x + w / 2, y + 68, sub_s, 13, "middle", color=MUTED)


def z06_copy():
    """복사 여부 — 직접 읽기와 복사 후 읽기의 HBM 왕복 횟수 · 커널 수."""
    f = Fig("z06-copy", 1500, 740)
    title(f, "구현 차이 — 선택한 KV를 바로 읽기 vs 새 버퍼에 모은 뒤 읽기",
          "알고리즘이 아니라 구현의 선택 · 같은 KV를 써도 HBM을 오가는 횟수와 커널 수가 달라짐")
    BW, GAPX = 220, 76
    xs = [64 + i * (BW + GAPX) for i in range(4)]
    SEL = [1, 5, 8]
    # (a) 직접 읽기
    y = 112
    card(f, 40, y, 1420, 170, WHITE, BOX_E)
    f.text(64, y + 34, "(a) 직접 읽기", 18, weight=700)
    by = y + 56
    _kv_box(f, xs[0], by, BW, "KV cache (HBM)", "선택한 행이 흩어져 있음", SEL)
    arrow(f, xs[0] + BW + 8, by + 48, xs[3] - 8, by + 48, MEM, 2.6)
    f.text((xs[0] + BW + xs[3]) / 2, by + 38, "인덱스로 선택한 행만 바로 읽음", 15, "middle", 700, MEM)
    _sm_box(f, xs[3], by, BW, "attention 커널", "SM에서 계산", CMP_L, CMP)
    f.text(1440, y + 82, "HBM 1번", 22, "end", 700)
    f.text(1440, y + 112, "읽기 · 커널 1개", 15, "end", 600, MUTED)
    # (b) 복사 후 읽기
    y = 296
    card(f, 40, y, 1420, 190, WHITE, BOX_E)
    f.text(64, y + 34, "(b) 복사 후 읽기", 18, weight=700)
    by = y + 56
    _kv_box(f, xs[0], by, BW, "KV cache (HBM)", "선택한 행이 흩어져 있음", SEL)
    _sm_box(f, xs[1], by, BW, "복사 커널", "선택한 행을 모음", CVT_L, CVT)
    _kv_box(f, xs[2], by, BW, "새 버퍼 (HBM)", "선택한 행만 이어 붙임", [0, 1, 2])
    _sm_box(f, xs[3], by, BW, "dense attention 커널", "버퍼를 연속으로 읽음", CMP_L, CMP)
    for i, lab in enumerate(("① 읽기", "② 쓰기", "③ 다시 읽기")):
        x1, x2 = xs[i] + BW + 6, xs[i + 1] - 6
        arrow(f, x1, by + 48, x2, by + 48, MEM, 2.4)
        f.text((x1 + x2) / 2, by + 36, lab, 13.5, "middle", 700, MEM)
    f.text(1440, y + 82, "HBM 3번", 22, "end", 700, CMP)
    f.text(1440, y + 112, "읽기 · 쓰기 · 읽기 · 커널 2개", 15, "end", 600, MUTED)
    f.text(1440, y + 168, "B200 QSA 쿼리 64개: 32 → 70 µs (2.2배)", 14, "end", 700, CMP)
    # 확인 방법
    y = 502
    card(f, 40, y, 1420, 216, BOX, BOX_E)
    f.text(64, y + 36, "코드에서 확인하는 방법", 18, weight=700)
    items = [("직접 읽기", "attention 커널이 인덱스(또는 페이지 크기 1인 페이지 표)를 받아 KV cache를 바로 읽음",
              "예: FlashMLA sparse decode · MSA 커널 · FlashAttention 3에 페이지 크기 1인 페이지 표를 넘기는 경로"),
             ("복사 후 읽기", "attention 커널 앞에 선택한 KV를 새 버퍼에 쓰는 커널(gather · copy)이 있음",
              "예: SGLang QSA의 B200 기본 경로(복사 → FlashInfer dense) · PyTorch gather() 후 attention"),
             ("실행 기록", "Nsight Systems에서 복사 커널이 따로 보이고, HBM 쓰기 바이트가 선택한 KV만큼 늘어남", "")]
    yy = y + 72
    for nm, d, ex in items:
        pill(f, 64, yy + 4, nm, WHITE, INK, 15)
        f.text(220, yy + 4, d, 15, weight=600)
        if ex:
            f.text(220, yy + 28, ex, 13.5, color=MUTED)
        yy += 52 if ex else 40
    save(f)


def z08_topk():
    """top-k (radix select) 개념도 — 비트를 나눠 히스토그램으로 k번째 값이 든 칸만 남기며 좁힘 (GVR 논문 §2.2 · vLLM top-k)."""
    f = Fig("z08-topk", 1500, 610)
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
    card(f, 40, 462, 1420, 128, BOX, BOX_E)
    rows = [("처리", "쿼리 1개의 점수 배열을 CTA 1개(SM 1개)가 맡아, shared memory의 히스토그램을 갱신하며 훑음"),
            ("순서", "단계마다 앞 단계의 경계 칸을 알아야 시작함 → 4단계가 차례로 진행되고 점수 배열을 약 6번 읽음"),
            ("결과", "B200 · 후보 128K에서 76 µs · HBM 대역폭의 약 8%만 씀 — 행렬곱도 아니고 읽기 속도로도 정해지지 않음")]
    for k, (h, s) in enumerate(rows):
        y = 498 + k * 34
        f.text(64, y, h, 15, weight=700, color=CVT)
        f.text(130, y, s, 15)
    save(f)


ALL = [z01_shapes, z02_balance, z03_read_unit, z04_outstanding, z05_concurrency, z06_copy, z08_topk]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(w in fn.__name__ for w in want):
            fn()
