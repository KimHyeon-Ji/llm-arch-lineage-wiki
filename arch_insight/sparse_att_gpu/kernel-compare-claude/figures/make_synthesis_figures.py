"""synthesis-claude.md 그림 (이름이 z로 시작).

  python make_synthesis_figures.py      → 이 폴더에 z*.svg · z*.png

수치는 종류별 그림과 같음: DSA (H800 · 410 TFLOPS · 656 B), CSA (B200 · 1,024 TFLOPS · 평균 336 B),
MSA2 (B200 FP8 스펙 · 256 B), MSA (B200 FP8 스펙 · 1,024 B), QSA (B200 BF16 스펙 · 2,048 B).
흩어 읽기 요인: MI355X aiter PR #6670 (1행 0.22 → 128행 6.27 TB/s), SGLang PR #51976 (B200 262 → 91 µs).
"""
import sys

from common import *  # noqa: F401,F403

PANELS = [
    dict(name="DSA", sub="DeepSeek-V3.2 · H800", idx="T행", mode="token", sel=[1, 5, 9, 14, 19, 22], heads=128,
         chunk="656 B", unit="토큰 1개", n="2,048개", ratio="계산이 읽기의 3.5배", verdict=("계산이 김", IDX_L)),
    dict(name="CSA", sub="DeepSeek-V4.1 · B200", idx="T/4행", mode="token", sel=[2, 7, 13, 19], window=True, heads=64,
         chunk="288 · 528 B", unit="압축 엔트리 1개", n="512개 + 창 128", ratio="계산이 읽기의 3.0배", verdict=("계산이 김", IDX_L)),
    dict(name="MSA2", sub="MiniMax-M4 · 논문만", idx="T/4행", mode="block", heads=128,
         chunk="4 KiB", unit="16토큰 블록", n="128블록", ratio="비슷함 (스펙 기준)", verdict=("비슷함", CVT_L)),
    dict(name="MSA", sub="MiniMax-M3 · B200", idx="T행", mode="block", heads=16,
         chunk="9 ~ 16 KiB", unit="128토큰 블록의 K 또는 V", n="KV head마다 16블록", ratio="읽기가 계산의 18배",
         verdict=("읽기가 김", CMP_L)),
    dict(name="QSA", sub="Qwen3.8 · B200", idx="T/4행", mode="token", sel=[0, 3, 6, 8, 11, 15, 17, 20, 23], heads=12,
         chunk="512 B", unit="토큰 1개의 K 또는 V", n="2,051개", ratio="읽기가 계산의 23배", verdict=("읽기가 김", CMP_L)),
]


def z01_shapes():
    W, G = 268, 20
    f = Fig("z01-shapes", 1500, 815)
    title(f, "종류별 읽는 모양 — 덩어리 크기와 KV를 같이 쓰는 q head 수가 다름",
          "decode 1스텝 · 층 1개 · 쿼리 토큰 1개 · 칸 수는 줄여 그림 · 왼쪽일수록 계산이 길고, 오른쪽일수록 읽기가 김")
    legend(f, 40, 125, [(IDX, "색인 키 (전부 · 연속 읽기)"), (MEM, "고른 KV (진한 칸만 읽음)"), (WIN, "최근 창 (원본)"),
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
        f.text(x + 22, by, "덩어리", 13, weight=600, color=MUTED)
        f.text(x + 22, by + 28, p["chunk"], 21, weight=700)
        f.text(x + 22, by + 50, p["unit"], 13, color=MUTED)
        f.text(x + 22, by + 82, "읽는 수", 13, weight=600, color=MUTED)
        f.text(x + 22, by + 106, p["n"], 16, weight=700)
        f.text(x + 22, by + 130, p["ratio"], 14, weight=600, color=AXIS)
        pill(f, x + 22, by + 174, p["verdict"][0], p["verdict"][1], size=15)
    save(f)


def z02_balance():
    rows = [("DSA", "H800 · 실제 성능 410 TFLOPS 기준", 100, 29, "HBM이 29%만 일함", "흩어 읽기가 느려져도 속도 그대로"),
            ("CSA", "B200 · 공개 최대 1,024 TFLOPS 기준", 100, 33, "HBM이 33%만 일함", "흩어 읽기가 느려져도 속도 그대로"),
            ("MSA2", "B200 · FP8 스펙 기준 (실제 계산은 더 김)", 80, 100, "거의 같음", "효율이 떨어지면 바로 느려짐"),
            ("MSA", "B200 · FP8 스펙 기준", 6, 100, "읽기가 속도를 정함", "블록이 커서 흩어짐 손해는 작음"),
            ("QSA", "B200 · BF16 스펙 기준", 4, 100, "읽기가 속도를 정함", "동시에 읽는 행 수에 민감")]
    H = 150 + len(rows) * 116 + 50
    f = Fig("z02-balance", 1500, H)
    title(f, "덩어리 1개의 계산 시간과 읽기 시간 — 긴 쪽 = 100%",
          "요청 1개 · 쿼리 토큰 1개 · 읽기: HBM 스펙 (H800 3,350 GB/s · B200 8,000 GB/s) · MSA · QSA · MSA2의 계산은 스펙으로 셈 (실제보다 짧음)")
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
    rows = [("동시에 읽는 행 수", "1행 → 128행 · MI355X 실측 · 토큰마다 무작위 위치 (512 B)", [(28.5, MEM)], "28배", True),
            ("읽는 양 (KV 형식)", "BF16 → FP4 · QSA 토큰당 2,048 → 576 B (계산값)", [(3.6, MEM)], "3.6배", False),
            ("구현 (복사 여부)", "복사 후 dense → 제자리 읽기 · B200 QSA 256행 실측", [(2.9, CMP)], "2.9배", False),
            ("덩어리 크기 (섹터 낭비)", "모든 커널의 덩어리가 288 B 이상 → 버리는 바이트 0 ~ 4%", [(1.04, GRAY_M)], "1.04배 이하", False),
            ("인덱스 대기", "다음 블록의 인덱스를 미리 읽어 숨김 (DSA · MSA 커널)", [(1.0, GRAY_M)], "숨김", False)]
    hbars("z03-factors", "흩어 읽기 시간을 바꾸는 요인 — 한 가지만 바꿨을 때의 시간 차이",
          "읽기가 속도를 정하는 경우 (MSA · QSA, 또는 계산이 짧아진 MLA 계열) · 실측은 GPU와 조건을 함께 적음",
          rows, 30, (0, 5, 10, 15, 20, 25, 30), lambda t: f"{t}배", lab_w=600, h_row=66)


ALL = [z01_shapes, z02_balance, z03_factors]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(w in fn.__name__ for w in want):
            fn()
