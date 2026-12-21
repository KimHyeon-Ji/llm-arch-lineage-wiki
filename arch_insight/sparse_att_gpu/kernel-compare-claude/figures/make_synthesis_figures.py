"""synthesis-claude.md 그림 (이름이 z로 시작).

  python make_synthesis_figures.py      → 이 폴더에 z*.svg · z*.png

수치는 종류별 그림과 같음: DSA (H800 · 410 TFLOPS · 656 B), CSA (B200 · 1,024 TFLOPS · 평균 336 B),
MSA2 (B200 FP8 스펙 · 256 B), MSA (B200 FP8 스펙 · 1,024 B), QSA (B200 BF16 스펙 · 2,048 B).
흩어 읽기 요인: MI355X aiter PR #6670 (쿼리 1개 0.22 → 128개 6.27 TB/s), SGLang PR #51976 (B200 262 → 91 µs).
공개 실측 (z04): Walker 2024 (A100 무작위 읽기) · Jain 외 2024 (embedding 조회) · Levy 2026 (H200 DSA 단순 구현) · FlashMLA dense 문서 (H800 3,000 GB/s).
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
    rows = [("동시 읽기 요청량 (쿼리 수)", "쿼리 1개 → 128개 · MI355X 실측 · 토큰마다 무작위 위치 (512 B)", [(28.5, MEM)], "28배", True),
            ("읽는 양 (KV 형식)", "BF16 → FP4 · QSA 토큰당 2,048 → 576 B (계산값)", [(3.6, MEM)], "3.6배", False),
            ("구현 (복사 여부)", "복사 후 dense → 직접 읽기 · B200 QSA 쿼리 256개 실측", [(2.9, CMP)], "2.9배", False),
            ("읽기 단위 크기 (섹터 낭비)", "모든 커널의 읽기 단위가 288 B 이상 → 버리는 바이트 0 ~ 4%", [(1.04, GRAY_M)], "1.04배 이하", False),
            ("인덱스 대기", "다음 블록의 인덱스를 미리 읽어 숨김 (DSA · MSA 커널)", [(1.0, GRAY_M)], "숨김", False)]
    hbars("z03-factors", "흩어 읽기 시간을 바꾸는 요인 — 한 가지만 바꿨을 때의 시간 차이",
          "읽기 병목인 경우 (MSA · QSA, 또는 계산이 빨라진 MLA 계열) · 실측은 GPU와 조건을 함께 적음",
          rows, 30, (0, 5, 10, 15, 20, 25, 30), lambda t: f"{t}배", lab_w=600, h_row=66)


def z04_measured():
    """흩어 읽을 때의 HBM 효율 — 공개 실측 (막대 = 그 GPU의 HBM 스펙 대비 %)."""
    groups = [
        ("연속 읽기 (비교 기준)", [
            ("dense 커널의 KV 읽기", "H800 · FlashMLA dense · 개발사 공개 수치 3,000 GB/s", 90, "90%", MEM)]),
        ("무작위 위치 읽기 실험 — GPU 전체가 최대한 많은 요청을 동시에 보냄", [
            ("한 곳에서 512 B씩", "A100 · 읽는 범위 64 GB 이하 (Walker 2024)", 84, "84%", CVT),
            ("한 곳에서 256 B씩", "A100 · 같은 조건", 74, "74%", CVT),
            ("한 곳에서 128 B씩", "A100 · 같은 조건 · 그림에서 읽은 값", 65, "65%", CVT)]),
        ("sparse attention 커널 — QSA가 선택한 KV 읽기 (읽기 단위 = 토큰 1개의 K 또는 V)", [
            ("쿼리 128개 · BF16 512 B", "MI355X · 토큰마다 무작위 위치 · 6.27 TB/s (AMD 커널 PR)", 6.27 / 8 * 100, "78%", CVT),
            ("쿼리 256개 · BF16 512 B", "B200 · 층 1개 · 문맥 32K · 직접 읽기 커널 · 5.9 TB/s (SGLang PR, 환산)", 74, "74%", CVT),
            ("쿼리 64개 · BF16 512 B", "B200 · 같은 커널 · 4.2 TB/s (환산)", 53, "53%", CVT),
            ("쿼리 128개 · FP8 256 B", "MI355X · 읽는 양은 절반인데 시간은 20%만 줄어듦 · 원인 미확인", 3.95 / 8 * 100, "49%", CVT),
            ("쿼리 1개 · BF16 512 B", "MI355X · 토큰마다 무작위 위치 · 동시 읽기 요청량이 적음 · 0.22 TB/s", 0.22 / 8 * 100, "3%", GRAY_M)]),
        ("낮게 나온 다른 값 — 원인이 밝혀진 경우", [
            ("embedding 조회 · PyTorch 기본", "A100 · 512 B 행 · SM에 warp 24개뿐 → 고치면 35% (Jain 외 2024)", 16.5, "16.5%", GRAY_M),
            ("한 곳에서 128 B씩 · 범위 78 GB", "A100 · TLB가 덮는 범위(64 GB)를 넘음 (Walker 2024)", 11, "11%", GRAY_M),
            ("DSA 단순 구현", "H200 · gather()로 복사한 뒤 attention · 같은 구현의 dense도 36% (Levy 2026)", 7.3, "7.3%", GRAY_M)]),
    ]
    HG, HR = 46, 60
    top = 150
    H = top + sum(HG + len(r) * HR for _, r in groups) + 96
    f = Fig("z04-hbm-measured", 1500, H)
    title(f, "흩어 읽을 때의 HBM 효율 — 공개 실측",
          "막대 = 그 GPU의 HBM 스펙 대비 실제 읽기 속도 (GPU가 서로 달라 비율로 비교) · 줄마다 GPU · 조건 · 출처를 적음")
    legend(f, 40, 125, [(MEM, "연속 읽기"), (CVT, "흩어 읽기"), (GRAY_M, "흩어 읽기 · 원인이 밝혀진 낮은 값")])
    X0, X1 = 700, 1340
    px = (X1 - X0) / 100
    y = top
    bot = H - 96
    for t in (0, 25, 50, 75, 100):
        f.line(X0 + t * px, top, X0 + t * px, bot, GRID, 1.2)
        f.text(X0 + t * px, bot + 24, f"{t}%", 13.5, "middle", color=MUTED)
    for g, rows in groups:
        f.text(40, y + 30, g, 17, weight=700)
        y += HG
        for nm, sb, v, end, col in rows:
            f.text(64, y + 24, nm, 16, weight=700)
            f.text(64, y + 45, sb, 13, color=MUTED)
            f.rect(X0, y + 14, max(v * px, 2), HR - 28, col, rx=4)
            f.text(X0 + max(v * px, 2) + 10, y + HR / 2 + 5, end, 15, weight=700)
            y += HR
    f.line(X0, top, X0, bot, AXIS, 1.5)
    f.text(40, bot + 60, "※ 그림에서 읽은 값 = 논문이 그래프로만 준 값을 눈금으로 읽은 것 (약 ±5%) · B200 값 = 커널 시간과 읽은 바이트로 환산한 값",
           13, color=MUTED)
    save(f)


ALL = [z01_shapes, z02_balance, z03_factors, z04_measured]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(w in fn.__name__ for w in want):
            fn()
