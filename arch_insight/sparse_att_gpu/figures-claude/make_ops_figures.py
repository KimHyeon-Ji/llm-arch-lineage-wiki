"""연산별 정리 (../ops-claude/) 그림 — p1 ~ p5.

  python make_ops_figures.py        → 이 폴더에 전부 (*.svg · *.png, PNG는 headless Chrome 2배)
  python make_ops_figures.py p3     → 이름에 p3이 들어간 그림만

p1 = 투영 · p2 = 색인 점수 · p3 = top-k 선택 · p4 = 고른 KV 읽기 · p5 = attention 계산 (ops-claude/의 문서 번호)
  - 연산 그림 · 요소 그림 = 하드웨어 동작 입문 그림 (make_tensor_figures.py)의 사본. 단계 번호 (① ~ ⑥) 대신 연산 이름을 씀
    p1-op-proj · p2-op-index = t04 · t05의 사본 (top-k 선택 · attention 계산은 x06 · x08을 그대로 씀)
  - p4-op-gather = 고른 KV 읽기가 하는 일을 차례 5개로 나눈 그림 (04 문서 1장 · 이 문서에만 씀)
    1 행 번호 찾기 → 2 주소 계산 → 3 복사 명령 발행 → 4 행 옮기기 → 5 형식 변환 · 1 ~ 4는 고른 위치마다 반복 · 요소 A ~ D는 해당 차례 아래
    p2b-overlap · p2c-units · p3a · p3c · p4a ~ p4c · p5b = e05b ~ e08b의 사본 (p2b · p2c는 두 문서가 같이 씀)
  - p3-devices · p4-devices = 디바이스 × 요소 표 그림 (기본 동작 기준 · 칸 색 = 그 요소에서 효율적인지)
    칸 내용과 색은 디바이스별 동작 입문 (sparse-attention-device-dataflow-claude.md) 2 · 3장과 x04 한눈에 보기와 같음
  - p1-devices · p2-devices = 디바이스별 시간 막대 (이어서 읽는 시간 = 메모리 속도에 반비례 · GPU = 100%)
    p1 오른쪽 = 계산이 시간을 정하기 시작하는 쿼리 수 (BF16 계산 ÷ 메모리 속도 ÷ 2) · p2 오른쪽 = head별 점수를 합치는 곳
  - 3장의 요소별 디바이스 그림은 디바이스 문서 그림을 그대로 씀 (x24 ~ x26 top-k · x03 attention)
    고른 KV 읽기만 p4a ~ p4d-devices = x20 ~ x23의 사본 (make_device_figures.OPS · 요소 이름을 04 문서의 말로 씀)
    04 문서는 요소마다 개념 → 개념 그림 (p4a ~ p4c · p2b) → 디바이스별 그림 (p4a ~ p4d-devices) 순서
  - p4e-time-h800 = 04 문서 4장 시간 계산 그림 (H800 · 쿼리 1개 · 층 1개 · 식의 항 시간과 FlashMLA 실측 · 루프라인 값 = 행렬곱 최대치)
수치: DSA (DeepSeek-V3.2) · decode 1스텝 · 문맥 128K · 출처는 각 문서 출처 표와 같음
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_figures import (Fig, arrow, save, text_w, INK, MUTED, AXIS, BOX, BOX_E, MEM, MEM_L, CMP, CVT, IDX, IDX_L,  # noqa: E402
                          GRAY_L, GRAY_M)
from make_tensor_figures import (WHITE, BAD, BAD_L, GOOD, GOOD_L, WARN, WARN_L, MEMBAND, MEMBAND_E,  # noqa: E402
                                 title2, fac, num)
import make_tensor_figures as mt  # noqa: E402
import make_device_figures as md  # noqa: E402


# ---------------------------------------------------------------- 연산 그림 · 요소 그림 (단계 번호 대신 연산 이름)
def named(*fns):
    mt.NAMED = True
    try:
        for fn in fns:
            fn()
    finally:
        mt.NAMED = False


def p1_op():
    named(mt.t04_proj)


def p2_op():
    named(mt.t05_index)


def p_factors():
    named(*mt.FACTOR_FIGS)


# ---------------------------------------------------------------- p4 고른 KV 읽기가 하는 일 (차례 5개)
def p4_op():
    """위 = 메모리 (top-k 인덱스 · KV cache, 진한 줄 = 고른 행) · 아래 = 칩: 차례 카드 → 맡는 유닛 → 요소 A ~ D.
    카드 글은 그 차례가 하는 일만 짧게 (예시 수는 본문 1장의 접힌 예에 둠) · 1 ~ 4는 고른 행마다 반복 (점선)."""
    W = 1200
    f = Fig("p4-op-gather", W, 596)
    title2(f, "고른 KV 읽기 — top-k 인덱스로 주소를 찾아, 흩어진 KV 행을 칩으로 옮김",
           "DSA · 고른 행 2,048개 · 행 = 토큰 1개의 KV (656 B) · 빨간 글자 = 처리 시간에 영향을 주는 요소")
    # 메모리 — top-k 인덱스 · KV cache
    my0, mh = 112, 152
    f.rect(40, my0, W - 80, mh, MEMBAND, MEMBAND_E, 14, 1.5)
    f.text(60, my0 + 28, "메모리 (칩 밖)", 16, weight=700, color=MEM)
    f.text(60, my0 + 64, "top-k 인덱스 (2,048개)", 14.5, weight=700, color=IDX)
    for i in range(8):
        f.rect(60 + i * 26, my0 + 78, 22, 24, IDX_L, IDX, 4, 1.2)
    f.text(60 + 8 * 26 + 2, my0 + 96, "…", 15, "start", 700, IDX)
    kx = 330
    f.text(kx, my0 + 64, "KV cache (진한 줄 = 고른 행)", 14.5, weight=700, color=MEM)
    sel = {0: [1], 1: [4], 3: [0, 3], 4: [5], 5: [4], 6: [0], 7: [2, 5], 8: [1]}
    hot = (5, 4)
    pw, pg = 80, 11
    hx = hy = 0
    for pg_i in range(9):
        px = kx + pg_i * (pw + pg)
        f.rect(px, my0 + 76, pw, 68, WHITE, "#b9d3f3", 6, 1.2)
        for r in range(6):
            yy = my0 + 83 + r * 10
            f.rect(px + 7, yy, pw - 14, 6, MEM if r in sel.get(pg_i, []) else MEM_L, rx=2)
            if (pg_i, r) == hot:
                f.rect(px + 3, yy - 3.5, pw - 6, 13, "none", INK, 3, 1.8)
                hx, hy = px + pw / 2, yy + 9.5
    # 칩 — 차례 카드 5개 (이름 + 하는 일 두 줄)
    cy0 = 300
    f.rect(40, cy0, W - 80, 270, BOX, BOX_E, 14, 1.5)
    f.text(60, cy0 + 28, "칩", 17, weight=700)
    cw, cg, yc, ch = 196, 25, 362, 90
    xs = [60 + i * (cw + cg) for i in range(5)]
    steps = [("행 번호 찾기", "top-k 인덱스로", "KV 행 번호를 찾음"),
             ("주소 계산", "행 번호로", "메모리 주소를 계산함"),
             ("복사 명령 발행", "그 주소의 행을", "칩으로 옮기라고 명령함"),
             ("행 옮기기", "메모리의 행을", "칩 버퍼로 옮김"),
             ("형식 변환", "FP8을 BF16으로 바꿔", "attention 계산에 넘김")]
    looks = [(WHITE, GRAY_M)] * 3 + [(MEM_L, MEM), (WHITE, INK)]
    lx0, lx1 = xs[0] - 10, xs[3] + cw + 10              # 1 ~ 4 = 고른 행마다 반복
    f.rect(lx0, yc - 18, lx1 - lx0, ch + 26, "none", MUTED, 12, 1.5, "6 5")
    lab = "고른 행마다 반복 (2,048번)"
    lw = text_w(lab, 14) + 20
    lcx = (lx0 + lx1) / 2
    f.rect(lcx - lw / 2, yc - 30, lw, 24, BOX, "none", 6, 0)
    f.text(lcx, yc - 12, lab, 14, "middle", 700, MUTED)
    for i, (x, (name, a, b), (fill, stroke)) in enumerate(zip(xs, steps, looks)):
        f.rect(x, yc, cw, ch, fill, stroke, 10, 1.6)
        num(f, x + 24, yc + 25, i + 1)
        f.text(x + 42, yc + 31, name, 16.5, weight=700)
        f.text(x + 16, yc + 58, a, 13.5)
        f.text(x + 16, yc + 78, b, 13.5)
        if i < 4:
            arrow(f, x + cw + 3, yc + ch / 2, x + cw + cg - 3, yc + ch / 2, INK, 1.8)
    # 메모리에서 오는 것: top-k 인덱스 → 1 · 고른 행 → 4
    ax = xs[0] + cw / 2
    arrow(f, ax, my0 + 104, ax, yc - 3, IDX, 2.2)
    arrow(f, hx, hy, hx, yc - 3, MEM, 2.2)
    # 맡는 유닛
    ly = yc + ch + 28

    def lanebox(x0, x1, s, fill, stroke, col):
        f.rect(x0, ly, x1 - x0, 30, fill, stroke, 15, 1.5)
        f.text((x0 + x1) / 2, ly + 20, s, 14, "middle", 700, col)
    lanebox(xs[0], xs[2] + cw, "명령 발행 유닛", GRAY_L, GRAY_M, INK)
    lanebox(xs[3], xs[3] + cw, "복사 장치", WHITE, MEM, MEM)
    lanebox(xs[4], xs[4] + cw, "벡터 유닛", WHITE, INK, INK)
    # 요소 A ~ D — 시간에 영향을 주는 곳 바로 아래
    fy = ly + 62
    fac(f, xs[0], fy, "A", "명령 발행 유닛 수")
    fac(f, xs[2], fy, "B", "명령당 이동 행 수")
    fac(f, xs[3], fy, "C", "최소 읽기 단위")
    fac(f, xs[4], fy, "D", "attention 계산과의 겹침", 14.5)
    save(f)


def p4_factor_devices():
    """x20 ~ x23의 사본 p4a ~ p4d-devices (요소 이름만 04 문서의 말로 · D는 첫 칸을 GPU만)."""
    md.OPS = True
    try:
        for fn in md.FACTOR_FIGS:
            fn()
    finally:
        md.OPS = False


# ---------------------------------------------------------------- 디바이스 × 요소 표 그림
G, Y, R, N = "g", "y", "r", "n"
COL = {G: (GOOD_L, GOOD), Y: (WARN_L, WARN), R: (BAD_L, BAD), N: (BOX, BOX_E)}
LEGEND = ((G, "효율적"), (Y, "조건이 붙음"), (R, "병목이 될 수 있음"), (N, "자료 없음 · GPU와 같음"))
DEVS = [("GPU", "B200 · 기준"), ("TPU", "Ironwood"), ("Ascend", "910C"), ("Trainium2", "AWS"),
        ("Groq LPU", "1세대 · SRAM만 씀"), ("HBM 밖 메모리", "CPU 메모리 · SSD")]


def fit(s, size, w):
    """칸 폭을 넘으면 글자를 조금 줄임."""
    while text_w(s, size) > w and size > 11:
        size -= .5
    return size


def grid(name, ttl, sub, cols, data, W=1320):
    """행 = 디바이스 · 열 = 요소 (마지막 열 = 결과).
    cols = [(요소 글자 또는 None, 이름)] · data[행] = [(상태, 굵은 글, 작은 글)] · 여러 칸을 합치면 (칸 수, 상태, 굵은 글, 작은 글)."""
    lw, gap, rgap = 196, 8, 22                   # 디바이스 이름 칸 · 칸 사이 · 결과 칸 앞
    n = len(cols)
    cw = (W - 80 - lw - gap * (n - 2) - rgap) / n
    xs = [40 + lw + i * (cw + gap) + (rgap - gap if i == n - 1 else 0) for i in range(n)]
    hy, rh, rg = 136, 74, 8
    top = hy + 22
    H = top + len(DEVS) * (rh + rg) + 64
    f = Fig(name, W, H)
    title2(f, ttl, sub)
    for i, (letter, s) in enumerate(cols):
        cx = xs[i] + cw / 2
        if letter:
            size = fit(s, 16, cw - 40)
            x = cx - (32 + text_w(s, size)) / 2
            fac(f, x, hy, letter)
            f.text(x + 32, hy, s, size, "start", 700, INK)
        else:
            f.text(cx, hy, s, 16, "middle", 700, INK)
    for r, (dn, ds) in enumerate(DEVS):
        y = top + r * (rh + rg)
        f.text(44, y + 33, dn, 17, weight=700, color=MEM if r == 0 else INK)
        f.text(44, y + 55, ds, 13.5, color=MUTED)
        c = 0
        for cell in data[r]:
            span = 1
            if isinstance(cell[0], int):
                span, cell = cell[0], cell[1:]
            st, a, b = cell
            x = xs[c]
            w = xs[c + span - 1] + cw - x
            fill, stroke = COL[st]
            f.rect(x, y, w, rh, fill, stroke, 10, 1.4)
            if b:
                f.text(x + w / 2, y + 32, a, fit(a, 15, w - 18), "middle", 700)
                f.text(x + w / 2, y + 55, b, fit(b, 13.5, w - 18), "middle", 400, MUTED)
            else:
                f.text(x + w / 2, y + 43, a, fit(a, 15, w - 18), "middle", 700)
            c += span
    x, ly = 40, H - 30
    for st, s in LEGEND:
        fill, stroke = COL[st]
        f.rect(x, ly - 15, 22, 18, fill, stroke, 4, 1.4)
        f.text(x + 30, ly, s, 14.5)
        x += 30 + text_w(s, 14.5) + 28
    save(f)


def p3_devices():
    grid("p3-devices", "top-k 선택 — GPU는 세서 빨리 고르고, TPU · Ascend는 정렬이라 오래 걸림",
         "DSA · 문맥 128K (후보 131,072개 → 2,048개) · 쿼리 1개 · 디바이스마다 기본 구현 기준 · 칸 색 = 그 요소에서 효율적인지",
         [("A", "고르는 방법"), ("B", "맡는 유닛"), ("C", "한 번에 다루는 후보 수"), (None, "결과")],
         [[(G, "세기", "많아야 4번 훑음"), (G, "SM 1개가 전담", "스레드 512개가 나눠 셈"),
           (G, "131,072개를 한 번에", "합칠 일 없음"), (G, "약 76 µs", "")],
          [(R, "정렬", "비교 단계가 많음"), (G, "벡터 유닛이 전담", "TensorCore 안"),
           (N, "공개 자료 없음", ""), (R, "약 1.3 ms", "색인 점수 포함")],
          [(R, "정렬 · 병합", "비교 단계가 많음"), (R, "점수가 메모리를 거침", "행렬 코어 → 벡터 코어"),
           (Y, "구간마다 정렬한 뒤 합침", "k는 2,048까지"), (N, "공개된 시간 없음", "")],
          [(G, "전용 명령", "점수 1개에 4 cycle"), (R, "KV 읽기와 유닛을 나눠 씀", "GpSimd 코어 8개"),
           (Y, "두 번 나눠 고름", "명령 1개에 6.5만 개 미만"), (R, "약 110 µs", "계산값 · GpSimd 공유")],
          [(R, "정렬 명령 없음", "다른 명령을 엮음 (추정)"), (3, N, "공개 자료 없음", "")],
          [(4, N, "GPU와 같음", "점수는 HBM에 둠")]])


def p4_devices():
    grid("p4-devices", "고른 KV 읽기 — 기본 동작에서는 GPU만 네 요소가 모두 유리함",
         "DSA · 고른 행 2,048개 × 656 B · 기본 동작 = 하드웨어 기능을 그대로 써서 고른 행마다 복사 명령을 발행 · 칸 색 = 그 요소에서 효율적인지",
         [("A", "명령 발행 유닛 수"), ("B", "명령당 이동 행 수"), ("C", "최소 읽기 단위"), ("D", "attention 계산과의 겹침"),
          (None, "결과")],
         [[(G, "SM 32개가 나눠 발행", "SM 안에서도 스레드 32개"), (G, "4행", "복사 장치 TMA"),
           (G, "32 B", "2%만 더 읽음"), (G, "버퍼 2개로 겹침", ""), (G, "읽기가 계산 뒤에 숨음", "")],
          [(R, "스칼라 코어 1개", "2,048행을 차례로"), (R, "1행", "명령 2,048개"),
           (R, "512 B", "1.6 ~ 2.3배를 읽음"), (R, "겹쳐도 숨지 않음", "읽기가 훨씬 김"),
           (R, "명령에 약 100 µs", "추정 · 이동 시간의 약 250배")],
          [(R, "스칼라 유닛이 차례로", "코어마다 1개"), (R, "1행", "공개 커널은 2행"),
           (R, "512 B", "1.6 ~ 2.3배를 읽음"), (Y, "버퍼 여러 개로 겹침", "공개 커널"),
           (R, "흩어 읽기로 느려짐", "Huawei 커널 문서")],
          [(R, "GpSimd가 명령을 만듦", "top-k 선택과 공유"), (R, "전송마다 고정 시간", "약 1.3 µs"),
           (R, "버퍼 줄마다 2 KiB 권장", "행 1개는 그 1/3"), (Y, "버퍼 2개로 겹침", "공개 커널"),
           (R, "GpSimd가 막힐 수 있음", "AWS 문서")],
          [(Y, "컴파일러가 정한 명령", "Gather 유닛"), (N, "공개 자료 없음", ""),
           (N, "320 B 단위", "SRAM에서 읽음"), (Y, "일정을 컴파일 때 정함", "읽는 행 수가 같아서 가능"),
           (Y, "읽는 행 수가 같으면 돎", "")],
          [(2, N, "GPU와 같음", "명령은 GPU가 발행"), (R, "SSD 4 KiB", "행 1개에 6.2배"),
           (R, "왕복이 길어 미리 읽어야 함", "SSD 왕복 약 32 µs"), (R, "연결 속도가 HBM의 1 ~ 6%", "")]])


# ---------------------------------------------------------------- 디바이스별 시간 막대 (투영 · 색인 점수)
BW = {"GPU": 8.0, "TPU": 7.37, "Ascend": 3.2, "Trainium2": 2.9}     # 메모리 속도 TB/s (Ascend 910C는 910B 다이 2개로 추정)
TF = {"GPU": 2250, "TPU": 2307, "Ascend": 780, "Trainium2": 667}     # BF16 TFLOPS
HBM4 = [("GPU B200", "HBM 8 TB/s · 기준", "GPU"), ("TPU Ironwood", "HBM 7.37 TB/s", "TPU"),
        ("Ascend 910C", "HBM 약 3.2 TB/s (추정)", "Ascend"), ("Trainium2", "HBM 2.9 TB/s", "Trainium2")]
LX, LW, LEND = 330, 420, 810       # 왼쪽 막대: 시작 · 300%의 길이 · 칸 끝
RX, RW, REND = 850, 320, 1256      # 오른쪽 막대 또는 칸


def rel(d):
    """이어서 읽는 시간 (GPU = 100%) = 메모리 속도에 반비례."""
    return 100 * BW["GPU"] / BW[d]


def pct(d):
    return "100% (기준)" if d == "GPU" else f"{rel(d):.0f}%"


def q_cross(d):
    """계산이 시간을 정하기 시작하는 쿼리 수 = BF16 계산 속도 ÷ 메모리 속도 ÷ 2 (FP8 가중치 1 B마다 쿼리 1개에 계산 2번)."""
    return TF[d] / BW[d] / 2


def speed_fig(name, ttl, sub, heads, rticks, rows, legend=(), W=1320):
    """행 = 디바이스 · 왼쪽 = 메모리 속도로 정한 시간 막대 (GPU = 100%, 점선) · 오른쪽 = 막대 (rticks = (최댓값, 눈금)) 또는 칸 (None).
    rows = [(이름, 작은 글, 왼쪽, 오른쪽)] · 막대 = ("bar", 값, 글) · 칸 = ("cell", 상태, 굵은 글, 작은 글)
    · 두 열을 합친 칸 = ("span", 상태, 굵은 글, 작은 글) (오른쪽 = None)."""
    top, rh, rg = 172, 64, 10
    ys = [top + r * (rh + rg) for r in range(len(rows))]
    H = ys[-1] + rh + (62 if legend else 26)
    f = Fig(name, W, H)
    title2(f, ttl, sub)
    f.text(LX, 126, heads[0], 16, "start", 700, MEM)
    f.text(RX, 126, heads[1], 16, "start", 700, CMP if rticks else INK)
    axes = [(LX, LW, 300, (0, 100, 200, 300), "%")]
    if rticks:
        axes.append((RX, RW, rticks[0], rticks[1], "개"))
    for x0, w, vmax, ticks, u in axes:
        for t in ticks:
            x = x0 + w * t / vmax
            f.text(x, 150, f"{t}{u}" if t else "0", 13, "middle", 400, MUTED)
            f.line(x, 156, x, 162, MUTED, 1.2)
    for y in ys:
        f.rect(40, y, W - 80, rh, WHITE, BOX_E, 12, 1.3)
    last = max(r for r, row in enumerate(rows) if row[2][0] == "bar")
    gx = LX + LW / 3                                       # GPU = 100% 기준선 (막대가 있는 줄까지만)
    f.line(gx, 162, gx, ys[last] + rh, AXIS, 1.3, "5 5")
    for r, (y, (dn, ds, left, right)) in enumerate(zip(ys, rows)):
        f.text(64, y + 28, dn, 17, weight=700, color=MEM if r == 0 else INK)
        f.text(64, y + 50, ds, 13.5, color=MUTED)
        for item, x0, w, xe, vmax, color in ((left, LX, LW, LEND, 300, MEM),
                                             (right, RX, RW, REND, rticks[0] if rticks else 1, CMP)):
            if item is None:
                continue
            if item[0] == "bar":
                _, v, s = item
                bw = max(w * v / vmax, 5)
                f.rect(x0, y + 18, bw, 28, color, rx=4)
                f.text(x0 + bw + 10, y + 38, s, 15, "start", 700, INK)
                continue
            kind, st, a, b = item
            xe = REND if kind == "span" else xe
            fill, stroke = COL[st]
            f.rect(x0, y + 8, xe - x0, rh - 16, fill, stroke, 10, 1.4)
            cx = (x0 + xe) / 2
            if b:
                f.text(cx, y + 29, a, fit(a, 15, xe - x0 - 18), "middle", 700)
                f.text(cx, y + 48, b, fit(b, 13, xe - x0 - 18), "middle", 400, MUTED)
            else:
                f.text(cx, y + 38, a, fit(a, 15, xe - x0 - 18), "middle", 700)
    x, ly = 40, H - 24
    for st, s in LEGEND:
        if st in legend:
            fill, stroke = COL[st]
            f.rect(x, ly - 15, 22, 18, fill, stroke, 4, 1.4)
            f.text(x + 30, ly, s, 14.5)
            x += 30 + text_w(s, 14.5) + 28
    save(f)


def p1_devices():
    rows = [(n, s, ("bar", rel(k), pct(k)), ("bar", q_cross(k), f"약 {round(q_cross(k) / 5) * 5}개")) for n, s, k in HBM4]
    rows += [("Groq LPU", "SRAM 80 TB/s · 칩 1개 230 MB",
              ("cell", Y, "SRAM에서 읽어서 읽기는 빠름", "가중치를 칩 여러 개에 나눠 담음"), ("bar", 188 / 80 / 2, "약 1개")),
             ("HBM 밖 메모리", "CPU 메모리 · SSD", ("span", N, "GPU와 같음", "가중치는 HBM에 두고, KV만 HBM 밖에 둠"), None)]
    speed_fig("p1-devices", "투영 — 쿼리가 적으면 메모리 속도만큼 차이가 남",
              "DSA · 가중치를 이어서 읽는 행렬곱 · 오른쪽 막대보다 쿼리가 많으면 계산이 시간을 정함 (BF16 계산 · FP8 계산이면 약 2배)",
              ("쿼리가 적을 때 걸리는 시간 (GPU = 100%)", "계산이 시간을 정하기 시작하는 쿼리 수"),
              (180, (0, 50, 100, 150)), rows, (Y, N))


def p2_devices():
    where = {"GPU": (G, "같은 SM 안에서 합침", "행렬 → 벡터 유닛"),
             "TPU": (G, "같은 TensorCore 안에서 합침", "행렬 → 벡터 유닛"),
             "Ascend": (Y, "행렬 코어가 head 합까지 함", "토큰마다 점수 1개만 메모리로 넘김"),
             "Trainium2": (G, "같은 NeuronCore 안에서 합침", "행렬 → 벡터 엔진")}
    rows = [(n, s, ("bar", rel(k), "100% (약 2.5 µs)" if k == "GPU" else pct(k)), ("cell",) + where[k]) for n, s, k in HBM4]
    rows += [("Groq LPU", "SRAM 80 TB/s · 칩 1개 230 MB",
              ("span", Y, "SRAM이 빨라서 계산이 시간을 정함", "색인 키도 SRAM에 담아야 해서, 용량이 먼저 문제"), None),
             ("HBM 밖 메모리", "CPU 메모리 · SSD", ("span", N, "GPU와 같음", "색인 키는 HBM에 둠"), None)]
    speed_fig("p2-devices", "색인 점수 — 메모리 속도만큼 차이가 나고, Ascend는 head 합까지 행렬 코어가 맡음",
              "DSA · 문맥 128K · 쿼리 1개 · 색인 키 전체를 이어서 읽는 행렬곱 · 막대 = 메모리 속도로 정한 시간",
              ("색인 키 읽기 시간 (GPU = 100%)", "head별 점수를 합치는 곳"), None, rows, (G, Y, N))


def p4_time():
    """04 문서 4장 · H800 · 쿼리 1개 · 층 1개: 식의 항 (메모리 · 형식 변환 · 행렬곱) 시간과 FlashMLA 실측 시간.
    메모리 = 2,048행 × 672 B (32 B 단위로 읽음) ÷ 3,350 GB/s · 유효 대역폭 = × 0.8 (흩어 읽기 효율 80%대 · 추정)
    행렬곱 = 570 MFLOP ÷ 989 TFLOPS (루프라인 값) · 형식 변환 = 행렬곱 × 25 ÷ 34 (토큰 1개 cycle · crossover 후 · 계산값)
    실측 = 570 MFLOP ÷ 410 TFLOPS · 회색 = 고정 시간 약 12% (top-k 2,048 · 410 · 460 TFLOPS 두 점에 맞춘 추정)."""
    flop = 2048 * 2 * 128 * (576 + 512)
    t_mem = 2048 * 672 / 3.35e12 * 1e6
    t_mma = flop / 989e12 * 1e6
    t_real = flop / 410e12 * 1e6
    W, H, x0, sc = 1200, 612, 470, 390                   # 막대 시작 · 1 µs의 길이
    f = Fig("p4e-time-h800", W, H)
    title2(f, "H800 — 메모리 시간은 유효 대역폭으로 늘려도 짧고, 실측은 루프라인 값의 2.4배",
           "고른 KV 읽기 + attention 계산 · 쿼리 1개 · 층 1개 · head 128 · top-k 2,048 · 실측 = FlashMLA 410 TFLOPS (batch 128 · s_q 2)")
    rows = [(188, 54, "메모리 — 최대 대역폭", ["실제로 읽는 1.38 MB ÷ 3,350 GB/s"], t_mem, MEM, None),
            (248, 54, "메모리 — 유효 대역폭", ["흩어 읽기 효율 80%를 곱함 (추정)"], t_mem / 0.8, MEM_L, MEM),
            (308, 54, "형식 변환 (FP8 → BF16)", ["행 1개에 25 cycle · SM 2개가 나눠 맡기 전에는 50 cycle"], t_mma * 25 / 34, CVT, None),
            (368, 54, "행렬곱 — 최대치 = 루프라인 값", ["570 MFLOP ÷ 989 TFLOPS"], t_mma, CMP, None),
            (466, 70, "FlashMLA 실측", ["410 TFLOPS · 행렬곱 최대치의 41%", "회색 = 고정 시간 약 12% (추정)"], t_real, INK, None)]
    yb = rows[-1][0] + rows[-1][1]
    for t in (0, .5, 1, 1.5):
        x = x0 + sc * t
        f.text(x, 150, f"{t:.1f} µs" if t else "0", 13, "middle", 400, MUTED)
        f.line(x, 156, x, 162, MUTED, 1.2)
        f.line(x, 186, x, yb, GRAY_L, 1.2)
    f.text(64, 178, "식의 항 — 세 일은 겹쳐 돌아서, 가장 긴 항이 시간을 정함", 15, "start", 700, MUTED)
    f.text(64, 456, "실측", 15, "start", 700, MUTED)
    for y, h, name, subs, t, fill, dash in rows:
        f.rect(40, y, W - 80, h, WHITE, BOX_E, 12, 1.3)
        f.text(64, y + 24, name, 16.5, weight=700)
        for i, s in enumerate(subs):
            f.text(64, y + 44 + i * 18, s, 13, color=MUTED)
        by, bh, bw = y + (h - 26) / 2, 26, sc * t
        xr = x0 + sc * t_mma                               # 루프라인 값 = 식의 가장 긴 항 (점선)
        lab = f"{t:.2f} µs"
        if dash:
            f.rect(x0, by, bw, bh, fill, dash, 4, 1.6, "6 4")
        elif fill == INK:
            fx = sc * t * .12
            f.rect(x0, by, bw, bh, fill, rx=4)
            f.rect(x0, by, fx, bh, GRAY_M, rx=4)
            f.text(x0 + fx / 2, by + 18, "고정", 12.5, "middle", 700)
            f.text((xr + x0 + bw) / 2, by + 18, "softmax · 동기화 등 식에 없는 일도 포함", 13, "middle", 600, WHITE)
            lab += " (2.4배)"
        else:
            f.rect(x0, by, bw, bh, fill, rx=4)
        if x0 + bw < xr - 4:                               # 점선 앞에서 끝나는 막대는 값을 막대 안 오른쪽에 씀
            f.text(x0 + bw - 10, by + 19, lab, 15, "end", 700, WHITE if fill == MEM else MEM if dash else INK)
        else:
            f.text(x0 + bw + 10, by + 19, lab, 15, "start", 700)
    xr = x0 + sc * t_mma
    f.line(xr, 166, xr, yb, CMP, 1.6, "6 5")
    f.text(xr + 8, 178, "루프라인 값", 13, "start", 700, CMP)
    f.text(40, H - 26, "→ 메모리 대역폭은 peak의 80%로 잡아도 시간을 정하지 않음 · 실측에 맞추려면 계산 효율과 고정 시간을 정함",
           16.5, weight=700)
    save(f)


ALL = [p1_op, p2_op, p4_op, p_factors, p4_factor_devices, p3_devices, p4_devices, p1_devices, p2_devices, p4_time]
NAMES = {p1_op: "p1", p2_op: "p2", p4_op: "p4", p_factors: "p2b p2c p3a p3c p4a p4b p4c p5b",
         p4_factor_devices: "p4a p4b p4c p4d", p3_devices: "p3", p4_devices: "p4", p1_devices: "p1", p2_devices: "p2",
         p4_time: "p4e"}

if __name__ == "__main__":
    keys = sys.argv[1:]
    for fn in ALL:
        if not keys or any(k in fn.__name__ or k in NAMES[fn] for k in keys):
            fn()
