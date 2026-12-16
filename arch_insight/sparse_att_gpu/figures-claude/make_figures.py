"""sparse-kv-gpu-study-claude.md 그림.

  python make_figures.py            → 이 폴더에 *.svg · *.png (PNG는 headless Chrome 2배)
  python make_figures.py f05 f07    → 이름에 f05 · f07이 들어간 그림만

양식은 dataflow-claude/report/make_report.py와 같음 (SVG 직접 작성, Noto Sans KR, 둥근 카드).
수치 출처는 본문 각 절과 같음 (FlashMLA 문서 · 코드 ba89a34, FlashInfer 논문). 계산값은 calc()에서 만듦.
"""
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CHROME = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
          r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
BROWSER = next((c for c in CHROME if os.path.exists(c)), None)

FONT = "'Noto Sans KR','Malgun Gothic',sans-serif"
INK, MUTED, AXIS, GRID = "#2b2f3a", "#6b7080", "#9aa0b0", "#e6e8f1"
BOX, BOX_E = "#f6f7fb", "#dfe2ec"
MEM, MEM_L = "#2a78d6", "#dceafb"      # 메모리 · 읽기
CMP, CMP_L = "#eb6834", "#fde5da"      # 계산 (tensor core)
IDX, IDX_L = "#1baf7a", "#d6f3e8"      # 인덱스
CVT, CVT_L = "#eda100", "#fdf0cc"      # FP8 → BF16 변환
GRAY_L, GRAY_M = "#e9eaef", "#c9ccd6"


# ---------------------------------------------------------------- 수치 (본문 3.1 · 부록과 같음)
def calc():
    sm, clk, hbm = 132, 1.83e9, 3.35e12            # H800: SM 수 · 클록(문서 기준) · HBM 대역폭
    mma = 64 * (576 + 512) * 2 / 4096              # head 64개, 토큰 1개, SM당 4,096 FLOP/clk (문서)
    deq = (1 / 64 + 1 / 64 + 1 / 16 + 1 / 256) * 512   # 문서의 변환 cycle
    b_per_clk = hbm / sm / clk                     # SM 1개 몫의 HBM 바이트/cycle
    rd = 656 / 2 / b_per_clk                       # CTA 1개가 토큰 1개당 읽는 양 = 행의 절반
    rd_h200 = rd * 3.35 / 4.8
    sectors = math.ceil((16 + 656) / 32)           # 행 시작이 섹터 경계에서 16 B 어긋난 경우도 21개
    return dict(mma=mma, deq=deq, deq2=deq / 2, b_per_clk=b_per_clk, rd=rd, rd_h200=rd_h200,
                thr=rd / mma, thr_h200=rd_h200 / mma, sectors=sectors, waste=(sectors * 32 - 656) / (sectors * 32))


# ---------------------------------------------------------------- SVG 도구
def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text_w(s, size):
    return sum(size if ord(c) > 0x2000 else size * 0.56 for c in s)


class Fig:
    def __init__(self, name, w, h):
        self.name, self.w, self.h, self.o = name, w, h, []

    def raw(self, s):
        self.o.append(s)

    def rect(self, x, y, w, h, fill, stroke="none", rx=10, sw=1.5, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.raw(f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{max(h, 0):.1f}" rx="{rx}" '
                 f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def text(self, x, y, s, size=18, anchor="start", weight=400, color=INK):
        self.raw(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" text-anchor="{anchor}" '
                 f'font-weight="{weight}" fill="{color}">{esc(s)}</text>')

    def lines(self, x, y, rows, size=17, gap=None, anchor="start", weight=400, color=INK):
        gap = gap or size * 1.5
        for i, r in enumerate(rows):
            self.text(x, y + i * gap, r, size, anchor, weight, color)

    def line(self, x1, y1, x2, y2, color=AXIS, sw=1.5, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.raw(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
                 f'stroke-width="{sw}" stroke-linecap="round"{d}/>')

    def svg(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" '
                f'height="{self.h}"><rect width="100%" height="100%" fill="#ffffff"/>' + "".join(self.o) + "</svg>")


def arrow(f, x1, y1, x2, y2, color=AXIS, sw=2.2, dash=None):
    a = math.atan2(y2 - y1, x2 - x1)
    hl = 10 + sw * 1.2
    bx, by = x2 - hl * 0.8 * math.cos(a), y2 - hl * 0.8 * math.sin(a)
    f.line(x1, y1, bx, by, color, sw, dash)
    p = [(x2, y2), (x2 - hl * math.cos(a - 0.42), y2 - hl * math.sin(a - 0.42)),
         (x2 - hl * math.cos(a + 0.42), y2 - hl * math.sin(a + 0.42))]
    f.raw('<polygon points="' + " ".join(f"{px:.1f},{py:.1f}" for px, py in p) + f'" fill="{color}"/>')


def pill(f, x, y, s, fill=GRAY_L, color=INK, size=16, anchor="start", weight=600, pad=12):
    """y = 글자 기준선. 폭은 글자 길이로."""
    w = text_w(s, size) + pad * 2
    x0 = x if anchor == "start" else x - w / 2 if anchor == "middle" else x - w
    f.rect(x0, y - size - 5, w, size + 14, fill, rx=(size + 14) / 2)
    f.text(x0 + w / 2, y, s, size, "middle", weight, color)
    return w


def card(f, x, y, w, h, fill=BOX, stroke=BOX_E, bar=None):
    f.rect(x, y, w, h, fill, stroke, 14, 1.5)
    if bar:
        f.raw(f'<path d="M{x + 14:.1f},{y:.1f} h{w - 28:.1f} a14,14 0 0 1 14,14 v0 h{-w:.1f} v0 '
              f'a14,14 0 0 1 14,-14 z" fill="{bar}"/>')


def title(f, t, sub=None):
    f.text(40, 46, t, 26, weight=700)
    if sub:
        f.text(40, 80, sub, 17, color=MUTED)


def takeaway(f, y, t):
    f.text(40, y, "→ " + t, 19, weight=700)


def save(f):
    with open(os.path.join(HERE, f.name + ".svg"), "w", encoding="utf-8") as fh:
        fh.write(f.svg())
    if BROWSER:
        with tempfile.TemporaryDirectory() as td:
            html = os.path.join(td, "fig.html")
            with open(html, "w", encoding="utf-8") as fh:
                fh.write(f'<html><body style="margin:0;background:#fff">{f.svg()}</body></html>')
            subprocess.run([BROWSER, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                            "--force-device-scale-factor=2", f"--window-size={f.w},{f.h}",
                            f"--screenshot={os.path.join(HERE, f.name + '.png')}", "file:///" + html.replace("\\", "/")],
                           check=False, capture_output=True, timeout=120)
    print("ok", f.name)


# ---------------------------------------------------------------- 1. 기초
def f01_path():
    f = Fig("f01-data-path", 1500, 520)
    title(f, "KV가 HBM에서 계산 유닛까지 오는 길", "H800 · H100 기준. 오른쪽으로 갈수록 작고 빠름")
    # HBM
    card(f, 40, 120, 290, 300, MEM_L, "#b9d3f3")
    f.text(185, 175, "HBM", 30, "middle", 700)
    f.lines(185, 215, ["KV cache가 있는 곳"], 17, anchor="middle", color=MUTED)
    pill(f, 185, 290, "80 GB", "#ffffff", anchor="middle")
    pill(f, 185, 340, "3.35 TB/s", "#ffffff", anchor="middle")
    # L2
    card(f, 420, 170, 240, 200, BOX, BOX_E)
    f.text(540, 225, "L2 캐시", 26, "middle", 700)
    f.lines(540, 262, ["SM 전체가 같이 씀"], 17, anchor="middle", color=MUTED)
    pill(f, 540, 330, "50 MB", "#ffffff", anchor="middle")
    arrow(f, 334, 270, 414, 270, MEM, 3)
    f.text(374, 300, "32 B 섹터", 15, "middle", color=MEM, weight=600)
    # SM
    card(f, 750, 110, 710, 330, "#ffffff", "#c9ccd6")
    f.text(775, 148, "SM", 24, weight=700)
    f.text(820, 148, "(132개 중 1개 · CTA 1개가 SM 1개를 씀)", 16, color=MUTED)
    # 레지스터 · shared memory
    f.rect(780, 175, 300, 105, MEM_L, "none", 10)
    f.text(800, 210, "레지스터", 20, weight=700)
    f.lines(800, 240, ["스레드마다 따로 가진 값", "SM당 32-bit × 65,536개"], 15, color=INK, gap=22)
    f.rect(780, 305, 300, 110, MEM_L, "none", 10)
    f.text(800, 340, "shared memory", 20, weight=700)
    f.lines(800, 370, ["SM 안의 작업 공간", "읽어 온 KV 행을 모아 둠"], 15, color=INK, gap=22)
    # 계산 유닛
    f.rect(1160, 175, 270, 105, CVT_L, "none", 10)
    f.text(1180, 210, "CUDA core", 20, weight=700)
    f.lines(1180, 240, ["일반 연산", "FP8→BF16 변환 · softmax"], 15, gap=22)
    f.rect(1160, 305, 270, 110, CMP_L, "none", 10)
    f.text(1180, 340, "tensor core", 20, weight=700)
    f.lines(1180, 370, ["행렬곱 전용", "QKᵀ · PV"], 15, gap=22)
    arrow(f, 1084, 228, 1154, 228, AXIS, 2.2)
    arrow(f, 1084, 360, 1154, 360, AXIS, 2.2)
    arrow(f, 930, 284, 930, 301, AXIS, 2)
    # L2 → SM 두 길
    arrow(f, 664, 230, 774, 228, MEM, 3)
    arrow(f, 664, 320, 774, 358, MEM, 3)
    f.text(700, 212, "스레드 load", 14, "middle", color=MEM, weight=600)
    f.text(700, 372, "LDGSTS · TMA", 14, "middle", color=MEM, weight=600)
    takeaway(f, 490, "KV는 HBM → L2 → (레지스터 또는 shared memory) 순서로 오고, 계산은 SM 안에서 함")
    save(f)


def _strip(f, x, y, n, cw, h=34):
    for i in range(n):
        f.rect(x + i * cw, y, cw - 2, h, "#ffffff", GRAY_M, 3, 1)


def f02_sector():
    f = Fig("f02-warp-sector", 1500, 620)
    title(f, "warp의 load 명령 1번이 섹터 몇 개가 되나",
          "스레드 32개(lane)가 동시에 주소를 냄 → 하드웨어가 32 B 단위(섹터)로 묶어 요청함")
    X, CW = 520, 30          # 섹터 칸 시작 · 폭 (칸 1개 = 32 B)
    rows = [(140, "① 이어진 128 B", "lane마다 4 B, 빈틈 없이 붙어 있음"),
            (300, "② 32곳에 흩어진 4 B", "lane마다 4 B, 모두 다른 곳"),
            (460, "③ FlashMLA sparse", "토큰 8개에서 64 B씩 (lane 4개 × 16 B)")]
    for y, h1, h2 in rows:
        card(f, 40, y - 20, 1420, 138, BOX, BOX_E)
        f.text(64, y + 22, h1, 21, weight=700)
        f.text(64, y + 52, h2, 16, color=MUTED)
    # ① 섹터 4개 꽉 참
    y = 140 + 12
    _strip(f, X, y, 28, CW)
    for i in range(4):
        f.rect(X + (6 + i) * CW, y, CW - 2, 34, MEM, "none", 3)
    f.text(X, y + 62, "칸 1개 = 섹터 32 B", 14, color=MUTED)
    pill(f, 1440, y + 66, "섹터 4개 = 128 B · 낭비 없음", MEM_L, anchor="end")
    # ② 섹터 32개에 4 B씩
    y = 300 + 12
    for i in range(28):
        f.rect(X + i * CW, y, CW - 2, 34, MEM_L, MEM, 3, 1)
        f.rect(X + i * CW + 11, y + 4, 6, 26, MEM, "none", 1)
    f.text(X + 28 * CW + 8, y + 23, "…", 18, color=MUTED)
    f.text(X, y + 62, "칸마다 4 B만 쓰고 나머지 28 B는 버림", 14, color=MUTED)
    pill(f, 1440, y + 66, "섹터 32개 = 1,024 B 요청 · 쓸모 128 B (12.5%)", GRAY_L, anchor="end")
    # ③ 64 B 덩어리 8개, 일부는 16 B 어긋남
    y = 460 + 12
    _strip(f, X, y, 28, CW)
    starts = [(0, 0), (3, 16), (7, 0), (10, 16), (14, 0), (17, 16), (21, 0), (24, 16)]
    for s0, off in starts:
        nsec = 3 if off else 2
        f.rect(X + s0 * CW, y, nsec * CW - 2, 34, MEM_L, MEM, 3, 1)
        f.rect(X + s0 * CW + off / 32 * CW, y + 4, 2 * CW - 2, 26, MEM, "none", 2)
    f.text(X + 1 * CW, y - 8, "경계에 맞음 → 2칸", 13, "middle", color=MUTED)
    f.text(X + 11.5 * CW, y - 8, "16 B 어긋남 → 3칸", 13, "middle", color=MUTED)
    f.text(X, y + 62, "진한 부분 = 실제로 쓰는 64 B · 연한 칸 = 같이 읽히는 섹터", 14, color=MUTED)
    pill(f, 1440, y + 66, "섹터 16~24개 · 쓸모 512 B", MEM_L, anchor="end")
    save(f)


def _mem_rows(f, x, y, w, n, rh, hi=(), fill=GRAY_L, hfill=MEM):
    for i in range(n):
        f.rect(x, y + i * rh, w, rh - 3, hfill if i in hi else fill, "none", 3)


def f03_copy():
    f = Fig("f03-copy-methods", 1500, 640)
    title(f, "global memory → shared memory로 옮기는 방법 3가지",
          "흩어진 KV 행을 모을 수 있는지가 핵심 차이")
    cols = [("스레드 load", "ld.global → 레지스터 → shared memory", [2, 7, 11, 16],
             ["스레드마다 주소를 따로 계산", "값이 레지스터를 거침 → 변환 같은 가공 가능"],
             "흩어진 행: 가능", MEM_L, "쓰는 곳: FlashMLA sparse (Hopper)"),
            ("LDGSTS (cp.async)", "global → shared memory 바로 (Ampere부터)", [1, 6, 12, 15],
             ["스레드마다 주소를 따로 지정", "레지스터를 거치지 않고 비동기로 복사"],
             "흩어진 행: 가능", MEM_L, "쓰는 곳: FlashInfer sparse"),
            ("TMA", "global → shared memory 타일 통째 (Hopper부터)", list(range(4, 12)),
             ["스레드 1개가 명령 1개로 사각 타일 복사", "규칙적인 간격(stride)의 타일만 가능"],
             "흩어진 행: 불가 (Hopper)", GRAY_L, "쓰는 곳: dense 커널 (FlashMLA dense · FA3)")]
    for i, (h, sub, hi, bl, ok, okc, use) in enumerate(cols):
        x = 40 + i * 480
        card(f, x, 110, 460, 470, BOX, BOX_E)
        f.text(x + 24, 152, h, 23, weight=700)
        f.text(x + 24, 180, sub, 14.5, color=MUTED)
        # 그림: global memory 행 20개 → shared memory
        f.text(x + 24, 214, "global memory", 13, color=MUTED)
        _mem_rows(f, x + 24, 222, 150, 20, 9.5, set(hi))
        f.text(x + 300, 214, "shared memory", 13, color=MUTED)
        f.rect(x + 300, 222, 130, 190 - 3, "#ffffff", MEM, 8, 1.5)
        k = len(hi)
        for j in range(k):
            f.rect(x + 308, 230 + j * (172 / k), 114, 172 / k - 4, MEM, "none", 3)
        if i < 2:
            for j, r in enumerate(hi):
                arrow(f, x + 178, 222 + r * 9.5 + 4, x + 294, 230 + j * 43 + 18, MEM, 1.6)
            if i == 0:
                f.rect(x + 214, 300, 46, 40, CVT_L, CVT, 6, 1.2)
                f.text(x + 237, 326, "REG", 12, "middle", weight=700)
        else:
            arrow(f, x + 178, 222 + 8 * 9.5, x + 294, 318, MEM, 4)
            f.text(x + 236, 300, "명령 1개", 13, "middle", color=MEM, weight=600)
        f.lines(x + 24, 448, ["· " + b for b in bl], 16, gap=26)
        pill(f, x + 24, 530, ok, okc)
        f.text(x + 24, 566, use, 14.5, color=MUTED)
    takeaway(f, 618, "Hopper의 TMA는 고정 간격 타일만 옮김 → 흩어진 KV 행은 스레드가 직접 읽음 (Blackwell은 TMA gather4로 4행씩 가능)")
    save(f)


def _timeline(f, y0, rows, unit, x0=300, gap=70, bh=44):
    """rows = [(이름, 색, 연한색, [(시작, 길이, 글자, 강조), ...])]"""
    for r, (nm, c, cl, segs) in enumerate(rows):
        y = y0 + r * gap
        f.text(x0 - 20, y + bh / 2 + 6, nm, 17, "end", 600)
        for s, ln, s_txt, hl in segs:
            f.rect(x0 + s * unit, y, ln * unit - 6, bh, c if hl else cl, c, 8, 1.2)
            f.text(x0 + s * unit + (ln * unit - 6) / 2, y + bh / 2 + 6, s_txt, 15, "middle", 600,
                   "#ffffff" if hl else INK)


def f04_pipeline():
    f = Fig("f04-producer-consumer", 1500, 400)
    title(f, "읽기와 계산을 겹치는 구조 — producer · consumer",
          "읽기 담당 warp가 다음 블록을 버퍼에 채우는 동안, 계산 담당 warp는 이미 채워진 버퍼를 계산")
    U = 140
    _timeline(f, 130, [
        ("읽기 담당 warp", MEM, MEM_L, [(0, 1.6, "블록 1 → 버퍼 A", False), (2, 1.6, "블록 2 → 버퍼 B", False),
                                       (4, 1.6, "블록 3 → 버퍼 A", False), (6, 1.6, "블록 4 → 버퍼 B", False)]),
        ("계산 담당 warp", CMP, CMP_L, [(2, 2, "블록 1 계산 (A)", False), (4, 2, "블록 2 계산 (B)", False),
                                       (6, 2, "블록 3 계산 (A)", False)])], U)
    for k in range(3):
        arrow(f, 300 + (1.6 + 2 * k) * U - 6, 176, 300 + (2 + 2 * k) * U + 8, 198, AXIS, 1.6, "4 3")
    f.line(300, 290, 300 + 8.2 * U, 290, AXIS, 1.5)
    arrow(f, 300 + 8 * U, 290, 300 + 8.3 * U, 290, AXIS, 1.5)
    f.text(300 + 8.3 * U, 318, "시간", 15, "end", color=MUTED)
    takeaway(f, 362, "읽기가 계산보다 빨리 끝나면 읽기 시간은 계산 뒤에 숨음 · 읽기가 더 길면 계산이 기다림")
    save(f)


# ---------------------------------------------------------------- 2. FlashMLA sparse decode
def f05_kvrow():
    f = Fig("f05-index-kvrow", 1500, 620)
    title(f, "커널 입력 — top-k 인덱스와 KV 행",
          "DeepSeek-V3.2 FP8 KV cache · page 1개 = 토큰 64개 · 토큰 1개 = 656 B 행")
    # 인덱스
    card(f, 40, 110, 250, 370, IDX_L, "#a9e3cc")
    f.text(64, 148, "top-k 인덱스", 21, weight=700)
    f.text(64, 174, "query 1개당 2,048개", 15, color=MUTED)
    idx = ["17", "902", "4,163", "−1", "…"]
    ys = []
    for i, s in enumerate(idx):
        yy = 200 + i * 52
        f.rect(64, yy, 200, 40, "#ffffff", IDX, 8, 1.5)
        f.text(164, yy + 27, s, 19, "middle", 700)
        ys.append(yy + 20)
    # KV 버퍼 page
    pages = [(0, 17), (14, 6), (65, 3)]
    px, pw = 470, 300
    f.text(px, 128, "KV 버퍼 (HBM)", 17, weight=700)
    for j, (pno, row) in enumerate(pages):
        py = 145 + j * 115
        f.rect(px, py, pw, 96, "#ffffff", GRAY_M, 8, 1.2)
        f.text(px + pw + 14, py + 30, f"page {pno}", 16, weight=600)
        f.text(px + pw + 14, py + 54, "토큰 64개", 14, color=MUTED)
        for r in range(16):
            f.rect(px + 8, py + 6 + r * 5.25, pw - 16, 3.6, GRAY_L, "none", 1)
        rr = row * 16 // 64
        f.rect(px + 8, py + 6 + rr * 5.25 - 1, pw - 16, 6, MEM, "none", 2)
        arrow(f, 268, ys[j], px - 6, py + 6 + rr * 5.25 + 2, IDX, 2)
    f.text(px + pw / 2, 497, "⋮", 22, "middle", color=MUTED)
    f.text(40, 512, "−1 = 빈 자리 (고를 토큰이 2,048개보다 적을 때) → 값을 0으로 채우고 softmax에서 뺌", 15, color=MUTED)
    # 주소 계산식
    card(f, 900, 110, 560, 190, BOX, BOX_E)
    f.text(924, 148, "주소 계산", 19, weight=700)
    f.lines(924, 184, ["인덱스 = page 번호 × 64 + page 안 위치",
                       "예) 4,163 = 65 × 64 + 3",
                       "주소 = KV 시작 + 65 × 41,984 B + 3 × 656 B"], 16, gap=30)
    f.text(924, 284, "page 간격 41,984 B = 64행 × 656 B · block table 조회 없음", 13.5, color=MUTED)
    # 행 구조
    f.text(900, 352, "토큰 1개의 행 (656 B)", 19, weight=700)
    x, y, sc = 900, 372, 540 / 656
    segs = [(512, "FP8 512 B", "값 512개 (NoPE)", MEM), (16, "", "", CVT), (128, "BF16 128 B", "RoPE 64개", IDX)]
    for nb, s1, s2, c in segs:
        w = nb * sc
        f.rect(x, y, w - 2, 56, c, "none", 4)
        if s1:
            f.text(x + w / 2, y + 34, s1, 15, "middle", 700, "#ffffff" if c == MEM else INK)
            f.text(x + w / 2, y + 82, s2, 14, "middle", color=MUTED)
        x += w
    arrow(f, 900 + 520 * sc + 6, y + 108, 900 + 520 * sc, y + 60, CVT, 1.6)
    f.text(900 + 520 * sc - 30, y + 128, "scale 16 B (FP32 4개, 값 128개마다 1개)", 14, "middle", color=MUTED)
    takeaway(f, 584, "인덱스 하나 = 흩어진 656 B 행 하나 · 커널은 인덱스로 주소를 바로 계산해 그 행만 읽음")
    save(f)


def f06_cta():
    f = Fig("f06-cta-roles", 1500, 580)
    title(f, "커널 구성 — CTA 2개가 한 쌍(cluster), CTA마다 warpgroup 3개",
          "head 128개일 때. CTA 1개 = SM 1개 = head 64개 · warpgroup 1개 = warp 4개 = 스레드 128개")
    for k in range(2):
        x = 40 + k * 740
        card(f, x, 110, 680, 400, "#ffffff", "#c9ccd6")
        f.text(x + 24, 148, f"CTA {k}", 22, weight=700)
        f.text(x + 110, 148, f"head {64 * k}~{64 * k + 63} · SM 1개", 16, color=MUTED)
        rows = [("WG2 · 읽기 · 변환", "레지스터 152개", ["인덱스 읽기 → 행 읽기 → FP8→BF16 변환",
                                                    f"블록(64토큰) 중 {32 * k}~{32 * k + 31}번 토큰 담당"], MEM_L, MEM),
                ("WG0 · 계산", "레지스터 192개", ["QKᵀ → softmax", "→ PV 왼쪽 절반 (출력 256차원)"], CMP_L, CMP),
                ("WG1 · 계산", "레지스터 160개", ["PV 오른쪽 절반 (출력 256차원)", "softmax 결과는 WG0에서 받음"], CMP_L, CMP)]
        for r, (h, reg, bl, fill, c) in enumerate(rows):
            y = 170 + r * 110
            f.rect(x + 24, y, 400, 96, fill, "none", 10)
            f.rect(x + 24, y, 8, 96, c, "none", 3)
            f.text(x + 46, y + 32, h, 18, weight=700)
            f.text(x + 410, y + 32, reg, 14, "end", color=MUTED)
            f.lines(x + 46, y + 60, bl, 15, gap=23)
        f.rect(x + 448, 170, 208, 316, BOX, BOX_E, 10)
        f.text(x + 552, 202, "shared memory", 16, "middle", 700)
        for b in range(2):
            f.rect(x + 466, 222 + b * 92, 172, 78, MEM_L, MEM, 8, 1.2)
            f.text(x + 552, 256 + b * 92, f"KV 버퍼 {b}", 16, "middle", 700)
            f.text(x + 552, 280 + b * 92, "64토큰 · BF16", 13.5, "middle", color=MUTED)
        f.rect(x + 466, 410, 172, 56, GRAY_L, "none", 8)
        f.text(x + 552, 444, "Q (head 64개)", 15, "middle", 600)
        arrow(f, x + 424, 218, x + 462, 250, MEM, 2)
    arrow(f, 700, 300, 800, 300, CVT, 3)
    arrow(f, 800, 336, 700, 336, CVT, 3)
    f.text(750, 286, "변환한 행", 13, "middle", color=MUTED)
    f.text(750, 366, "서로 교환", 13, "middle", color=MUTED)
    takeaway(f, 552, "읽기 담당 1개 + 계산 담당 2개 · 각 CTA가 블록의 절반을 읽고 변환해서 상대 CTA에도 넘겨 줌")
    save(f)


def f07_lanes():
    c = calc()
    f = Fig("f07-lane-map", 1500, 700)
    title(f, "행을 읽는 방법 — warp 명령 1번 = 토큰 8개 × 64 B",
          "읽기 담당 warp 4개가 32토큰을 나눔 (warp 0 = 토큰 0~7, warp 1 = 8~15 …) · lane 4개가 토큰 1개를 맡음")
    # warp 0 lane 격자 4 × 8
    gx, gy, cw, ch = 220, 170, 66, 50
    f.text(40, 140, "warp 0의 lane 32개", 19, weight=700)
    for t in range(8):
        f.text(gx + t * cw + cw / 2, gy - 12, f"토큰 {t}", 14, "middle", 600, MUTED)
    f.text(gx - 14, gy - 12, "64 B 안 위치", 13, "end", 600, MUTED)
    for r in range(4):
        f.text(gx - 14, gy + r * ch + 32, f"{16 * r}~{16 * r + 15} B", 15, "end", 600, MUTED)
        for t in range(8):
            lane = 8 * r + t
            hl = t == 0
            f.rect(gx + t * cw, gy + r * ch, cw - 6, ch - 6, MEM if hl else MEM_L, "none", 6)
            f.text(gx + t * cw + (cw - 6) / 2, gy + r * ch + 29, f"lane {lane}", 13, "middle", 600,
                   "#ffffff" if hl else INK)
    f.lines(40, 410, ["· 같은 열(토큰)의 lane 4개가 64 B를 16 B씩 나눠 읽음",
                      "· 한 명령으로 토큰 8개를 동시에 읽음",
                      "· 위치를 64 B씩 옮겨 가며 8번 → FP8 512 B 완료",
                      "· warp 4개 × 명령 11번 = 44번으로 32토큰을 읽음"], 16, gap=28)
    # 토큰 0의 행 656 B
    x0, y0, sc = 790, 170, 660 / 656
    f.text(x0, 140, "토큰 0의 행 656 B — 명령 순서", 19, weight=700)
    for k in range(8):
        f.rect(x0 + k * 64 * sc, y0, 64 * sc - 2, 50, MEM if k == 0 else MEM_L, "none", 4)
        f.text(x0 + k * 64 * sc + 32 * sc, y0 + 31, f"{k + 1}", 15, "middle", 700, "#ffffff" if k == 0 else INK)
    f.rect(x0 + 512 * sc, y0, 16 * sc - 2, 50, CVT, "none", 3)
    for k in range(2):
        f.rect(x0 + (528 + 64 * k) * sc, y0, 64 * sc - 2, 50, IDX_L, "none", 4)
        f.text(x0 + (528 + 64 * k + 32) * sc, y0 + 31, f"{10 + k}", 15, "middle", 700)
    f.text(x0 + 256 * sc, y0 + 78, "FP8 값 512 B: 명령 1~8", 14, "middle", color=MUTED)
    f.text(x0 + 592 * sc, y0 + 78, "9 scale · 10~11 RoPE", 14, "middle", color=MUTED)
    # 섹터 눈금
    y1 = 330
    f.text(x0, y1 - 12, "같은 행을 32 B 섹터로 본 모습 (행 시작이 16 B 어긋난 경우)", 15, color=MUTED)
    for s in range(c["sectors"]):
        f.rect(x0 + s * 32 * sc - 16 * sc, y1, 32 * sc - 2, 34, "#ffffff", GRAY_M, 3, 1)
    f.rect(x0, y1 + 6, 656 * sc, 22, MEM_L, "none", 2)
    pill(f, x0, y1 + 86, f"섹터 {c['sectors']}개 = {c['sectors'] * 32} B · 낭비 16 B ({c['waste']:.1%})", MEM_L)
    card(f, 790, 470, 670, 150, BOX, BOX_E)
    f.text(814, 506, "실제 load 명령 (코드)", 17, weight=700)
    f.text(814, 538, "ld.global.nc.L1::evict_last.L2::256B.v4.s32", 15, color=INK)
    f.lines(814, 570, ["16 B 읽기 · 읽기 전용 경로 · L1에 오래 남김",
                       "L2에는 256 B를 미리 가져오라는 힌트 (실제 HBM 읽기량은 실측으로 확인)"], 14.5, gap=24, color=MUTED)
    takeaway(f, 668, "warp당 명령 11번(FP8 8 + scale 1 + RoPE 2)으로 토큰 8개를 읽음 · 섹터 낭비는 2.4%로 작음")
    save(f)


def f08_crossover():
    f = Fig("f08-crossover", 1500, 600)
    title(f, "crossover — FP8→BF16 변환을 CTA 2개가 반씩 나눠 맡음",
          "MLA는 head 128개가 같은 KV 행을 씀 → 한 번 변환한 BF16 행을 두 CTA가 같이 쓸 수 있음")
    panels = [("crossover 전 (이전 커널)", False), ("crossover 후 (현재 커널)", True)]
    for p, (h, cross) in enumerate(panels):
        x = 40 + p * 730
        card(f, x, 110, 690, 400, BOX, BOX_E)
        f.text(x + 24, 150, h, 21, weight=700)
        for k in range(2):
            y = 180 + k * 150
            f.rect(x + 24, y, 160, 120, "#ffffff", "#c9ccd6", 10)
            f.text(x + 104, y + 52, f"CTA {k}", 19, "middle", 700)
            f.text(x + 104, y + 80, f"head {64 * k}~{64 * k + 63}", 14, "middle", color=MUTED)
            tok = (f"토큰 {32 * k}~{32 * k + 31}" if cross else "토큰 0~63")
            f.rect(x + 210, y + 14, 230, 92, CVT_L, CVT, 10, 1.2)
            f.text(x + 325, y + 50, tok, 18, "middle", 700)
            f.text(x + 325, y + 78, "읽기 + 변환", 15, "middle", color=MUTED)
            f.rect(x + 480, y + 14, 180, 92, MEM_L, MEM, 10, 1.2)
            f.text(x + 570, y + 52, f"CTA {k}의", 15, "middle", color=MUTED)
            f.text(x + 570, y + 76, "shared memory", 15, "middle", 700)
            arrow(f, x + 444, y + 60, x + 474, y + 60, CVT, 2.2)
        if cross:
            arrow(f, x + 440, 260, x + 478, 360, CVT, 2.4)
            arrow(f, x + 440, 380, x + 478, 220, CVT, 2.4)
            f.text(x + 24, 488, "st.async로 상대 CTA의 shared memory에 바로 씀 (Hopper 분산 shared memory)", 14.5,
                   color=MUTED)
        else:
            f.text(x + 24, 488, "두 CTA가 같은 64토큰을 각각 읽고 변환함 (같은 일 두 번)", 14.5, color=MUTED)
    pill(f, 385, 548, "변환 50 cycle/토큰 · 250 TFLOPS", GRAY_L, anchor="middle", size=18)
    pill(f, 1115, 548, "변환 25 cycle/토큰 · 410 TFLOPS", CVT_L, anchor="middle", size=18)
    save(f)


def f09_timeline():
    f = Fig("f09-flashmla-pipeline", 1500, 470)
    title(f, "FlashMLA sparse decode의 실제 겹침 — 버퍼 2개 + 인덱스 미리 읽기",
          "그림 4와 같은 구조 · 읽기 담당이 변환까지 하고, 계산 담당이 2개로 나뉨")
    U = 140
    rows = [("WG2 읽기 · 변환", MEM, MEM_L, [(0, 1.8, "블록 1 → 버퍼 0", False), (2, 1.8, "블록 2 → 버퍼 1", False),
                                          (4, 1.8, "블록 3 → 버퍼 0", False), (6, 1.8, "블록 4 → 버퍼 1", False)]),
            ("WG0 계산", CMP, CMP_L, [(2, 1.3, "QKᵀ · softmax", False), (3.3, 0.7, "PV 왼", False),
                                     (4, 1.3, "QKᵀ · softmax", False), (5.3, 0.7, "PV 왼", False),
                                     (6, 1.3, "QKᵀ · softmax", False), (7.3, 0.7, "PV 왼", False)]),
            ("WG1 계산", CMP, CMP_L, [(3.3, 0.7, "PV 오", False), (5.3, 0.7, "PV 오", False),
                                     (7.3, 0.7, "PV 오", False)])]
    _timeline(f, 120, rows, U, gap=66)
    for k in range(4):
        f.rect(300 + 2 * k * U + 4, 124, 40, 36, IDX, "none", 6)
        f.text(300 + 2 * k * U + 24, 148, "i", 15, "middle", 700, "#ffffff")
    f.line(300, 330, 300 + 8.2 * U, 330, AXIS, 1.5)
    arrow(f, 300 + 8 * U, 330, 300 + 8.3 * U, 330, AXIS, 1.5)
    f.text(300 + 8.3 * U, 356, "시간", 15, "end", color=MUTED)
    f.rect(300, 372, 26, 22, IDX, "none", 5)
    f.text(336, 389, "i = 다음 블록의 인덱스를 미리 레지스터에 읽음 → 인덱스 → 주소 → 행 읽기의 대기가 줄어듦", 15, color=MUTED)
    takeaway(f, 440, "읽기 · 변환(WG2)이 계산(WG0 · WG1)보다 짧으면 숨고, 길면 계산 담당이 버퍼를 기다림")
    save(f)


def f10_cycles():
    c = calc()
    f = Fig("f10-cycles-per-token", 1500, 580)
    title(f, "토큰 1개를 처리할 때 SM 1개가 쓰는 시간 (cycle) — H800",
          "세 일은 서로 다른 유닛이 맡아 겹쳐 돌아감 → 가장 긴 막대가 커널 속도를 정함 (단순 모델)")
    x0, sc, bh = 430, 15.5, 46
    xl = x0 + c["mma"] * sc
    f.line(xl, 128, xl, 466, INK, 1.5, "6 5")
    f.text(xl + 8, 124, "행렬곱 34 — 이보다 긴 일이 병목", 15, weight=700)
    bars = [("행렬곱 (tensor core)", c["mma"], CMP, "문서"),
            ("FP8→BF16 변환 · crossover 전", c["deq"], CVT, "문서"),
            ("FP8→BF16 변환 · crossover 후", c["deq2"], CVT, "문서 값의 절반"),
            ("HBM 읽기 · 대역폭 100% 가정", c["rd"], MEM, "계산값")]
    for i, (nm, v, col, src) in enumerate(bars):
        y = 146 + i * 76
        f.text(x0 - 20, y + bh / 2 + 7, nm, 18, "end", 600)
        f.rect(x0, y, v * sc, bh, col, "none", 6)
        lx = max(x0 + v * sc, xl if v < c["mma"] else 0) + 12
        f.text(lx, y + bh / 2 + 7, f"{v:.0f}", 20, weight=700)
        f.text(lx + 36, y + bh / 2 + 7, src, 14, color=MUTED)
    y = 146 + 3 * 76
    f.rect(x0 + c["rd"] * sc, y, (c["mma"] - c["rd"]) * sc, bh, "#ffffff", MEM, 6, 1.5, "5 4")
    f.text(xl + 12, y + bh + 24, f"점선: 읽기 효율이 {c['thr']:.0%}로 떨어지면 34 → 행렬곱과 같아짐", 14,
           color=MEM, weight=600)
    f.line(x0, 476, x0 + 55 * sc, 476, AXIS, 1.2)
    for t in range(0, 60, 10):
        f.line(x0 + t * sc, 476, x0 + t * sc, 482, AXIS, 1.2)
        f.text(x0 + t * sc, 502, f"{t}", 13, "middle", color=MUTED)
    f.text(x0 + 55 * sc, 502, "cycle", 13, "end", color=MUTED)
    f.text(40, 548, f"계산값 = 656 B 행의 절반(CTA 1개 몫) ÷ SM 1개의 HBM 몫(3.35 TB/s ÷ 132 ÷ 1.83 GHz ≈ {c['b_per_clk']:.1f} B/cycle)",
           14, color=MUTED)
    save(f)


def f11_dense_sparse():
    f = Fig("f11-dense-vs-sparse", 1500, 600)
    title(f, "dense와 sparse의 KV 읽기 비교 (64토큰 블록 1개)",
          "dense = FlashMLA dense decode (V3 · V3.1) · sparse = FlashMLA sparse decode (V3.2 DSA)")
    # dense
    card(f, 40, 110, 690, 420, BOX, BOX_E)
    f.text(64, 150, "dense", 22, weight=700)
    f.text(150, 150, "BF16 · 행 1,152 B", 16, color=MUTED)
    f.text(64, 190, "page 1개 (연속 64행)", 14, color=MUTED)
    _mem_rows(f, 64, 200, 190, 24, 11.5, set(range(24)), GRAY_L, MEM)
    f.text(64, 498, "※ 64행 중 24행만 그림", 13, color=MUTED)
    arrow(f, 262, 340, 470, 340, MEM, 5)
    f.text(366, 318, "TMA 명령 9개", 17, "middle", 700, MEM)
    f.text(366, 372, "64 × 64 타일 · 스레드 1개가 냄", 14, "middle", color=MUTED)
    f.rect(480, 230, 220, 220, MEM_L, MEM, 10, 1.5)
    f.text(590, 330, "shared", 17, "middle", 700)
    f.text(590, 356, "memory", 17, "middle", 700)
    pill(f, 590, 420, "변환 없음", "#ffffff", anchor="middle", size=15)
    # sparse
    x = 770
    card(f, x, 110, 690, 420, BOX, BOX_E)
    f.text(x + 24, 150, "sparse", 22, weight=700)
    f.text(x + 120, 150, "FP8 · 행 656 B", 16, color=MUTED)
    f.text(x + 24, 190, "여러 page에 흩어진 행", 14, color=MUTED)
    hi = {1, 4, 6, 9, 13, 15, 19, 22}
    _mem_rows(f, x + 24, 200, 190, 24, 11.5, hi, GRAY_L, MEM)
    f.text(x + 24, 498, "※ CTA 1개가 맡는 32행 중 8행만 그림", 13, color=MUTED)
    arrow(f, x + 222, 340, x + 330, 340, MEM, 2.4)
    f.text(x + 276, 318, "warp 명령 44번", 16, "middle", 700, MEM)
    f.text(x + 276, 372, "warp 4개 × 11번", 13.5, "middle", color=MUTED)
    f.rect(x + 336, 300, 100, 80, CVT_L, CVT, 10, 1.2)
    f.text(x + 386, 336, "FP8→", 15, "middle", 700)
    f.text(x + 386, 358, "BF16", 15, "middle", 700)
    arrow(f, x + 440, 340, x + 470, 340, CVT, 2.4)
    f.rect(x + 480, 230, 186, 220, MEM_L, MEM, 10, 1.5)
    f.text(x + 573, 320, "shared", 17, "middle", 700)
    f.text(x + 573, 346, "memory", 17, "middle", 700)
    f.text(x + 573, 372, "(+ 짝 CTA)", 14, "middle", color=MUTED)
    pill(f, x + 573, 420, "스레드 128개", "#ffffff", anchor="middle", size=15)
    takeaway(f, 574, "같은 시간에 dense는 약 3,000토큰, sparse는 2,048토큰을 처리 (H800 · 배치 128 · DeepSeek 문서)")
    save(f)


ALL = [f01_path, f02_sector, f03_copy, f04_pipeline, f05_kvrow, f06_cta, f07_lanes,
       f08_crossover, f09_timeline, f10_cycles, f11_dense_sparse]

if __name__ == "__main__":
    want = sys.argv[1:]
    if want == ["print"]:
        for k, v in calc().items():
            print(f"{k:10s} {v:.4g}")
        sys.exit()
    for fn in ALL:
        if not want or any(w in fn.__name__ for w in want):
            fn()
