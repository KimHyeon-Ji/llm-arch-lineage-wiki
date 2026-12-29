"""sparse-attention-kernel-hiding-claude.md 그림 (이름이 k로 시작).

  python make_hiding_figures.py        → 이 폴더에 k*.svg · k*.png (PNG는 headless Chrome 2배)
  python make_hiding_figures.py k02    → 이름에 k02가 들어간 그림만

수치: 커널 코드의 블록 · 버퍼 크기 (FlashMLA sparse decode · CSA · MSA 커널),
필요량 = HBM 대역폭 × 왕복 330 ~ 600 ns ÷ SM 수 (H800 3.35 TB/s · SM 132개, B200 8 TB/s · SM 148개),
split 수 = AMD aiter PR #6670 (MI355X · QSA · 쿼리 1개에 split 17개).
gather4 (k03 ~ k06) = FlashMLA B200 sparse decode 커널의 코드에서 센 값 (KV 64행 · CTA 1개 기준):
  스레드 방식 = 첫 커널 fd249aa (sm100/decode/sparse_fp8/splitkv_mla.cu L183-L258),
  gather4 = ba89a34 (sm100/decode/sparse/head64/kernel.cuh L568-L795). 계산은 gather_counts().
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_figures import (Fig, card, pill, arrow, title, save, text_w,  # noqa: E402,F401
                          INK, MUTED, AXIS, GRID, BOX, BOX_E, MEM, MEM_L, CMP, CMP_L,
                          IDX, IDX_L, CVT, CVT_L, GRAY_L, GRAY_M)

WHITE = "#ffffff"


def need_kb(bw, sm, lat_ns):
    return bw * lat_ns * 1e-9 / sm / 1000


H800 = (need_kb(3.35e12, 132, 330), need_kb(3.35e12, 132, 600))
B200 = (need_kb(8e12, 148, 330), need_kb(8e12, 148, 600))


# ---------------------------------------------------------------- 2. 동시 요청량 — 커널이 SM마다 쌓아 두는 양
def k01_buffer():
    rows = [("DSA", "H800 · FlashMLA", "블록마다 32행 × 656 B를 연달아 요청", 32 * 656 / 1000, H800),
            ("CSA (FP4)", "B200", "최대 128행 × 288 B (TMA gather4)", 128 * 288 / 1000, B200),
            ("CSA (FP8)", "B200", "최대 128행 × 528 B (TMA gather4)", 128 * 528 / 1000, B200),
            ("MSA", "B200", "블록 9 KiB × 8단", 8 * 9 * 1024 / 1000, B200)]
    f = Fig("k01-buffer-need", 1500, 600)
    title(f, "SM마다 미리 보내 두는 읽기 양 — 공개 커널은 모두 필요량보다 많음",
          "막대 = 커널이 SM 1개에서 한꺼번에 요청하는 KV 양 (커널 코드) · 회색 띠 = HBM을 스펙만큼 쓰려면 SM마다 늘 보내 둬야 하는 양")
    f.rect(40, 112, 18, 18, GRAY_M, rx=3)
    f.text(66, 127, "필요량 = HBM 대역폭 × 왕복 시간(330 ~ 600 ns) ÷ SM 수 · H800 8 ~ 15 KB · B200 18 ~ 32 KB", 15)
    X0, X1, xmax = 430, 1300, 80
    tx = lambda v: X0 + v / xmax * (X1 - X0)
    Y0, RH = 170, 82
    for g in (0, 20, 40, 60, 80):
        f.line(tx(g), Y0 - 10, tx(g), Y0 + RH * len(rows), GRID, 1.2)
        f.text(tx(g), Y0 + RH * len(rows) + 26, f"{g} KB", 14, "middle", color=MUTED)
    for i, (name, gpu, how, kb, (lo, hi)) in enumerate(rows):
        y = Y0 + i * RH
        f.text(40, y + 30, name, 19, weight=700)
        f.text(40 + text_w(name, 19) + 12, y + 30, gpu, 14.5, color=MUTED)
        f.text(40, y + 56, how, 14.5, color=MUTED)
        f.rect(tx(lo), y + 8, tx(hi) - tx(lo), 50, GRAY_M, rx=4)
        f.rect(tx(0), y + 18, tx(kb) - tx(0), 30, MEM, rx=4)
        f.text(tx(kb) + 12, y + 40, f"{kb:.0f} KB", 17, weight=700, color=MEM)
        f.text(tx(kb) + 12 + text_w(f"{kb:.0f} KB", 17) + 12, y + 40,
               f"필요량의 {kb / hi:.1f} ~ {kb / lo:.1f}배", 15, color=INK)
    f.text(40, 582, "QSA는 버퍼 크기 대신 쿼리 수에 맞춰 SM 수를 늘림 (split-KV · 5절) · MSA2는 커널이 공개되지 않음", 14, color=MUTED)
    save(f)


# ---------------------------------------------------------------- 5. 요청이 적을 때 — split-KV
def k02_split():
    f = Fig("k02-split-kv", 1500, 600)
    title(f, "요청이 적을 때 — 쿼리 1개의 KV를 여러 SM이 나눠 읽음 (split-KV)",
          "decode · 쿼리 1개 · 고른 KV 약 2,000토큰 · 네모 1개 = SM 1개 (일부만 그림) · split 수는 MI355X QSA 커널의 실제 값 (쿼리 1개 → 17개)")
    panels = [(40, "나누지 않으면", "SM 1개만 읽고 나머지는 쉼", 1, "보내 둔 요청이 SM 1개 몫뿐", GRAY_L, INK),
              (770, "split-KV", "고른 KV를 17조각으로 나눠 SM 17개가 동시에 읽음", 17, "요청이 17배로 늘어남", IDX_L, IDX)]
    PW = 690
    for px0, name, sub, n, verdict, vf, vc in panels:
        card(f, px0, 112, PW, 386, WHITE, BOX_E)
        f.text(px0 + 24, 150, name, 20, weight=700)
        f.text(px0 + 24, 176, sub, 14, color=MUTED)
        cols, cw, ch, gx, gy = 12, 42, 34, 10, 10
        gx0 = px0 + (PW - (cols * cw + (cols - 1) * gx)) / 2
        for k in range(48):
            r, c = divmod(k, cols)
            x, y = gx0 + c * (cw + gx), 206 + r * (ch + gy)
            on = k < n
            f.rect(x, y, cw, ch, MEM if on else GRAY_L, rx=5)
        f.text(gx0, 206 + 4 * (ch + gy) + 18, "파란 네모 = KV를 읽는 SM · 회색 = 이 쿼리에는 쉬는 SM", 13.5, color=MUTED)
        pill(f, px0 + 24, 472, verdict, vf, vc, 15)
    arrow(f, 735, 300, 765, 300, INK, 2)
    card(f, 40, 512, 1420, 70, BOX, BOX_E)
    f.text(64, 545, "split마다 부분 결과가 나오므로, 끝에 합치는 커널이 따로 돎", 17, weight=700)
    f.text(64, 570, "→ 요청은 채우지만 커널 실행 · 합치기의 고정 시간(커널 1번에 약 12 ~ 19 µs)은 남음", 15, weight=600, color=MUTED)
    save(f)


# ---------------------------------------------------------------- 4. Blackwell gather4
def gather_counts():
    """KV 64행(블록 1개)을 옮길 때의 명령 · 주소 계산 수 (DSA 형식: FP8 512 B + scale 16 B + RoPE 128 B)."""
    rows, per_row, req = 64, 4, 16                       # 행 1개를 스레드 4개가 나눠, 한 번에 16 B씩
    loads = 512 // (per_row * req) + 128 // (per_row * req) + 1   # 스레드 1개가 행 1개에서 내는 load: 8 + 2 + scale 1
    assert loads == 11
    return dict(loads=loads, warp_loads=rows * per_row * loads // 32, addr=rows * per_row,
                g_value=rows // 4, g_rope=rows // 4 * 2)


ROWNO = ["17", "902", "4,163", "6,020"]                  # 예시 행 번호
HBM_N, HBM_HI = 16, (2, 6, 9, 14)                        # 그림의 HBM 행 16개 중 고른 4개


def _hbm(f, x, y, w, rh, hi=HBM_HI, n=HBM_N):
    for i in range(n):
        f.rect(x, y + i * rh, w, rh - 3, MEM if i in hi else GRAY_L, rx=2)


def k03_three_ways():
    f = Fig("k03-copy-three-ways", 1500, 640)
    title(f, "HBM → shared memory로 옮기는 세 가지 방법",
          "파란 줄 = 옮길 KV 행 · 회색 줄 = 읽지 않는 행")
    cols = [("스레드가 직접 읽음", "모든 GPU", HBM_HI, "흩어진 행도 읽음", IDX_L, IDX,
             [("명령 1개가 옮기는 양", "스레드마다 16 B"), ("주소 계산", "스레드"), ("값이 도착하는 곳", "레지스터")]),
            ("TMA 타일 복사", "Hopper부터", (6, 7, 8, 9), "이어진 행만 한 번에 옮김", GRAY_L, INK,
             [("명령 1개가 옮기는 양", "이어진 타일 1개"), ("주소 계산", "복사 장치"), ("값이 도착하는 곳", "shared memory")]),
            ("TMA gather4", "Blackwell부터", HBM_HI, "흩어진 4행을 한 번에 옮김", IDX_L, IDX,
             [("명령 1개가 옮기는 양", "흩어진 4행"), ("주소 계산", "복사 장치"), ("값이 도착하는 곳", "shared memory")])]
    CW, Y = 460, 210
    for i, (name, gpu, hi, verdict, vf, vc, facts) in enumerate(cols):
        x = 40 + i * 480
        card(f, x, 104, CW, 512, WHITE, BOX_E)
        f.text(x + 24, 142, name, 21, weight=700)
        f.text(x + CW - 24, 142, gpu, 15, "end", color=MUTED)
        f.text(x + 24 + 55, Y - 12, "HBM", 14, "middle", 600, MUTED)
        f.text(x + CW - 24 - 55, Y - 12, "shared memory", 14, "middle", 600, MUTED)
        _hbm(f, x + 24, Y, 110, 11, hi)
        sx, sy = x + CW - 24 - 110, Y + 38
        f.rect(sx, sy, 110, 100, WHITE, AXIS, 8, 1.4)
        for j in range(4):
            f.rect(sx + 8, sy + 9 + j * 21, 94, 17, MEM, rx=3)
        mx, mw = x + 170, 120                              # 가운데 상자
        if i == 0:
            f.rect(mx, Y + 38, mw, 100, MEM_L, MEM, 8, 1.5)
            f.text(mx + mw / 2, Y + 82, "스레드", 16, "middle", 700)
            f.text(mx + mw / 2, Y + 106, "레지스터를 거침", 13, "middle", color=MUTED)
        else:
            f.rect(mx, Y + 38, mw, 100, GRAY_L, GRAY_M, 8, 1.5)
            f.text(mx + mw / 2, Y + 82, "복사 장치", 16, "middle", 700)
            f.text(mx + mw / 2, Y + 106, "명령 1개", 13, "middle", color=MUTED)
        if i == 1:
            arrow(f, x + 138, Y + 88, mx - 4, Y + 88, MEM, 3.4)
        else:
            for j, r in enumerate(hi):
                arrow(f, x + 138, Y + r * 11 + 4, mx - 4, Y + 52 + j * 24, MEM, 1.5)
        arrow(f, mx + mw + 4, Y + 88, sx - 4, Y + 88, MEM, 2.4)
        pill(f, x + 24, 432, verdict, vf, vc, 16)
        for j, (k, v) in enumerate(facts):
            yy = 486 + j * 42
            f.line(x + 24, yy - 26, x + CW - 24, yy - 26, GRID, 1.2)
            f.text(x + 24, yy, k, 15.5, color=MUTED)
            f.text(x + CW - 24, yy, v, 16.5, "end", 700)
    save(f)


def k04_thread_cost():
    n = gather_counts()
    f = Fig("k04-thread-read-cost", 1500, 560)
    title(f, "스레드가 흩어진 행을 직접 읽을 때 — 행 1개에 스레드 4개가 묶임",
          "KV 행 1개(656 B) 중 첫 64 B만 그림 · FP8 값은 512 B라 ② ~ ④를 8번 되풀이함")
    # 단계 이름
    XS = [40, 330, 640, 960, 1270]
    WS = [220, 240, 250, 240, 190]
    heads = ["① 주소 계산", "② 16 B 읽기 요청", "③ 도착까지 자리를 비워 둠", "④ FP8 → BF16 변환", "shared memory"]
    for x, w, h in zip(XS, WS, heads):
        f.text(x + w / 2, 134, h, 17, "middle", 700)
    for t in range(4):
        y = 158 + t * 66
        f.rect(XS[0], y, WS[0], 50, IDX_L, IDX, 8, 1.3)
        f.text(XS[0] + WS[0] / 2, y + 22, f"스레드 {t + 1}", 14.5, "middle", 700)
        f.text(XS[0] + WS[0] / 2, y + 41, "행 17의 주소", 13.5, "middle", color=MUTED)
        f.rect(XS[1], y, WS[1], 50, WHITE, GRAY_M, 8, 1.3)
        for k in range(4):
            f.rect(XS[1] + 10 + k * 56, y + 10, 52, 30, MEM if k == t else GRAY_L, rx=4)
        f.text(XS[1] + 10 + t * 56 + 26, y + 30, "16 B", 13, "middle", 700, WHITE)
        f.rect(XS[2], y, WS[2], 50, WHITE, MEM, 8, 1.4, "6 4")
        f.text(XS[2] + WS[2] / 2, y + 31, "레지스터 4개", 15, "middle", 600, MEM)
        f.rect(XS[3], y, WS[3], 50, CVT_L, CVT, 8, 1.3)
        f.text(XS[3] + WS[3] / 2, y + 31, "값이 와야 시작", 15, "middle", 600)
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 4)):
            arrow(f, XS[a] + WS[a] + 5, y + 25, XS[b] - 5, y + 25, AXIS, 1.8)
    f.rect(XS[4], 158, WS[4], 66 * 4 - 16, WHITE, AXIS, 10, 1.4)
    f.text(XS[4] + WS[4] / 2, 158 + 118, "행 17", 17, "middle", 700)
    f.text(XS[4] + WS[4] / 2, 158 + 142, "값 64개 (BF16)", 13.5, "middle", color=MUTED)
    # 블록 1개 합계
    card(f, 40, 440, 1420, 96, BOX, BOX_E)
    f.text(64, 480, "KV 64행을 옮기면", 18, weight=700)
    f.text(64, 508, "FlashMLA B200 커널 (2025-09)", 14, color=MUTED)
    items = [(f"{n['addr']}번", "행 주소 계산", "행마다 4번 겹침"), (f"{n['warp_loads']}번", "읽기 명령", "8행마다 11번 · warp 단위 load"),
             ("128개", "묶이는 스레드", "읽기와 변환을 번갈아 함")]
    for i, (big, nm, sub) in enumerate(items):
        x = 330 + i * 380
        f.text(x, 500, big, 32, weight=700, color=CMP)
        xx = x + text_w(big, 32) + 16
        f.text(xx, 480, nm, 17, weight=700)
        f.text(xx, 506, sub, 14, color=MUTED)
    save(f)


def k05_gather4():
    f = Fig("k05-gather4", 1500, 600)
    title(f, "gather4 — 행 번호 4개를 받아 흩어진 4행을 명령 1개로 옮김",
          "FlashMLA Blackwell 커널 · 명령 1개 = 4행 × 512 B = 2 KB (DSA의 FP8 값 부분) · 행 번호는 예시")
    # 스레드 1개 → 명령
    card(f, 40, 130, 300, 300, IDX_L, IDX)
    f.text(64, 166, "스레드 1개", 19, weight=700)
    f.text(64, 191, "명령에 행 번호 4개를 적어 보냄", 14, color=MUTED)
    for i, r in enumerate(ROWNO):
        y = 210 + i * 51
        f.rect(64, y, 252, 41, WHITE, IDX, 7, 1.3)
        f.text(82, y + 27, f"행 번호 {i + 1}", 14.5, color=MUTED)
        f.text(298, y + 27, r, 18, "end", 700)
    f.text(190, 462, "보낸 뒤 바로 다음 명령으로 넘어감", 14.5, "middle", 600, IDX)
    # 복사 장치
    card(f, 430, 130, 330, 300, GRAY_L, GRAY_M)
    f.text(454, 166, "복사 장치 (TMA)", 19, weight=700)
    for i, (a, b) in enumerate([("① 주소 계산", "시작 주소 + 행 번호 × 656 B"),
                                ("② 읽기 요청", "흩어진 4행을 HBM에 요청"),
                                ("③ 놓기", "행 번호를 적은 순서대로 놓음"),
                                ("④ 도착 바이트 세기", "다 오면 barrier가 알려 줌")]):
        y = 188 + i * 59
        f.rect(454, y, 282, 50, WHITE, GRAY_M, 7, 1.2)
        f.text(468, y + 21, a, 15, weight=700)
        f.text(468, y + 41, b, 13.5, color=MUTED)
    arrow(f, 346, 280, 424, 280, IDX, 3)
    f.text(385, 264, "명령 1개", 14, "middle", 700, IDX)
    # HBM
    f.text(945, 122, "HBM", 16, "middle", 700)
    hx, hy, hw, rh = 860, 134, 170, 18.5
    _hbm(f, hx, hy, hw, rh)
    for j, r in enumerate(HBM_HI):
        f.text(hx + hw / 2, hy + r * rh + 12.5, ROWNO[j], 12, "middle", 700, WHITE)
    arrow(f, 766, 280, 852, 280, MEM, 2.2, "6 4")
    f.text(809, 264, "요청", 14, "middle", 600, MEM)
    # shared memory
    f.text(1320, 162, "shared memory", 16, "middle", 700)
    sx, sy, sw = 1200, 176, 240
    f.rect(sx, sy, sw, 208, WHITE, AXIS, 10, 1.5)
    for j in range(4):
        y = sy + 12 + j * 47
        f.rect(sx + 12, y, sw - 24, 41, MEM, rx=5)
        f.text(sx + sw / 2, y + 27, f"행 {ROWNO[j]}", 16, "middle", 700, WHITE)
        arrow(f, hx + hw + 6, hy + HBM_HI[j] * rh + 8, sx - 6, y + 20, MEM, 2)
    f.text(1320, 412, "레지스터를 거치지 않고 바로 놓임", 14.5, "middle", 600, MEM)
    # 블록 1개 합계
    n = gather_counts()
    card(f, 40, 486, 1420, 92, BOX, BOX_E)
    f.text(64, 525, "KV 64행을 옮기면", 18, weight=700)
    f.text(64, 552, "FlashMLA B200 커널 (2026-09)", 14, color=MUTED)
    items = [("64번", "행 번호 계산", "행마다 1번 · 주소는 복사 장치가 계산"),
             (f"{n['g_value'] + n['g_rope']}번", "gather4 명령", f"값 {n['g_value']}번 · RoPE {n['g_rope']}번"),
             ("2개", "명령을 내는 스레드", "값 1개 · RoPE 1개")]
    for i, (big, nm, sub) in enumerate(items):
        x = 330 + i * 380
        f.text(x, 545, big, 32, weight=700, color=IDX)
        xx = x + text_w(big, 32) + 16
        f.text(xx, 525, nm, 17, weight=700)
        f.text(xx, 551, sub, 14, color=MUTED)
    save(f)


def k06_overlap():
    f = Fig("k06-gather4-overlap", 1500, 660)
    title(f, "읽기와 변환이 나뉘어, 겹쳐 도는 단계가 2개에서 3개로 늘어남",
          "가로 = 시간 · 숫자 = 블록 번호(1블록 = KV 64행) · 막대 길이는 실측이 아닌 예시")
    X0, U = 330, 74
    RD, CV, CP = 1.6, 2.0, 1.8                              # 예시 길이: 읽기 · 변환 · 계산

    def lane(y, name, sub, segs, fill, edge):
        f.text(X0 - 24, y + 21, name, 16.5, "end", 700)
        f.text(X0 - 24, y + 41, sub, 13.5, "end", color=MUTED)
        for s, ln, t in segs:
            f.rect(X0 + s * U, y, ln * U - 4, 46, fill, edge, 7, 1.3)
            f.text(X0 + s * U + (ln * U - 4) / 2, y + 29, t, 15, "middle", 700)

    def gap(y, s, ln, t):                                   # 블록 1개에 걸리는 시간
        a, b = X0 + s * U, X0 + (s + ln) * U
        for x in (a, b):
            f.line(x, y - 9, x, y + 9, INK, 1.6)
        arrow(f, (a + b) / 2, y, a + 1, y, INK, 1.6)
        arrow(f, (a + b) / 2, y, b - 1, y, INK, 1.6)
        f.text(b + 16, y + 6, t, 15.5, weight=700)

    # 위: 스레드 방식 — 읽기와 변환이 같은 스레드에서 이어짐
    card(f, 40, 106, 1420, 222, WHITE, BOX_E)
    f.text(64, 140, "스레드 방식", 18, weight=700)
    per = RD + CV
    y = 156
    f.text(X0 - 24, y + 21, "읽기 + 변환", 16.5, "end", 700)
    f.text(X0 - 24, y + 41, "스레드 128개", 13.5, "end", color=MUTED)
    for b in range(4):
        s = b * per
        f.rect(X0 + s * U, y, RD * U, 46, MEM_L, MEM, 7, 1.3)
        f.text(X0 + (s + RD / 2) * U, y + 29, f"읽기 {b + 1}", 15, "middle", 700)
        f.rect(X0 + (s + RD) * U, y, CV * U - 4, 46, CVT_L, CVT, 7, 1.3)
        f.text(X0 + (s + RD + CV / 2) * U, y + 29, f"변환 {b + 1}", 15, "middle", 700)
    lane(y + 62, "계산", "tensor core", [((b + 1) * per, CP, f"계산 {b + 1}") for b in range(3)], CMP_L, CMP)
    gap(y + 134, per, per, "블록 1개에 걸리는 시간 = 읽기 + 변환")
    # 아래: gather4 — 세 단계가 따로 돎
    card(f, 40, 346, 1420, 286, WHITE, BOX_E)
    f.text(64, 380, "gather4", 18, weight=700)
    y, step = 396, max(RD, CV, CP)
    nb = 6
    lane(y, "읽기", "복사 장치 (명령은 스레드 2개)", [(b * step, RD, f"읽기 {b + 1}") for b in range(nb)], MEM_L, MEM)
    lane(y + 62, "변환", "스레드 128개", [(RD + b * step, CV, f"변환 {b + 1}") for b in range(nb)], CVT_L, CVT)
    lane(y + 124, "계산", "tensor core", [(RD + CV + b * step, CP, f"계산 {b + 1}") for b in range(nb - 1)], CMP_L, CMP)
    gap(y + 196, RD + CV, step, "블록 1개에 걸리는 시간 = 셋 중 가장 긴 단계 (이 예시에서는 변환)")
    save(f)


ALL = [k01_buffer, k02_split, k03_three_ways, k04_thread_cost, k05_gather4, k06_overlap]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(w in fn.__name__ for w in want):
            fn()
