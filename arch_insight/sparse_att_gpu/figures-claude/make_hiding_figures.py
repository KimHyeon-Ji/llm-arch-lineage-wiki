"""sparse-attention-kernel-hiding-claude.md 그림 (이름이 k로 시작).

  python make_hiding_figures.py        → 이 폴더에 k*.svg · k*.png (PNG는 headless Chrome 2배)
  python make_hiding_figures.py k02    → 이름에 k02가 들어간 그림만

수치: 커널 코드의 블록 · 버퍼 크기 (FlashMLA sparse decode · CSA · MSA 커널),
필요량 = HBM 대역폭 × 왕복 330 ~ 600 ns ÷ SM 수 (H800 3.35 TB/s · SM 132개, B200 8 TB/s · SM 148개),
split 수 = AMD aiter PR #6670 (MI355X · QSA · 쿼리 1개에 split 17개).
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
    f.text(40, 582, "QSA는 버퍼 크기 대신 쿼리 수에 맞춰 SM 수를 늘림 (split-KV · 4절) · MSA2는 커널이 공개되지 않음", 14, color=MUTED)
    save(f)


# ---------------------------------------------------------------- 4. 요청이 적을 때 — split-KV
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


ALL = [k01_buffer, k02_split]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(w in fn.__name__ for w in want):
            fn()
