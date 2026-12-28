"""sparse-attention-device-dataflow-claude.md 그림 (입문판) — x01 ~ x04.

  python make_device_figures.py        → 이 폴더에 x01 ~ x04 (*.svg · *.png, PNG는 headless Chrome 2배)
  python make_device_figures.py x02    → 이름에 x02가 들어간 그림만

글은 적게: 그림에는 디바이스 이름 · 핵심 수치만 적고, 설명은 본문에 둠.
도구 · 색은 make_tensor_figures.py와 같음 (메모리 = 파랑 띠 · 칩 = 회색 · 알약 = 일하는 유닛 · 초록 = 문제 없음 · 빨강 = 병목).
수치: DSA (DeepSeek-V3.2) · decode 1스텝 · 문맥 128K · 출처는 본문 출처 표와 같음
  GPU B200: 최소 읽기 단위 32 B (656 B 행에서 버리는 양 약 2%) · top-k 약 76 µs (14 µs + 0.47 ns × 후보 131,072개)
  TPU Ironwood: 복사 명령 1개 약 50 ns → 2,048행에 약 100 µs (같은 양의 데이터 이동은 약 0.4 µs · 추정)
  Ascend 910C: 행마다 scalar 복사 · 접근 단위 512 B · 행렬 코어와 벡터 코어가 메모리로 주고받음
  Trainium2: 2 KiB 미만 전송 비효율 · 실제 바이트의 16배 이동 · top-k 후보 6.5만 개에 약 220 µs (계산값)
  Groq LPU: SRAM 230 MB → DSA 요청 1개 (128K · 61층 · 6.3 GB)에 칩 약 27개
  HBM 밖: 대역폭 HBM의 1 ~ 6% (PCIe 5 · NVLink-C2C) · SSD 4 KiB 페이지 · 왕복 1 ~ 32 µs
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_figures import Fig, arrow, save, text_w, INK, MUTED, AXIS, BOX, BOX_E, MEM, CMP, IDX, GRAY_L, GRAY_M  # noqa: E402
from make_tensor_figures import (WHITE, BAD, BAD_L, GOOD, GOOD_L, WARN, WARN_L, MEMBAND, MEMBAND_E,  # noqa: E402
                                 title2, cells, unit, badge, stag, shade, route)

SEL = (1, 4, 6)          # 흩어진 KV 행 그림에서 고른 행


# ---------------------------------------------------------------- x01 해야 하는 일
def x01_need():
    f = Fig("x01-need", 1320, 456)
    title2(f, "디바이스가 바뀌어도 해야 하는 일은 같음 — 차이는 ③ · ④ · 저장에서 큼",
           "DSA · decode 1스텝 · 문맥 128K · ① · ⑥ 투영은 dense와 같아서 뺌 · 아래 표지 = 디바이스에 따른 차이")
    y0, h, w = 116, 312, 222
    xs = [40, 290, 540, 790, 1056]
    names = [(2, "색인 점수"), (3, "top-k"), (4, "KV 읽기"), (5, "attention")]
    texts = [("색인 키 13만 행을", "순서대로 전부 읽음"), ("점수 13만 개 중", "큰 2,048개를 고름"),
             ("흩어진 656 B 행", "2,048개를 모아 옴"), ("칩 안에서 계산", "QKᵀ → softmax → PV"),
             ("요청 1개 · 61층 · 128K", "sparse여도 줄지 않음")]
    big = [False, True, True, False, True]
    for k, x in enumerate(xs):
        cx = x + w / 2
        f.rect(x, y0, w, h, WHITE, BOX_E, 14, 1.4, None if k < 4 else "7 5")
        if k < 4:
            stag(f, x + 16, y0 + 38, *names[k])
            if k < 3:
                arrow(f, x + w + 4, y0 + h / 2, x + w + 25, y0 + h / 2, AXIS, 2)
        else:
            f.text(x + 16, y0 + 38, "저장", 18, weight=700)
        a, b = texts[k]
        f.text(cx, y0 + 214, a, 15.5, "middle")
        f.text(cx, y0 + 238, b, 15.5, "middle")
        if big[k]:
            badge(f, cx, y0 + 288, "차이 큼", BAD_L, BAD, BAD, "middle", 15)
        else:
            badge(f, cx, y0 + 288, "차이 작음", GOOD_L, GOOD, GOOD, "middle", 15)
    # ② 색인 키 전부를 순서대로
    cx = xs[0] + w / 2
    cells(f, cx - 72, y0 + 66, 6, 12, IDX, cs=12, a=.55)
    arrow(f, cx - 72, y0 + 162, cx + 72, y0 + 162, IDX, 2.6)
    # ③ 점수 → 고른 위치
    cx = xs[1] + w / 2
    hi = {2, 6, 7, 11}
    cells(f, cx - 84, y0 + 78, 1, 14, CMP, cs=12,
          fn=lambda i, j: .95 if j in hi else .12 + .2 * ((j * 5) % 4) / 3)
    arrow(f, cx, y0 + 100, cx, y0 + 136, AXIS, 2)
    cells(f, cx - 24, y0 + 144, 1, 4, IDX, cs=12, a=.95)
    # ④ 흩어진 행 → 모은 타일
    cx = xs[2] + w / 2
    gx, gy, cs = cx - 92, y0 + 66, 11
    cells(f, gx, gy, 8, 6, MEM, cs=cs, fn=lambda i, j: .95 if i in SEL else .12)
    tx, ty = cx + 26, gy + 27
    cells(f, tx, ty, 3, 6, MEM, cs=cs, a=.95)
    for k, r in enumerate(SEL):
        arrow(f, gx + 6 * cs + 5, gy + r * cs + cs / 2, tx - 6, ty + k * cs + cs / 2, MEM, 1.6)
    # ⑤ Q × K → 점수 (칩 안)
    cx = xs[3] + w / 2
    cells(f, cx - 95, y0 + 84, 5, 5, CMP, cs=11, a=.9)
    f.text(cx - 29, y0 + 118, "×", 20, "middle", 700)
    cells(f, cx - 18, y0 + 84, 5, 4, MEM, cs=11, a=.9)
    f.text(cx + 38, y0 + 118, "=", 20, "middle", 700)
    cells(f, cx + 50, y0 + 84, 5, 4, CMP, cs=11, fn=shade)
    # 저장
    cx = xs[4] + w / 2
    cells(f, cx - 55, y0 + 62, 7, 11, MEM, cs=10, fn=lambda i, j: (IDX, .55) if j >= 9 else .45)
    f.text(cx, y0 + 172, "6.3 GB", 26, "middle", 700, MEM)
    save(f)


# ---------------------------------------------------------------- x02 ④ 모아 오기
def x02_gather():
    f = Fig("x02-gather", 1320, 712)
    title2(f, "④ 모아 오기 — 주소를 만드는 곳이 디바이스마다 다름",
           "DSA · 고른 행 2,048개 (656 B씩) · 요청 1개 · 층 1개")
    rows = [("gpu", ["GPU"], "B200 · 기준"), ("cmd", ["TPU", "Ascend", "Trainium"], None),
            ("far", ["HBM 밖 메모리"], "KV를 CPU 메모리 · SSD에 둠")]
    res = {"gpu": (GOOD_L, GOOD, "손해가 거의 없음", ["최소 읽기 단위 32 B", "버리는 양 약 2%"], None),
           "cmd": (BAD_L, BAD, "명령 시간이 더 김", ["명령 내기 약 100 µs", "데이터 이동 약 0.4 µs"], "TPU 기준 추정"),
           "far": (BAD_L, BAD, "읽기가 시간을 정함", ["대역폭 HBM의 1 ~ 6%", "왕복 1 ~ 32 µs"], None)}
    mx, mw, cxb, cw, rx, rw = 250, 200, 900, 130, 1050, 212
    for r, (kind, names, sub) in enumerate(rows):
        y = 116 + r * 196
        f.rect(40, y, 1240, 176, WHITE, BOX_E, 14, 1.3)
        for k, n in enumerate(names):
            f.text(64, y + 48 + k * 26, n, 19, weight=700)
        if sub:
            f.text(64, y + 48 + len(names) * 26, sub, 14, color=MUTED)
        # 메모리
        if kind == "far":
            f.rect(mx, y + 16, mw, 144, GRAY_L, GRAY_M, 12, 1.4)
            f.text(mx + 14, y + 40, "CPU 메모리 · SSD", 14.5, weight=700)
            px, pw = mx + 25, 150
            f.rect(px, y + 66, pw, 40, "#f6f7fa", GRAY_M, 4, 1.2)
            f.rect(px + 52, y + 66, pw * 656 / 4096, 40, MEM, rx=2)
            f.text(px + pw / 2, y + 128, "4 KiB 페이지", 14.5, "middle", 700)
            f.text(px + pw / 2, y + 149, "필요한 것은 656 B", 13.5, "middle", 400, MUTED)
        else:
            f.rect(mx, y + 16, mw, 144, MEMBAND, MEMBAND_E, 12, 1.4)
            f.text(mx + 14, y + 40, "메모리 (HBM)", 14.5, weight=700, color=MEM)
            cells(f, mx + 25, y + 62, 8, 15, MEM, cs=10, fn=lambda i, j: .95 if i in SEL else .12)
        # 칩
        f.rect(cxb, y + 16, cw, 144, BOX, BOX_E, 12, 1.4)
        f.text(cxb + 14, y + 40, "칩 (GPU)" if kind == "far" else "칩", 14.5, weight=700)
        cells(f, cxb + 21, y + 92, 3, 8, MEM, cs=11, a=.95)
        # 가운데: 주소를 만드는 곳과 읽는 길
        if kind == "gpu":
            unit(f, 675, y + 46, "스레드 수천 개", "vec", "middle", 15)
            f.text(675, y + 72, "주소를 만들고 바로 읽음", 14.5, "middle", 400, MUTED)
            for k, rr in enumerate(SEL):
                arrow(f, 428, y + 62 + rr * 10 + 5, 915, y + 92 + k * 11 + 5.5, MEM, 2)
        elif kind == "cmd":
            unit(f, 506, y + 54, "스칼라 코어", "sca", "start", 15)
            arrow(f, 614, y + 49, 645, y + 49, INK, 1.8)
            for k in range(3):                       # 명령 카드 더미 (뒤 → 앞)
                o = (2 - k) * 5
                f.rect(650 + o, y + 30 - o, 52, 32, WHITE, INK, 5, 1.4)
            f.text(676, y + 51, "명령", 14, "middle", 700)
            f.text(720, y + 52, "× 2,048", 16, "start", 700, BAD)
            arrow(f, 676, y + 66, 676, y + 106, INK, 1.8)
            uw = unit(f, 676, y + 128, "복사 장치", "vec", "middle", 15)
            for rr in SEL:
                f.line(428, y + 62 + rr * 10 + 5, 676 - uw / 2 - 4, y + 123, MEM, 1.6)
            arrow(f, 676 + uw / 2 + 4, y + 123, 915, y + 108.5, MEM, 2)
            f.text(816, y + 104, "1행씩", 14.5, "middle", 700, MEM)
        else:
            f.text(672, y + 72, "PCIe · NVLink-C2C", 15, "middle", 700)
            arrow(f, 430, y + 86, 896, y + 86, MEM, 1.6, "7 5")
            f.text(672, y + 112, "HBM보다 느린 연결", 14.5, "middle", 400, MUTED)
        # 결과
        fill, stroke, t, ls, note = res[kind]
        f.rect(rx, y + 16, rw, 144, fill, stroke, 12, 1.6)
        f.text(rx + 16, y + 50, t, 17, weight=700, color=stroke)
        for k, s in enumerate(ls):
            f.text(rx + 16, y + 84 + k * 25, s, 14.5)
        if note:
            f.text(rx + 16, y + 142, note, 13, color=MUTED)
    save(f)


# ---------------------------------------------------------------- x03 ⑤ attention
def x03_attn():
    f = Fig("x03-attn", 1200, 440)
    title2(f, "⑤ attention — 대부분 칩 안에서 끝나고, Ascend는 메모리를 거침",
           "QKᵀ (행렬) → softmax (벡터) → PV (행렬) · 64행 타일 32개마다 반복")
    ops = (("QKᵀ", "mat"), ("softmax", "vec"), ("PV", "mat"))
    for px, name in ((40, "GPU · TPU · Trainium"), (620, "Ascend 910C")):
        f.rect(px, 112, 540, 308, WHITE, BOX_E, 14, 1.3)
        f.text(px + 24, 148, name, 19, weight=700)
        f.rect(px + 24, 296, 492, 64, MEMBAND, MEMBAND_E, 10, 1.4)
        f.text(px + 38, 334, "메모리 (HBM)", 14.5, weight=700, color=MEM)
    # 왼쪽: 코어 1개 안에서 바로 이어짐
    px = 40
    f.rect(px + 24, 166, 492, 100, BOX, INK, 12, 1.6)
    f.text(px + 38, 190, "코어 1개", 14.5, weight=700)
    cxs = [px + 24 + 492 * t for t in (1 / 6, 3 / 6, 5 / 6)]
    ws = [unit(f, cx, 240, s, kind, "middle", 16) for cx, (s, kind) in zip(cxs, ops)]
    for k in range(2):
        arrow(f, cxs[k] + ws[k] / 2 + 6, 234, cxs[k + 1] - ws[k + 1] / 2 - 6, 234, INK, 2)
    arrow(f, cxs[2], 254, cxs[2], 318, CMP, 2.4)
    f.text(cxs[2], 350, "출력만 1번 쓰기", 14, "middle", 700, CMP)
    badge(f, px + 270, 398, "중간 결과가 칩 안에서 바로 넘어감", GOOD_L, GOOD, GOOD, "middle", 15)
    # 오른쪽: 행렬 코어 ↔ 벡터 코어가 메모리를 거침
    px = 620
    bxs = [px + 24 + k * 176 for k in range(3)]
    for bx, cn, (s, kind) in zip(bxs, ("행렬 코어", "벡터 코어", "행렬 코어"), ops):
        f.rect(bx, 166, 140, 100, BOX, INK, 12, 1.6)
        f.text(bx + 14, 190, cn, 14.5, weight=700)
        unit(f, bx + 70, 240, s, kind, "middle", 16)
    for k, s in enumerate(("점수", "확률")):
        x1, x2 = bxs[k] + 124, bxs[k + 1] + 20
        route(f, [(x1, 266), (x1, 328), (x2, 328), (x2, 269)], BAD, 2.4)
        f.text((x1 + x2) / 2, 352, s, 14.5, "middle", 700, BAD)
    badge(f, px + 270, 398, "중간 결과가 메모리를 거쳐 감", BAD_L, BAD, BAD, "middle", 15)
    save(f)


# ---------------------------------------------------------------- x04 정리
def x04_summary():
    f = Fig("x04-summary", 1320, 580)
    title2(f, "정리 — 병목이 되는 단계가 디바이스마다 다름",
           "DSA · decode · 문맥 128K · 칸 색 = GPU와 비교해 문제가 되는 정도")
    devs = [("GPU", "B200 · 기준"), ("TPU", "Ironwood"), ("Ascend", "910C"), ("Trainium2", "AWS"),
            ("Groq LPU", "SRAM만 씀"), ("HBM 밖", "CPU 메모리 · SSD")]
    rows = [("③ top-k", "고르기"), ("④ 모아 오기", "흩어진 행 읽기"), ("⑤ attention", "칩 안 계산"),
            ("저장 용량", "칩 1개에 담는 요청 수")]
    G, Y, R, N = "g", "y", "r", "n"
    data = [
        [(G, "개수 세기 방식", "약 76 µs"), (R, "정렬 방식이라 느림", "페이지 단위로 고름"),
         (Y, "색인 커널 안에서", "k ≤ 2,048만"), (R, "약 220 µs", "후보 6.5만 개 기준"),
         (R, "정렬 명령 없음", "공개 자료 기준"), (N, "GPU와 같음", "")],
        [(G, "스레드가 바로 읽음", "손해 거의 없음"), (R, "행마다 명령", "약 50 ns × 2,048"),
         (R, "행마다 복사", "접근 단위 512 B"), (R, "2 KiB 미만 비효율", "실제의 16배를 옮김"),
         (Y, "Gather 명령", "읽는 개수 고정"), (R, "대역폭 1 ~ 6%", "SSD는 4 KiB 단위")],
        [(G, "한 코어 안", ""), (G, "한 코어 안", ""), (R, "메모리 왕복", "행렬 ↔ 벡터 코어"),
         (G, "한 코어 안", ""), (G, "칩 안", "계산이 시간을 정함"), (N, "GPU와 같음", "")],
        [(G, "30요청", "HBM 192 GB"), (G, "32요청", "HBM 192 GiB"), (G, "20요청", "HBM 128 GB"),
         (G, "16요청", "HBM 96 GiB"), (R, "1요청에 칩 27개", "SRAM 230 MB"), (G, "용량 큼", "CPU 메모리 · SSD")],
    ]
    col = {G: (GOOD_L, GOOD), Y: (WARN_L, WARN), R: (BAD_L, BAD), N: (BOX, BOX_E)}
    lx, x0, cw, gap = 40, 214, 170, 8
    for c, (n, s) in enumerate(devs):
        cx = x0 + c * (cw + gap) + cw / 2
        f.text(cx, 136, n, 17, "middle", 700, MEM if c == 0 else INK)
        f.text(cx, 156, s, 13.5, "middle", 400, MUTED)
    for r, (n, s) in enumerate(rows):
        y = 172 + r * 88
        f.text(lx + 4, y + 36, n, 17, weight=700)
        f.text(lx + 4, y + 58, s, 13.5, color=MUTED)
        for c, (st, a, b) in enumerate(data[r]):
            x = x0 + c * (cw + gap)
            fill, stroke = col[st]
            f.rect(x, y, cw, 80, fill, stroke, 10, 1.4)
            if b:
                f.text(x + cw / 2, y + 36, a, 15, "middle", 700)
                f.text(x + cw / 2, y + 59, b, 13.5, "middle", 400, MUTED)
            else:
                f.text(x + cw / 2, y + 46, a, 15, "middle", 700)
    x = lx
    for st, s in ((G, "문제 없음"), (Y, "조건이 붙음"), (R, "병목이 될 수 있음"), (N, "GPU와 같음")):
        fill, stroke = col[st]
        f.rect(x, 534, 22, 18, fill, stroke, 4, 1.4)
        f.text(x + 30, 549, s, 14.5)
        x += 30 + text_w(s, 14.5) + 28
    save(f)


ALL = [x01_need, x02_gather, x03_attn, x04_summary]

if __name__ == "__main__":
    keys = sys.argv[1:]
    for fn in ALL:
        if not keys or any(k in fn.__name__ for k in keys):
            fn()
