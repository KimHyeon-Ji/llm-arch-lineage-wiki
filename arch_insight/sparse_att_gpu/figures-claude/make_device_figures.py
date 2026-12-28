"""sparse-attention-device-dataflow-claude.md 그림 (입문판) — x01 ~ x09.

  python make_device_figures.py        → 이 폴더에 x01 ~ x05 · x07 (*.svg · *.png, PNG는 headless Chrome 2배)
  python make_device_figures.py x02    → 이름에 x02가 들어간 그림만

글은 적게: 그림에는 디바이스 이름 · 핵심 수치만 적고, 설명은 본문에 둠.
도구 · 색은 make_tensor_figures.py와 같음 (메모리 = 파랑 띠 · 칩 = 회색 · 알약 = 일하는 유닛 · 초록 = 문제 없음 · 빨강 = 병목).
수치: DSA (DeepSeek-V3.2) · decode 1스텝 · 문맥 128K · 출처는 본문 출처 표와 같음
  GPU B200: SM 148개 · SM마다 주소 계산 warp + 복사 장치 (TMA, 명령 1개 = 4행) · 최소 읽기 단위 32 B (버리는 양 약 2%)
            top-k 약 76 µs (14 µs + 0.47 ns × 후보 131,072개)
  TPU7x: TensorCore 2개 · SparseCore 4개 · HBM 192 GiB · 7.37 TB/s (Google 문서)
  Trainium2: NeuronCore-v3 8개 · 엔진 Tensor · Vector · Scalar · GpSimd (512-bit 코어 8개, 1.2 GHz) (AWS 문서)
  TPU Ironwood: 복사 명령 1개 약 50 ns → 2,048행에 약 100 µs (같은 양의 데이터 이동은 약 0.4 µs · 추정)
  Ascend 910C: 행마다 scalar 복사 · 접근 단위 512 B · 행렬 코어와 벡터 코어가 메모리로 주고받음
  Trainium2: 2 KiB 미만 전송 비효율 · 실제 바이트의 16배 이동 · top-k 명령 4 × n + k cycle → n 65,536 · k 2,048에
             약 264K cycle ÷ 1.2 GHz ≈ 220 µs (계산값)
  Groq LPU: SRAM 230 MB → DSA 요청 1개 (128K · 61층 · 6.3 GB)에 칩 약 27개
  HBM 밖: 대역폭 HBM의 1 ~ 6% (PCIe 5 · NVLink-C2C) · SSD 4 KiB 페이지 · 왕복 1 ~ 32 µs
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_figures import (Fig, arrow, save, text_w, INK, MUTED, AXIS, BOX, BOX_E, MEM, MEM_L, CMP, IDX,  # noqa: E402
                          GRAY_L, GRAY_M)
from make_tensor_figures import (WHITE, BAD, BAD_L, GOOD, GOOD_L, WARN, WARN_L, MEMBAND, MEMBAND_E, HL, HL_E,  # noqa: E402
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
            unit(f, 675, y + 46, "SM 148개", "vec", "middle", 15)
            f.text(675, y + 72, "SM마다 주소를 만들고 4행씩 모아 읽음", 14.5, "middle", 400, MUTED)
            for k, rr in enumerate(SEL):
                arrow(f, 428, y + 62 + rr * 10 + 5, 915, y + 92 + k * 11 + 5.5, MEM, 2)
        elif kind == "cmd":
            unit(f, 506, y + 54, "스칼라 코어", "sca", "start", 15)
            f.text(506, y + 84, "Trainium은 GpSimd", 13.5, color=MUTED)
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
        [(G, "SM마다 모아 읽기", "손해 거의 없음"), (R, "행마다 명령", "약 50 ns × 2,048"),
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


# ---------------------------------------------------------------- x05 디바이스별 하드웨어
PW, PH = 396, 330          # 칸 크기


def dma(f, x, y, s="복사 장치", size=14.5):
    """복사 장치 알약 (파랑 테두리). y = 글자 기준선. 반환 = 폭."""
    w = text_w(s, size) + 20
    h = size + 13
    f.rect(x, y - size - 4, w, h, WHITE, MEM, h / 2, 1.8)
    f.text(x + w / 2, y, s, size, "middle", 700, MEM)
    return w


def pills(f, x, y, items, size=14.5, gap=10):
    """알약 한 줄. items = (글자, 종류, 빨간 테두리). 종류 = mat · vec · sca · dma. 반환 = [(x0, 폭)]."""
    out = []
    for s, kind, hl in items:
        w = dma(f, x, y, s, size) if kind == "dma" else unit(f, x, y, s, kind, "start", size)
        if hl:
            h = size + 13
            f.rect(x - 5, y - size - 9, w + 10, h + 10, "none", BAD, (h + 10) / 2, 2.4)
        out.append((x, w))
        x += w + gap + (8 if hl else 0)
    return out


def panel(f, px, py, name, sub):
    f.rect(px, py, PW, PH, WHITE, BOX_E, 14, 1.3)
    f.text(px + 20, py + 36, name, 20, weight=700)
    f.text(px + 34 + text_w(name, 20) * 1.15, py + 36, sub, 14.5, color=MUTED)


def band(f, px, py, label, kind="hbm"):
    """메모리 띠 (위 py+52 ~ py+106)."""
    x, y, w, h = px + 20, py + 52, PW - 40, 54
    if kind == "hbm":
        f.rect(x, y, w, h, MEMBAND, MEMBAND_E, 10, 1.4)
        f.text(x + 14, y + 33, label, 15, weight=700, color=MEM)
    elif kind == "none":
        f.rect(x, y, w, h, WHITE, GRAY_M, 10, 1.4, "6 5")
        f.text(x + 14, y + 33, label, 15, weight=700, color=MUTED)
    else:
        f.rect(x, y, w, h, GRAY_L, GRAY_M, 10, 1.4)
        f.text(x + 14, y + 33, label, 15, weight=700)


def chip(f, px, py, label):
    """칩 상자 (위 py+130 ~ py+286)."""
    f.rect(px + 20, py + 130, PW - 40, 156, BOX, BOX_E, 12, 1.4)
    f.text(px + 34, py + 154, label, 14.5, weight=700)


def core(f, x, y, w=300, h=92, stack=0):
    """코어 카드. stack = 뒤에 겹친 카드 수 (여러 개라는 뜻)."""
    for k in range(stack, 0, -1):
        f.rect(x + 6 * k, y + 6 * k, w, h, WHITE, GRAY_M, 10, 1.2)
    f.rect(x, y, w, h, WHITE, INK, 10, 1.5)


def reads(f, xs, py, color=MEM, dash=None):
    for x in xs:
        arrow(f, x, py + 108, x, py + 128, color, 2.2, dash)


def x05_hw():
    f = Fig("x05-hw", 1320, 830)
    title2(f, "디바이스 6가지의 하드웨어 — 칩 안 구성과 복사 명령을 내는 곳이 다름",
           "칩 1개 기준 · 알약 = 유닛 (검정 = 행렬 · 흰색 = 벡터 · 회색 = 스칼라 · 파랑 = 복사 장치) · 빨간 테두리 = GPU와 크게 다른 곳")
    X = [40, 462, 884]
    Y = [112, 470]
    # GPU
    px, py = X[0], Y[0]
    panel(f, px, py, "GPU", "B200 · 기준")
    band(f, px, py, "HBM 192 GB · 8 TB/s")
    reads(f, [px + 90, px + 160, px + 230, px + 300], py)
    chip(f, px, py, "SM × 148")
    core(f, px + 36, py + 166, stack=2)
    pills(f, px + 52, py + 166 + 38, [("행렬", "mat", 0), ("벡터 · 스칼라", "vec", 0)])
    pills(f, px + 52, py + 166 + 76, [("복사 장치", "dma", 0)])
    badge(f, px + PW / 2, py + 314, "SM마다 주소 계산 · 복사 장치", GOOD_L, GOOD, GOOD, "middle")
    # TPU
    px, py = X[1], Y[0]
    panel(f, px, py, "TPU", "Ironwood")
    band(f, px, py, "HBM 192 GiB · 7.4 TB/s")
    chip(f, px, py, "TensorCore × 2")
    core(f, px + 36, py + 166, stack=1)
    pills(f, px + 52, py + 166 + 38, [("행렬", "mat", 0), ("벡터", "vec", 0)])
    sp = pills(f, px + 57, py + 166 + 76, [("스칼라 코어", "sca", 1), ("복사 장치", "dma", 0)])
    reads(f, [sp[1][0] + sp[1][1] / 2], py)
    badge(f, px + PW / 2, py + 314, "스칼라 코어가 행마다 명령", BAD_L, BAD, BAD, "middle")
    # Ascend
    px, py = X[2], Y[0]
    panel(f, px, py, "Ascend", "910C")
    band(f, px, py, "HBM 128 GB · 약 3.2 TB/s")
    reads(f, [px + 70], py)
    chip(f, px, py, "칩")
    badge(f, px + PW - 34, py + 156, "FP8 없음", BAD_L, BAD, BAD, "end", 14)
    for bx, nm, k in ((px + 36, "행렬 코어", "mat"), (px + 206, "벡터 코어", "vec")):
        f.rect(bx, py + 170, 154, 100, WHITE, INK, 10, 1.5)
        f.text(bx + 12, py + 194, nm, 14, weight=700)
        pills(f, bx + 12, py + 170 + 70, [("행렬" if k == "mat" else "벡터", k, 0), ("스칼라", "sca", 0)])
    route(f, [(px + 130, py + 170), (px + 130, py + 97), (px + 240, py + 97), (px + 240, py + 168)], BAD, 2.6)
    badge(f, px + PW / 2, py + 314, "행렬 ↔ 벡터가 메모리를 거침", BAD_L, BAD, BAD, "middle")
    # Trainium2
    px, py = X[0], Y[1]
    panel(f, px, py, "Trainium2", "AWS")
    band(f, px, py, "HBM 96 GiB · 2.9 TB/s")
    chip(f, px, py, "NeuronCore × 8")
    core(f, px + 36, py + 166, stack=2)
    pills(f, px + 52, py + 166 + 38, [("행렬", "mat", 0), ("벡터", "vec", 0), ("스칼라", "sca", 0)])
    sp = pills(f, px + 57, py + 166 + 76, [("GpSimd", "sca", 1)])
    gx = sp[0][0] + sp[0][1] + 14
    arrow(f, gx, py + 166 + 67, gx + 34, py + 166 + 67, INK, 1.8)
    dx = gx + 42
    dma(f, dx, py + 166 + 76)
    reads(f, [dx + 43], py)
    badge(f, px + PW / 2, py + 314, "GpSimd가 복사 명령을 만듦", BAD_L, BAD, BAD, "middle")
    # Groq LPU
    px, py = X[1], Y[1]
    panel(f, px, py, "Groq LPU", "1세대")
    band(f, px, py, "HBM 없음", "none")
    chip(f, px, py, "칩")
    f.rect(px + 36, py + 168, PW - 72, 46, MEM_L, MEM, 8, 1.4)
    f.rect(px + 31, py + 163, PW - 62, 56, "none", BAD, 12, 2.4)
    f.text(px + PW / 2, py + 197, "SRAM 230 MB · 80 TB/s", 15.5, "middle", 700, MEM)
    pills(f, px + 40, py + 262, [("행렬", "mat", 0), ("벡터", "vec", 0), ("Gather", "vec", 0)])
    badge(f, px + PW / 2, py + 314, "저장 용량이 작음", BAD_L, BAD, BAD, "middle")
    # HBM 밖
    px, py = X[2], Y[1]
    panel(f, px, py, "HBM 밖 메모리", "")
    band(f, px, py, "CPU 메모리 · SSD", "far")
    reads(f, [px + 80], py, BAD, "5 4")
    f.text(px + 96, py + 124, "PCIe · NVLink-C2C", 14, weight=700, color=BAD)
    chip(f, px, py, "GPU (B200과 같음)")
    core(f, px + 36, py + 166)
    pills(f, px + 52, py + 166 + 38, [("행렬", "mat", 0), ("벡터 · 스칼라", "vec", 0)])
    pills(f, px + 52, py + 166 + 76, [("복사 장치", "dma", 0)])
    badge(f, px + PW / 2, py + 314, "연결 속도가 HBM의 1 ~ 6%", BAD_L, BAD, BAD, "middle")
    save(f)


# ---------------------------------------------------------------- x07 ③ top-k
def bars(f, x, y0, hs, fill, bw=20, gap=6, stroke=None):
    """막대 여러 개. y0 = 바닥. fill = 색 또는 함수(i) → 색."""
    for i, h in enumerate(hs):
        c = fill(i) if callable(fill) else fill
        f.rect(x + i * (bw + gap), y0 - h, bw, h, c, stroke or "none", 3, 1.2)
    return len(hs) * (bw + gap) - gap


def x07_topk():
    f = Fig("x07-topk", 1320, 884)
    title2(f, "③ top-k — 고르는 방법과 그 일을 맡는 유닛이 디바이스마다 다름",
           "DSA · 쿼리 1개 · 후보 = 문맥 토큰 131,072개 · 고르는 수 2,048개 · 알약 = 그 일을 맡는 곳 · HBM 밖 메모리는 GPU와 같아서 뺌")
    rows = [("GPU", "B200 · 기준", "gpu", "SM 1개"), ("TPU", "Ironwood", "tpu", "TensorCore"),
            ("Ascend", "910C", "asc", "벡터 코어"), ("Trainium2", "AWS", "trn", "GpSimd"),
            ("Groq LPU", "1세대", "groq", None)]
    res = {"gpu": (GOOD_L, GOOD, "약 76 µs", "칸 세기 최대 4번", None),
           "tpu": (BAD_L, BAD, "정렬이라 느림", "점수 행렬곱의 27배", "TPU v5e 측정"),
           "asc": (WARN_L, WARN, "색인 커널 안에서", "k ≤ 2,048 · INT8만", None),
           "trn": (BAD_L, BAD, "약 220 µs", "후보 6.5만 개 · k 2,048", "문서 식으로 계산"),
           "groq": (BAD_L, BAD, "정렬 명령 없음", "공개 자료 기준", None)}
    hist = [10, 18, 30, 44, 56, 52, 42, 32, 24, 18, 14, 12]
    srt = [6, 9, 13, 17, 22, 27, 32, 37, 42, 47, 52, 56]
    for r, (name, sub, kind, who) in enumerate(rows):
        y = 112 + r * 150
        f.rect(40, y, 1240, 136, WHITE, BOX_E, 14, 1.3)
        f.text(64, y + 60, name, 19, weight=700)
        f.text(64, y + 86, sub, 14, color=MUTED)
        if who:
            unit(f, 262, y + 76, who, "sca" if kind == "trn" else "vec", "start", 15)
        x0, base = 440, y + 96
        if kind == "gpu":
            col = lambda i: IDX if i >= 10 else (HL if i == 9 else GRAY_L)
            bars(f, x0, base, hist, col, stroke=None)
            bx = x0 + 9 * 26 + 10
            f.rect(bx - 13, base - 18 - 5, 26, 23, "none", HL_E, 4, 1.8)
            route(f, [(bx, base - 25), (bx, y + 40), (800, y + 40)], INK, 1.8)
            f.text(812, y + 45, "경계 칸만 다음 자리로", 14.5, weight=700)
            f.text(812, y + 68, "다시 셈 (최대 4번)", 14.5, weight=700)
            f.text(x0 + 155, y + 122, "칸마다 개수를 셈", 14.5, "middle", 400, MUTED)
        elif kind == "tpu":
            bars(f, x0, base, srt, lambda i: IDX if i >= 10 else GRAY_M)
            f.text(x0 + 155, y + 122, "점수 전체를 정렬", 14.5, "middle", 400, MUTED)
            arrow(f, 772, y + 66, 812, y + 66, GOOD, 2, "5 4")
            f.text(824, y + 62, "대응: 64토큰 페이지마다", 14.5, weight=700, color=GOOD)
            f.text(824, y + 84, "최댓값 1개 → 후보 64분의 1", 14.5, weight=700, color=GOOD)
        elif kind == "asc":
            w1 = bars(f, x0, base, srt[::2], GRAY_M, bw=14, gap=5)
            w2 = bars(f, x0 + w1 + 26, base, srt[1::2], GRAY_M, bw=14, gap=5)
            mx = x0 + w1 + 26 + w2 + 22
            arrow(f, mx, y + 70, mx + 42, y + 70, INK, 2)
            bars(f, mx + 54, base, srt, lambda i: IDX if i >= 10 else GRAY_M, bw=12, gap=4)
            f.text(x0 + 165, y + 122, "나눠 정렬 → 병합", 14.5, "middle", 400, MUTED)
        elif kind == "trn":
            f.rect(x0, y + 38, 190, 50, WHITE, INK, 10, 1.6)
            f.text(x0 + 95, y + 70, "top-k 명령", 16, "middle", 700)
            arrow(f, x0 + 200, y + 63, x0 + 240, y + 63, INK, 2)
            cells(f, x0 + 252, y + 57, 1, 8, IDX, cs=12, a=.95)
            f.text(x0 + 95, y + 122, "한 번에 후보 65,536개 미만", 14.5, "middle", 400, MUTED)
            f.text(x0 + 360, y + 68, "128K는 나눠 고른 뒤 합침", 14.5, weight=700)
        else:
            bars(f, x0, base, srt, GRAY_L, stroke=GRAY_M)
            f.line(x0 + 40, y + 34, x0 + 270, y + 100, BAD, 4)
            f.line(x0 + 40, y + 100, x0 + 270, y + 34, BAD, 4)
            f.text(x0 + 155, y + 122, "정렬 명령이 없음", 14.5, "middle", 400, MUTED)
        fill, stroke, t, l1, note = res[kind]
        f.rect(1050, y + 14, 212, 108, fill, stroke, 12, 1.6)
        f.text(1066, y + 48, t, 17, weight=700, color=stroke)
        f.text(1066, y + 78, l1, 14.5)
        if note:
            f.text(1066, y + 104, note, 13, color=MUTED)
    save(f)


# ---------------------------------------------------------------- 공통 흐름 + 손해 요소 (x06 · x08 · x09)
def fac(f, x, y, letter, s, size=15):
    """손해 요소 표지: 빨간 동그라미 글자 + 빨간 굵은 설명. y = 글자 기준선."""
    f.rect(x, y - 18, 24, 24, BAD, BAD, 12, 1)
    f.text(x + 12, y - 1, letter, 14, "middle", 700, WHITE)
    f.text(x + 32, y, s, size, "start", 700, BAD)


def step_row(f, y, steps, h=104, x0=64, w_all=1192, gap=46):
    """단계 카드 한 줄. steps = (제목, 보조, [(알약, 종류)]). 반환 = [(x, w)]."""
    n = len(steps)
    w = (w_all - gap * (n - 1)) / n
    out = []
    for i, (head, sub, ps) in enumerate(steps):
        x = x0 + i * (w + gap)
        f.rect(x, y, w, h, WHITE, INK, 12, 1.5)
        f.text(x + 18, y + 32, head, 17, weight=700)
        if sub:
            f.text(x + 18, y + 56, sub, 13.5, color=MUTED)
        if ps:
            pills(f, x + 18, y + 90, [(t, k, False) for t, k in ps], 14)
        if i:
            arrow(f, x - gap + 6, y + h / 2, x - 6, y + h / 2, INK, 1.8)
        out.append((x, w))
    return out


def flow_top(f, h):
    """공통 흐름 판 + 메모리 띠. 반환 = 메모리 띠 위 y."""
    f.rect(40, 108, 1240, h, BOX, BOX_E, 14, 1.3)
    f.text(64, 142, "공통 흐름", 18, weight=700)
    my = 160
    f.rect(64, my, 1192, 72, MEMBAND, MEMBAND_E, 12, 1.4)
    f.text(84, my + 43, "메모리", 16, weight=700, color=MEM)
    return my


def x06_gather_flow():
    f = Fig("x06-gather-flow", 1320, 806)
    title2(f, "④ 모아 오기 — 흐름은 어느 디바이스나 같고, 손해는 4곳에서 생김",
           "고른 행 2,048개 (656 B씩 · 주소가 모두 다름) · 빨간 글자 = 디바이스에 따라 손해가 생기는 곳")
    my = flow_top(f, 340)
    hot = {1: 2, 3: 0, 4: 3, 6: 1, 8: 4, 9: 2}          # 페이지 → 고른 행
    for p in range(11):
        x = 190 + p * 96
        for r in range(5):
            f.rect(x, my + 12 + r * 10, 80, 7, MEM if hot.get(p) == r else "#c9dcf5", rx=2)
    cy = 272
    xs = step_row(f, cy, [("④-1 위치 → 행 번호", "페이지 표 찾기", [("스칼라", "sca")]),
                          ("④-2 행 번호 → 주소", "곱셈 · 덧셈", [("스칼라", "sca")]),
                          ("④-3 복사 명령", "주소마다 명령 → 옮김", [("스칼라", "sca"), ("복사 장치", "dma")]),
                          ("④-4 형식 변환 → ⑤", "FP8 × scale → BF16", [("벡터", "vec")])])
    ax = xs[2][0] + 150
    arrow(f, ax, my + 74, ax, cy - 4, MEM, 2.6)
    fac(f, ax + 16, my + 104, "C", "메모리 쪽 — 최소 읽기 단위 · 연결 속도")
    fac(f, xs[1][0] + 18, cy + 144, "A", "명령을 내는 곳의 수")
    fac(f, xs[2][0] + 18, cy + 144, "B", "명령 1개가 옮기는 양 · 시간")
    fac(f, xs[3][0] + 18, cy + 144, "D", "계산과 겹치기")
    # 2) 명령을 내는 곳의 수에 따라
    py = 468
    f.rect(40, py, 1240, 318, BOX, BOX_E, 14, 1.3)
    f.text(64, py + 34, "같은 2,048행을 옮길 때 — A · B가 시간을 가름", 18, weight=700)
    f.rect(924, py + 21, 9, 9, INK, rx=1.5)
    f.text(940, py + 31, "명령 1개", 13.5, color=MUTED)
    f.rect(1032, py + 21, 34, 9, MEM, rx=2)
    f.text(1074, py + 31, "데이터 이동", 13.5, color=MUTED)
    tx = 360
    rows = [("명령을 내는 곳이 많음", "GPU — SM마다 주소 계산 · 명령", True),
            ("명령을 내는 곳이 적음", "TPU — 스칼라 코어가 차례로 명령", False)]
    for k, (name, sub, many) in enumerate(rows):
        y0 = py + 64 + k * 118
        f.text(64, y0 + 30, name, 17, weight=700)
        f.text(64, y0 + 55, sub, 13.5, color=MUTED)
        if many:
            for ln in range(6):
                for j in range(4):
                    f.rect(tx + j * 13, y0 + 6 + ln * 11, 9, 7, INK, rx=1.5)
            f.rect(tx, y0 + 80, 42, 9, MEM, rx=2)
            res = (GOOD_L, GOOD, "명령이 금방 끝남", "손해가 거의 없음")
        else:
            for j in range(38):
                f.rect(tx + j * 15, y0 + 30, 9, 7, INK, rx=1.5)
            f.text(tx + 38 * 15 + 8, y0 + 38, "× 2,048", 15, "start", 700, BAD)
            f.rect(tx, y0 + 80, 42, 9, MEM, rx=2)
            res = (BAD_L, BAD, "명령 시간이 더 김", "명령 약 100 µs · 이동 약 0.4 µs")
        fill, stroke, t1, t2 = res
        f.rect(1064, y0 + 2, 196, 88, fill, stroke, 12, 1.6)
        f.text(1080, y0 + 36, t1, 16, weight=700, color=stroke)
        f.text(1080, y0 + 64, t2, 13, color=INK)
    arrow(f, tx, py + 300, 1036, py + 300, AXIS, 1.6)
    f.text(1044, py + 305, "시간 (길이는 개념)", 13.5, color=MUTED)
    save(f)


def x08_topk_flow():
    f = Fig("x08-topk-flow", 1320, 532)
    title2(f, "③ top-k — 흐름은 어느 디바이스나 같고, 손해는 4곳에서 생김",
           "점수 131,072개에서 큰 2,048개의 위치를 고름 · 빨간 글자 = 디바이스에 따라 손해가 생기는 곳")
    my = flow_top(f, 402)
    cells(f, 190, my + 22, 2, 34, CMP, cs=13, fn=lambda i, j: .2 + .7 * (((i * 7 + j * 13) % 11) / 10))
    f.text(190 + 34 * 13 + 18, my + 43, "점수 0.5 MB", 15, "start", 700, CMP)
    cells(f, 900, my + 22, 2, 16, IDX, cs=13, a=.9)
    f.text(900 + 16 * 13 + 18, my + 43, "위치 8 KB", 15, "start", 700, IDX)
    cy = 272
    xs = step_row(f, cy, [("점수 읽기", "방법에 따라 여러 번", [("복사 장치", "dma")]),
                          ("고르기", "세기 · 정렬 · 전용 명령", [("벡터", "vec"), ("스칼라", "sca")]),
                          ("위치 쓰기", "2,048개", [("복사 장치", "dma")]),
                          ("④ 시작", "③이 끝나야 시작", None)])
    arrow(f, xs[0][0] + 130, my + 74, xs[0][0] + 130, cy - 4, CMP, 2.6)
    arrow(f, xs[2][0] + 130, cy - 4, xs[2][0] + 130, my + 74, IDX, 2.6)
    fac(f, xs[1][0] + 18, cy + 144, "A", "맡는 유닛 — 행렬 유닛을 못 씀")
    fac(f, xs[1][0] + 18, cy + 178, "B", "고르는 방법 — 일의 양")
    fac(f, xs[1][0] + 18, cy + 212, "C", "나눠 맡기 — 쿼리 1개 = 코어 1개")
    fac(f, xs[3][0] + 18, cy + 144, "D", "기다림 — ④가 멈춰 있음")
    save(f)


def x09_attn_flow():
    f = Fig("x09-attn-flow", 1320, 462)
    title2(f, "⑤ attention — 흐름은 어느 디바이스나 같고, 손해는 2곳에서 생김",
           "고른 2,048행 = 64행 타일 32개 · 빨간 글자 = 디바이스에 따라 손해가 생기는 곳")
    my = flow_top(f, 334)
    f.text(190, my + 43, "KV — ④가 이미 칩으로 가져옴", 15, "start", 400, MUTED)
    cells(f, 1000, my + 22, 2, 14, CMP, cs=13, a=.9)
    f.text(1000 + 14 * 13 + 14, my + 43, "출력", 15, "start", 700, CMP)
    cy = 272
    xs = step_row(f, cy, [("QKᵀ", "타일 64행 × q head 128개", [("행렬", "mat")]),
                          ("softmax", "최댓값 · exp · 합", [("벡터", "vec")]),
                          ("PV", "확률 × V (같은 타일)", [("행렬", "mat")]),
                          ("출력 쓰기", "타일 32개를 다 계산한 뒤", None)])
    x1, x3 = xs[0][0], xs[2][0] + xs[2][1]
    f.line(x1, cy - 14, x3, cy - 14, MUTED, 1.4)
    f.line(x1, cy - 14, x1, cy - 6, MUTED, 1.4)
    f.line(x3, cy - 14, x3, cy - 6, MUTED, 1.4)
    f.rect((x1 + x3) / 2 - 92, cy - 26, 184, 24, BOX, rx=6)
    f.text((x1 + x3) / 2, cy - 9, "타일마다 반복 (32번)", 14, "middle", 700, MUTED)
    arrow(f, xs[3][0] + 130, cy - 4, xs[3][0] + 130, my + 74, CMP, 2.6)
    fac(f, xs[1][0] + 18, cy + 144, "A", "행렬 ↔ 벡터 유닛의 위치")
    fac(f, xs[3][0] + 18, cy + 144, "B", "나눠 맡기 · 합치기")
    save(f)


# ---------------------------------------------------------------- d01 ~ d04 디바이스 1개의 ③ → ④ → ⑤ 흐름
DEVS = [
    dict(name="d01-gpu-flow", ttl="GPU B200 — SM마다 주소를 만들고 4행씩 모아 읽어서, 흩어 읽는 비용이 숨음",
         sub="기준 디바이스 · SM 1개를 그림 (B200에 148개) · 요청 1개 · 초록 = 손해 없음 · 노랑 = 느림 · 빨강 = 손해",
         mem="메모리 (HBM 192 GB · 8 TB/s)", core="칩 — SM 148개 중 1개", tag=("32 B 단위", True),
         topk=(("SM 1개", "vec"), "개수 세기", "스레드 512개 · 최대 4번", (WARN_L, WARN, "약 76 µs", "색인 키 읽기의 30배")),
         gather=("warp 1개", ["스레드 32개가", "64행 주소 계산"], "SM마다 × 48", "명령 1개 = 4행", False,
                 (GOOD_L, GOOD, "SM마다 동시에 명령을 냄", "다음 타일 읽기가 ⑤ 계산과 겹쳐 숨음")),
         attn=(False, (GOOD_L, GOOD, "칩 안에서 바로 넘어감", "요청 1개면 SM 32개가 나눠 계산"))),
    dict(name="d02-tpu-flow", ttl="TPU Ironwood — 스칼라 코어 1개가 행마다 복사 명령을 차례로 냄",
         sub="TensorCore 1개를 그림 (칩에 2개) · 요청 1개 · 초록 = 손해 없음 · 빨강 = GPU보다 손해",
         mem="메모리 (HBM 192 GiB · 7.37 TB/s)", core="칩 — TensorCore 2개 중 1개", tag=("512 B 타일", False),
         topk=(("벡터 유닛", "vec"), "정렬", "점수 전체를 크기 순서로", (BAD_L, BAD, "점수 행렬곱의 27배", "TPU v5e 측정")),
         gather=("스칼라 코어", ["행 번호 → 주소", "행마다 명령"], "× 2,048", "명령 1개 = 1행", True,
                 (BAD_L, BAD, "명령 내기 약 100 µs", "같은 양의 데이터 이동은 약 0.4 µs (추정)")),
         attn=(False, (GOOD_L, GOOD, "칩 안에서 바로 넘어감", "행렬 (MXU) → 벡터 → 행렬"))),
    dict(name="d03-ascend-flow", ttl="Ascend 910C — 행마다 복사하고, attention 중간 결과가 메모리를 거침",
         sub="코어 1쌍을 그림 · 요청 1개 · 초록 = 손해 없음 · 노랑 = 제한 · 빨강 = GPU보다 손해",
         mem="메모리 (HBM 128 GB · 약 3.2 TB/s)", core="칩 — 행렬 코어와 벡터 코어가 따로 있음", tag=("512 B 단위", False),
         topk=(("벡터 코어", "vec"), "나눠 정렬 → 병합", "색인 점수 커널 안에서", (WARN_L, WARN, "k ≤ 2,048", "INT8 · 색인 head 64개만")),
         gather=("스칼라 유닛", ["행 번호 → 주소", "행마다 복사"], "× 2,048", "명령 1개 = 1행", True,
                 (BAD_L, BAD, "행마다 복사", "흩어 읽기로 이동 시간이 늘어남")),
         attn=(True, (BAD_L, BAD, "점수 · 확률이 메모리를 거침", "코어 사이 이동이 계산에 더해짐"))),
    dict(name="d04-trainium-flow", ttl="Trainium2 — 범용 코어(GpSimd)가 top-k와 흩어 읽기 명령을 함께 맡음",
         sub="NeuronCore 1개를 그림 (칩에 8개) · 요청 1개 · 초록 = 손해 없음 · 빨강 = GPU보다 손해",
         mem="메모리 (HBM 96 GiB · 2.9 TB/s)", core="칩 — NeuronCore 8개 중 1개", tag=("2 KiB 이상 권장", False),
         topk=(("GpSimd", "sca"), "top-k 명령", "한 번에 후보 6.5만 개 미만", (BAD_L, BAD, "약 220 µs (6.5만 개)", "④와 같은 GpSimd를 나눠 씀")),
         gather=("GpSimd", ["흩어 읽기", "명령을 만듦"], "전송마다", "약 1.3 µs 고정 비용", True,
                 (BAD_L, BAD, "작은 전송은 고정 비용이 큼", "AWS 커널은 실제 양의 16배를 옮김")),
         attn=(False, (GOOD_L, GOOD, "NeuronCore 안에서 이어짐", "행렬 배치를 바꿔 1.3배 빨라짐"))),
]


def res_box(f, x, y, w, r):
    fill, stroke, t1, t2 = r
    f.rect(x, y, w, 82, fill, stroke, 12, 1.6)
    f.text(x + 16, y + 32, t1, 16, weight=700, color=stroke)
    f.text(x + 16, y + 60, t2, 13.5, color=INK)


def dev_flow(d):
    f = Fig(d["name"], 1320, 740)
    title2(f, d["ttl"], d["sub"])
    my, mh = 108, 128
    f.rect(40, my, 1240, mh, MEMBAND, MEMBAND_E, 14, 1.5)
    f.text(60, my + 30, d["mem"], 16, weight=700, color=MEM)
    iy = my + 64
    cells(f, 80, iy, 2, 12, CMP, cs=12, fn=lambda i, j: .2 + .7 * (((i * 7 + j * 13) % 11) / 10))
    f.text(80, iy - 12, "점수", 14.5, weight=700, color=CMP)
    cells(f, 270, iy, 2, 9, IDX, cs=12, a=.9)
    f.text(270, iy - 12, "고른 위치", 14.5, weight=700, color=IDX)
    kx = 470
    hot = {0: 1, 2: 3, 3: 0, 5: 2}
    for p in range(6):
        for r in range(5):
            f.rect(kx + p * 62, iy - 2 + r * 8, 52, 5.5, MEM if hot.get(p) == r else "#c9dcf5", rx=1.5)
    f.text(kx, iy - 12, "KV cache", 14.5, weight=700, color=MEM)
    t, good = d["tag"]
    badge(f, kx + 92, iy - 12, t, GOOD_L if good else BAD_L, GOOD if good else BAD, GOOD if good else BAD, size=13)
    # 칩 띠
    cy, ch = 290, 424
    f.rect(40, cy, 1240, ch, BOX, BOX_E, 14, 1.5)
    f.text(60, cy + 30, "칩", 16, weight=700)
    for x in (392, 902):
        f.line(x, cy + 50, x, cy + ch - 18, GRAY_M, 1.2, "5 5")
    for x, s_ in ((60, "③ top-k"), (412, "④ 모아 오기"), (918, "⑤ attention")):
        badge(f, x, cy + 78, s_, INK, INK, WHITE, size=13.5)
    # ③
    (ul, uk), meth, msub, r3 = d["topk"]
    py = cy + 168
    w = unit(f, 170, py, ul, uk, "middle", 15)
    arrow(f, 160, my + mh + 2, 160, py - 23, CMP, 2.4)
    route(f, [(170 + w / 2 + 2, py - 8), (300, py - 8), (300, my + mh + 4)], IDX, 2.2)
    f.text(170, py + 46, meth, 16, "middle", 700)
    f.text(170, py + 70, msub, 13.5, "middle", 400, MUTED)
    res_box(f, 60, cy + 314, 316, r3)
    # ④
    iss, isub, cmd, csub, bad, r4 = d["gather"]
    route(f, [(350, my + mh + 4), (350, cy + 186), (416, cy + 186)], IDX, 2.2)
    f.text(420, cy + 124, "④-1 · ④-2", 13, color=MUTED)
    f.rect(420, cy + 132, 164, 106, GRAY_L, GRAY_M, 12, 1.5)
    f.text(436, cy + 162, iss, 16, weight=700)
    for k, s_ in enumerate(isub):
        f.text(436, cy + 188 + k * 22, s_, 13.5)
    arrow(f, 588, cy + 172, 616, cy + 172, INK, 1.8)
    f.text(622, cy + 136, "④-3", 13, color=MUTED)
    for k in range(3):
        o = (2 - k) * 5
        f.rect(622 + o, cy + 156 - o, 52, 32, WHITE, INK, 5, 1.4)
    f.text(648, cy + 177, "명령", 14, "middle", 700)
    f.text(652, cy + 222, cmd, 15.5, "middle", 700, BAD if bad else INK)
    f.text(652, cy + 244, csub, 13, "middle", 400, MUTED)
    arrow(f, 684, cy + 172, 742, cy + 172, INK, 1.8)
    dw = dma(f, 748, cy + 178)
    dc = 748 + dw / 2
    for p, r in hot.items():
        f.line(kx + p * 62 + 26, iy + r * 8 + 1, dc, cy + 156, MEM, 1.6)
    arrow(f, dc, cy + 186, dc, cy + 236, MEM, 2.2)
    f.rect(dc - 66, cy + 240, 132, 70, WHITE, BOX_E, 10, 1.4)
    f.text(dc - 54, cy + 260, "버퍼 (④-4)", 13.5, weight=700)
    cells(f, dc - 52, cy + 270, 3, 9, MEM, cs=10, a=.9)
    res_box(f, 412, cy + 314, 474, r4)
    bx = dc + 66
    # ⑤
    split, r5 = d["attn"]
    if not split:
        f.rect(918, cy + 124, 344, 120, WHITE, INK, 12, 1.5)
        f.text(934, cy + 148, "같은 코어 안", 13.5, color=MUTED)
        x = 940
        xs = []
        for k, (s_, kk) in enumerate((("QKᵀ", "mat"), ("softmax", "vec"), ("PV", "mat"))):
            w_ = unit(f, x, cy + 200, s_, kk, "start", 15)
            xs.append((x, w_))
            if k:
                arrow(f, x - 30, cy + 192, x - 4, cy + 192, INK, 1.8)
            x += w_ + 34
        route(f, [(bx, cy + 275), (906, cy + 275), (906, cy + 192), (936, cy + 192)], MEM, 2.2)
        pv = xs[2][0] + xs[2][1] / 2
    else:
        boxes = ((958, 86, "행렬 코어", "QKᵀ", "mat"), (1060, 106, "벡터 코어", "softmax", "vec"),
                 (1182, 86, "행렬 코어", "PV", "mat"))
        for x0, bw, bn, s_, kk in boxes:
            f.rect(x0, cy + 150, bw, 96, WHITE, INK, 10, 1.5)
            f.text(x0 + 9, cy + 172, bn, 13, weight=700)
            unit(f, x0 + bw / 2, cy + 222, s_, kk, "middle", 14)
        top = my + mh - 8
        for k, lab in enumerate(("점수", "확률")):
            xa = boxes[k][0] + boxes[k][1] - 12
            xb = boxes[k + 1][0] + 18
            route(f, [(xa, cy + 148), (xa, top), (xb, top), (xb, cy + 148)], BAD, 2.2)
            f.text((xa + xb) / 2, top - 8, lab, 13.5, "middle", 700, BAD)
        route(f, [(bx, cy + 275), (934, cy + 275), (934, cy + 214), (956, cy + 214)], MEM, 2.2)
        pv = 1182 + 64
    ox = min(pv - 42, 1176)
    cells(f, ox, iy, 2, 7, CMP, cs=12, a=.9)
    f.text(ox, iy - 12, "출력", 14.5, weight=700, color=CMP)
    arrow(f, pv, cy + (180 if not split else 148), pv, my + mh + 4, CMP, 2.4)
    res_box(f, 922, cy + 314, 338, r5)
    save(f)


def d_flows():
    for d in DEVS:
        dev_flow(d)


ALL = [x01_need, x05_hw, x07_topk, x02_gather, x03_attn, x04_summary, x06_gather_flow,
       x08_topk_flow, x09_attn_flow, d_flows]

if __name__ == "__main__":
    keys = sys.argv[1:]
    for fn in ALL:
        if not keys or any(k in fn.__name__ for k in keys):
            fn()
