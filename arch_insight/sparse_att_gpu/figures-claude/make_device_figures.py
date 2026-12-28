"""sparse-attention-device-dataflow-claude.md 그림 (입문판) — x01 · x03 ~ x06 · x08 · x09 · x18 · x20 ~ x26.

  python make_device_figures.py        → 이 폴더에 전부 (*.svg · *.png, PNG는 headless Chrome 2배)
  python make_device_figures.py x20    → 이름에 x20이 들어간 그림만
  ③ top-k는 손해 요소별 그림 (x24 A 고르는 방법 · x25 B 맡는 유닛 · x26 C 한 번에 다루는 후보 수)
  ④ 모아 오기는 손해 요소별 그림 (x20 A 명령을 내는 곳 · x21 B 명령 1개의 행 수 · x22 C 최소 읽기 단위 · x23 D 겹치기)

글은 적게: 그림에는 디바이스 이름 · 핵심 수치만 적고, 설명은 본문에 둠.
도구 · 색은 make_tensor_figures.py와 같음 (메모리 = 파랑 띠 · 칩 = 회색 · 알약 = 일하는 유닛 · 초록 = 문제 없음 · 빨강 = 병목).
수치: DSA (DeepSeek-V3.2) · decode 1스텝 · 문맥 128K · 출처는 본문 출처 표와 같음
  GPU B200: SM 148개 · SM마다 주소 계산 warp + 복사 장치 (TMA, 명령 1개 = 4행) · 최소 읽기 단위 32 B (버리는 양 약 2%)
            top-k 약 76 µs (14 µs + 0.47 ns × 후보 131,072개)
  TPU7x: TensorCore 2개 · SparseCore 4개 · HBM 192 GiB · 7.37 TB/s (Google 문서)
  Trainium2: NeuronCore-v3 8개 · 엔진 Tensor · Vector · Scalar · GpSimd (512-bit 코어 8개, 1.2 GHz) (AWS 문서)
  TPU Ironwood: 복사 명령 1개 약 50 ns → 2,048행에 약 100 µs (같은 양의 데이터 이동은 약 0.4 µs · 추정)
  Ascend 910C: 행마다 scalar 복사 · 접근 단위 512 B · 행렬 코어와 벡터 코어가 메모리로 주고받음
  Trainium2: 2 KiB 미만 전송 비효율 · 실제 바이트의 16배 이동
             top-k 명령 (4 × n + k) cycle · n = 16줄 묶음 1개의 후보 수 (65,536 미만) · 묶음 8개가 GpSimd 코어 8개에서 동시에
             → 128K를 8묶음 (16,384개씩)으로 67,584 cycle + 고른 16,384개에서 다시 67,584 cycle ÷ 1.2 GHz ≈ 113 µs (계산값)
  Groq LPU: SRAM 230 MB → DSA 요청 1개 (128K · 61층 · 6.3 GB)에 칩 약 27개
  HBM 밖: 대역폭 HBM의 1 ~ 6% (PCIe 5 · NVLink-C2C) · SSD 4 KiB 페이지 · 왕복 1 ~ 32 µs
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_figures import (Fig, arrow, save, text_w, INK, MUTED, AXIS, BOX, BOX_E, MEM, MEM_L, CMP, CMP_L, IDX, IDX_L,  # noqa: E402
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


# ---------------------------------------------------------------- x03 ⑤ attention
def x03_attn():
    f = Fig("x03-attn", 1200, 440)
    title2(f, "⑤ A. 행렬 유닛과 벡터 유닛의 위치 — Ascend만 중간 결과가 메모리를 거침",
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
         (Y, "색인 커널 안에서", "k ≤ 2,048만"), (R, "약 110 µs", "GpSimd를 ④와 나눠 씀"),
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
    f = Fig("x06-gather-flow", 1320, 630)
    title2(f, "④ 모아 오기 — 흩어진 행 2,048개를 하나씩 찾아서 칩으로 모음",
           "고른 위치가 2,048개라서 ④-1 ~ ④-3도 2,048번씩 함 · 빨강 = 디바이스마다 차이가 나는 곳")
    # 메모리
    f.rect(40, 108, 1240, 174, MEMBAND, MEMBAND_E, 14, 1.5)
    f.text(60, 140, "메모리 (HBM)", 17, weight=700, color=MEM)
    f.text(64, 176, "고른 위치 2,048개", 15, weight=700, color=IDX)
    f.text(64 + text_w("고른 위치 2,048개", 15) + 8, 176, "몇 번째 토큰인지만 있음", 13, color=MUTED)
    for i, v in enumerate(("165", "1,203", "7,450", "90,117")):
        x = 64 + i * 70
        f.rect(x, 190, 62, 30, IDX_L, IDX, 6, 1.4)
        f.text(x + 31, 210, v, 13.5, "middle", 700)
    f.text(356, 212, "…", 17, "middle", 700, IDX)
    f.line(64, 232, 372, 232, IDX, 1.6)
    for x in (64, 372):
        f.line(x, 226, x, 232, IDX, 1.6)
    f.text(470, 176, "KV cache", 15, weight=700, color=MEM)
    f.text(470 + text_w("KV cache", 15) + 8, 176, "진한 줄 = 고른 행", 13, color=MUTED)
    hot = {0: (2,), 1: (0, 4), 2: (5,), 3: (1, 3), 4: (5,), 5: (2, 4), 6: (5,), 7: (0, 3), 8: (4,), 9: (1,)}
    for p in range(10):
        x = 470 + p * 77
        for r in range(6):
            f.rect(x, 190 + r * 11, 68, 7, MEM if r in hot[p] else "#c9dcf5", rx=2)
    f.line(470, 258, 538, 258, MUTED, 1.2)
    for x in (470, 538):
        f.line(x, 254, x, 258, MUTED, 1.2)
    f.text(504, 274, "페이지", 12, "middle", 400, MUTED)
    # 칩
    f.rect(40, 318, 1240, 284, BOX, BOX_E, 14, 1.5)
    f.text(60, 350, "칩", 17, weight=700)
    # 메모리 → 칩: 위치는 1개씩, 흩어진 행은 1개씩 버퍼로
    arrow(f, 218, 234, 218, 374, IDX, 2.4)
    f.text(230, 304, "위치를 1개씩 꺼냄", 13, "start", 700, IDX)
    for p, r in ((1, 4), (2, 5), (3, 3), (4, 5), (5, 4), (6, 5), (7, 3), (8, 4)):
        f.line(470 + p * 77 + 34, 190 + r * 11 + 3.5, 936, 344, MEM, 1.3)
    arrow(f, 936, 344, 936, 372, MEM, 2.4)
    f.text(700, 304, "흩어진 행을 1개씩 가져옴", 13, "end", 700, MEM)
    sy, sh, sw = 384, 116, 216
    steps = ((84, "④-1 위치 → 행 번호", "페이지 표를 찾아봄", [("스칼라", "sca")]),
             (342, "④-2 행 번호 → 주소", "곱셈과 덧셈으로 계산", [("스칼라", "sca")]),
             (600, "④-3 복사 명령", "주소 1개에 명령 1개", [("스칼라", "sca"), ("복사 장치", "dma")]))
    for i, (x, head, sub, ps) in enumerate(steps):
        for k in (2, 1):
            f.rect(x + 6 * k, sy + 6 * k, sw, sh, WHITE, GRAY_M, 12, 1.2)
        f.rect(x, sy, sw, sh, WHITE, INK, 12, 1.6)
        f.text(x + 16, sy + 32, head, 16, weight=700)
        f.text(x + 16, sy + 57, sub, 13.5, color=MUTED)
        pills(f, x + 16, sy + 96, [(t, k, False) for t, k in ps], 13.5)
        badge(f, x + sw + 8, sy + 6, "× 2,048", INK, INK, WHITE, "end", 13)
        if i:
            arrow(f, x - 27, sy + sh / 2, x - 3, sy + sh / 2, INK, 1.8)
    arrow(f, 831, sy + sh / 2, 868, sy + sh / 2, INK, 1.8)
    # 칩 버퍼: 흩어진 행이 모이는 곳
    f.rect(872, 376, 128, 152, WHITE, INK, 10, 1.6)
    f.text(936, 400, "칩 버퍼", 14, "middle", 700)
    for k in range(6):
        on = k < 4
        f.rect(886, 414 + k * 17, 100, 11, MEM if on else WHITE, MEM if on else GRAY_M, 2, 1.1)
    arrow(f, 1004, sy + sh / 2, 1036, sy + sh / 2, INK, 1.8)
    f.rect(1040, sy, 216, sh, WHITE, INK, 12, 1.6)
    f.text(1056, sy + 32, "④-4 형식 변환", 16, weight=700)
    f.text(1056, sy + 57, "⑤ 계산으로 넘김", 13.5, color=MUTED)
    pills(f, 1056, sy + 96, [("벡터", "vec", False)], 13.5)
    fac(f, 84, 576, "A", "④-1 ~ ④-3을 몇 곳에서 나눠 하는지")
    fac(f, 600, 576, "B", "명령 1개가 옮기는 행 수")
    fac(f, 1010, 344, "C", "최소 읽기 단위")
    fac(f, 1040, 576, "D", "⑤ 계산과 겹치는지")
    save(f)


def x08_topk_flow():
    f = Fig("x08-topk-flow", 1320, 532)
    title2(f, "③ top-k — 흐름은 어느 디바이스나 같고, 손해는 3곳에서 생김",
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
    fac(f, xs[1][0] + 18, cy + 144, "A", "고르는 방법")
    fac(f, xs[1][0] + 18, cy + 178, "B", "맡는 유닛")
    fac(f, xs[1][0] + 18, cy + 212, "C", "한 번에 다루는 후보 수")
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


def res_box(f, x, y, w, r):
    fill, stroke, t1, t2 = r
    f.rect(x, y, w, 82, fill, stroke, 12, 1.6)
    f.text(x + 16, y + 32, t1, 16, weight=700, color=stroke)
    f.text(x + 16, y + 60, t2, 13.5, color=INK)


# ---------------------------------------------------------------- x18 ⑤ 나눠 맡기 · 합치기
PALE = ("#fbe3d6", "#f2b8a0")  # 버리는 점수 칸


def bars_k(f, x, base, hs, colors, bw=24, gap=6):
    for k, hh in enumerate(hs):
        fill, st = colors(k)
        f.rect(x + k * (bw + gap), base - hh, bw, hh, fill, st, 3, 1.3)
    f.line(x - 6, base, x + len(hs) * (bw + gap), base, INK, 1.4)


def x18_attn_gpu():
    f = Fig("x18-attn-gpu", 1320, 612)
    title2(f, "⑤ B. 요청이 적을 때 — 요청 1개를 SM 여러 개가 나눠 계산하고, 마지막에 합침",
           "GPU B200 · 요청 1개 = 타일 32개 (고른 행 2,048개 ÷ 64) · 가로 = 시간")
    tx, tw = 380, 22
    # 1) 나누지 않으면
    y = 108
    f.rect(40, y, 1240, 136, WHITE, BOX_E, 14, 1.3)
    f.text(64, y + 40, "나누지 않으면", 19, weight=700)
    f.text(64, y + 66, "SM 1개가 타일 32개를 차례로", 14, color=MUTED)
    f.text(tx - 12, y + 41, "SM 1", 12.5, "end", 700)
    for t in range(32):
        f.rect(tx + t * tw + 1, y + 24, tw - 2, 26, GRAY_L, GRAY_M, 4, 1.1)
    f.text(tx - 12, y + 81, "나머지 147개", 12.5, "end", 700, MUTED)
    f.rect(tx, y + 62, 32 * tw, 28, WHITE, GRAY_M, 5, 1.2, "6 5")
    f.text(tx + 16 * tw, y + 81, "쉼", 13, "middle", 700, MUTED)
    span(f, tx, tx + 32 * tw, y + 112, "타일 32개만큼 걸림", BAD)
    # 2) 나누면 (FlashMLA)
    y = 258
    f.rect(40, y, 1240, 254, WHITE, BOX_E, 14, 1.3)
    f.text(64, y + 40, "나누면 (FlashMLA)", 19, weight=700)
    f.text(64, y + 66, "SM 32개가 타일을 1개씩 계산", 14, color=MUTED)
    f.text(64, y + 88, "끝에 부분 결과 32개를 합침", 14, color=MUTED)
    for k, i in enumerate(list(range(5)) + [31]):
        ly = y + 20 + k * 26 + (16 if i == 31 else 0)
        f.text(tx - 12, ly + 17, f"SM {i + 1}", 12.5, "end", 700)
        f.rect(tx + 1, ly, tw - 2, 22, GRAY_L, GRAY_M, 4, 1.1)
    f.text(tx - 34, y + 20 + 5 * 26 + 10, "⋮", 15, "middle", 700, MUTED)
    top, bot = y + 20, y + 20 + 5 * 26 + 16 + 22
    cx = tx + tw + 8
    f.rect(cx, top, 66, bot - top, IDX_L, IDX, 6, 1.4)
    f.text(cx + 33, (top + bot) / 2 + 5, "합치기", 13.5, "middle", 700, IDX)
    f.text(tx - 12, bot + 34, "SM 33 ~ 148", 12.5, "end", 700, MUTED)
    f.rect(tx, bot + 16, cx + 66 - tx, 28, WHITE, GRAY_M, 5, 1.2, "6 5")
    f.text(tx + (cx + 66 - tx) / 2, bot + 35, "쉼", 13, "middle", 700, MUTED)
    span(f, tx, cx + 66, bot + 64, "타일 1개 + 합치기만큼 걸림", GOOD)
    res_box(f, 900, y + 64, 360, (GOOD_L, GOOD, "놀던 SM을 써서 빨리 끝남", "대신 부분 결과를 쓰고 다시 읽는 합치기가 붙음"))
    # 3) 요청이 많으면
    y = 526
    f.rect(40, y, 1240, 66, BOX, BOX_E, 14, 1.3)
    f.text(64, y + 41, "요청이 SM 수(148)보다 많으면", 16, weight=700)
    f.text(330, y + 41, "SM마다 요청 1개를 맡음. 나눌 일도, 합칠 일도 없음", 15, color=INK)
    save(f)


# ---------------------------------------------------------------- x20 ~ x23 ④ 손해 요소 A ~ D별 비교
def fpanel(f, px, py, h, name, sub):
    f.rect(px, py, PW, h, WHITE, BOX_E, 14, 1.3)
    f.text(px + 20, py + 36, name, 20, weight=700)
    f.text(px + 34 + text_w(name, 20) * 1.15, py + 36, sub, 14.5, color=MUTED)


def chunk(f, x, y, n, w=25):
    """고른 위치 64개 묶음 (번호 n)."""
    f.rect(x + 1, y, w - 2, 20, "#bfead9" if n % 2 else IDX_L, IDX, 3, 1.1)
    f.text(x + w / 2, y + 14.5, str(n), 10.5, "middle", 700, INK)


def span(f, x1, x2, y, s, color):
    """가로 구간 표시 (끝 눈금) + 오른쪽 글자."""
    f.line(x1, y, x2, y, color, 1.8)
    f.line(x1, y - 6, x1, y + 6, color, 1.8)
    f.line(x2, y - 6, x2, y + 6, color, 1.8)
    f.text(x2 + 12, y + 5, s, 14, "start", 700, color)


def x20_gather_a():
    f = Fig("x20-gather-a", 1320, 572)
    title2(f, "④ A. 명령을 내는 곳 — 나눠서 동시에 하면 금방 끝남",
           "고른 위치 2,048개마다 행 번호 → 주소 → 복사 명령 (④-1 ~ ④-3)을 함 · 가로 = 시간")
    tx, cw = 360, 25
    f.text(64, 132, "고른 위치 2,048개", 15, weight=700, color=IDX)
    f.text(64, 152, "64개씩 32묶음 (숫자 = 묶음)", 13, color=MUTED)
    for i in range(32):
        chunk(f, tx + i * cw, 120, i + 1)
    # GPU — 32곳이 1묶음씩 동시에
    y0 = 172
    f.rect(40, y0, 1240, 214, WHITE, BOX_E, 14, 1.3)
    f.text(64, y0 + 40, "GPU B200", 19, weight=700)
    f.text(64, y0 + 66, "SM 32개가 1묶음씩 맡음", 14, color=MUTED)
    f.text(64, y0 + 90, "SM 안에서는 스레드 32개가 나눔", 13, color=MUTED)
    for k, i in enumerate(list(range(6)) + [31]):
        ly = y0 + 18 + k * 24 + (14 if i == 31 else 0)
        f.text(tx - 10, ly + 15, f"SM {i + 1}", 12.5, "end", 700)
        f.rect(tx, ly, 800, 20, BOX, "none", 3, 0)
        chunk(f, tx, ly, i + 1)
    f.text(tx - 30, y0 + 18 + 6 * 24 + 8, "⋮", 15, "middle", 700, MUTED)
    f.line(tx + cw + 3, y0 + 10, tx + cw + 3, y0 + 204, GOOD, 2, "5 4")
    badge(f, tx + 90, y0 + 112, "32곳이 동시에 하니까, 1묶음 시간이면 끝남", GOOD_L, GOOD, GOOD, "start", 15)
    # TPU · Ascend · Trainium2 — 1곳이 32묶음을 차례로
    y1 = 402
    f.rect(40, y1, 1240, 150, WHITE, BOX_E, 14, 1.3)
    f.text(64, y1 + 40, "TPU · Ascend · Trainium2", 19, weight=700)
    f.text(64, y1 + 66, "코어마다 1곳이 차례로 함", 14, color=MUTED)
    for i in range(32):
        chunk(f, tx + i * cw, y1 + 22, i + 1)
    f.line(tx + 800 + 3, y1 + 10, tx + 800 + 3, y1 + 140, BAD, 2, "5 4")
    f.rect(tx, y1 + 58, 3.2, 20, MEM, rx=1)
    f.text(tx + 12, y1 + 73, "같은 양의 데이터를 옮기는 시간은 약 0.4 µs (TPU)", 13, "start", 700, MEM)
    badge(f, tx, y1 + 122, "1곳이 2,048번 차례로 → 약 50 ns × 2,048 = 약 100 µs (TPU)", BAD_L, BAD, BAD, "start", 15)
    save(f)


def mem_pages(f, y, hot):
    """메모리 띠 (x 330 ~ 880) + 페이지 6개 (5행씩). hot = {페이지: 행 또는 'all'}. 반환 = 고른 곳 가운데 좌표."""
    f.rect(330, y, 550, 64, MEMBAND, MEMBAND_E, 10, 1.4)
    f.text(344, y + 37, "메모리", 13, weight=700, color=MEM)
    out = []
    for p in range(6):
        x = 400 + p * 78
        h_ = hot.get(p)
        for r in range(5):
            on = h_ == "all" or h_ == r
            f.rect(x, y + 8 + r * 10, 66, 6, MEM if on else "#c9dcf5", rx=1.5)
            if on and h_ != "all":
                out.append((x + 33, y + 11 + r * 10))
        if h_ == "all":
            f.rect(x - 3, y + 5, 72, 52, "none", INK, 4, 2)
            out.append((x + 33, y + 57))
    return out


def tag(f, x, y, n):
    """작은 번호 동그라미 (명령 카드의 행 ↔ 메모리의 행)."""
    f.rect(x - 8, y - 8, 16, 16, MEM, MEM, 8, 1)
    f.text(x, y + 4, str(n), 10.5, "middle", 700, WHITE)


def x21_gather_b():
    f = Fig("x21-gather-b", 1320, 760)
    title2(f, "④ B. 명령 1개가 옮기는 행 수 — 여러 행을 한 번에 옮기면 명령이 줄어듦",
           "고른 행을 칩 버퍼로 옮기는 명령 · 줄무늬 = 메모리의 KV cache (페이지 6개) · 진한 파랑 = 이번 명령이 옮기는 행")
    panels = [
        (108, 236, WHITE, "GPU B200", "SM 안 복사 장치 (TMA)", "명령 1개 = 4행", "값 부분 64행 = 명령 16개", GOOD,
         {0: 1, 2: 3, 3: 0, 5: 2}, ["행 58,085", "행 1,203", "행 90,117", "행 7,450"], "스레드 1개가 씀", 8, 4,
         (GOOD_L, GOOD, "명령 1개로 흩어진 4행을 모아 옴", "명령을 낸 스레드는 기다리지 않고 다음 명령을 씀")),
        (358, 190, WHITE, "TPU · Ascend", "스칼라 코어가 명령을 냄", "명령 1개 = 1행", "2,048행 = 명령 2,048개", BAD,
         {2: 3}, ["행 58,085"], "스칼라 코어가 씀", 4, 1,
         (BAD_L, BAD, "명령 1개로 1행만 옮김", "TPU는 명령 1개에 약 50 ns → 2,048개면 약 100 µs")),
        (562, 180, BOX, "대응: 페이지째로 고름", "TPU용 sglang-jax", "명령 1개 = 64행", "2,048토큰 = 명령 32개", GOOD,
         {2: "all"}, ["페이지 907 전체"], "스칼라 코어가 씀", 4, 4,
         (GOOD_L, GOOD, "고르는 단위를 페이지(64토큰)로 바꿈", "고른 64행이 원래 이어져 있어서 한 번에 옮김")),
    ]
    for (y, h, fill, name, sub, rule, count, col, hot, rows, who, nslot, nfill, res) in panels:
        f.rect(40, y, 1240, h, fill, BOX_E, 14, 1.3)
        f.text(64, y + 40, name, 19, weight=700)
        f.text(64, y + 66, sub, 14, color=MUTED)
        f.text(64, y + 102, rule, 16, weight=700, color=col)
        f.text(64, y + 128, count, 14)
        pts = mem_pages(f, y + 14, hot)
        ch = 34 + 20 * len(rows)
        cy0 = y + 104
        f.text(330, y + 96, who, 12.5, color=MUTED)
        f.rect(330, cy0, 170, ch, WHITE, INK, 8, 1.6)
        f.text(342, cy0 + 22, "명령 1개", 14.5, weight=700)
        for i, s in enumerate(rows):
            if len(pts) > 1:
                tag(f, 350, cy0 + 40 + i * 20, i + 1)
                f.text(364, cy0 + 45 + i * 20, s, 13.5, weight=700)
            else:
                f.text(342, cy0 + 45 + i * 20, s, 13.5, weight=700)
        my = cy0 + ch / 2
        arrow(f, 502, my, 536, my, INK, 1.8)
        lab = "복사 장치 (TMA)" if len(pts) > 1 else "복사 장치"
        w = dma(f, 540, my + 6, lab, 13.5)
        px = 540 + w / 2
        for i, (x, yy) in enumerate(pts):
            f.line(x, yy, px, my - 14, MEM, 1.6)
            if len(pts) > 1:
                tag(f, x, yy - 1, i + 1)
        arrow(f, 540 + w + 4, my, 716, my, MEM, 2.2)
        bh = 30 + nslot * 11
        f.rect(720, my - bh / 2, 160, bh, WHITE, INK, 8, 1.6)
        f.text(732, my - bh / 2 + 20, "칩 버퍼", 13.5, weight=700)
        for k in range(nslot):
            on = k < nfill or nfill == nslot
            f.rect(732, my - bh / 2 + 28 + k * 11, 136, 7, MEM if on else WHITE, MEM if on else GRAY_M, 2, 1)
        res_box(f, 900, y + 30, 360, res)
    f.text(900, 562 + 140, "대신 덜 중요한 토큰도 페이지째로 같이 읽음", 13, color=MUTED)
    save(f)


def x22_gather_c():
    f = Fig("x22-gather-c", 1320, 672)
    title2(f, "④ C. 최소 읽기 단위 — 행(656 B)보다 작으면 필요한 만큼만 읽음",
           "행 1개(656 B)를 읽을 때 실제로 읽는 양 · 가로 = 바이트 · 진한 파랑 = 필요한 656 B · 회색 칸 = 한 번에 읽는 최소 크기")
    x0, k_ = 380, 860 / 4096
    for kb in range(5):
        x = x0 + kb * 1024 * k_
        f.line(x, 128, x, 136, MUTED, 1.2)
        f.text(x, 122, f"{kb} KiB" if kb else "0", 13, "middle", 400, MUTED)
    rows = [("GPU B200", "최소 읽기 단위 32 B", 32, 0, "672 B를 읽음 · 2% 더", GOOD),
            ("TPU · Ascend", "512 B 단위 (TPU는 512 B 타일)", 512, 400, "1,024 ~ 1,536 B를 읽음 · 1.6 ~ 2.3배", BAD),
            ("Trainium2", "전송 1번에 2 KiB 이상 권장", 2048, None, "행 1개 = 권장 크기의 1/3", BAD),
            ("SSD (HBM 밖)", "4 KiB 페이지", 4096, 0, "4,096 B를 읽음 · 6.2배", BAD),
            ("대응 — 블록 단위로 고름", "MSA2 · 16토큰 블록 = 4 KiB", 4096, "fill", "페이지를 가득 채워 읽음", GOOD)]
    for k, (name, sub, ub, off, res, col) in enumerate(rows):
        y = 144 + k * 104
        f.rect(40, y, 1240, 92, WHITE if k < 4 else BOX, BOX_E, 12, 1.3)
        f.text(64, y + 30, name, 17, weight=700)
        f.text(64, y + 53, sub, 13.5, color=MUTED)
        f.text(64, y + 77, res, 14, weight=700, color=col)
        by = y + 24
        if off is None:
            f.rect(x0, by, ub * k_, 44, WHITE, GRAY_M, 4, 1.4, "6 4")
            f.text(x0 + ub * k_ - 14, by + 28, "권장 크기 2 KiB", 13.5, "end", 400, MUTED)
            f.rect(x0, by + 8, 656 * k_, 28, MEM, rx=3)
        elif off == "fill":
            f.rect(x0, by, ub * k_, 44, GRAY_L, GRAY_M, 4, 1.2)
            seg = ub * k_ / 16
            for i in range(16):
                f.rect(x0 + i * seg + 1.5, by + 8, seg - 3, 28, MEM, rx=2)
        else:
            n = -(-(off + 656) // ub)
            for i in range(n):
                f.rect(x0 + i * ub * k_, by, ub * k_, 44, GRAY_L, GRAY_M, 1.5 if ub < 100 else 4, 1.1)
            f.rect(x0 + off * k_, by + 8, 656 * k_, 28, MEM, rx=3)
    save(f)


def lane(f, x, y, w, fill, stroke, s=None, col=INK):
    f.rect(x, y, w, 26, fill, stroke, 5, 1.3)
    if s:
        f.text(x + w / 2, y + 18, s, 13, "middle", 700, col)


def x23_gather_d():
    f = Fig("x23-gather-d", 1320, 708)
    title2(f, "④ D. ⑤ 계산과 겹치기 — 겹치면 둘 중 긴 쪽 시간만 걸림",
           "④ = 다음 타일 읽어 오기 · ⑤ = 지금 타일 계산 · 가로 = 시간")
    tx, aw, cw = 380, 56, 84
    # 1) 숨는다는 뜻 — 겹치지 않으면 · 겹치면 (GPU)
    y = 108
    f.rect(40, y, 1240, 236, WHITE, BOX_E, 14, 1.3)
    f.text(64, y + 40, "숨는다는 뜻", 19, weight=700)
    f.text(64, y + 66, "④가 ⑤보다 짧으면", 14, color=MUTED)
    f.text(64, y + 88, "④ 시간이 전체 시간에", 14, color=MUTED)
    f.text(64, y + 110, "더해지지 않음", 14, color=MUTED)
    yy = y + 24
    f.text(tx - 14, yy + 18, "겹치지 않으면", 14, "end", 700)
    x = tx
    for t in range(3):
        lane(f, x, yy, aw, MEM_L, MEM, f"④ {t + 1}")
        lane(f, x + aw, yy, cw, GRAY_L, GRAY_M, f"⑤ {t + 1}")
        x += aw + cw
    span(f, tx, x, yy + 44, "전체 = ④ + ⑤", BAD)
    yy = y + 110
    f.text(tx - 14, yy + 18, "겹치면 (GPU)", 14, "end", 700)
    for t in range(3):
        lane(f, tx + (0 if t == 0 else aw + (t - 1) * cw), yy, aw, MEM_L, MEM, f"④ {t + 1}")
        lane(f, tx + aw + t * cw, yy + 32, cw, GRAY_L, GRAY_M, f"⑤ {t + 1}")
    span(f, tx, tx + aw + 3 * cw, yy + 76, "전체 ≈ ⑤ 시간 (④는 숨음)", GOOD)
    res_box(f, 900, y + 118, 360, (GOOD_L, GOOD, "GPU는 버퍼 2개로 겹침", "다음 타일을 읽는 동안 지금 타일을 계산함"))
    # 2) TPU — ④가 훨씬 길어서 겹쳐도 드러남
    y = 358
    f.rect(40, y, 1240, 158, WHITE, BOX_E, 14, 1.3)
    f.text(64, y + 40, "TPU", 19, weight=700)
    f.text(64, y + 66, "④가 ⑤보다 훨씬 길면", 14, color=MUTED)
    f.text(64, y + 88, "겹쳐도 ④ 시간이 드러남", 14, color=MUTED)
    bw = 560
    f.text(tx - 14, y + 42, "④", 15, "end", 700)
    lane(f, tx, y + 24, bw, BAD_L, BAD, "④ 명령 내기: 2,048번 × 약 50 ns = 약 100 µs", BAD)
    f.text(tx - 14, y + 80, "⑤", 15, "end", 700)
    for t in range(8):
        f.rect(tx + 34 + t * 70, y + 62, 3, 26, GRAY_M, GRAY_M, 1, 1)
    f.text(tx + bw + 14, y + 80, "⑤ 계산은 다 합쳐 약 0.25 µs", 14, "start", 700)
    span(f, tx, tx + bw, y + 122, "전체 ≈ ④ 시간", BAD)
    # 3) HBM 밖 — 2층 앞을 미리 읽어 왕복을 숨김
    y = 530
    f.rect(40, y, 1240, 158, WHITE, BOX_E, 14, 1.3)
    f.text(64, y + 40, "HBM 밖 메모리", 19, weight=700)
    f.text(64, y + 66, "읽기 1번 왕복 1 ~ 32 µs", 14, color=MUTED)
    f.text(64, y + 88, "MSA2: 2층 앞을 미리 읽음", 14, color=MUTED)
    for r, (lab, fill, st, layers, start) in enumerate((("KV 읽기", MEM_L, MEM, 5, 0), ("⑤ 계산", GRAY_L, GRAY_M, 3, 2))):
        yy = y + 30 + r * 44
        f.text(tx - 14, yy + 18, lab, 14, "end", 700)
        for i in range(layers):
            lane(f, tx + (start + i) * 90, yy, 84, fill, st, f"층 {i + 1}")
    hx = tx + 2 * 90 - 4
    f.rect(hx, y + 22, 92, 92, "none", GOOD, 6, 1.8, "5 4")
    f.text(hx + 46, y + 136, "층 3을 읽는 동안 층 1을 계산", 13.5, "middle", 700, GOOD)
    res_box(f, 900, y + 38, 360, (GOOD_L, GOOD, "읽기 왕복이 계산 뒤에 숨음", "HBM에 다 둔 경우의 99.3% 처리량 (MSA2)"))
    save(f)


# ---------------------------------------------------------------- x24 ~ x26 ③ 손해 요소 A ~ C별 비교
SC12 = [.35, .8, .5, .25, .9, .6, .3, .7, .45, .2, .55, .4]      # 점수 12개 진하기


def x24_topk_a():
    f = Fig("x24-topk-a", 1320, 500)
    title2(f, "③ A. 고르는 방법 — 정렬은 후보가 늘수록 일이 빨리 늘어남",
           "점수 131,072개 중 큰 2,048개를 고름 (그림은 점수 12개로 줄임) · 초록 = 고른 것")
    X, py, ph = [40, 462, 884], 112, 360
    for px, (n, sub) in zip(X, [("세기", "GPU B200"), ("정렬", "TPU · Ascend"), ("전용 명령", "Trainium2")]):
        fpanel(f, px, py, ph, n, sub)
    # 세기 — 칸마다 개수를 세고, 경계 칸만 다시 셈
    px = X[0]
    cells(f, px + 42, py + 64, 1, 12, CMP, cs=26, fn=lambda i, j: SC12[j])
    arrow(f, px + 198, py + 98, px + 198, py + 128, INK, 1.8)
    f.text(px + 212, py + 119, "점수를 칸에 나눠 셈", 14, weight=700)

    def col(k):
        return (IDX, IDX) if k < 2 else (WARN_L, WARN) if k == 2 else PALE
    base = py + 240
    bars_k(f, px + 43, base, [12, 22, 36, 52, 66, 56, 40, 24], col, bw=30, gap=10)
    f.text(px + 138, base - 44, "경계 칸", 13, "middle", 700, WARN)
    f.text(px + 43, base + 20, "큰 점수", 12.5, color=MUTED)
    f.text(px + 353, base + 20, "작은 점수", 12.5, "end", 400, MUTED)
    f.text(px + 43, py + 292, "경계 칸만 한 번 더 셈 (최대 4번)", 14, weight=700)
    badge(f, px + PW / 2, py + 336, "일이 후보 수에 비례함", GOOD_L, GOOD, GOOD, "middle", 15)
    # 정렬 — 점수끼리 비교해 줄 세운 뒤 앞에서 가져감
    px = X[1]
    bars_k(f, px + 46, py + 128, [30, 52, 18, 60, 26, 44, 12, 56, 34, 22, 48, 16], lambda k: PALE, bw=18, gap=8)
    arrow(f, px + 90, py + 140, px + 90, py + 172, INK, 1.8)
    f.text(px + 104, py + 162, "둘씩 비교해 자리를 바꿈 (여러 번)", 14, weight=700)
    bars_k(f, px + 46, py + 246, [60, 56, 52, 46, 40, 34, 28, 22, 18, 14, 10, 6],
           lambda k: (IDX, IDX) if k < 3 else PALE, bw=18, gap=8)
    f.text(px + 46, py + 292, "줄 세운 뒤 앞에서 2,048개", 14, weight=700)
    badge(f, px + PW / 2, py + 336, "비교가 많아 느림: 점수 계산의 27배 (TPU v5e)", BAD_L, BAD, BAD, "middle", 14)
    # 전용 명령 — 명령 1개가 후보마다 4 cycle
    px = X[2]
    cells(f, px + 42, py + 64, 1, 12, CMP, cs=26, fn=lambda i, j: SC12[j])
    arrow(f, px + 198, py + 98, px + 198, py + 128, INK, 1.8)
    f.rect(px + 113, py + 132, 170, 46, WHITE, INK, 8, 1.6)
    f.text(px + 198, py + 161, "top-k 명령 1개", 15, "middle", 700)
    arrow(f, px + 198, py + 182, px + 198, py + 216, INK, 1.8)
    cells(f, px + 159, py + 222, 1, 3, IDX, cs=26, a=.9)
    f.text(px + 42, py + 292, "점수 1개에 4 cycle씩 걸림", 14, weight=700)
    badge(f, px + PW / 2, py + 336, "일이 후보 수에 비례함", GOOD_L, GOOD, GOOD, "middle", 15)
    save(f)


def x25_topk_b():
    f = Fig("x25-topk-b", 1320, 540)
    title2(f, "③ B. 맡는 유닛 — 넓은 유닛이 top-k만 맡으면 빨리 끝남",
           "쿼리 1개 기준 · 빨강 = 손해가 생기는 곳")
    X, py, w, ph = [40, 354, 668, 982], 112, 298, 400
    heads = [("GPU", "SM 1개가 쿼리 1개를 맡음"), ("TPU", "TensorCore 1개"),
             ("Ascend", "행렬 코어와 벡터 코어"), ("Trainium2", "NeuronCore 1개")]
    for px, (n, sub) in zip(X, heads):
        f.rect(px, py, w, ph, WHITE, BOX_E, 14, 1.3)
        f.text(px + 18, py + 34, n, 19, weight=700)
        f.text(px + 18, py + 58, sub, 13.5, color=MUTED)
        f.rect(px + 14, py + 74, w - 28, 50, MEMBAND, MEMBAND_E, 10, 1.4)
        f.text(px + 28, py + 105, "메모리", 14.5, weight=700, color=MEM)
        cells(f, px + 100, py + 92, 1, 12, CMP, cs=14, fn=lambda i, j: SC12[j])
        f.rect(px + 14, py + 144, w - 28, 196, BOX, BOX_E, 12, 1.4)
        f.text(px + 28, py + 168, "칩", 14, weight=700)
    # GPU — SM 1개의 스레드 512개가 나눠 셈
    px = X[0]
    f.rect(px + 30, py + 182, 150, 140, WHITE, INK, 10, 1.5)
    f.text(px + 42, py + 204, "SM 1개", 14, weight=700)
    for r in range(3):
        for j in range(12):
            f.rect(px + 44 + j * 10.5, py + 218 + r * 16, 5, 11, GRAY_M, rx=1)
    f.text(px + 105, py + 288, "스레드 512개", 13, "middle", 700)
    f.text(px + 105, py + 307, "256개씩 셈", 12.5, "middle", 400, MUTED)
    arrow(f, px + 150, py + 126, px + 150, py + 180, CMP, 2.2)
    f.rect(px + 194, py + 182, 76, 140, WHITE, GRAY_M, 10, 1.3, "6 5")
    for r in range(3):
        for c in range(2):
            f.rect(px + 208 + c * 26, py + 198 + r * 26, 20, 18, GRAY_L, GRAY_M, 4, 1.1)
    f.text(px + 232, py + 290, "SM 147개", 12.5, "middle", 700, MUTED)
    f.text(px + 232, py + 308, "쉼", 12.5, "middle", 400, MUTED)
    badge(f, px + w / 2, py + 374, "스레드 512개가 나눠 셈", GOOD_L, GOOD, GOOD, "middle", 15)
    # TPU — TensorCore의 벡터 유닛이 정렬함 · SparseCore는 안 씀
    px = X[1]
    f.rect(px + 30, py + 182, 238, 76, WHITE, INK, 10, 1.5)
    f.text(px + 42, py + 204, "TensorCore", 14, weight=700)
    unit(f, px + 42, py + 241, "벡터 유닛이 정렬", "vec", "start", 13.5)
    arrow(f, px + 220, py + 126, px + 220, py + 180, CMP, 2.2)
    f.rect(px + 30, py + 270, 238, 52, WHITE, GRAY_M, 10, 1.3, "6 5")
    f.text(px + 44, py + 292, "SparseCore (정렬 전용)", 13.5, weight=700, color=MUTED)
    f.text(px + 44, py + 311, "DSA 구현에서는 안 씀", 12.5, color=MUTED)
    badge(f, px + w / 2, py + 374, "벡터 유닛이 top-k만 맡음", GOOD_L, GOOD, GOOD, "middle", 15)
    # Ascend — 행렬 코어가 만든 head별 점수가 메모리를 거쳐 벡터 코어로 감
    px = X[2]
    for k, (nm, items) in enumerate((("행렬 코어", [("점수 계산", "mat")]),
                                      ("벡터 코어", [("head 합", "vec"), ("정렬, 병합", "vec")]))):
        x0 = px + 26 + k * 128
        f.rect(x0, py + 182, 118, 140, WHITE, INK, 10, 1.5)
        f.text(x0 + 12, py + 204, nm, 14, weight=700)
        for i, (t, kind) in enumerate(items):
            unit(f, x0 + 12, py + 244 + i * 36, t, kind, "start", 13)
    arrow(f, px + 85, py + 180, px + 85, py + 126, BAD, 2.4)
    f.text(px + 93, py + 160, "쓰기", 12.5, weight=700, color=BAD)
    arrow(f, px + 213, py + 126, px + 213, py + 180, BAD, 2.4)
    f.text(px + 221, py + 160, "다시 읽기", 12.5, weight=700, color=BAD)
    badge(f, px + w / 2, py + 374, "점수가 메모리를 한 번 거쳐 감", BAD_L, BAD, BAD, "middle", 15)
    # Trainium2 — GpSimd가 ③ top-k와 ④ 명령 만들기를 함께 맡음
    px = X[3]
    f.rect(px + 30, py + 182, 238, 140, WHITE, INK, 10, 1.5)
    f.text(px + 42, py + 204, "NeuronCore", 14, weight=700)
    badge(f, px + 44, py + 240, "③ top-k", WHITE, INK, INK, "start", 13)
    badge(f, px + 140, py + 240, "④ 명령 만들기", BAD_L, BAD, BAD, "start", 13)
    arrow(f, px + 88, py + 250, px + 120, py + 276, INK, 1.8)
    arrow(f, px + 196, py + 250, px + 176, py + 276, BAD, 1.8)
    pills(f, px + 84, py + 302, [("GpSimd (코어 8개)", "sca", True)], 13.5)
    arrow(f, px + 250, py + 126, px + 250, py + 180, CMP, 2.2)
    badge(f, px + w / 2, py + 374, "④와 GpSimd를 나눠 씀", BAD_L, BAD, BAD, "middle", 15)
    save(f)


def x26_topk_c():
    f = Fig("x26-topk-c", 1320, 612)
    title2(f, "③ C. 한 번에 다루는 후보 수 — 한도가 작으면 나눠 고르고 한 번 더 고름",
           "쿼리 1개 기준 · 막대 길이 = 후보 수 (전체 = 131,072개) · 초록 = 고른 2,048개")
    x0, k_ = 380, 760 / 131072
    kw = 2048 * k_
    for v, t in ((0, "0"), (65536, "65,536"), (131072, "131,072")):
        x = x0 + v * k_
        f.line(x, 128, x, 136, MUTED, 1.2)
        f.text(x, 122, t, 13, "middle", 400, MUTED)

    def row(y, h, name, sub, res, col, fill=WHITE):
        f.rect(40, y, 1240, h, fill, BOX_E, 12, 1.3)
        f.text(64, y + 30, name, 17, weight=700)
        f.text(64, y + 53, sub, 13.5, color=MUTED)
        f.text(64, y + 77, res, 14, weight=700, color=col)

    def pick(x, y, t="2,048개", label=None):
        arrow(f, x, y + 15, x + 30, y + 15, INK, 1.8)
        if label:
            f.text(x + 15, y - 6, label, 12.5, "middle", 700)
        f.rect(x + 36, y, kw, 30, IDX, rx=2)
        f.text(x + 44 + kw, y + 20, t, 13.5, "start", 700, IDX)

    def seg_bar(y, n, labels):
        sw = 760 / n
        for i in range(n):
            f.rect(x0 + i * sw + 1.5, y, sw - 3, 30, CMP_L, CMP, 4, 1.2)
            f.text(x0 + i * sw + sw / 2, y + 20, labels[i], 12.5, "middle", 700, CMP)

    y = 144
    row(y, 92, "GPU B200", "SM 1개가 전부 한 번에 셈", "합칠 필요 없음", GOOD)
    seg_bar(y + 30, 1, ["131,072개를 한 번에"])
    pick(x0 + 768, y + 30)
    y = 248
    row(y, 92, "Ascend 910C", "구간을 나눠 정렬한 뒤 합침", "합치는 단계가 더 있음 (k는 2,048까지)", WARN)
    seg_bar(y + 30, 8, ["정렬"] * 8)
    pick(x0 + 768, y + 30, label="합침")
    y = 352
    row(y, 132, "Trainium2", "명령 1개에 6.5만 개 미만만 들어감", "두 번 고름: 약 110 µs (계산값)", BAD)
    b1, b2 = y + 30, y + 88
    f.text(x0, b1 - 9, "1단계: 코어 8개가 동시에 고름 (약 56 µs)", 12.5, weight=700)
    seg_bar(b1, 8, [f"코어 {i + 1}" for i in range(8)])
    lx = x0 + 65536 * k_
    f.line(lx, b1 - 6, lx, b1 + 36, BAD, 2, "5 4")
    f.text(lx, b1 - 9, "명령 1개의 한도", 12.5, "middle", 700, BAD)
    arrow(f, x0 + 47, b1 + 33, x0 + 47, b2 - 3, INK, 1.8)
    f.text(x0 + 60, b1 + 50, "묶음마다 2,048개씩 남김", 12.5, color=MUTED)
    w2 = 16384 * k_
    f.rect(x0 + 1.5, b2, w2 - 3, 30, CMP_L, CMP, 4, 1.2)
    f.text(x0 + w2 / 2, b2 + 20, "16,384개", 12.5, "middle", 700, CMP)
    pick(x0 + w2 + 8, b2)
    f.text(x0 + w2 + 145, b2 + 20, "2단계: 남은 것에서 한 번 더 고름 (약 56 µs)", 12.5, weight=700)
    y = 496
    row(y, 92, "대응: 페이지 단위로 고름", "TPU sglang-jax, 페이지마다 가장 큰 점수", "후보가 64분의 1로 줄어듦", GOOD, BOX)
    by = y + 30
    f.rect(x0, by, 760, 30, WHITE, GRAY_M, 4, 1.3, "6 4")
    f.text(x0 + 570, by + 20, "토큰 131,072개", 13, "middle", 400, MUTED)
    f.rect(x0, by, kw, 30, CMP, rx=2)
    f.text(x0 + kw + 10, by + 20, "페이지 점수 2,048개", 13.5, "start", 700, CMP)
    pick(x0 + 768, by, "32페이지")
    save(f)


STAGE_FIGS = [x18_attn_gpu]
TOPK_FIGS = [x24_topk_a, x25_topk_b, x26_topk_c]
FACTOR_FIGS = [x20_gather_a, x21_gather_b, x22_gather_c, x23_gather_d]


ALL = [x01_need, x05_hw, x03_attn, x04_summary, x06_gather_flow, x08_topk_flow, x09_attn_flow] + TOPK_FIGS + STAGE_FIGS + FACTOR_FIGS

if __name__ == "__main__":
    keys = sys.argv[1:]
    for fn in ALL:
        if not keys or any(k in fn.__name__ for k in keys):
            fn()
