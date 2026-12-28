"""sparse-attention-device-dataflow-claude.md 그림 (입문판) — x01 · x03 ~ x06 · x08 ~ x13 · x18 · x20 ~ x23.

  python make_device_figures.py        → 이 폴더에 전부 (*.svg · *.png, PNG는 headless Chrome 2배)
  python make_device_figures.py x20    → 이름에 x20이 들어간 그림만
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


# ---------------------------------------------------------------- x03 ⑤ attention
def x03_attn():
    f = Fig("x03-attn", 1200, 440)
    title2(f, "⑤ A 행렬 ↔ 벡터 유닛의 위치 — Ascend만 중간 결과가 메모리를 거침",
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
    f = Fig("x06-gather-flow", 1320, 468)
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
    fac(f, ax + 16, my + 104, "C", "최소 읽기 단위 ↔ 행 656 B")
    fac(f, xs[1][0] + 18, cy + 144, "A", "주소 · 명령을 내는 곳의 수")
    fac(f, xs[2][0] + 18, cy + 144, "B", "명령 1개가 옮기는 행 수")
    fac(f, xs[3][0] + 18, cy + 144, "D", "⑤ 계산과 겹치기")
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


def res_box(f, x, y, w, r):
    fill, stroke, t1, t2 = r
    f.rect(x, y, w, 82, fill, stroke, 12, 1.6)
    f.text(x + 16, y + 32, t1, 16, weight=700, color=stroke)
    f.text(x + 16, y + 60, t2, 13.5, color=INK)


# ---------------------------------------------------------------- x10 ~ x13 · x18 단계마다 디바이스별 자세히 (메모리 ↔ 칩)
MY, MB, CY = 108, 232, 306     # 메모리 띠 위 · 아래 · 칩 띠 위
PALE = ("#fbe3d6", "#f2b8a0")  # 버리는 점수 칸


def sfig(name, ttl, sub, mem, ch, extra=0):
    """위 = 메모리 띠 · 아래 = 칩 띠 (높이 ch) · extra = 그 아래 '대응' 판 높이."""
    h = CY + ch + 26 + (extra + 24 if extra else 0)
    f = Fig(name, 1320, h)
    title2(f, ttl, sub)
    f.rect(40, MY, 1240, MB - MY, MEMBAND, MEMBAND_E, 14, 1.5)
    f.text(60, MY + 30, mem, 16, weight=700, color=MEM)
    f.rect(40, CY, 1240, ch, BOX, BOX_E, 14, 1.5)
    f.text(60, CY + 30, "칩", 16, weight=700)
    return f


def num(f, x, y, n):
    """차례 표지 = 흰 동그라미 숫자 (검은 단계 번호와 구분함)."""
    f.rect(x - 12, y - 12, 24, 24, WHITE, INK, 12, 1.6)
    f.text(x, y + 5, str(n), 13.5, "middle", 700, INK)


def note(f, x, y, n, s, color=INK, size=14):
    """차례 표지 + 짧은 글. (x, y) = 동그라미 가운데."""
    num(f, x, y, n)
    f.text(x + 20, y + 5, s, size, "start", 700, color)


def lower(f, y, h, head):
    f.rect(40, y, 1240, h, WHITE, BOX_E, 14, 1.3)
    f.text(64, y + 34, head, 17, weight=700)


def sc(i, j):
    return .2 + .7 * (((i * 7 + j * 13) % 11) / 10)


def mcells(f, x, label, cols, color, fn=None, a=.9, lc=None):
    """메모리 띠 안 데이터 (2줄 칸)."""
    f.text(x, 166, label, 14.5, weight=700, color=lc or color)
    cells(f, x, 178, 2, cols, color, cs=12, a=a, fn=fn)


def bars_k(f, x, base, hs, colors, bw=24, gap=6):
    for k, hh in enumerate(hs):
        fill, st = colors(k)
        f.rect(x + k * (bw + gap), base - hh, bw, hh, fill, st, 3, 1.3)
    f.line(x - 6, base, x + len(hs) * (bw + gap), base, INK, 1.4)


def stack_cmd(f, x, y, n=3, s="명령"):
    """겹친 명령 카드. (x, y) = 맨 앞 카드 왼쪽 위."""
    for k in range(n):
        o = (n - 1 - k) * 5
        f.rect(x + o, y - o, 52, 32, WHITE, INK, 5, 1.4)
    f.text(x + 26, y + 21, s, 14, "middle", 700)


def x10_topk_gpu():
    f = sfig("x10-topk-gpu", "GPU B200 — SM 1개가 스레드 512개로 칸을 세고, 경계 칸만 다시 셈",
             "쿼리 1개 · 점수 131,072개에서 2,048개를 고름 · 숫자 = 차례 · 노랑 = 느림",
             "메모리 (HBM 192 GB · 8 TB/s)", 420)
    mcells(f, 80, "점수 131,072개 (0.5 MB)", 24, CMP, fn=sc)
    mcells(f, 700, "고른 위치 2,048개 (8 KB)", 14, IDX)
    f.rect(70, 356, 760, 250, WHITE, INK, 12, 1.6)
    f.text(86, 382, "SM 1개 — 쿼리 1개를 맡음", 15.5, weight=700)
    for k in range(16):
        f.rect(100 + k * 24, 418, 18, 26, GRAY_L, GRAY_M, 4, 1.2)
    f.text(500, 437, "스레드 512개 · 1개당 점수 256개", 13.5, color=MUTED)
    arrow(f, 330, MB + 4, 330, 414, CMP, 2.4)
    note(f, 354, 270, 1, "점수 읽기 (반복마다)", CMP)
    arrow(f, 330, 450, 330, 486, INK, 1.8)
    note(f, 354, 470, 2, "칸 번호 → 개수 +1")

    def col(k):
        return (WARN_L, WARN) if k == 9 else (CMP, CMP) if k > 9 else PALE
    bars_k(f, 100, 572, [14, 26, 40, 54, 64, 58, 46, 32, 20, 12, 8, 5], col)
    f.text(382, 552, "경계 칸", 13, "middle", 700, WARN)
    f.text(100, 596, "칸 2,048개의 개수 (SM 버퍼)", 13.5, color=MUTED)
    route(f, [(96, 548), (82, 548), (82, 431), (96, 431)], WARN, 2, "5 4")
    note(f, 512, 506, 3, "다 셀 때까지 기다림 → 경계 칸 찾기")
    note(f, 512, 548, 4, "경계 칸만 다음 자리로 다시 (최대 4번)", WARN)
    arrow(f, 784, 352, 784, MB + 4, IDX, 2.4)
    note(f, 808, 270, 5, "위치 쓰기", IDX)
    f.rect(860, 356, 400, 250, WHITE, GRAY_M, 12, 1.4, "6 5")
    f.text(876, 382, "나머지 SM 147개 — 쉼", 15.5, weight=700, color=MUTED)
    for r in range(5):
        for c in range(9):
            f.rect(880 + c * 40, 402 + r * 38, 30, 26, GRAY_L, GRAY_M, 4, 1.1)
    res_box(f, 70, 624, 560, (WARN_L, WARN, "약 76 µs (후보 128K)", "14 µs + 0.47 ns × 후보 수 · 색인 키 읽기의 30배"))
    res_box(f, 650, 624, 610, (WARN_L, WARN, "SM 148개 중 1개만 일함", "읽기 속도의 약 8%만 씀 · 반복과 기다림이 시간을 정함"))
    save(f)


def x11_topk_tpu():
    f = sfig("x11-topk-tpu", "TPU — 정확한 top-k는 정렬로 해서 느리고, 실제 구현은 페이지 단위로 고름",
             "TensorCore 1개 (칩에 2개) · 쿼리 1개 · 숫자 = 차례 · 빨강 = GPU보다 손해 · 초록 = 대응",
             "메모리 (HBM 192 GiB · 7.37 TB/s)", 300, extra=166)
    mcells(f, 80, "점수 131,072개 (0.5 MB)", 24, CMP, fn=sc)
    mcells(f, 520, "고른 위치 2,048개 (8 KB)", 14, IDX)
    f.rect(70, 356, 760, 220, WHITE, INK, 12, 1.6)
    f.text(86, 382, "TensorCore 1개", 15.5, weight=700)
    bars_k(f, 100, 540, [30, 52, 18, 60, 26, 44, 12, 56, 34, 22, 48, 16], lambda k: PALE, bw=16, gap=4)
    f.text(100, 564, "점수 (순서 없음)", 13.5, color=MUTED)
    arrow(f, 220, MB + 4, 220, 470, CMP, 2.4)
    note(f, 244, 270, 1, "점수 읽기", CMP)
    arrow(f, 344, 510, 372, 510, INK, 1.8)
    w = unit(f, 378, 516, "벡터 유닛 · 정렬", "vec", "start", 15)
    arrow(f, 378 + w + 6, 510, 378 + w + 34, 510, INK, 1.8)
    note(f, 398, 462, 2, "점수끼리 비교 · 줄 세움")
    sx = 378 + w + 40
    bars_k(f, sx, 540, [60, 56, 52, 46, 40, 34, 28, 22, 18, 14, 10, 6],
           lambda k: (IDX, IDX) if k < 3 else PALE, bw=16, gap=4)
    f.text(sx, 564, "크기 순서 → 앞 2,048개", 13.5, color=MUTED)
    arrow(f, sx + 30, 474, sx + 30, MB + 4, IDX, 2.4)
    note(f, sx + 54, 270, 3, "위치 쓰기", IDX)
    res_box(f, 860, 376, 400, (BAD_L, BAD, "점수 행렬곱의 27배", "TPU v5e · 상위 2%를 고를 때"))
    f.rect(860, 478, 400, 82, WHITE, GRAY_M, 12, 1.4, "6 5")
    f.text(876, 510, "SparseCore 4개 — 정렬 · 모아 읽기 전용", 15, weight=700, color=MUTED)
    f.text(876, 538, "DSA 공개 구현은 쓰지 않음", 13.5, color=MUTED)
    ly = CY + 300 + 24
    lower(f, ly, 166, "대응 — 실제 구현 (sglang-jax)은 64토큰 페이지 단위로 고름")
    yy = ly + 82
    for g in range(4):
        cells(f, 80 + g * 70, yy, 1, 5, CMP, cs=12, fn=lambda i, j, g=g: sc(g, j))
    f.text(80, yy + 42, "토큰 131,072개 (페이지 = 64토큰)", 13.5, color=MUTED)
    arrow(f, 358, yy + 6, 388, yy + 6, INK, 1.8)
    w = unit(f, 394, yy + 12, "페이지마다 최댓값", "vec", "start", 14)
    x = 394 + w + 8
    arrow(f, x, yy + 6, x + 30, yy + 6, INK, 1.8)
    x += 36
    cells(f, x, yy, 1, 4, CMP, cs=12, a=.9)
    f.text(x, yy + 42, "페이지 점수 2,048개", 13.5, color=MUTED)
    arrow(f, x + 56, yy + 6, x + 86, yy + 6, INK, 1.8)
    w = unit(f, x + 92, yy + 12, "정렬", "vec", "start", 14)
    x += 92 + w + 8
    arrow(f, x, yy + 6, x + 30, yy + 6, INK, 1.8)
    cells(f, x + 36, yy, 1, 2, IDX, cs=12, a=.9)
    f.text(x + 36, yy + 42, "페이지 32개 = 2,048토큰", 13.5, color=MUTED)
    res_box(f, 960, ly + 60, 300, (GOOD_L, GOOD, "후보 64분의 1", "④도 페이지 단위 → 명령 32개"))
    save(f)


def x12_topk_ascend():
    f = sfig("x12-topk-ascend", "Ascend 910C — 색인 점수 커널 안에서, 벡터 코어가 나눠 정렬한 뒤 병합함",
             "코어 1쌍을 그림 (코어마다 구간을 나눠 맡음) · 숫자 = 차례 · 노랑 = 제한 · 빨강 = 메모리를 거침",
             "메모리 (HBM 128 GB · 약 3.2 TB/s)", 340)
    mcells(f, 80, "색인 키 (INT8)", 18, IDX, a=.45)
    mcells(f, 470, "head별 점수", 14, CMP, fn=sc, lc=BAD)
    mcells(f, 1000, "고른 위치 2,048개", 14, IDX)
    core(f, 70, 380, 380, 130, stack=2)
    f.text(86, 406, "행렬 코어 (Cube)", 15.5, weight=700)
    unit(f, 260, 462, "색인 q × 색인 키", "mat", "middle", 15)
    f.text(260, 492, "INT8 → INT32 · 색인 head 64개", 13.5, "middle", 400, MUTED)
    core(f, 560, 380, 560, 130, stack=2)
    f.text(576, 406, "벡터 코어 (Vector)", 15.5, weight=700)
    x = 584
    for k, s in enumerate(("ReLU · 가중치 · head 합", "구간마다 정렬", "병합")):
        if k:
            arrow(f, x - 30, 456, x - 6, 456, INK, 1.8)
        x += unit(f, x, 462, s, "vec", "start", 14) + 36
    num(f, 870, 428, 4)
    arrow(f, 200, MB + 4, 200, 376, IDX, 2.4)
    note(f, 222, 270, 1, "색인 키 읽기", IDX)
    route(f, [(400, 376), (400, 262), (520, 262), (520, MB + 4)], BAD, 2.4)
    note(f, 424, 290, 2, "쓰기", BAD)
    arrow(f, 600, MB + 4, 600, 376, BAD, 2.4)
    note(f, 624, 290, 3, "다시 읽기", BAD)
    arrow(f, 1060, 376, 1060, MB + 4, IDX, 2.4)
    note(f, 1084, 270, 5, "위치 쓰기", IDX)
    res_box(f, 70, 540, 560, (WARN_L, WARN, "k ≤ 2,048 · INT8 · 색인 head 64개만", "910C 제한 · 950은 k ≤ 8,192 · FP8"))
    res_box(f, 650, 540, 610, (BAD_L, BAD, "head별 점수가 메모리를 거쳐 감", "행렬 코어 → 메모리 → 벡터 코어"))
    save(f)


def x13_topk_trainium():
    f = sfig("x13-topk-trainium", "Trainium2 — top-k 명령이 GpSimd에서 돌고, ④와 같은 코어를 나눠 씀",
             "NeuronCore 1개 (칩에 8개) · 쿼리 1개 · 숫자 = 차례 · 빨강 = GPU보다 손해",
             "메모리 (HBM 96 GiB · 2.9 TB/s)", 390)
    mcells(f, 80, "점수 131,072개", 24, CMP, fn=sc)
    mcells(f, 1000, "고른 위치 2,048개", 14, IDX)
    f.rect(70, 370, 320, 210, WHITE, INK, 12, 1.6)
    f.text(86, 396, "버퍼 (SBUF) · 16줄 × 8묶음", 15, weight=700)
    for k in range(8):
        f.rect(90, 414 + k * 18, 280, 12, PALE[0], PALE[1], 2, 1)
    arrow(f, 200, MB + 4, 200, 366, CMP, 2.4)
    note(f, 222, 270, 1, "점수 읽기 (BF16)", CMP)
    arrow(f, 396, 475, 474, 475, INK, 2)
    f.rect(480, 370, 380, 210, WHITE, INK, 12, 1.6)
    f.text(496, 396, "GpSimd — 코어 8개 (1.2 GHz)", 15, weight=700)
    for r in range(2):
        for c in range(4):
            x0, y0 = 500 + c * 88, 412 + r * 50
            f.rect(x0, y0, 74, 40, GRAY_L, GRAY_M, 8, 1.3)
            f.text(x0 + 37, y0 + 26, "top-k", 13.5, "middle", 700)
    note(f, 512, 532, 2, "16줄마다 코어 1개가 top-k 명령")
    note(f, 512, 562, 3, "한 번에 후보 6.5만 개 미만 → 나눠 고른 뒤 합침")
    f.rect(920, 370, 340, 100, BAD_L, BAD, 12, 1.6)
    f.text(936, 404, "④ 흩어 읽기 명령 만들기", 15, weight=700, color=BAD)
    f.text(936, 434, "같은 GpSimd가 맡음", 13.5)
    arrow(f, 866, 420, 914, 420, BAD, 2, "5 4")
    arrow(f, 914, 420, 866, 420, BAD, 2, "5 4")
    route(f, [(820, 366), (820, 262), (1060, 262), (1060, MB + 4)], IDX, 2.4)
    note(f, 880, 290, 4, "위치 쓰기", IDX)
    res_box(f, 70, 600, 560, (BAD_L, BAD, "후보 6.5만 개에 약 220 µs", "(4 × 후보 수 + k) cycle ÷ 1.2 GHz · 문서 식으로 계산"))
    res_box(f, 650, 600, 610, (BAD_L, BAD, "③과 ④가 같은 GpSimd를 나눠 씀", "GpSimd가 바쁘면 ④ 명령 만들기가 늦어짐 (AWS 문서)"))
    save(f)


def x18_attn_gpu():
    f = sfig("x18-attn-gpu", "⑤ B 나눠 맡기 · 합치기 — GPU는 요청 1개를 SM 32개가 나눠 계산하고 합침",
             "요청 1개 · 타일 32개 · 숫자 = 차례 · 초록 = 손해 없음 · 노랑 = 느림",
             "메모리 (HBM 192 GB · 8 TB/s)", 380)
    mcells(f, 420, "부분 출력 32개 (FP32)", 20, CMP, a=.55)
    mcells(f, 1000, "출력 128 KB", 12, CMP)
    f.rect(70, 370, 400, 150, WHITE, INK, 12, 1.6)
    f.text(86, 396, "SM 1개 = 타일 1개", 15.5, weight=700)
    f.text(90, 430, "타일 (④)", 13, weight=700, color=MEM)
    cells(f, 90, 440, 3, 5, MEM, cs=10, a=.9)
    x = 150
    for k, (s, kk) in enumerate((("QKᵀ", "mat"), ("softmax", "vec"), ("PV", "mat"))):
        arrow(f, x + 4, 456, x + 26, 456, INK, 1.8)
        x += 32
        x += unit(f, x, 462, s, kk, "start", 15)
    num(f, 400, 404, 1)
    f.text(90, 506, "같은 SM 안에서 바로 넘어감", 13.5, weight=700, color=GOOD)
    f.rect(500, 370, 360, 150, WHITE, INK, 12, 1.6)
    f.text(516, 396, "SM 32개 — 동시에", 15.5, weight=700)
    for r in range(4):
        for c in range(8):
            f.rect(516 + c * 41, 410 + r * 26, 33, 20, WHITE, INK, 4, 1.2)
    arrow(f, 560, 366, 560, MB + 4, CMP, 2.4)
    note(f, 584, 280, 2, "부분 출력 쓰기", CMP)
    num(f, 890, 446, 3)
    badge(f, 876, 486, "기다림", WARN_L, WARN, WARN, size=14)
    f.rect(960, 370, 300, 150, WHITE, INK, 12, 1.6)
    f.text(976, 396, "합치기 커널", 15.5, weight=700)
    unit(f, 976, 452, "32개 → 1개", "vec", "start", 14)
    f.text(976, 492, "SM 몇 개가 짧게 돎", 13.5, color=MUTED)
    route(f, [(640, MB + 4), (640, 252), (1000, 252), (1000, 366)], CMP, 2.2)
    note(f, 760, 280, 4, "다시 읽기", CMP)
    arrow(f, 1120, 366, 1120, MB + 4, CMP, 2.4)
    note(f, 1144, 280, 5, "출력 쓰기", CMP)
    f.text(70, 546, "head 128개는 64개씩 나눠 커널을 2번 실행함 (B200)", 13.5, color=MUTED)
    res_box(f, 70, 572, 560, (GOOD_L, GOOD, "QKᵀ → softmax → PV가 SM 안에서 이어짐", "행렬 · 벡터 유닛이 같은 SM에 있음"))
    res_box(f, 650, 572, 610, (WARN_L, WARN, "SM 32개만 일하고, 합치기가 1번 더", "나머지 SM 116개는 쉼 · 요청이 많으면 합칠 일 없음"))
    save(f)


# ---------------------------------------------------------------- x20 ~ x23 ④ 손해 요소 A ~ D별 비교
def fpanel(f, px, py, h, name, sub):
    f.rect(px, py, PW, h, WHITE, BOX_E, 14, 1.3)
    f.text(px + 20, py + 36, name, 20, weight=700)
    f.text(px + 34 + text_w(name, 20) * 1.15, py + 36, sub, 14.5, color=MUTED)


def kv_band(f, px, py, label="메모리 (HBM)"):
    """패널 위 메모리 띠 (py+52 ~ py+106) + 흩어진 KV 행 (페이지 6개 × 4행 · 고른 행 = 진한 파랑)."""
    hot = {0: 1, 1: 3, 2: 0, 3: 2, 4: 1, 5: 3}
    f.rect(px + 20, py + 52, PW - 40, 54, MEMBAND, MEMBAND_E, 10, 1.4)
    f.text(px + 34, py + 85, label, 15, weight=700, color=MEM)
    x0 = px + 34 + text_w(label, 15) + 16
    pw = (px + PW - 34 - x0) / 6
    for p in range(6):
        for r in range(4):
            f.rect(x0 + p * pw, py + 64 + r * 8, pw - 7, 5, MEM if hot[p] == r else "#c9dcf5", rx=1.5)


def issue_row(f, px, py, who):
    """코어 1개 안: [명령을 내는 곳 (빨간 테두리)] → [명령 카드] → [복사 장치]. 반환 = 명령 카드 가운데 x."""
    ps = pills(f, px + 52, py + 232, [(who, "sca", True)], 13.5)
    xa = ps[0][0] + ps[0][1] + 9
    arrow(f, xa, py + 228, xa + 22, py + 228, INK, 1.8)
    stack_cmd(f, xa + 26, py + 212)
    xb = xa + 26 + 66
    arrow(f, xb, py + 228, xb + 20, py + 228, INK, 1.8)
    w = dma(f, xb + 24, py + 234, "복사 장치", 13.5)
    cx = xb + 24 + w / 2
    arrow(f, cx, py + 108, cx, py + 214, MEM, 2.2)
    return xa + 52


def x20_gather_a():
    f = Fig("x20-gather-a", 1320, 530)
    title2(f, "④ A 명령을 내는 곳 — GPU는 SM 32곳이 나눠 내고, 다른 디바이스는 1곳이 차례로 냄",
           "요청 1개 · 고른 행 2,048개 · 빨간 테두리 = 코어마다 1곳뿐인 명령을 내는 곳")
    X, py, ph = [40, 462, 884], 112, 396
    heads = [("GPU", "B200 · 요청 1개면 SM 32개가 일함"), ("TPU · Ascend", "코어 1개를 그림"),
             ("Trainium2", "NeuronCore 1개를 그림")]
    for px, (n, sub) in zip(X, heads):
        fpanel(f, px, py, ph, n, sub)
        kv_band(f, px, py)
        f.rect(px + 20, py + 130, PW - 40, 196, BOX, BOX_E, 12, 1.4)
        f.text(px + 34, py + 154, "칩", 14.5, weight=700)
    # GPU — SM 4개 (32개 중)
    px = X[0]
    for k in range(4):
        x0 = px + 33 + k * 84
        f.rect(x0, py + 168, 78, 118, WHITE, INK, 10, 1.5)
        f.text(x0 + 10, py + 188, "SM", 13.5, weight=700)
        w = dma(f, x0 + 17, py + 218, "복사", 12)
        arrow(f, x0 + 17 + w / 2, py + 108, x0 + 17 + w / 2, py + 199, MEM, 2.2)
        for r in range(2):
            for j in range(8):
                f.rect(x0 + 11 + j * 7.5, py + 232 + r * 15, 4, 10, GRAY_M, rx=1)
        f.text(x0 + 39, py + 277, "스레드 32개", 12, "middle", 400, MUTED)
    f.text(px + PW / 2, py + 310, "SM마다 64행 · 스레드 1개당 2행", 13.5, "middle", 400, MUTED)
    badge(f, px + PW / 2, py + 366, "32곳이 동시에 냄 → 금방 끝남", GOOD_L, GOOD, GOOD, "middle", 15)
    # TPU · Ascend — 스칼라 1개가 2,048번
    px = X[1]
    f.rect(px + 33, py + 168, 330, 118, WHITE, INK, 10, 1.5)
    f.text(px + 47, py + 191, "코어 1개", 13.5, weight=700)
    cmd = issue_row(f, px, py, "스칼라 1개")
    f.text(cmd, py + 272, "× 2,048 · 차례로", 14, "middle", 700, BAD)
    f.text(px + PW / 2, py + 310, "TPU는 TensorCore마다, Ascend는 코어마다 1개", 13.5, "middle", 400, MUTED)
    badge(f, px + PW / 2, py + 366, "1곳이 2,048번 → TPU 약 100 µs", BAD_L, BAD, BAD, "middle", 15)
    # Trainium2 — GpSimd가 명령을 만들고, ③ top-k와 나눠 씀
    px = X[2]
    f.rect(px + 33, py + 168, 330, 118, WHITE, INK, 10, 1.5)
    f.text(px + 47, py + 191, "NeuronCore 1개", 13.5, weight=700)
    issue_row(f, px, py, "GpSimd")
    badge(f, px + 52, py + 272, "③ top-k도 같은 코어", BAD_L, BAD, BAD, "start", 13)
    f.text(px + PW / 2, py + 310, "흩어 읽기 명령은 GpSimd만 만듦", 13.5, "middle", 400, MUTED)
    badge(f, px + PW / 2, py + 366, "③ top-k와 같은 코어를 나눠 씀", BAD_L, BAD, BAD, "middle", 15)
    save(f)


def x21_gather_b():
    f = Fig("x21-gather-b", 1320, 530)
    title2(f, "④ B 명령 1개가 옮기는 행 수 — GPU는 4행씩, TPU · Ascend는 1행씩 옮김",
           "고른 행 2,048개 · 줄무늬 = KV cache (페이지 6개) · 진한 파랑 = 명령 1개가 옮기는 행 · 초록 = 손해 없음 · 빨강 = 손해")
    rows = [("GPU B200", "SM 안 복사 장치 (TMA)", {0: 1, 2: 3, 3: 0, 5: 2},
             (GOOD_L, GOOD, "명령 1개 = 4행", "데이터를 기다리지 않고 다음 명령을 냄")),
            ("TPU · Ascend", "스칼라 코어 (유닛)", {2: 3},
             (BAD_L, BAD, "명령 1개 = 1행", "2,048행 = 명령 2,048개 · TPU 1개 약 50 ns")),
            ("대응 — 페이지 단위로 고름", "TPU (sglang-jax)", {2: "all"},
             (GOOD_L, GOOD, "명령 1개 = 64행 (페이지 1개)", "같은 2,048토큰 = 명령 32개"))]
    kx, pw = 500, 58
    for k, (name, sub, hot, res) in enumerate(rows):
        y = 112 + k * 138
        f.rect(40, y, 1240, 122, WHITE if k < 2 else BOX, BOX_E, 14, 1.3)
        f.text(64, y + 54, name, 19, weight=700)
        f.text(64, y + 80, sub, 14, color=MUTED)
        cy = y + 62
        f.rect(356, cy - 18, 84, 36, WHITE, INK, 6, 1.6)
        f.text(398, cy + 6, "명령 1개", 14.5, "middle", 700)
        ky, bus = y + 38, y + 24
        far = kx + max(hot) * pw - 5
        f.line(440, cy, 462, cy, MEM, 1.8)
        f.line(462, cy, 462, bus, MEM, 1.8)
        f.line(462, bus, far, bus, MEM, 1.8)
        for p in range(6):
            h_ = hot.get(p)
            for r in range(5):
                on = h_ == "all" or h_ == r
                f.rect(kx + p * pw, ky + r * 13, pw - 10, 7, MEM if on else "#c9dcf5", rx=2)
            if h_ is None:
                continue
            gx = kx + p * pw - 5
            if h_ == "all":
                f.line(gx, bus, gx, ky + 4 * 13 + 7, MEM, 2.6)
            else:
                f.line(gx, bus, gx, ky + h_ * 13 + 3.5, MEM, 1.8)
                f.line(gx, ky + h_ * 13 + 3.5, gx + 5, ky + h_ * 13 + 3.5, MEM, 1.8)
        if k == 2:
            f.text(kx, y + 116, "고른 페이지 = 이어진 64행", 13, color=MUTED)
        res_box(f, 880, y + 20, 380, res)
    save(f)


def x22_gather_c():
    f = Fig("x22-gather-c", 1320, 672)
    title2(f, "④ C 최소 읽기 단위 — 행(656 B)보다 작으면 필요한 만큼만 읽음",
           "656 B 행 1개를 읽을 때 · 가로 = 바이트 (비례) · 진한 파랑 = 필요한 656 B · 회색 칸 = 최소 읽기 단위")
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
    f = Fig("x23-gather-d", 1320, 640)
    title2(f, "④ D 계산과 겹치기 — ④가 ⑤ 계산 뒤에 숨으면 드러나지 않음",
           "요청 1개 · 가로 = 시간 (길이는 개념) · 초록 = 숨음 · 빨강 = 드러남")
    tx = 420
    # 1) GPU — 버퍼 2개로 읽기 · 변환 · 계산이 겹침
    y = 112
    f.rect(40, y, 1240, 168, WHITE, BOX_E, 14, 1.3)
    f.text(64, y + 48, "GPU B200", 19, weight=700)
    f.text(64, y + 74, "버퍼 2개 · 타일 32개", 14, color=MUTED)
    for r, (lab, fill, st) in enumerate((("④ 읽기", MEM_L, MEM), ("④ 변환", WHITE, INK), ("⑤ 계산", GRAY_L, GRAY_M))):
        yy = y + 24 + r * 40
        f.text(tx - 16, yy + 18, lab, 14, "end", 700)
        for t in range(6):
            lane(f, tx + (t + r) * 52, yy, 46, fill, st, str(t + 1))
    hx = tx + 2 * 52 - 4
    f.rect(hx, y + 18, 54, 118, "none", GOOD, 6, 1.8, "5 4")
    f.text(hx + 27, y + 156, "같은 시간", 13, "middle", 700, GOOD)
    res_box(f, 880, y + 43, 380, (GOOD_L, GOOD, "④가 ⑤ 뒤에 숨음", "다음 타일을 읽는 동안 지금 타일을 계산함"))
    # 2) TPU — 명령 내기가 ⑤보다 훨씬 길어서 드러남
    y = 300
    f.rect(40, y, 1240, 150, WHITE, BOX_E, 14, 1.3)
    f.text(64, y + 48, "TPU", 19, weight=700)
    f.text(64, y + 74, "행마다 명령 · 추정", 14, color=MUTED)
    bw = 320
    f.text(tx - 16, y + 42, "④ 명령 내기", 14, "end", 700)
    f.rect(tx, y + 24, bw, 26, BAD, BAD, 5, 1)
    f.text(tx + bw - 12, y + 42, "약 100 µs", 13.5, "end", 700, WHITE)
    for r, (lab, col, s) in enumerate((("④ 데이터 이동", MEM, "합쳐 약 0.4 µs"), ("⑤ 계산", GRAY_M, "합쳐 약 0.25 µs"))):
        yy = y + 64 + r * 40
        f.text(tx - 16, yy + 18, lab, 14, "end", 700)
        for t in range(8):
            f.rect(tx + 18 + t * 40, yy, 3, 26, col, col, 1, 1)
        f.text(tx + bw + 12, yy + 18, s, 13.5, "start", 700, col if col == MEM else INK)
    res_box(f, 880, y + 34, 380, (BAD_L, BAD, "④가 ⑤보다 훨씬 김", "겹쳐도 그 차이가 그대로 드러남"))
    # 3) HBM 밖 — 층 단위로 미리 읽어 왕복을 숨김
    y = 470
    f.rect(40, y, 1240, 150, WHITE, BOX_E, 14, 1.3)
    f.text(64, y + 44, "HBM 밖 메모리", 19, weight=700)
    f.text(64, y + 70, "MSA2 · 2층 앞을 미리 읽음", 14, color=MUTED)
    f.text(64, y + 94, "읽기 왕복 1 ~ 32 µs", 14, color=MUTED)
    for r, (lab, fill, st, layers, start) in enumerate(((("KV 읽기"), MEM_L, MEM, 5, 0), ("⑤ 계산", GRAY_L, GRAY_M, 3, 2))):
        yy = y + 36 + r * 44
        f.text(tx - 16, yy + 18, lab, 14, "end", 700)
        for i in range(layers):
            lane(f, tx + (start + i) * 84, yy, 78, fill, st, f"층 {i + 1}")
    hx = tx + 2 * 84 - 4
    f.rect(hx, y + 28, 86, 86, "none", GOOD, 6, 1.8, "5 4")
    f.text(hx + 43, y + 136, "층 3 읽기 + 층 1 계산", 13, "middle", 700, GOOD)
    res_box(f, 880, y + 34, 380, (GOOD_L, GOOD, "왕복이 계산 뒤에 숨음", "HBM에 다 둔 경우의 99.3% 처리량 (MSA2)"))
    save(f)


STAGE_FIGS = [x10_topk_gpu, x11_topk_tpu, x12_topk_ascend, x13_topk_trainium, x18_attn_gpu]
FACTOR_FIGS = [x20_gather_a, x21_gather_b, x22_gather_c, x23_gather_d]


ALL = [x01_need, x05_hw, x03_attn, x04_summary, x06_gather_flow, x08_topk_flow, x09_attn_flow] + STAGE_FIGS + FACTOR_FIGS

if __name__ == "__main__":
    keys = sys.argv[1:]
    for fn in ALL:
        if not keys or any(k in fn.__name__ for k in keys):
            fn()
