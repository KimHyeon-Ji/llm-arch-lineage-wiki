"""sparse-attention-device-dataflow-claude.md 그림 (이름이 x로 시작).

  python make_device_figures.py        → 이 폴더에 x*.svg · x*.png (PNG는 headless Chrome 2배)
  python make_device_figures.py x03    → 이름에 x03이 들어간 그림만

양식은 make_figures.py와 같음 (SVG 직접 작성, Noto Sans KR, 둥근 카드).
수치 출처는 본문 출처 표와 같음. 디바이스 스펙은 DEV 표에 모음.
"""
import sys

from make_figures import (Fig, card, pill, arrow, title, text_w, save, INK, MUTED, AXIS, GRID, BOX, BOX_E,
                          MEM, MEM_L, CMP, CMP_L, IDX, IDX_L, CVT, CVT_L, GRAY_L, GRAY_M)

WHITE = "#ffffff"
BAD, BAD_L = "#d6453d", "#fbe1df"      # GPU보다 불리 (병목이 생길 수 있음)
GOOD, GOOD_L = "#1baf7a", "#d9f4ea"    # GPU보다 유리


def legend(f, x, y, items, size=15, gap=36):
    for it in items:
        c, e, lab = it
        f.rect(x, y - 15, 18, 18, c, e, 3, 1.6)
        f.text(x + 26, y, lab, size)
        x += 26 + text_w(lab, size) + gap
    return x


# ---------------------------------------------------------------- 1. 디바이스와 무관한 흐름
def x01_flow():
    f = Fig("x01-flow", 1500, 610)
    title(f, "디바이스와 무관한 데이터 흐름 — 단계마다 읽기 형태 · 계산 종류 · 앞 단계 의존이 정해짐",
          "decode 1스텝 · 층 1개 · 쿼리 토큰 1개 · T = 문맥 길이 · k = 고르는 수 · 쿼리 투영 · 출력 투영은 dense와 같아 뺌")
    stages = [
        ("⓪ 새 토큰 저장", AXIS, GRAY_L, "쓰기 1행 (KV · 색인 키)", "투영 · 압축 (CSA · QSA)", "관계없음", "Q6"),
        ("② 색인 점수", IDX, IDX_L, "색인 키 전부 · 연속", "작은 행렬곱", "비례 (T 또는 T/4행)", "Q1 · Q5"),
        ("③ top-k", CVT, CVT_L, "점수 배열을 여러 번", "비교 · 선택 (행렬곱 아님)", "비례 + 고정 시간", "Q4 · Q6"),
        ("④ 고른 KV 읽기", MEM, MEM_L, "고른 k개만 · 모아 읽기", "FP8 · FP4 → BF16 변환", "고정 (k개)", "Q1 · Q2 · Q3"),
        ("⑤ attention", CMP, CMP_L, "칩 안 버퍼에서", "행렬곱 · softmax", "고정 (k개)", "Q5"),
    ]
    X0, W, G, Y0, H = 40, 262, 28, 120, 330
    rows = [("읽기", 3), ("계산", 4), ("문맥 T가 길면", 5)]
    for i, st in enumerate(stages):
        x = X0 + i * (W + G)
        name, col, lt = st[0], st[1], st[2]
        card(f, x, Y0, W, H, WHITE, BOX_E, col)
        f.text(x + 18, Y0 + 52, name, 21, weight=700)
        y = Y0 + 96
        for lab, k in rows:
            f.text(x + 18, y, lab, 14, weight=600, color=MUTED)
            f.rect(x + 14, y + 10, W - 28, 40, lt, rx=8)
            f.text(x + 26, y + 37, st[k], 16, weight=600)
            y += 74
        f.text(x + 18, Y0 + H - 20, "관련 질문  " + st[6], 14.5, weight=700, color=col if col != AXIS else MUTED)
        if i < len(stages) - 1:
            arrow(f, x + W + 3, Y0 + 48, x + W + G - 3, Y0 + 48, AXIS, 2.4)
    # ③ → ④ 주소 의존 (아래로 돌아 들어감)
    xa = X0 + 2 * (W + G) + W / 2
    xb = X0 + 3 * (W + G) + W / 2
    yb = Y0 + H + 44
    f.line(xa, Y0 + H + 4, xa, yb, CVT, 3)
    f.line(xa, yb, xb, yb, CVT, 3)
    arrow(f, xb, yb, xb, Y0 + H + 6, CVT, 3)
    pill(f, (xa + xb) / 2, yb + 44, "top-k 결과(위치 k개)가 ④의 읽기 주소가 됨 — dense에는 없는 경로", CVT_L, INK, 16, "middle", 700)
    # 선택 단계 묶음
    xs, xe = X0 + 1 * (W + G), X0 + 2 * (W + G) + W
    f.text(X0, yb + 44, "②③ = 선택 단계 · 앞 단계가 끝나야 다음 단계 시작", 15, weight=700, color=IDX)
    f.text(X0, 596, "관련 질문 = 2절 공통 틀의 질문 번호 (Q1 최소 읽기 단위 · Q2 주소 생성 · Q3 동시 읽기 요청량 · Q4 top-k 방식"
                    " · Q5 계산 유닛 · Q6 단계마다 고정 시간)", 13.5, color=MUTED)
    save(f)


# ---------------------------------------------------------------- 2. 공통 하드웨어 틀
# 상자 위치 (x, y, w, h) — 모든 디바이스 그림이 같은 자리를 씀
BOXES = {
    "addr": (370, 150, 560, 118),
    "sel":  (990, 150, 470, 118),
    "mem":  (40, 300, 290, 240),
    "move": (370, 300, 270, 240),
    "buf":  (680, 300, 250, 240),
    "mm":   (990, 300, 470, 114),
    "vec":  (990, 426, 470, 114),
    "sync": (40, 568, 1420, 96),
}
GENERIC = {
    "addr": ("주소 생성", "누가 · 언제 읽기 주소를 만드나", "Q2"),
    "sel":  ("선택 유닛", "③ top-k를 무엇으로 하나", "Q4"),
    "mem":  ("바깥 메모리", "KV cache · 색인 키를 둠", "Q1"),
    "move": ("이동 장치", "연속 읽기 · 모아 읽기", "Q3"),
    "buf":  ("칩 안 버퍼", "읽은 KV를 계산 전에 둠", ""),
    "mm":   ("행렬 유닛", "② 색인 점수 · ⑤ QK · PV", "Q5"),
    "vec":  ("벡터 유닛", "변환 · softmax · 압축", "Q5"),
    "sync": ("단계 사이", "커널 · op 실행과 동기", "Q6"),
}
QTXT = {"Q1": "최소 읽기 단위 · 용량", "Q2": "주소를 만드는 곳", "Q3": "동시 읽기 요청량", "Q4": "top-k 방식",
        "Q5": "최소 행렬 크기 · 형식", "Q6": "단계마다 고정 시간"}
QTXT_BOX = {"vec": "변환 · softmax를 맡는 곳"}
STATE = {"same": (WHITE, BOX_E, INK), "bad": (BAD_L, BAD, BAD), "good": (GOOD_L, GOOD, GOOD), "na": (GRAY_L, GRAY_M, MUTED)}


def frame(f, content=None, y_shift=0):
    """content = {상자: (굵은 글, 보조 글, 상태)} · None이면 일반 틀 (질문 번호 표시)."""
    def B(k):
        x, y, w, h = BOXES[k]
        return x, y + y_shift, w, h

    for k, (x, y, w, h) in ((k, B(k)) for k in BOXES):
        gen, gsub, q = GENERIC[k]
        if content is None:
            f.rect(x, y, w, h, BOX, BOX_E, 12, 1.6)
            f.text(x + 18, y + 34, gen, 20, weight=700)
            f.text(x + 18, y + 62, gsub, 15, color=MUTED)
        else:
            main, sub, st = content.get(k, ("", "", "same"))
            fill, edge, col = STATE[st]
            f.rect(x, y, w, h, fill, edge, 12, 2.2 if st in ("bad", "good") else 1.6)
            f.text(x + 18, y + 28, gen, 14, weight=700, color=col if st != "same" else MUTED)
            f.text(x + 18, y + 56, main, 17.5, weight=700)
            for j, s in enumerate(sub.split("\n") if sub else []):
                f.text(x + 18, y + 82 + j * 22, s, 14.5, color=INK)
    # 화살표
    mx, my, mw, mh = B("mem")
    vx, vy, vw, vh = B("move")
    bx, by, bw, bh = B("buf")
    ax, ay, aw, ah = B("addr")
    sx, sy, sw, sh = B("sel")
    cx, cy, cw, ch = B("mm")
    arrow(f, mx + mw + 4, my + mh / 2, vx - 4, vy + vh / 2, AXIS, 2.6)
    arrow(f, vx + vw + 4, vy + vh / 2, bx - 4, by + bh / 2, AXIS, 2.6)
    arrow(f, bx + bw + 4, by + bh / 2, cx - 4, by + bh / 2, AXIS, 2.6)
    arrow(f, vx + vw / 2, ay + ah + 4, vx + vw / 2, vy - 4, CVT, 3)
    arrow(f, sx - 4, sy + sh / 2, ax + aw + 4, ay + ah / 2, CVT, 3)
    f.text(sx - 30, sy - 12, "top-k 인덱스 → 다음 읽기 주소", 14.5, "end", 700, CVT)


def qpills(f, y_shift=0):
    for k in BOXES:
        x, y, w, h = BOXES[k]
        q = GENERIC[k][2]
        if q:
            pill(f, x + 18 + text_w(GENERIC[k][0], 14) + 12, y + y_shift + 29, f"{q} {QTXT_BOX.get(k, QTXT[q])}",
                 CVT_L if q in ("Q2", "Q4") else GRAY_L, INK, 13, "start", 700, 9)


def device_fig(name, head, sub, content, with_q=False):
    f = Fig(name, 1500, 730)
    title(f, head, sub)
    legend(f, 40, 128, [(WHITE, BOX_E, "GPU와 같거나 비슷함"), (BAD_L, BAD, "GPU보다 불리 — 병목이 될 수 있음"),
                        (GOOD_L, GOOD, "GPU보다 유리")], 15, 34)
    frame(f, content, 40)
    if with_q:
        qpills(f, 40)
    save(f)


# GPU (B200) — 기준
GPU = {
    "addr": ("계산하는 스레드가 직접 만듦", "인덱스 × 행 크기로 바로 계산\n다음 블록 인덱스를 미리 읽음", "same"),
    "sel":  ("SM 1개 · 히스토그램 4단계", "쿼리마다 약 14 µs + 후보 1만 개당 4.7 µs", "same"),
    "mem":  ("HBM3e 192 GB · 8 TB/s", "최소 읽기 단위 32 B (섹터)\n512 B씩 흩어 읽으면 연속보다\n약 5%p 낮음", "same"),
    "move": ("읽기 전담 스레드 · TMA", "행마다 명령 · Blackwell은 4행씩\n모아 옮김 (gather4)\n코어(SM)마다 필요한 양의\n1.1 ~ 4배를 동시에 보냄", "same"),
    "buf":  ("shared memory", "SM 148개 × 228 KB\n버퍼 2개를 번갈아 씀", "same"),
    "mm":   ("tensor core", "BF16 2,250 · FP8 4,500 TFLOPS\nq head 64개 단위로 계산", "same"),
    "vec":  ("CUDA core (같은 SM 안)", "FP8 · FP4 → BF16 변환 · softmax\n행렬 연산과 동시에 돎", "same"),
    "sync": ("커널마다 고정 시간 약 12 ~ 19 µs", "요청이 적을 때 시간을 정함 · 여러 코어가 나눠 계산하거나 커널을 합쳐 줄임", "same"),
}


def x02_frame():
    device_fig("x02-frame", "공통 하드웨어 틀 — 상자 8개 · 질문 6개 (GPU B200의 답을 채운 예)",
               "주황 화살표 = sparse에만 있는 경로 (top-k 결과가 다음 읽기 주소가 됨) · 다른 디바이스도 같은 자리에 그리고 다른 칸만 색으로 표시",
               GPU, with_q=True)


# ---------------------------------------------------------------- 4. 디바이스별 — 같은 틀, 다른 칸만 색
TPU = {
    "addr": ("scalar 코어가 행마다 복사 명령을 냄", "인덱스를 scalar용 메모리에 미리 읽어 둠\n행 1개마다 약 50 ns → 토큰 2,048개면 약 100 µs (추정)", "bad"),
    "sel":  ("정렬 기반 top-k", "정확한 top-k = 점수 행렬곱의 27배 (v5e)\nsglang-jax는 64토큰 페이지 단위로 고름", "bad"),
    "mem":  ("HBM 192 GiB · 7.37 TB/s", "512 B 타일 단위로 저장\n토큰 1개씩은 읽기 어려움\n(BF16 2개 · FP8 4개가\n32비트 1칸에 묶임)", "bad"),
    "move": ("DMA · SparseCore", "DMA 1개 흐름 1.13 TB/s\n약 10개를 동시에 보내야\n3.34 TB/s (TensorCore 1개)\nSparseCore = 모아 읽기 ·\n정렬 전용 유닛", "same"),
    "buf":  ("VMEM 64 MiB", "TensorCore마다\nscalar용 메모리 1 MiB\n(인덱스 · 주소용)", "same"),
    "mm":   ("MXU 256 × 256 (TensorCore마다 2개)", "BF16 2,307 · FP8 4,614 TFLOPS (칩)\nRoPE 64폭을 128로 채워 계산 · 저장", "same"),
    "vec":  ("VPU (같은 TensorCore 안)", "FP8 → BF16 변환 · softmax", "same"),
    "sync": ("크기는 컴파일 때 고정 · 프로그램 1개씩 실행", "k가 고정이라 문제 없음 · 프로그램 사이에서는 앞뒤 단계가 겹치지 않음", "same"),
}
ASC = {
    "addr": ("scalar 유닛이 인덱스를 하나씩 읽음", "고른 행마다 복사 명령 1번\n토큰 단위면 쿼리 1개 · 층 1개에 2,048번", "bad"),
    "sel":  ("indexer 연산자 안에서 top-k", "INT8 · 색인 head 64개 · k ≤ 2,048만 지원\n(910B · 910C)", "same"),
    "mem":  ("HBM 128 GB · 약 3.2 TB/s", "메모리 접근 단위 512 B\n(다음 세대 950은 128 B)\n복사는 32 B 정렬", "bad"),
    "move": ("MTE (복사 엔진)", "global memory →\nL1 · UB로 복사\n512 B 정렬이 빠름", "same"),
    "buf":  ("L1 · L0 · UB", "크기 비공개\nKV를 ND → NZ 형식으로\n바꿔 담음", "bad"),
    "mm":   ("Cube 코어 (AIC) · FP8 없음", "다이마다 24개 · INT8 · BF16\nKV · 색인 키는 INT8 + scale로 저장", "bad"),
    "vec":  ("Vector 코어 (AIV) · Cube와 다른 코어", "다이마다 48개 · Cube와 global memory로 주고받음\nQK → softmax → PV가 코어 사이를 오감", "bad"),
    "sync": ("graph 실행마다 시작 시간 0.6 ~ 0.8 ms", "graph로 묶어도 연산자마다 시작 비용이 남음", "bad"),
}
TRN = {
    "addr": ("범용 코어(GpSimd) 8개가 복사 명령을 만듦", "모아 읽기는 이 방식만 지원\ntop-k와 같은 엔진을 나눠 씀", "bad"),
    "sel":  ("범용 코어의 top-k 명령 (Trainium3부터)", "후보 6.5만 개 미만 · (4 × 후보 수 + k) cycle\n6.5만 개 · k 2,048이면 약 220 µs (계산값)", "bad"),
    "mem":  ("HBM 96 GiB · 2.9 TB/s", "버퍼 줄마다 2 KiB 이상\n권장 · 256 B 미만은\n명령 비용이 대부분", "bad"),
    "move": ("DMA 엔진 16개", "코어마다 · 전송마다\n약 1.3 µs 고정 비용\nDSA 커널: 실제 바이트의\n약 16배를 옮김", "bad"),
    "buf":  ("SBUF 28 MiB", "버퍼 128줄\n× 224 KiB\nPSUM 2 MiB", "same"),
    "mm":   ("Tensor Engine 128 × 128", "BF16 667 · FP8 1,299 TFLOPS (칩)\nq head 수만큼만 채우면 배열이 빔 → 배치를 바꿔 521 → 402 µs", "same"),
    "vec":  ("Vector · Scalar 엔진 (같은 코어)", "형식 변환 · exp", "same"),
    "sync": ("크기는 컴파일 때 고정 · 명령마다 약 100 cycle", "배치 · 길이는 정해 둔 크기로 맞춤", "same"),
}
GROQ = {
    "addr": ("컴파일러가 정한 일정 + Gather 명령", "주소 목록을 stream으로 받아 읽음\n읽는 개수는 컴파일 때 고정 (k가 고정이라 가능)", "same"),
    "sel":  ("정렬 명령 없음 (공개 자료 기준)", "비교 · 마스크 연산으로 짜야 함 (추정)", "bad"),
    "mem":  ("SRAM 230 MB · 80 TB/s", "HBM 없음 · 읽기 단위 320 B\nDSA 요청 1개(128K)의\nKV에 칩 약 27개", "bad"),
    "move": ("stream으로 바로 전달", "왕복 대기가 없음\n(일정이 컴파일 때\n정해짐)", "good"),
    "buf":  ("따로 없음", "SRAM이 곧 저장소", "na"),
    "mm":   ("MXM · FP16 188 TFLOPS", "읽기가 매우 빨라 모든 종류에서 계산이 시간을 정함\n(계산 스펙 ÷ 대역폭 = 2.4 FLOP/B)", "bad"),
    "vec":  ("VXM (벡터 유닛)", "변환 · softmax", "same"),
    "sync": ("컴파일 때 정한 일정 · 시간 변동 없음", "문맥 길이는 정해 둔 크기 + 마스크로 처리", "same"),
}
OFF = {
    "addr": ("GPU 스레드 · GPU가 보내는 RDMA", "CPU 메모리는 GPU 스레드가 직접 읽음\nSSD는 GPU가 RDMA로 요청 (MSA2)", "same"),
    "sel":  ("GPU에서 처리", "색인 키는 HBM에 둠", "same"),
    "mem":  ("CPU 메모리 · SSD", "PCIe 5 64 GB/s\nNVLink-C2C 450 GB/s\nSSD 4 KiB 페이지\n읽기 1번 약 32 µs", "bad"),
    "move": ("PCIe · NVLink-C2C", "PCIe 요청 최대 128 B\n왕복 1 ~ 1.6 µs\nSSD에서 토큰 1개(256 B)를\n읽으면 94%를 버림", "bad"),
    "buf":  ("HBM = 캐시", "자주 고르는 블록을\nHBM에 둠\n(MSA2 적중률 91.5%,\n요청 평균 81.6%)", "good"),
    "mm":   ("GPU tensor core (같음)", "읽기가 느려 모든 종류에서 읽기가 시간을 정함", "same"),
    "vec":  ("GPU CUDA core (같음)", "변환 · softmax", "same"),
    "sync": ("인덱스 → KV 왕복이 µs ~ 수십 µs", "MSA2는 2층 앞을 미리 읽어 숨김 · 미리 읽지 못하면 top-k 다음에 왕복 시간을 그대로 기다림", "bad"),
}


def x03_tpu():
    device_fig("x03-tpu", "TPU (Ironwood) — 행마다 복사 명령 · 512 B 타일 · 정렬 기반 top-k가 불리함",
               "공개 문서 · 구현 기준 · GPU와 다른 칸만 색으로 표시 · 칩 1개 = TensorCore 2개 (칩렛마다 1개)", TPU)


def x04_ascend():
    device_fig("x04-ascend", "Ascend 910C — 행렬 · 벡터 코어가 분리되고 FP8이 없으며, 행마다 scalar가 복사함",
               "공개 문서 · vllm-ascend 연산자 코드 기준 · GPU와 다른 칸만 색으로 표시 · 910C = 다이 2개", ASC)


def x05_trainium():
    device_fig("x05-trainium", "Trainium2 — 모아 읽기 명령을 범용 코어가 만들고, 작은 전송은 고정 비용이 큼",
               "AWS Neuron 문서 · 공개 DSA 커널 기준 · GPU와 다른 칸만 색으로 표시 · 칩 1개 = NeuronCore 8개", TRN)


def x06_groq():
    device_fig("x06-groq", "Groq LPU — 저장 용량이 먼저 막히고, 읽기가 빨라 계산이 병목이 됨",
               "1세대 LPU 공개 자료 기준 (다음 세대 SRAM 500 MB · 150 TB/s) · GPU와 다른 칸만 색으로 표시", GROQ)


def x07_offload():
    device_fig("x07-offload", "HBM 밖 메모리 (CPU 메모리 · SSD) — 최소 읽기 단위와 왕복 시간이 정함",
               "GPU는 그대로 두고 KV를 HBM 밖에 둔 경우 · 공개 측정 · MSA2 논문 기준 · GPU와 다른 칸만 색으로 표시", OFF)


# ---------------------------------------------------------------- 5. 비교 — 계산 ÷ 읽기 (디바이스 × 종류)
# (이름, 메모리, BF16 TFLOPS, FP8 TFLOPS (없으면 None), KV 읽기 대역폭 TB/s, 묶음)
DEV = [
    ("GPU B200", "HBM", 2250, 4500, 8.0, "hbm"),
    ("TPU Ironwood", "HBM", 2307, 4614, 7.37, "hbm"),
    ("Ascend 910C", "HBM", 780, None, 3.2, "hbm"),
    ("Trainium2", "HBM", 667, 1299, 2.9, "hbm"),
    ("Groq LPU", "SRAM", 188, None, 80.0, "sram"),
    ("B200 + CPU 메모리", "NVLink-C2C", 2250, 4500, 0.45, "off"),
    ("B200 + CPU 메모리", "PCIe 5", 2250, 4500, 0.064, "off"),
]
# (이름, 모델, KV 1행 FLOP (쿼리 1개), KV 1행 바이트, 행렬곱 형식) — 바이트 · 형식은 GPU 배포 형식 (o03과 같음)
KINDS = [
    ("DSA", "q head 128 · 656 B", 128 * 2 * (576 + 512), 656, "bf16"),
    ("CSA", "q head 64 · 336 B", 64 * 2 * (512 + 512), 336, "bf16"),
    ("MSA", "q head 16 · FP8 행렬곱", 16 * 2 * 256, 256, "fp8"),
    ("QSA", "q head 12 · 1,024 B", 12 * 2 * 512, 1024, "bf16"),
]


def balance(kind, dev):
    """계산 시간 ÷ 읽기 시간 (%) · FP8 행렬곱이 없는 디바이스는 BF16(FP16) 스펙으로 나눔."""
    _, _, flop, b, mm = kind
    _, _, bf16, fp8, bw, _ = dev
    peak = (fp8 if (mm == "fp8" and fp8) else bf16) * 1e12
    return (flop / peak) / (b / (bw * 1e12)) * 100


def cell_color(r):
    if r >= 100:
        return CMP_L if r < 1000 else CMP          # 계산이 10배 미만 / 이상
    return "#a9cbf2" if r > 2 else MEM              # 읽기가 50배 미만 / 이상


def fmt(r):
    if r >= 100:
        x = r / 100
        return "계산", (f"{x:.1f}배" if x < 10 else f"{x:,.0f}배")
    y = 100 / r
    return "읽기", (f"{y:.1f}배" if y < 10 else f"{y:,.0f}배")


def x08_balance():
    f = Fig("x08-balance", 1500, 640)
    title(f, "계산 ÷ 읽기 — HBM 디바이스는 GPU와 같은 패턴, SRAM은 모두 계산이, HBM 밖은 모두 읽기가 시간을 정함",
          "칸 = 쿼리 1개가 KV 1행에 쓰는 계산 시간과 그 행을 읽는 시간 중 긴 쪽이 몇 배인지 · 스펙 기준 · KV 형식은 GPU 배포 형식 · HBM 밖은 KV를 전부 그곳에서 읽는다고 가정")
    X0, Y0 = 230, 200
    CW, CH = 176, 82
    groups = [("hbm", "HBM 디바이스", BOX), ("sram", "SRAM", BOX), ("off", "GPU + HBM 밖 메모리", BOX)]
    for g, lab, col in groups:
        idx = [i for i, d in enumerate(DEV) if d[5] == g]
        xa, xb = X0 + idx[0] * CW + 4, X0 + (idx[-1] + 1) * CW - 4
        f.rect(xa, 112, xb - xa, 30, GRAY_L, rx=8)
        f.text((xa + xb) / 2, 133, lab, 15, "middle", 700)
    for j, d in enumerate(DEV):
        cx = X0 + j * CW + CW / 2
        f.text(cx, 166, d[0], 15.5, "middle", 700)
        bal = (d[2]) / d[4]
        f.text(cx, 188, f"{d[1]} · " + (f"{bal:.1f}" if bal < 10 else f"{bal:,.0f}") + " FLOP/B", 13, "middle", color=MUTED)
    for i, k in enumerate(KINDS):
        y = Y0 + 10 + i * (CH + 10)
        f.text(40, y + 36, k[0], 21, weight=700)
        f.text(40, y + 62, k[1], 13.5, color=MUTED)
        for j, d in enumerate(DEV):
            r = balance(k, d)
            x = X0 + j * CW
            fill = cell_color(r)
            f.rect(x + 4, y, CW - 8, CH, fill, rx=10)
            dark = fill in (CMP, MEM)
            col = WHITE if dark else INK
            a, b = fmt(r)
            f.text(x + CW / 2, y + 34, ("계산이 읽기의" if a == "계산" else "읽기가 계산의"), 13.5, "middle", 600, col)
            f.text(x + CW / 2, y + 62, b, 21, "middle", 700, col)
    yl = Y0 + 10 + 4 * (CH + 10) + 26
    legend(f, 40, yl, [(CMP_L, "none", "계산이 정함 · 10배 미만"), (CMP, "none", "계산이 정함 · 10배 이상"),
                       ("#a9cbf2", "none", "읽기가 정함 · 50배 미만"), (MEM, "none", "읽기가 정함 · 50배 이상")], 14.5, 30)
    f.text(40, yl + 32, "FLOP/B = 행렬곱 스펙(BF16, Groq는 FP16) ÷ KV를 읽는 대역폭 · MSA는 FP8 스펙으로 나눔 (FP8이 없는 Ascend 910C · Groq는 BF16 · FP16 스펙)"
                        " · Ascend 910C 계산 · 대역폭은 2차 자료 · 추정", 13, color=MUTED)
    save(f)


ALL = [x01_flow, x02_frame, x03_tpu, x04_ascend, x05_trainium, x06_groq, x07_offload, x08_balance]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(w in fn.__name__ for w in want):
            fn()
