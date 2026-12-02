"""데이터 이동 정리(guide-dataflow.md) 그림 — 연산기(SM) ↔ 메모리(HBM) 사이 이동과 SM 안 계산.

  <venv python> tools/make_dataflow_figs.py         → figures/m*.svg · *.png
  <venv python> tools/make_dataflow_figs.py print   본문 수치 출력

수치는 sim_terms.py의 op 목록(layer_types · ops_layer, dataflow 장부와 격자 검사 일치)에서 가져옴.

m1-gpu-map      GPU 안 데이터 길 — roofline이 세는 것 / 못 세는 것
m2-full-flow    Full attention 층 1개: KV 전부를 page 단위로 읽어 SM 안에서 끝냄
m3-sparse-flow  Sparse 층 1개 (DSA): op 4개, op 사이 중간값이 HBM을 거침
m4-inside-sm    SM 안: top-k(일하는 SM 수) · 골라 읽기(주소 · 덩어리)
m5-hybrid-flow  Hybrid linear 층 1개 (KDA): state 전부 읽고 다시 씀
m6-step-mix     한 스텝 이동량 구성 (모델 전체 · 가중치 제외)
m7-points       모델링 포인트 지도 ① ~ ⑨
o1-store-vs-read  의견 1: 저장량 = HBM 칸 크기, 읽는 양 = 화살표 굵기
o2-access         의견 2: 덩어리 크기 · 주소를 아는 시점 (Full · 블록 · 토큰)
o3-granularity    의견 3: 고르는 단위 b에 따라 같이 바뀌는 화살표 세 개
e1-toy-full       작은 예제 ① Full: 과거 토큰 8개 — 8줄 저장, 8줄 읽기
e2-toy-dsa        작은 예제 ② DSA: 8개 중 2개 — 색인 키 8개를 먼저 읽음
e3-fusion         같은 알고리즘 다른 실행 ①: 커널 경계 · 중간값 · L2 (점수 왕복 vs 커널 합침)
e4-split          같은 알고리즘 다른 실행 ②: split 전후 (SM 채움 vs 부분합 왕복 · 합치기 커널)
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import make_guide_figs as gf    # noqa: E402  (sim_terms · make_report · make_synthesis_report 경로와 FIG 위치를 같이 잡음)

st, mr, ms = gf.st, gf.mr, gf.ms
W = ms.W
MODELS, NAME = ms.MODELS, ms.NAME
INK, MU = mr.INK, mr.MUTED
READ_C, WRITE_C = gf.READ_C, gf.WRITE_C
KV_L = gf.KV_L
PINK = "#e87ba4"
TEAL = "#0e7490"
DONE_C, MISS_C = "#1f4fa3", "#b42318"          # roofline이 세는 것 / 못 세는 것 표시
HBM_BG, SM_BG = "#f3f4f7", "#eef3f8"
HW = st.M("dsa-v32")["map"]["hw"]
box, pill, dash, kb = gf.box, gf.pill, gf.dash, gf.kb


# ------------------------------------------------------------------ 그리기 도구
def arrow(f, x1, y1, x2, y2, color=mr.AXIS, sw=2.2):
    """굵기에 맞춘 화살촉."""
    a = math.atan2(y2 - y1, x2 - x1)
    hl = 10 + sw * 1.1
    bx, by = x2 - hl * 0.8 * math.cos(a), y2 - hl * 0.8 * math.sin(a)
    f.line(x1, y1, bx, by, color, sw)
    p = [(x2, y2), (x2 - hl * math.cos(a - 0.45), y2 - hl * math.sin(a - 0.45)),
         (x2 - hl * math.cos(a + 0.45), y2 - hl * math.sin(a + 0.45))]
    f.raw('<polygon points="' + " ".join(f"{px:.1f},{py:.1f}" for px, py in p) + f'" fill="{color}"/>')


def dash_arrow(f, x1, y, x2, color="#8a90a2"):
    dash(f, x1, y, x2 - 10, y, color)
    f.raw(f'<polygon points="{x2:.1f},{y:.1f} {x2 - 11:.1f},{y - 6:.1f} {x2 - 11:.1f},{y + 6:.1f}" fill="{color}"/>')


def marker(f, x, y, n, color):
    f.raw(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="15" fill="{color}"/>')
    f.text(x, y + 6, str(n), 16, "middle", 800, "#ffffff")


def chip(f, x, y, w, h, title, sub, color, dashed=False, tsize=15):
    """HBM 안의 데이터 칸 — 왼쪽 색 막대 + 이름 + 설명. dashed = 커널 사이 중간값."""
    if dashed:
        f.raw(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8" fill="#ffffff" '
              f'stroke="{color}" stroke-width="2" stroke-dasharray="6 4"/>')
    else:
        f.rect(x, y, w, h, "#ffffff", color, 8, 2)
        f.rect(x, y, 8, h, color, "none", 3)
    cx = x + w / 2 + (0 if dashed else 4)
    if sub:
        f.text(cx, y + h / 2 - 3, title, tsize, "middle", 800)
        f.text(cx, y + h / 2 + 18, sub, 12.5, "middle", 500, MU)
    else:
        f.text(cx, y + h / 2 + 6, title, tsize, "middle", 800)


def op_box(f, x, y, w, h, title, lines, unit=None, unit_c=TEAL, fill="#ffffff", stroke="#b8c7e0"):
    f.rect(x, y, w, h, fill, stroke, 10, 1.6)
    f.text(x + w / 2, y + 32, title, 17, "middle", 800)
    yy = y + 60
    for t in lines:
        f.text(x + w / 2, yy, t, 13.5, "middle", 500, INK)
        yy += 22
    if unit:
        pw = mr.text_w(unit, 13) + 22
        f.rect(x + (w - pw) / 2, y + h - 36, pw, 24, unit_c, "none", 12)
        f.text(x + w / 2, y + h - 19, unit, 13, "middle", 800, "#ffffff")


def band(f, y, h, label, sub=None, fill=HBM_BG, x0=40, x1=None):
    x1 = x1 or W - 40
    f.rect(x0, y, x1 - x0, h, fill, "none", 10)
    f.text(x0 + 16, y + 26, label, 16, weight=800, color=INK)
    if sub:
        f.text(x0 + 16, y + 46, sub, 12.5, color=MU)


def sw_of(frac, ref=0.2):
    """굵기 = 바이트 비율의 제곱근 (ref에서 약 11)."""
    return 2.4 + 9 * math.sqrt(max(frac, 0) / ref)


def p1(v):
    return f"{v:.0%}" if v >= 0.095 else f"{v:.1%}" if v >= 0.001 else f"{v:.2%}"


def sm_grid(f, x, y, lit, n=132, cols=12, s=14, g=4, color=mr.BLUE):
    for i in range(n):
        r, c = divmod(i, cols)
        f.rect(x + c * (s + g), y + r * (s + g), s, s, color if i < lit else "#dfe3ec", "none", 3)
    return cols * (s + g) - g, ((n - 1) // cols + 1) * (s + g) - g


# ------------------------------------------------------------------ 수치
def dsa_layer(B=1, T=131072):
    """DSA 층 1개의 op별 바이트 (요청별 데이터 + 중간값)."""
    _, _, ops = st.layer_types("dsa-v32", B, T)[0]
    by = {o["name"]: o["bytes"] for o in ops}
    ref = st.ops_layer("mla-v31", B, T)["kv_stream"]
    g = lambda nm, k: by.get(nm, {}).get(k, 0)   # noqa: E731
    names = [o["name"] for o in ops]
    n_idx = next(n for n in names if n.startswith("색인 점수"))
    n_att = next(n for n in names if n.startswith("골라 읽기"))
    n_cmb = next((n for n in names if n.startswith("split")), None)
    d = dict(idx_r=g(n_idx, "idx_r"), score_w=g(n_idx, "select_w"), score_r=g("top-k", "select_r"),
             pos_w=g("top-k", "select_w"), pos_r=g(n_att, "select_r"), gather=g(n_att, "kv_gather"),
             split_w=g(n_cmb, "split_w") if n_cmb else 0, split_r=g(n_cmb, "split_r") if n_cmb else 0,
             new=g("KV · 색인 키 쓰기", "kv_w") + g("KV · 색인 키 쓰기", "idx_w"))
    topk = next(o for o in ops if o["kind"] == "topk")
    t_topk, _ = st.op_time_us(topk, HW)
    return d, ref, t_topk


def kda_ratio():
    L = st.ledger_layer("kda-k3", 1, 131072)
    return (L["state_r"] + L["state_w"]) / L["weight"], L


CATS = [("kv_stream", "KV 연속 읽기", mr.BLUE), ("kv_gather", "KV 골라 읽기", TEAL), ("idx", "색인 키 읽기", mr.ORANGE),
        ("select", "점수 · 위치 왕복", PINK), ("split", "부분합 왕복", mr.YELLOW), ("state", "state 왕복", mr.GREEN),
        ("new", "새 줄 쓰기", mr.GRAY)]


def step_mix(mid, B, T):
    """모델 전체 · decode 1스텝 · 가중치 · 활성값 제외."""
    out = {k: 0.0 for k, _, _ in CATS}
    if mid == "mla-v31":
        o = st.ops_layer(mid, B, T)
        L = st.D(mid, B, T)["n_layer"]
        out["kv_stream"] = L * o["kv_stream"]
        out["new"] = L * o["kv_w"]
        return out
    for _, L, ops in st.layer_types(mid, B, T):
        for op in ops:
            for k, v in op["bytes"].items():
                key = {"kv_stream": "kv_stream", "kv_gather": "kv_gather", "idx_r": "idx", "select_r": "select",
                       "select_w": "select", "split_r": "split", "split_w": "split", "state_r": "state", "state_w": "state",
                       "conv_r": "state", "conv_w": "state", "cst_r": "state", "cst_w": "state", "kv_w": "new",
                       "idx_w": "new"}.get(k)
                if key:
                    out[key] += L * v
    return out


# ------------------------------------------------------------------ m1 GPU 안 데이터 길
def m1():
    f = mr.Fig("m1-gpu-map", W, 900)
    mr.title(f, "GPU 안에서 데이터가 움직이는 길 — 지금 시뮬레이터(roofline)는 화살표 바이트와 행렬 곱 계산량만 셈",
             "H200 기준 · 번호 = 모델링 포인트 ① ~ ⑨ (참조표 A와 같음) · 파란 번호 = 지금도 세지만 하나로 뭉뚱그림, 빨간 번호 = 못 세거나 0으로 셈")
    # HBM
    f.rect(40, 120, 400, 510, HBM_BG, "#c9ccd6", 12, 1.4)
    f.text(60, 154, "HBM — GPU 메모리", 19, weight=800)
    f.text(60, 180, "141 GB · 초당 4.8 TB", 14, color=MU)
    rows = [("가중치", "요청 수와 무관 · 매 스텝 읽음", mr.GRAY, False),
            ("KV cache (page 단위)", "요청마다 · 토큰마다 쌓임", mr.BLUE, False),
            ("색인 키 (sparse)", "토큰마다 작은 키", mr.ORANGE, False),
            ("state (hybrid)", "요청마다 고정 크기", mr.GREEN, False),
            ("중간값 — 점수 · 위치 · 부분합", "op 사이에서 잠깐 머묾", mr.YELLOW, True)]
    for i, (t, s, c, dsh) in enumerate(rows):
        chip(f, 60, 205 + i * 82, 360, 66, t, s, c, dsh)
    # L2
    box(f, 560, 210, 150, 330, [("L2 캐시", 17, 800, INK), ("50 MB", 15, 700, INK), ("", 8, 400, INK),
                                ("최근 읽고 쓴", 13, 500, MU), ("값이 잠깐 남음", 13, 500, MU)])
    for xa, xb in ((444, 556), (714, 818)):
        arrow(f, xa, 330, xb, 330, READ_C, 9)
        arrow(f, xb, 420, xa, 420, WRITE_C, 5)
    f.text(500, 312, "읽기", 14, "middle", 800, READ_C)
    f.text(500, 452, "쓰기", 14, "middle", 800, WRITE_C)
    f.text(766, 312, "읽기", 14, "middle", 800, READ_C)
    f.text(766, 452, "쓰기", 14, "middle", 800, WRITE_C)
    marker(f, 486, 375, 2, DONE_C)
    marker(f, 516, 375, 3, MISS_C)
    marker(f, 766, 375, 4, MISS_C)
    marker(f, 410, 154, 1, MISS_C)
    # SM
    f.rect(820, 120, 600, 510, SM_BG, "#b8c7e0", 12, 1.4)
    f.text(840, 154, "SM (연산기 묶음) 1개", 19, weight=800)
    f.text(840, 180, "132개가 일을 나눠 받음", 14, color=MU)
    box(f, 850, 205, 540, 110, [("공유 메모리 · 레지스터", 16, 800, INK),
                                ("SM마다 228 KB · 256 KB", 14, 500, INK),
                                ("HBM에서 읽어 온 덩어리와 중간 결과를 잠깐 둠", 13, 500, MU)], fill="#ffffff")
    marker(f, 1372, 225, 5, MISS_C)
    box(f, 850, 345, 260, 140, [("tensor core", 17, 800, INK), ("행렬 곱", 14, 700, INK),
                                ("QKᵀ · ×V · 색인 점수 · 투영", 13, 500, MU)], fill="#dbe8fb", stroke="none")
    box(f, 1130, 345, 260, 140, [("일반 연산기", 17, 800, INK), ("지수 · 덧셈 · 비교", 14, 700, INK),
                                 ("softmax · state 갱신 · top-k", 13, 500, MU)], fill="#e6f5ee", stroke="none")
    marker(f, 1340, 362, 6, MISS_C)
    marker(f, 1372, 362, 7, MISS_C)
    for xc in (980, 1260):
        arrow(f, xc - 14, 318, xc - 14, 342, mr.AXIS, 2)
        arrow(f, xc + 14, 342, xc + 14, 318, mr.AXIS, 2)
    pk = HW["peak"]
    f.text(850, 525, f"계산 속도: tensor core BF16 {pk['bf16'] / 1e12:,.0f} · FP8 {pk['fp8'] / 1e12:,.0f} TFLOPS", 13.5, color=INK)
    f.text(850, 550, f"일반 연산기 {pk['vec'] / 1e12:,.0f} TFLOPS — tensor core BF16의 {pk['vec'] / pk['bf16'] * 100:.0f}% 수준", 13.5, color=INK)
    f.text(850, 575, "top-k의 비교 · 세기는 계산량(FLOP)으로 안 잡힘", 13.5, color=INK)
    f.text(850, 605, "커널(op) 하나가 끝나면 결과를 HBM에 쓰고, 다음 커널이 다시 읽음", 13, color=MU)
    # SM 132개
    f.text(1460, 154, "SM 132개", 17, weight=800)
    gw, gh = sm_grid(f, 1460, 172, 2)
    marker(f, 1700, 148, 8, MISS_C)
    f.text(1460, 172 + gh + 26, "일거리(행)가 적으면 일부만 일함", 13.5, weight=700)
    f.text(1460, 172 + gh + 48, "예: 요청 1개의 top-k = 행 1개", 13, color=MU)
    f.text(1460, 172 + gh + 68, "→ SM 1 ~ 몇 개만 일함", 13, color=MU)
    yq = 172 + gh + 104
    f.text(1460, yq, "op는 차례로", 17, weight=800)
    marker(f, 1700, yq - 6, 9, MISS_C)
    for i, t in enumerate(("op A", "op B", "op C")):
        f.rect(1460 + i * 90, yq + 18, 64, 34, "#ffffff", "#b8c7e0", 6, 1.4)
        f.text(1492 + i * 90, yq + 41, t, 13, "middle", 700)
        if i < 2:
            dash_arrow(f, 1526 + i * 90, yq + 35, 1548 + i * 90)
    f.text(1460, yq + 76, "앞 op가 끝나야 시작", 13, color=MU)
    f.text(1460, yq + 96, "op마다 시작 비용", 13, color=MU)
    # 아래 — 세는 것 / 못 세는 것
    f.rect(40, 660, 820, 160, "#eaf1fb", "none", 10)
    f.text(60, 692, "지금 roofline이 세는 것 (일반 경로)", 17, weight=800, color=DONE_C)
    for i, t in enumerate(("② HBM ↔ SM 바이트 ÷ 대역폭 (값 하나, 데이터 종류 구분 없음)",
                           "계산량 ÷ 피크 (tensor core 기준 값 하나)",
                           "→ op 시간 = 둘 중 긴 쪽, 앞에 고정 비용을 더함")):
        f.text(60, 726 + i * 28, t, 15, weight=700 if i < 2 else 500)
    f.rect(900, 660, 820, 160, "#fbefee", "none", 10)
    f.text(920, 692, "못 세는 것 — sparse · hybrid에서 커짐", 17, weight=800, color=MISS_C)
    for i, t in enumerate(("① 요청당 고정 저장(state) · ③ state 다시 쓰기 — 0으로 셈",
                           "④ 읽는 모양 — 작은 덩어리로 흩어 읽으면 대역폭을 다 못 씀 · ⑤ 중간값 HBM 왕복",
                           "⑥ 일반 연산기 계산 · ⑦ 비교(top-k) — 피크가 다르거나 FLOP 0",
                           "⑧ SM 일부만 일함 · ⑨ 앞 op 기다림 · op 수만큼 시작 비용")):
        f.text(920, 722 + i * 26, t, 14.5, weight=600)
    mr.takeaway(f, 868, "sparse · hybrid가 새로 만든 일은 대부분 빨간 번호 쪽 — attention 노드 하나를 op로 나누고, 화살표 · 상자마다 값을 붙이는 것이 모델링")
    mr.save(f)


# ------------------------------------------------------------------ m2 Full attention 층
def m2():
    f = mr.Fig("m2-full-flow", W, 720)
    mr.title(f, "Full attention 층 1개 — KV 전부를 page 단위로 읽어 SM 안에서 끝냄 (큰 화살표 하나)",
             "Full MLA · decode 1스텝 · 요청 1개 · 문맥 128K · 회색 = 가중치 (요청 수와 무관, 지금 시뮬레이터도 그대로 셈)")
    mr.legend(f, [("HBM에서 읽기", READ_C), ("HBM에 쓰기", WRITE_C), ("가중치 읽기", mr.GRAY)], 40, 126)
    band(f, 150, 140, "HBM")
    band(f, 400, 230, "SM", fill=SM_BG)
    C = [(110, 330), (450, 650), (770, 1450), (1530, 1720)]
    chip(f, 120, 190, 200, 70, "가중치", "q · KV 투영", mr.GRAY)
    chip(f, 480, 190, 140, 70, "새 KV 1줄", "656 B", mr.BLUE)
    # KV cache: page 칸으로
    chip(f, 790, 190, 640, 70, "", None, mr.BLUE)
    for i in range(16):
        f.rect(806 + i * 38.5, 198, 34, 30, mr.BLUE if i % 5 != 3 else KV_L, "none", 3)
    f.text(1114, 250, "KV cache — 128K줄 = page(64토큰 · 약 42 KB) 2,048개", 13.5, "middle", 700)
    chip(f, 1540, 190, 170, 70, "가중치", "출력 투영", mr.GRAY)
    op_box(f, 110, 440, 220, 160, "q · KV 투영", ["새 토큰의 q · KV 만들기"], "tensor core", "#4a5573")
    op_box(f, 450, 440, 200, 160, "새 KV 쓰기", ["KV cache 끝에 1줄"], None)
    f.rect(770, 440, 680, 160, "#ffffff", "#b8c7e0", 10, 1.6)
    f.text(1110, 470, "attention — page마다 아래를 반복", 17, "middle", 800)
    steps = [("page 1개", "공유 메모리로", "#dbe8fb"), ("QKᵀ", "tensor core", "#dbe8fb"), ("softmax", "일반 연산기", "#e6f5ee"),
             ("× V", "tensor core", "#dbe8fb")]
    for i, (a, b, c) in enumerate(steps):
        x = 795 + i * 162
        box(f, x, 492, 128, 62, [(a, 15, 800, INK), (b, 12.5, 500, MU)], fill=c, stroke="none", rx=8)
        if i < 3:
            arrow(f, x + 130, 523, x + 160, 523, mr.AXIS, 2)
    f.text(1110, 584, "부분 결과는 SM 안에 둔 채 다음 page로 → 끝나면 출력만 씀", 13, "middle", 500, MU)
    op_box(f, 1530, 440, 190, 160, "출력 투영", ["head 출력 → 은닉"], "tensor core", "#4a5573")
    arrow(f, 220, 262, 220, 436, mr.GRAY, 6)
    arrow(f, 550, 436, 550, 262, WRITE_C, 2.6)
    arrow(f, 859, 274, 859, 488, READ_C, 16)
    f.text(890, 330, "KV 전부 읽기 = 100%", 16, weight=800, color=READ_C)
    f.text(890, 352, "page 순서는 흩어져 있어도 page 하나는 길게 이어서 읽음", 13, color=MU)
    arrow(f, 1625, 262, 1625, 436, mr.GRAY, 6)
    f.text(40, 660, "시뮬레이터: attention 노드 1개 = 'KV 바이트 + 계산량' → roofline · 저장한 것 = 읽는 것 → 지금 방식으로 충분", 16, weight=700)
    mr.takeaway(f, 700, "Full은 화살표가 사실상 하나(KV 전부 읽기) — 이 화살표 크기로 시간이 거의 정해짐")
    mr.save(f)


# ------------------------------------------------------------------ m3 Sparse 층 (DSA)
def m3():
    d, ref, _ = dsa_layer()
    r = {k: v / ref for k, v in d.items()}
    tot = sum(v for k, v in r.items())
    d64, ref64, _ = dsa_layer(64, 32768)
    f = mr.Fig("m3-sparse-flow", W, 950)
    mr.title(f, "Sparse 층 1개 (DSA) — 화살표 하나가 op 4개로 나뉘고, op 사이 중간값이 HBM을 거침",
             "decode 1스텝 · 요청 1개 · 문맥 128K · % = 같은 조건에서 Full MLA가 읽는 KV(100%) 대비 · 투영 GEMM(가중치) 생략")
    mr.legend(f, [("HBM에서 읽기", READ_C), ("HBM에 쓰기", WRITE_C)], 40, 126)
    f.raw('<rect x="420" y="112" width="30" height="18" rx="4" fill="#fff" stroke="#eda100" stroke-width="2" stroke-dasharray="5 3"/>')
    f.text(458, 127, "중간값 (op 사이에서만 씀)", 15, color=MU)
    dash_arrow(f, 700, 121, 740)
    f.text(750, 127, "앞 op가 끝나야 다음 op 시작", 15, color=MU)
    band(f, 150, 150, "HBM")
    band(f, 440, 225, "SM", fill=SM_BG)
    # 칸
    chip(f, 90, 196, 230, 80, "색인 키 — 128K개", "저장 · 토큰마다 132 B", mr.ORANGE)
    chip(f, 375, 196, 170, 80, "점수 128K개", "중간값", mr.YELLOW, True)
    chip(f, 775, 196, 170, 80, "위치 2,048개", "중간값", PINK, True)
    chip(f, 960, 196, 270, 80, "", None, mr.BLUE)
    import random
    rnd = random.Random(5)
    f.rect(976, 204, 246, 26, KV_L, "none", 3)
    for _ in range(26):
        f.rect(978 + rnd.random() * 238, 204, 4, 26, READ_C, "none", 1)
    f.text(1099, 252, "KV cache 128K줄 (저장은 Full과 같음)", 13, "middle", 700)
    f.text(1099, 270, "고른 줄만 흩어서 읽음", 12.5, "middle", 500, MU)
    chip(f, 1255, 196, 170, 80, "부분합 32조각", "중간값", mr.YELLOW, True)
    # op
    Y, H = 480, 170
    op_box(f, 110, Y, 300, H, "① 색인 점수", ["q를 색인 키 128K개와 곱함", "색인 head 64개 점수를 합침"], "tensor core FP8")
    op_box(f, 510, Y, 300, H, "② top-k", ["점수 128K개 중", "상위 2,048개 위치 고르기"], "비교 · 세기 (FLOP 0)", PINK)
    op_box(f, 910, Y, 380, H, "③ 골라 읽기 attention", ["위치 → page 표 → 주소", "656 B 줄 2,048개를 따로 읽기",
                                                       "QKᵀ · softmax · ×V"], "tensor core BF16")
    op_box(f, 1390, Y, 300, H, "④ split 합치기", ["SM 32곳의 부분 결과 합침", "요청이 적을 때만 생김"], "일반 연산기", mr.GREEN)
    for xa, xb in ((410, 510), (810, 910), (1290, 1390)):
        dash_arrow(f, xa + 8, Y + H / 2, xb - 6)
    # 화살표 (읽기 진한 · 쓰기 옅은)
    top, bot = 278, Y - 4

    def lab(x, y, t, sub, c, anchor="start"):
        f.text(x, y, t, 15, anchor, 800, c)
        if sub:
            f.text(x, y + 19, sub, 12.5, anchor, 500, MU)

    arrow(f, 205, top, 205, bot, READ_C, sw_of(r["idx_r"]))
    lab(222, 340, p1(r["idx_r"]), "색인 키 전부 (연속)", READ_C)
    arrow(f, 380, bot, 430, top + 2, WRITE_C, sw_of(r["score_w"]))
    lab(372, 400, p1(r["score_w"]), None, WRITE_C, "end")
    arrow(f, 490, top, 540, bot, READ_C, sw_of(r["score_r"]))
    lab(546, 400, p1(r["score_r"]), None, READ_C)
    arrow(f, 780, bot, 830, top + 2, WRITE_C, sw_of(r["pos_w"]))
    lab(772, 400, p1(r["pos_w"]), None, WRITE_C, "end")
    arrow(f, 890, top, 940, bot, READ_C, sw_of(r["pos_r"]))
    lab(946, 400, p1(r["pos_r"]), None, READ_C)
    arrow(f, 1100, top, 1100, bot, READ_C, sw_of(r["gather"]))
    lab(1116, 340, p1(r["gather"]), "고른 줄 (흩어진 읽기)", READ_C)
    arrow(f, 1262, bot, 1312, top + 2, WRITE_C, sw_of(r["split_w"]))
    lab(1254, 400, p1(r["split_w"]), None, WRITE_C, "end")
    arrow(f, 1370, top, 1420, bot, READ_C, sw_of(r["split_r"]))
    lab(1428, 400, p1(r["split_r"]), None, READ_C)
    # 시간을 정하는 것
    f.text(110, 700, "시간을 정하는 것", 15, weight=800, color=MU)
    notes = [("색인 키 연속 읽기", "+ FP8 행렬 곱"), ("행 수 = 요청 수", "요청이 적으면 지연이 정함 (4장)"),
             ("작은 덩어리(656 B) 읽기 효율", "+ 계산 (q head 128개가 같은 줄 사용)"), ("부분합 쓰기 · 읽기", "L2(50 MB)에 머물면 작아짐")]
    for (a, b), (x0, x1) in zip(notes, ((110, 410), (510, 810), (910, 1290), (1390, 1690))):
        f.text((x0 + x1) / 2, 732, a, 14.5, "middle", 700)
        f.text((x0 + x1) / 2, 754, b, 13, "middle", 500, MU)
    f.text(660, 796, "▲ 주소(어디를 읽을지)는 ② top-k가 끝나야 정해짐 → ③은 미리 읽을 수 없음", 14, "start", 700, PINK)
    mr.takeaway(f, 860, f"읽고 쓰는 양 합 = Full의 {tot:.0%} — 그중 '고른 KV'는 {p1(r['gather'])}, 나머지는 고르기 위한 이동"
                f"(색인 {p1(r['idx_r'])})과 SM을 채우려고 생긴 부분합 왕복({p1(r['split_w'] + r['split_r'])})",
                f"요청이 많으면 부분합은 사라짐(요청 64개 · 32K에서 {d64['split_w'] + d64['split_r']:.0f} B) · "
                f"새 KV · 색인 키 1줄 쓰기는 0.01% 미만이라 생략 · 부분합 32조각 = 이 조건에서 엔진(FlashMLA) 규칙이 정한 split 수")
    mr.save(f)


# ------------------------------------------------------------------ m4 SM 안: top-k · 골라 읽기
def m4():
    d, ref, t_topk = dsa_layer()
    smem = HW["onchip"]["smem"]["per_sm"]
    T = 131072
    f = mr.Fig("m4-inside-sm", W, 940)
    mr.title(f, "SM 안에서 보면 — top-k는 '일하는 SM 수', 골라 읽기는 '주소 · 덩어리 크기'가 시간을 정함",
             "DSA · decode · 문맥 128K · H200 SM 132개 · SM마다 공유 메모리 228 KB")
    # 왼쪽 top-k
    f.rect(40, 110, 820, 770, ms.FAM_BG["sparse"], "none", 10)
    f.text(60, 146, "top-k — 비교만 하는 op", 20, weight=800)
    f.text(60, 172, "바이트는 작지만, 행 하나를 소수 SM이 끝까지 처리함", 14.5, color=MU)
    sc = 600 / (4 * T)
    f.text(60, 214, "점수 1행 크기 vs SM 1개 공유 메모리", 15, weight=800)
    f.rect(60, 228, 4 * T * sc, 30, mr.YELLOW, "none", 4)
    f.text(70 + 4 * T * sc, 249, f"점수 {4 * T // 1024} KB", 14, weight=800)
    f.rect(60, 266, smem * sc, 30, "#ffffff", mr.BLUE, 4, 2)
    f.text(70 + smem * sc, 287, "공유 메모리 228 KB", 14, weight=800, color=mr.BLUE)
    f.text(60, 322, f"→ 한 SM에 다 안 들어감 (문맥 약 {smem / 4 / 1000:.0f}K 토큰부터) — 나눠서 여러 번 훑거나, 여러 SM이 나눠 고른 뒤 합침",
           13.5, color=INK)
    f.text(60, 372, "고를 행 수 = 요청 수 (query 1개 = 행 1개)", 15, weight=800)
    for i, (x, lit, t) in enumerate(((80, 1, "요청 1개 → 행 1개"), (470, 64, "요청 64개 → 행 64개"))):
        f.text(x, 402, t, 14.5, weight=700)
        sm_grid(f, x, 416, lit, color=PINK)
    f.text(80, 642, "SM 대부분이 놂", 13.5, weight=700, color=mr.MUTED)
    f.text(470, 642, "SM 절반쯤 일함", 13.5, weight=700, color=mr.MUTED)
    f.text(60, 690, "top-k가 하는 일 (개념)", 15, weight=800)
    for i, t in enumerate(("점수를 훑으며 구간별 개수 세기", "상위 2,048개 경계값 찾기", "경계보다 큰 위치만 모아 쓰기")):
        box(f, 60 + i * 262, 706, 240, 50, [(t, 13.5, 700, INK)], fill="#ffffff")
        if i < 2:
            arrow(f, 302 + i * 262, 731, 320 + i * 262, 731, mr.AXIS, 2)
    f.text(60, 782, "비교 · 세기만 해서 계산량(FLOP) = 0 → roofline 시간 ≈ 0", 13.5, color=MU)
    f.text(60, 820, f"바이트 ÷ 대역폭 = 층당 {t_topk:.1f} µs", 16, weight=800, color=READ_C)
    f.text(330, 820, "vs", 15, weight=600, color=MU)
    f.text(362, 820, "예전 V4 경로의 측정값(요청 1개) = 층당 15 µs", 16, weight=800, color=MISS_C)
    f.text(60, 848, f"→ 약 {15 / t_topk:.0f}배 차이: 요청이 적으면 '한 행을 끝까지 처리하는 시간'이 정함, 많으면 전체 후보 수에 비례", 13.5, color=INK)
    # 오른쪽 골라 읽기
    X = 900
    f.rect(X, 110, 820, 770, ms.FAM_BG["sparse"], "none", 10)
    f.text(X + 20, 146, "골라 읽기 attention — 주소를 알아야 읽고, 작은 덩어리로 읽음", 20, weight=800)
    f.text(X + 20, 172, "위치 2,048개 → 주소 → 656 B 줄 2,048번 → tensor core", 14.5, color=MU)
    steps = [("① 위치 2,048개 읽기", ["top-k가 끝나야 시작 → 미리 읽기 불가"]),
             ("② page 표로 주소 계산", ["page 번호 = 위치 ÷ 64, 나머지 = page 안 줄"]),
             ("③ 656 B 줄을 2,048번 따로 읽기", ["덩어리가 page(약 42 KB)보다 64배 작음",
                                             "→ 메모리 요청 횟수가 많아 대역폭 효율 η가 떨어질 수 있음"]),
             ("④ 공유 메모리에 모아 계산", ["줄 1개를 q head 128개가 같이 씀 → 1바이트당 계산 425회",
                                       "BF16 경계 206회보다 많음 → DSA는 계산이 시간을 정할 수도",
                                       "GQA형(QSA)은 1바이트당 12회 → ③이 시간을 정함"])]
    ys = [200, 300, 400, 610]
    for (t, notes), y in zip(steps, ys):
        box(f, X + 20, y, 330, 64, [(t, 15, 800, INK)], fill="#ffffff")
        for j, n in enumerate(notes):
            f.text(X + 370, y + 24 + j * 22, n, 13.5, weight=600 if j == 0 else 500, color=INK if j == 0 else MU)
    for y0, y1 in ((264, 298), (364, 398), (464, 606)):
        arrow(f, X + 185, y0 + 2, X + 185, y1, mr.AXIS, 2)
    # ③ 그림: HBM 줄 흩어진 읽기
    f.text(X + 210, 496, "HBM의 page들 (진한 칸 = 고른 줄)", 12.5, color=MU)
    import random
    rnd = random.Random(11)
    for p in range(9):
        x = X + 210 + p * 64
        f.rect(x, 506, 58, 30, KV_L, "none", 3)
        for _ in range(rnd.choice((0, 1, 1, 2))):
            f.rect(x + 3 + rnd.random() * 48, 506, 4, 30, READ_C, "none", 1)
    for p in range(9):
        x = X + 210 + p * 64
        if p % 3 == 1:
            f.line(x + 29, 538, X + 185 + (p - 4) * 6, 600, "#9aa8c8", 1.2)
    f.text(X + 20, 760, "시간 = 둘 중 긴 쪽", 16, weight=800)
    f.text(X + 20, 788, "· 흩어진 읽기 바이트 ÷ (대역폭 × η(덩어리 크기))", 14.5, weight=600)
    f.text(X + 20, 812, "· 계산량 ÷ tensor core 피크", 14.5, weight=600)
    f.text(X + 20, 836, "+ top-k가 끝나기를 기다리는 시간 (앞 op 의존)", 14.5, weight=600)
    mr.takeaway(f, 918, "roofline 바이트 · FLOP만으로는 둘 다 '거의 0' 또는 '연속 읽기'로 보임 — top-k는 행 수 · 지연, 골라 읽기는 덩어리 효율 η를 따로 붙여야 함")
    mr.save(f)


# ------------------------------------------------------------------ m5 Hybrid linear 층 (KDA)
def m5():
    ratio, L = kda_ratio()
    d = st.D("kda-k3", 1, 131072)
    head_kb = d["d_k"] * d["d_v"] * d["state_b"]
    f = mr.Fig("m5-hybrid-flow", W, 1000)
    mr.title(f, "Hybrid linear 층 1개 (KDA) — state 전부를 읽고 같은 크기로 다시 씀 (문맥과 무관, 요청 수에 비례)",
             f"KDA + DSA의 KDA 층 · decode 1스텝 · state = 요청마다 head {d['n_h']}개 × {d['d_k']} × {d['d_v']} · FP32 · 회색 = 가중치")
    mr.legend(f, [("HBM에서 읽기", READ_C), ("HBM에 쓰기", WRITE_C), ("가중치 읽기", mr.GRAY)], 40, 126)
    band(f, 150, 140, "HBM")
    band(f, 400, 250, "SM", fill=SM_BG)
    chip(f, 110, 190, 240, 70, "가중치", "입력 투영 (BF16)", mr.GRAY)
    chip(f, 450, 190, 220, 70, "conv state", "요청마다 최근 3토큰 값", PINK)
    chip(f, 770, 190, 420, 70, "state — 요청마다 고정 크기", "문맥이 길어도 그대로", mr.GREEN)
    chip(f, 1510, 190, 200, 70, "가중치", "출력 투영", mr.GRAY)
    Y, H = 440, 190
    op_box(f, 100, Y, 260, H, "입력 투영", ["q · k · v · 감쇠 · β · gate", "만들기"], "tensor core BF16", "#4a5573")
    op_box(f, 450, Y, 220, H, "짧은 합성곱", ["최근 3토큰 값과 섞기"], "일반 연산기", mr.GREEN)
    f.rect(770, Y, 420, H, "#ffffff", "#b8c7e0", 10, 1.6)
    f.text(980, Y + 32, "state 갱신 — head마다", 17, "middle", 800)
    steps = [("state 읽기", "#dbe8fb"), ("× 감쇠", "#e6f5ee"), ("+ k ⊗ v", "#e6f5ee"), ("q와 곱해 출력", "#e6f5ee")]
    for i, (t, c) in enumerate(steps):
        x = 786 + i * 101
        box(f, x, Y + 52, 92, 44, [(t, 12.5, 800, INK)], fill=c, stroke="none", rx=7)
    f.text(980, Y + 122, f"head 1개 state = {head_kb // 1024} KB → 공유 메모리에 들어감", 13, "middle", 500, INK)
    f.text(980, Y + 144, "원소 하나에 계산 약 7회 · 이동 8 B → 1바이트당 1회 미만", 13, "middle", 500, INK)
    pw = mr.text_w("일반 연산기 FP32", 13) + 22
    f.rect(980 - pw / 2, Y + H - 36, pw, 24, mr.GREEN, "none", 12)
    f.text(980, Y + H - 19, "일반 연산기 FP32", 13, "middle", 800, "#ffffff")
    op_box(f, 1270, Y, 200, H, "gate · 정규화", ["출력 다듬기"], "일반 연산기", mr.GREEN)
    op_box(f, 1510, Y, 200, H, "출력 투영", ["head 출력 → 은닉"], "tensor core BF16", "#4a5573")
    for xa, xb in ((360, 450), (670, 770), (1190, 1270), (1470, 1510)):
        dash_arrow(f, xa + 6, Y + H / 2, xb - 4)
    arrow(f, 230, 262, 230, 436, mr.GRAY, 6)
    arrow(f, 525, 262, 525, 436, READ_C, 2.8)
    arrow(f, 600, 436, 600, 262, WRITE_C, 2.8)
    arrow(f, 880, 262, 880, 436, READ_C, 11)
    arrow(f, 1080, 436, 1080, 262, WRITE_C, 11)
    f.text(862, 340, "state 전부 읽기", 15, "end", 800, READ_C)
    f.text(1100, 340, "같은 크기로 다시 쓰기", 15, "start", 800, WRITE_C)
    f.text(862, 362, "요청마다", 13, "end", 500, MU)
    f.text(1100, 362, "요청마다", 13, "start", 500, MU)
    arrow(f, 1610, 262, 1610, 436, mr.GRAY, 6)
    # 아래: state 왕복 ÷ 층 가중치
    f.text(40, 700, "state 왕복(읽기 + 쓰기) ÷ 이 층 가중치 읽기 — 요청 수에 따라", 17, weight=800)
    X0, PW, RH = 260, 1000, 40
    mx = 4.0
    f.raw(f'<line x1="{X0 + PW / mx:.1f}" y1="716" x2="{X0 + PW / mx:.1f}" y2="{716 + 4 * RH + 8}" stroke="#8a90a2" '
          f'stroke-width="1.6" stroke-dasharray="5 4"/>')
    for i, B in enumerate((1, 16, 64, 256)):
        y = 720 + i * RH
        v = ratio * B
        f.text(X0 - 16, y + 25, f"요청 {B}개", 15, "end", 700)
        w = min(v, mx) / mx * PW
        f.rect(X0, y + 6, max(w, 2), RH - 12, mr.GREEN, "none", 3)
        f.text(X0 + max(w, 2) + 8, y + 26, f"{v:.0%}", 14, weight=800)
    f.text(X0 + PW / mx, 716 + 4 * RH + 28, "100% = 층 가중치만큼", 13, "middle", color=MU)
    f.text(1340, 760, f"요청 약 {1 / ratio:.0f}개부터", 16, weight=800, color=mr.GREEN)
    f.text(1340, 784, "state 왕복이 가중치보다 큼", 15, weight=700)
    f.text(1340, 808, "→ 요청이 많으면 이 층 시간의 대부분", 14, color=MU)
    mr.takeaway(f, 965, "지금 시뮬레이터는 이 층을 '128토큰 attention'으로 대신 셈 → state 읽기 · 쓰기가 빠짐 — state 갱신 op 하나를 '읽기 = 쓰기 = 요청 수 × state'로 넣으면 됨")
    mr.save(f)


# ------------------------------------------------------------------ m6 한 스텝 이동량 구성
def m6():
    RH, FG, TOP = 50, 10, 330
    f = mr.Fig("m6-step-mix", W, TOP + 5 * RH + 2 * FG + 120)
    mr.title(f, "한 스텝에서 attention 쪽 이동량 구성 — 모델 · 조건마다 큰 화살표가 다름",
             "decode 1스텝 · 모델 전체 층 합 · 요청마다 쌓이는 데이터 + op 사이 중간값 · 가중치 제외 (지금 시뮬레이터도 그대로 셈) · 오른쪽 = Full MLA 대비 합")
    mr.legend(f, [(t, c) for _, t, c in CATS[:4]], 40, 128)
    mr.legend(f, [(t, c) for _, t, c in CATS[4:]], 40, 162)
    ms.fam_legend(f, 40, 204)
    P = [(400, 1, 131072, "요청 1개 · 문맥 128K"), (1080, 64, 32768, "요청 64개 · 문맥 32K")]
    PW = 500
    for x0, _, _, lab in P:
        f.text(x0, TOP - 40, lab, 17, weight=800)
    full = {(B, T): sum(step_mix("mla-v31", B, T).values()) for _, B, T, _ in P}

    def row(mid, y):
        for x0, B, T, _ in P:
            mix = step_mix(mid, B, T)
            tot = sum(mix.values())
            x = x0
            for k, _, c in CATS:
                w = PW * mix[k] / tot
                if w <= 0:
                    continue
                f.rect(x, y + 8, w, RH - 16, c, "none", 2)
                if w > 44:
                    f.text(x + w / 2, y + RH / 2 + 5, f"{mix[k] / tot:.0%}", 13, "middle", 800, "#ffffff")
                x += w
            f.text(x0 + PW + 12, y + RH / 2 + 5, f"Full의 {tot / full[(B, T)]:.0%}", 14, weight=800)

    y_end = ms.fam_rows(f, TOP, RH, FG, W - 40, row)
    mr.takeaway(f, y_end + 60, "Full은 KV 연속 읽기 하나 · sparse는 색인 키 읽기가 고른 KV보다 큼 · hybrid는 요청이 많아지면 state 왕복이 대부분",
                "요청 1개에서만 DSA의 부분합 왕복이 큼 (SM을 채우려고 문맥을 32조각으로 나눔) — 같은 모델도 조건마다 큰 화살표가 바뀌어 op별로 나눠 세야 함")
    mr.save(f)


# ------------------------------------------------------------------ m7 모델링 포인트 지도
def m7():
    f = mr.Fig("m7-points", W, 830)
    mr.title(f, "모델링 포인트 지도 — 데이터가 머무는 곳 · 오가는 화살표 · SM 안 계산 · op 순서와 SM 채움",
             "sparse 층(왼쪽 셋)과 hybrid linear 층(오른쪽 하나)을 한 그림에 · 번호 = 오른쪽 목록")
    band(f, 120, 150, "HBM", x1=1100)
    band(f, 420, 280, "SM", fill=SM_BG, x1=1100)
    chip(f, 70, 165, 220, 74, "색인 키", "토큰마다", mr.ORANGE)
    chip(f, 320, 165, 200, 74, "중간값", "점수 · 위치 · 부분합", mr.YELLOW, True)
    chip(f, 550, 165, 250, 74, "KV cache", "토큰마다 (page)", mr.BLUE)
    chip(f, 830, 165, 250, 74, "state", "요청마다 고정", mr.GREEN)
    marker(f, 1072, 146, 1, MISS_C)
    Y, H = 460, 140
    op_box(f, 70, Y, 220, H, "색인 점수", [], "tensor core")
    op_box(f, 320, Y, 200, H, "top-k", [], "비교", PINK)
    op_box(f, 550, Y, 250, H, "골라 읽기 attention", [], "tensor core")
    op_box(f, 830, Y, 250, H, "state 갱신", [], "일반 연산기", mr.GREEN)
    top, bot = 241, Y - 4
    arrow(f, 160, top, 160, bot, READ_C, 9)
    marker(f, 130, 350, 2, DONE_C)
    arrow(f, 262, bot, 344, top + 2, WRITE_C, 3)
    arrow(f, 400, top, 400, bot, READ_C, 3)
    arrow(f, 450, bot, 450, top + 2, WRITE_C, 3)
    marker(f, 425, 300, 5, MISS_C)
    arrow(f, 500, top, 580, bot, READ_C, 3)
    arrow(f, 690, top, 690, bot, READ_C, 4.5)
    marker(f, 722, 350, 4, MISS_C)
    arrow(f, 900, top, 900, bot, READ_C, 9)
    arrow(f, 1010, bot, 1010, top + 2, WRITE_C, 9)
    marker(f, 955, 300, 2, DONE_C)
    marker(f, 1045, 350, 3, MISS_C)
    marker(f, 180, Y + 70, 6, MISS_C)
    marker(f, 940, Y + 70, 6, MISS_C)
    marker(f, 420, Y + 70, 7, MISS_C)
    dash_arrow(f, 296, Y + 115, 316)
    dash_arrow(f, 526, Y + 115, 546)
    marker(f, 305, Y + 80, 9, MISS_C)
    f.text(70, 662, "SM 132개 중", 14, weight=700)
    sm_grid(f, 180, 644, 3, n=48, cols=24, s=10, g=3)
    marker(f, 520, 656, 8, MISS_C)
    f.text(550, 662, "행(요청 × head)이 적으면 일부만 일함", 14, weight=700, color=MU)
    f.text(70, 732, "점선 화살표 = 앞 op가 끝나야 다음 op 시작 (⑨)", 13, color=MU)
    # 오른쪽 목록
    X = 1150
    groups = [("HBM에 머무는 것", [(1, "저장량 = 토큰당 + 요청당 고정", "config")]),
              ("HBM ↔ SM 화살표", [(2, "읽기 바이트 — 데이터 종류별로", "config"),
                                  (3, "쓰기 바이트 — state 다시 쓰기 · 중간값", "config"),
                                  (4, "읽는 모양 — 덩어리 크기별 효율 η", "측정"),
                                  (5, "중간값이 HBM을 거치나 (커널 합침 · L2)", "엔진 확인")]),
              ("SM 안 계산", [(6, "연산기 종류별 계산량 · 피크", "config"),
                             (7, "비교 연산(top-k) 시간 식", "측정")]),
              ("SM 채움 · 순서", [(8, "병렬 행 수 → SM을 얼마나 채우나", "config + 식"),
                              (9, "op 순서 · op 수 → 기다림 · 시작 비용", "측정")])]
    tag_c = {"config": mr.GREEN, "측정": mr.ORANGE, "엔진 확인": "#6250d6", "config + 식": mr.GREEN}
    y = 140
    for g, items in groups:
        f.text(X, y, g, 16, weight=800, color=MU)
        y += 38
        for n, t, tag in items:
            marker(f, X + 16, y - 6, n, DONE_C if n in (2,) else MISS_C)
            f.text(X + 42, y, t, 15, weight=700)
            pw = mr.text_w(tag, 12.5) + 16
            f.rect(W - 40 - pw, y - 17, pw, 22, tag_c[tag], "none", 11)
            f.text(W - 40 - pw / 2, y - 1, tag, 12.5, "middle", 800, "#ffffff")
            y += 42
        y += 14
    f.text(X, y, "파란 번호 = 지금도 세지만 데이터 종류 구분 없이 하나로 셈", 13, color=MU)
    mr.takeaway(f, 790, "① ② ③ ⑥ ⑧은 config(모델 구조)만으로 계산 — 먼저 넣고, ④ ⑤ ⑦ ⑨는 측정 · 엔진 확인 후 보정 값으로 붙임")
    mr.save(f)


# ------------------------------------------------------------------ o1 의견 1: 저장량 vs 읽는 양
def swr(frac):
    """저장량 대비 비율 → 굵기 (100%에서 약 16)."""
    return 2.4 + 14 * math.sqrt(max(frac, 0))


def panel(f, x, y, w, h, fam, tag, name):
    f.rect(x, y, w, h, ms.FAM_BG[fam], "none", 10)
    f.rect(x, y, 6, h, ms.FAM_ACC[fam], "none", 3)
    pw = pill(f, x + 20, y + 32, tag, ms.FAM_ACC[fam])
    f.text(x + 32 + pw, y + 38, name, 17, weight=800)


def o1():
    T = 131072
    dd = st.D("dsa-v32", 1, T)
    od = st.ops_layer("dsa-v32", 1, T)
    s_dsa = T * (dd["kv_row"] + dd["idx_row"])
    r_idx, r_g = od["idx_r"] / s_dsa, od["kv_gather"] / s_dsa
    G = {m: gf.gap(m) for m in ("dsa-v32", "kda-k3")}
    f = mr.Fig("o1-store-vs-read", W, 920)
    mr.title(f, "의견 1 — 저장량 = HBM 칸의 크기, 읽는 양 = 화살표 굵기 · Full만 둘이 같음",
             "층 1개 · 요청 1개 · 문맥 128K · 칸 = 그 층에 요청 1개가 차지하는 저장량 · 화살표 = 스텝마다 읽고 쓰는 양 (op 사이 중간값 제외)")
    Y, PH, PW = 120, 560, 540
    for fam, tag, name, x in (("full", "기준선", "Full MLA 층", 40), ("sparse", "Sparse", "DSA 층", 610),
                              ("hybrid", "Hybrid", "KDA 층 (KDA + DSA)", 1180)):
        panel(f, x, Y, PW, PH, fam, tag, name)
        f.text(x + 24, Y + 82, "HBM에 저장 (칸 너비 = 저장량)", 14, weight=800, color=MU)
        f.text(x + 24, Y + 318, "SM", 14, weight=800, color=MU)
    # Full
    x = 40
    chip(f, x + 30, 220, 480, 60, "KV cache — 128K줄", None, mr.BLUE)
    f.text(x + 30, 304, "→ 문맥이 길수록 칸이 길어짐", 13, color=MU)
    arrow(f, x + 270, 312, x + 270, 446, READ_C, swr(1.0))
    f.text(x + 292, 386, "100%", 16, weight=800, color=READ_C)
    box(f, x + 130, 450, 280, 66, [("attention", 16, 800, INK)], fill="#ffffff")
    f.text(x + 270, 566, "읽기 = 저장량의 100%", 17, "middle", 800, READ_C)
    f.text(x + 270, 592, "저장량 · 읽는 양 모두 문맥에 비례", 13.5, "middle", 500, MU)
    # DSA
    x = 610
    kw = 480 * dd["kv_row"] / (dd["kv_row"] + dd["idx_row"])
    chip(f, x + 30, 220, kw - 4, 60, "KV cache — 128K줄", None, mr.BLUE)
    chip(f, x + 30 + kw, 220, 480 - kw, 60, "색인 키", None, mr.ORANGE, tsize=13)
    f.text(x + 30, 304, "→ 문맥이 길수록 칸이 길어짐 (저장은 Full + 색인 키)", 13, color=MU)
    xi = x + 30 + kw + (480 - kw) / 2
    arrow(f, x + 230, 312, x + 230, 446, READ_C, swr(r_g))
    f.text(x + 246, 366, f"{r_g:.1%}", 15, weight=800, color=READ_C)
    f.text(x + 246, 386, "고른 줄만", 12.5, color=MU)
    arrow(f, xi, 312, xi, 446, READ_C, swr(r_idx))
    f.text(xi - 16, 406, f"{r_idx:.0%}", 15, "end", 800, READ_C)
    f.text(xi - 16, 426, "색인 키 전부", 12.5, "end", 500, MU)
    box(f, x + 150, 450, 360, 66, [("색인 점수 · 골라 읽기 attention", 15, 800, INK)], fill="#ffffff")
    f.text(x + 270, 566, f"읽기 = 저장량의 {r_idx + r_g:.0%}", 17, "middle", 800, READ_C)
    f.text(x + 270, 592, "저장은 그대로 · 읽기만 줄어듦 (문맥이 2,048토큰보다 길 때)", 13.5, "middle", 500, MU)
    # KDA
    x = 1180
    chip(f, x + 150, 220, 240, 60, "state", "요청마다 고정 크기", mr.GREEN)
    f.text(x + 30, 304, "→ 문맥이 길어도 칸은 그대로", 13, color=MU)
    arrow(f, x + 225, 312, x + 225, 446, READ_C, swr(1.0))
    arrow(f, x + 315, 446, x + 315, 312, WRITE_C, swr(1.0))
    f.text(x + 203, 386, "읽기 100%", 15, "end", 800, READ_C)
    f.text(x + 337, 386, "쓰기 100%", 15, "start", 800, WRITE_C)
    box(f, x + 130, 450, 280, 66, [("state 갱신", 16, 800, INK)], fill="#ffffff")
    f.text(x + 270, 566, "읽기 = 쓰기 = 저장량 전부", 17, "middle", 800, mr.GREEN)
    f.text(x + 270, 592, "문맥과 무관 · 요청 수에 비례", 13.5, "middle", 500, MU)
    for x in (40, 610, 1180):
        f.text(x + 24, 650, "칸 → ① 메모리 모델 · 화살표 → ② ③ roofline 바이트", 13.5, weight=700, color=INK)
    # 아래
    f.rect(40, 704, 830, 124, "#eaf1fb", "none", 10)
    f.text(60, 736, "시뮬레이터에 두 자리가 이미 따로 있음", 16, weight=800, color=DONE_C)
    f.text(60, 766, "① 칸 크기 → 메모리 모델: 배치 크기 상한 · 선점 · P/D 전송량 (토큰당 + 요청당 고정 두 칸)", 14.5, weight=600)
    f.text(60, 794, "② ③ 화살표 굵기 → op마다 roofline 바이트: 스텝 시간", 14.5, weight=600)
    f.rect(890, 704, 830, 124, "#fbefee", "none", 10)
    f.text(910, 736, "지금은 두 자리를 같은 식('KV 1줄 × 토큰 수')으로 채움", 16, weight=800, color=MISS_C)
    f.text(910, 766, f"· DSA: 화살표를 칸만큼 굵게 셈 → 스텝 이동이 실제의 {G['dsa-v32'][('rw', 1, 131072)]:.0%} (요청 1개 · 128K)", 14.5, weight=600)
    f.text(910, 794, f"· KDA + DSA: state 칸을 0으로 셈 → 저장량 {G['kda-k3'][('store', 2048)]:.0%} (2K 요청), "
                     f"스텝 이동 {G['kda-k3'][('rw', 256, 8192)]:.0%} (요청 256개 · 8K)", 14.5, weight=600)
    mr.takeaway(f, 884, "칸(①)과 화살표(② ③)를 따로 세면 됨 — 둘 다 모델 구조(config)만으로 계산 가능, 오차 방향이 조건마다 반대라 상수 보정은 불가")
    mr.save(f)


# ------------------------------------------------------------------ o2 의견 2: 덩어리 크기 · 주소 시점
def o2():
    f = mr.Fig("o2-access", W, 930)
    mr.title(f, "의견 2 — 같은 바이트라도 '한 번에 읽는 덩어리 크기'와 '주소를 언제 아는지'가 다름",
             "층 1개 · 요청 1개 · 문맥 128K · 가운데 화살표 = HBM → SM 읽기를 덩어리 단위로 그림 (조각 수는 개념, 크기 비율은 아래 숫자)")
    rows = [("full", "기준선", "Full attention", "full", "덩어리 = page 1개 ≈ 42 KB", "× 2,048개 (KV 전부)", (5, 88, 8),
             [("주소: page 표에 미리 있음", None, INK), ("→ 순서대로 미리 몰아서 읽을 수 있음", None, MU),
              ("η ≈ 1 — 지금 계산 그대로 둬도 됨", None, MU)]),
            ("sparse", "Sparse", "블록 단위 (GDN + QSA)", "blk", "덩어리 = 4토큰 블록 ≈ 8 KB", "× 512개 (고른 블록)", (20, 20, 4),
             [("주소: top-k가 끝나야 앎", 9, INK), ("덩어리 효율 η 측정 필요", 4, INK),
              ("1바이트당 계산 12회 → η가 시간에 그대로 드러남", None, MU)]),
            ("sparse", "Sparse", "토큰 단위 (DSA)", "tok", "덩어리 = KV 1줄 656 B (page의 64분의 1)", "× 2,048개 (고른 줄)", (60, 4, 4),
             [("주소: top-k가 끝나야 앎", 9, INK), ("덩어리 효율 η 측정 필요", 4, INK),
              ("1바이트당 계산 425회 → 계산이 병목일 수도", 6, MU)])]
    import random
    rnd = random.Random(3)
    y = 130
    for fam, tag, name, mode, chunk, count, (n, bw, bg), notes in rows:
        f.rect(40, y, W - 80, 180, ms.FAM_BG[fam], "none", 8)
        f.rect(40, y, 6, 180, ms.FAM_ACC[fam], "none", 3)
        pill(f, 60, y + 34, tag, ms.FAM_ACC[fam])
        f.text(60, y + 76, name, 15, weight=800)
        f.text(290, y + 46, "HBM의 page", 12.5, color=MU)
        for p in range(4):
            px = 290 + p * 66
            f.rect(px, y + 58, 60, 56, mr.BLUE if mode == "full" else KV_L, "none", 4)
            if mode == "blk":
                c = rnd.randint(0, 5)
                f.rect(px + 4 + c * 8, y + 62, 14, 48, READ_C, "none", 2)
            elif mode == "tok":
                for _ in range(rnd.choice((1, 2, 2))):
                    f.rect(px + 4 + rnd.random() * 50, y + 62, 3, 48, READ_C, "none", 1)
        f.text(290, y + 140, "진한 칸 = 이번 스텝에 읽는 부분", 12, color=MU)
        f.text(590, y + 50, chunk, 15, weight=800)
        x = 590
        for i in range(n):
            f.rect(x, y + 72, bw, 30, READ_C, "none", 2 if bw > 6 else 1)
            x += bw + bg
        f.raw(f'<polygon points="{x + 22:.1f},{y + 87:.1f} {x + 2:.1f},{y + 73:.1f} {x + 2:.1f},{y + 101:.1f}" fill="{READ_C}"/>')
        f.text(590, y + 130, count, 13.5, color=MU)
        box(f, 1110, y + 56, 120, 64, [("SM", 15, 800, INK), ("공유 메모리", 12, 500, MU)], fill="#ffffff")
        yy = y + 52
        for t, mk, c in notes:
            if mk:
                marker(f, 1290, yy - 6, mk, MISS_C)
            f.text(1316, yy, t, 14.5 if c == INK else 13.5, weight=700 if c == INK else 500, color=c)
            yy += 40
        y += 196
    f.rect(40, 728, W - 80, 134, "#f6f7fb", "none", 10)
    f.text(60, 760, "흩어진 읽기(random access)의 정의 = 두 성질", 16, weight=800)
    f.text(60, 790, "④ 덩어리가 작음 → 시간 = 바이트 ÷ (대역폭 × η(덩어리 크기))", 14.5, weight=600)
    f.text(60, 816, "⑨ 주소를 앞 op(top-k) 결과로 앎 → top-k가 끝난 뒤에 시작, 미리 읽기 불가", 14.5, weight=600)
    f.text(60, 846, "확인할 것: 엔진의 page 크기(vLLM 기본 16토큰 · FlashMLA 64토큰) · K와 V를 따로 저장하는지(따로면 덩어리가 절반) · "
                    "dense · sparse 커널이 실제로 내는 대역폭(ncu)", 13, color=MU)
    mr.takeaway(f, 904, "full도 page 단위로 흩어져 있지만 덩어리가 커서 연속에 가까움 — '연속 vs 흩어짐' 대신 덩어리 크기(④)와 주소 시점(⑨)으로 나눠 붙임")
    mr.save(f)


# ------------------------------------------------------------------ o3 의견 3: 고르는 단위 b
def o3():
    T = 131072
    d = st.D("dsa-v32", 1, T)
    row, idx, budget = d["kv_row"], d["idx_row"], d["k"]
    ref = T * row
    f = mr.Fig("o3-granularity", W, 900)
    mr.title(f, "의견 3 — 고르는 단위 b를 키우면 화살표 세 개가 같이 바뀜 (덩어리는 커지고, 색인 · top-k는 줄고, 고르는 위치는 거칠어짐)",
             f"가정: DSA 차원(KV 1줄 {row} B · 색인 키 {idx} B) · 문맥 128K · 읽는 예산 {budget:,}토큰 고정 · 블록마다 색인 키 1개 · "
             "% = Full MLA가 읽는 KV 대비")
    PW = 540
    for i, (b, lab) in enumerate(((1, "b = 1 · 토큰 단위 (DSA)"), (4, "b = 4 · QSA와 같은 블록 크기"), (64, "b = 64 · page 크기"))):
        x = 40 + i * 570
        panel(f, x, 120, PW, 590, "sparse", "Sparse", lab)
        f.rect(x + 20, 172, PW - 40, 110, HBM_BG, "none", 8)
        f.text(x + 34, 194, "HBM", 13, weight=800, color=MU)
        chip(f, x + 34, 204, 190, 64, "색인 키", f"{T // b:,}개", mr.ORANGE)
        chip(f, x + 300, 204, 210, 64, "KV cache", "128K줄", mr.BLUE)
        f.rect(x + 20, 390, PW - 40, 130, SM_BG, "none", 8)
        f.text(x + 34, 412, "SM", 13, weight=800, color=MU)
        fi, fg = (T / b) * idx / ref, budget * row / ref
        op_box(f, x + 34, 420, 140, 86, "색인 점수", [])
        op_box(f, x + 196, 420, 140, 86, "top-k", [], None)
        op_box(f, x + 358, 420, 152, 86, "골라 읽기", [])
        f.text(x + 266, 488, f"후보 {T // b:,}개", 13, "middle", 700, PINK)
        f.text(x + 434, 488, f"덩어리 {kb(b * row)}", 13, "middle", 700, READ_C)
        dash_arrow(f, x + 176, 463, x + 194)
        dash_arrow(f, x + 338, 463, x + 356)
        arrow(f, x + 104, 270, x + 104, 416, READ_C, sw_of(fi))
        f.text(x + 124, 330, p1(fi), 15, weight=800, color=READ_C)
        f.text(x + 124, 350, "색인 키 전부", 12.5, color=MU)
        arrow(f, x + 434, 270, x + 434, 416, READ_C, sw_of(fg))
        f.text(x + 418, 330, p1(fg), 15, "end", 800, READ_C)
        f.text(x + 418, 350, "고른 줄 (같음)", 12.5, "end", 500, MU)
        yy = 560
        for mk, t, c in ((2, f"색인 키 읽기 {p1(fi)}", READ_C), (7, f"top-k 후보 {T // b:,}개", PINK),
                         (4, f"덩어리 {kb(b * row)} × {budget // b:,}개", READ_C)):
            marker(f, x + 40, yy - 6, mk, MISS_C if mk != 2 else DONE_C)
            f.text(x + 66, yy, t, 15, weight=800, color=c)
            yy += 36
        f.text(x + 24, yy + 10, f"고를 수 있는 위치 {budget // b:,}곳" + (" — 가장 세밀" if b == 1 else " — 블록 안 안 쓰는 토큰도 같이 읽음"),
               13.5, weight=700, color=MU)
    f.text(40, 754, "b가 page 크기이고 전부 고르면 = Full attention → 토큰 sparse와 full은 '고르는 단위 · 고르는 비율' 축의 양 끝", 15.5, weight=700)
    f.text(40, 784, "시뮬레이터: sparse 층에 b 하나 → ② 색인 키 바이트 = 문맥 ÷ b × 색인 키 · ⑦ top-k 후보 = 문맥 ÷ b · ④ 덩어리 = b × KV 1줄 (→ η)", 14.5, weight=600)
    f.text(40, 810, "정확도 쪽 대가(고를 수 있는 위치 수)는 시뮬레이터가 아니라 알고리즘 자료와 같이 봄", 13.5, color=MU)
    mr.takeaway(f, 868, "b를 바꿔 돌리면 '블록을 키우면 HW 이득이 얼마인지'를 같은 시뮬레이터에서 바로 비교 가능 — 측정 값은 의견 2의 η 곡선과 top-k 시간 식(⑦)을 같이 씀")
    mr.save(f)


# ------------------------------------------------------------------ 작은 예제 (과거 토큰 8개)
MONO = "Consolas,'D2Coding','Malgun Gothic',monospace"
TOY_T, TOY_K = 8, 2
TOY_SEL = (1, 6)
TOY_SCORE = (0.1, 0.9, 0.3, 0.2, 0.0, 0.4, 0.8, 0.1)


def code_box(f, x, y, w, h, lines, size=15):
    f.rect(x, y, w, h, "#1f2533", "none", 10)
    yy = y + 30
    for t in lines:
        col = "#8fa0bf" if t.lstrip().startswith("#") else "#f2f4f8"
        f.raw(f'<text x="{x + 18:.1f}" y="{yy:.1f}" font-family="{MONO}" font-size="{size}" fill="{col}">{mr.esc(t)}</text>')
        yy += size * 1.6


def toy():
    d = st.D("dsa-v32", 1, 131072)
    row, idx = d["kv_row"], d["idx_row"]
    full = TOY_T * row
    parts = dict(kv=TOY_K * row, idx=TOY_T * idx, score=2 * 4 * TOY_T, pos=2 * 4 * TOY_K)
    return row, idx, full, parts


def term(f, x, y, word, desc):
    pw = mr.text_w(word, 13) + 18
    f.rect(x, y - 16, pw, 22, "#4a5573", "none", 11)
    f.text(x + pw / 2, y, word, 13, "middle", 800, "#ffffff")
    f.text(x + pw + 10, y, desc, 13.5, weight=600, color=INK)


def e1():
    row, idx, full, _ = toy()
    f = mr.Fig("e1-toy-full", W, 660)
    mr.title(f, "작은 예제 ① Full attention — 과거 토큰 8개: KV 8줄을 저장하고, 이번 스텝에 8줄을 전부 읽음",
             f"요청 1개 · decode 1스텝 · 층 1개 · KV 1줄 = {row} B (DeepSeek MLA 형식) · 화살표 = HBM과 SM 사이 이동")
    code_box(f, 40, 120, 520, 170, ["# decode 1스텝, 층 1개", "kv_cache.append(kv_new)   # 1줄 쓰기",
                                    "s = q @ K[0:8].T          # 점수 8개", "p = softmax(s)", "o = p @ V[0:8]"])
    f.rect(40, 340, 520, 200, "#f6f7fb", "none", 10)
    f.text(60, 372, "처음 나오는 말", 15, weight=800, color=MU)
    term(f, 60, 410, "HBM", "KV cache가 있는 GPU 메모리 → 바이트 항")
    term(f, 60, 450, "SM", "가져와 계산하는 연산기 묶음 → 계산 항")
    term(f, 60, 490, "커널", "GPU에서 한 번에 실행되는 함수 (여기선 1개)")
    # HBM
    f.rect(620, 120, 400, 420, HBM_BG, "#c9ccd6", 12, 1.4)
    f.text(640, 152, "HBM", 17, weight=800)
    f.text(700, 152, "KV cache — 저장 8줄", 14, color=MU)
    for i in range(TOY_T):
        y = 172 + i * 36
        f.rect(660, y, 320, 28, mr.BLUE, "none", 4)
        f.text(672, y + 20, f"t{i}", 13, weight=800, color="#ffffff")
        f.text(966, y + 20, f"{row} B", 12.5, "end", 600, "#e8eefb")
    yN = 172 + TOY_T * 36 + 6
    f.raw(f'<rect x="660" y="{yN}" width="320" height="28" rx="4" fill="#ffffff" stroke="{WRITE_C}" stroke-width="2" stroke-dasharray="6 4"/>')
    f.text(820, yN + 20, "새 줄 (이번 토큰)", 13, "middle", 700, WRITE_C)
    # 화살표
    arrow(f, 1024, 300, 1156, 300, READ_C, 14)
    f.text(1090, 270, "8줄 읽기", 15, "middle", 800, READ_C)
    f.text(1090, 336, f"{full:,} B", 14, "middle", 800, READ_C)
    arrow(f, 1156, yN + 14, 1000, yN + 14, WRITE_C, 3)
    f.text(1090, yN + 2, f"1줄 쓰기 {row} B", 13, "middle", 700, WRITE_C)
    # SM
    f.rect(1160, 120, 560, 290, SM_BG, "#b8c7e0", 12, 1.4)
    f.text(1180, 152, "SM", 17, weight=800)
    f.text(1230, 152, "attention 커널 1개", 14, color=MU)
    for i, (a, b, c) in enumerate((("QKᵀ", "점수 8개", "#dbe8fb"), ("softmax", "", "#e6f5ee"), ("× V", "출력", "#dbe8fb"))):
        x = 1185 + i * 178
        box(f, x, 180, 150, 70, [(a, 16, 800, INK)] + ([(b, 12.5, 500, MU)] if b else []), fill=c, stroke="none", rx=8)
        if i < 2:
            arrow(f, x + 152, 215, x + 176, 215, mr.AXIS, 2)
    f.text(1185, 290, "점수 8개는 SM 안에만 둠 → HBM에 안 씀", 14.5, weight=700)
    f.text(1185, 316, "(세 계산이 한 커널 안에서 끝나서 중간값이 없음)", 13, color=MU)
    f.text(1185, 360, "다음 단계가 기다리는 값: 없음", 14.5, weight=700)
    # roofline
    f.rect(1160, 430, 560, 110, "#eaf1fb", "none", 10)
    f.text(1180, 462, "roofline에 넣는 값", 15, weight=800, color=DONE_C)
    f.text(1180, 492, f"바이트 항 = {full:,} B ÷ HBM 대역폭", 14.5, weight=600)
    f.text(1180, 520, "계산 항 = FLOPs (2 × head × 줄 폭 × 8줄) ÷ 피크", 14.5, weight=600)
    mr.takeaway(f, 600, "저장한 줄 수(8) = 읽는 줄 수(8) — 지금 시뮬레이터의 'KV 1줄 × 토큰 수' 식이 정확히 이 경우",
                "문맥이 길어지면 줄 수만 늘어남 (128K면 KV 읽기 86 MB = 이 문서의 기준 100%)")
    mr.save(f)


def e2():
    row, idx, full, P = toy()
    tot = sum(P.values())
    f = mr.Fig("e2-toy-dsa", W, 1010)
    mr.title(f, "작은 예제 ② DSA — 8개 중 2개만 고르지만, 어떤 2개인지 알려면 색인 키 8개를 먼저 읽어야 함",
             f"같은 조건 · 색인 키 1개 = {idx} B · 점수 · 위치 = 4 B · 숫자 = HBM ↔ SM 이동 바이트 (괄호 = Full의 KV 읽기 {full:,} B 대비)")
    code_box(f, 40, 116, 520, 80, ["# ① 색인 점수", "score = index_score(q_I, K_I[0:8])"])
    code_box(f, 620, 116, 480, 80, ["# ② top-k", "sel = topk(score, k=2)   # -> [1, 6]"])
    code_box(f, 1160, 116, 560, 80, ["# ③ 골라 읽기 attention", "o = attention(q, KV[sel])"])
    band(f, 226, 196, "HBM")
    # 색인 키
    f.text(70, 268, f"색인 키 8개 ({idx} B씩) — 저장", 13.5, weight=700, color=mr.ORANGE)
    for i in range(TOY_T):
        f.rect(70 + i * 44, 282, 38, 34, "#fde3d6", mr.ORANGE, 4, 1.4)
        f.text(89 + i * 44, 305, f"k{i}", 12.5, "middle", 700)
    # 점수
    f.text(470, 352, "점수 8개 (4 B씩) — 중간값", 13.5, weight=700, color="#b37700")
    for i, v in enumerate(TOY_SCORE):
        hit = i in TOY_SEL
        f.raw(f'<rect x="{470 + i * 40}" y="364" width="34" height="34" rx="4" fill="{"#fff1c7" if hit else "#ffffff"}" '
              f'stroke="{mr.YELLOW}" stroke-width="1.6" stroke-dasharray="4 3"/>')
        f.text(487 + i * 40, 386, f"{v:.1f}", 12, "middle", 800 if hit else 500)
    # 위치
    f.text(940, 268, "위치 2개 — 중간값", 13.5, weight=700, color=PINK)
    for j, p in enumerate(TOY_SEL):
        f.raw(f'<rect x="{960 + j * 50}" y="282" width="44" height="34" rx="4" fill="#fde7f0" stroke="{PINK}" '
              f'stroke-width="1.6" stroke-dasharray="4 3"/>')
        f.text(982 + j * 50, 305, str(p), 14, "middle", 800)
    # KV
    f.text(1250, 268, f"KV cache 8줄 ({row} B씩) — 저장", 13.5, weight=700, color=mr.BLUE)
    for i in range(TOY_T):
        hit = i in TOY_SEL
        f.rect(1250 + i * 56, 282, 50, 34, READ_C if hit else KV_L, "none", 4)
        f.text(1275 + i * 56, 305, f"t{i}", 12.5, "middle", 800, "#ffffff" if hit else MU)
    # SM
    band(f, 560, 170, "SM", fill=SM_BG)
    op_box(f, 70, 590, 400, 120, "① 색인 점수", ["q_I와 색인 키 8개를 곱해 점수 8개"], None)
    op_box(f, 650, 590, 400, 120, "② top-k", ["점수 8개를 비교해 상위 2개 위치"], None)
    op_box(f, 1200, 590, 500, 120, "③ 골라 읽기 attention", ["위치로 주소 계산 → KV 2줄만 읽어 attention"], None)
    for xa, xb, t in ((470, 650, "점수 8개가 다 나와야"), (1050, 1200, "위치 [1, 6]을 받아야")):
        dash_arrow(f, xa + 8, 650, xb - 6)
        f.text((xa + xb) / 2, 680, t, 12.5, "middle", 700, MU)

    def lab(x, y, t, c, anchor="start"):
        f.text(x, y, t, 14, anchor, 800, c)

    arrow(f, 240, 320, 240, 586, READ_C, sw_of(P["idx"] / full))
    lab(258, 470, f"{P['idx']:,} B ({P['idx'] / full:.0%})", READ_C)
    arrow(f, 440, 586, 520, 402, WRITE_C, 2.8)
    lab(452, 520, "32 B 쓰기", WRITE_C, "end")
    arrow(f, 700, 402, 760, 586, READ_C, 2.8)
    lab(744, 470, "32 B", READ_C)
    arrow(f, 1010, 586, 1000, 320, WRITE_C, 2.6)
    lab(994, 470, "8 B 쓰기", WRITE_C, "end")
    arrow(f, 1060, 320, 1230, 586, READ_C, 2.6)
    lab(1150, 430, "8 B", READ_C)
    for p in TOY_SEL:
        arrow(f, 1275 + p * 56, 320, 1275 + p * 56, 586, READ_C, 4)
    lab(1630, 470, f"{P['kv']:,} B ({P['kv'] / full:.0%})", READ_C)
    f.text(1630, 492, "KV 2줄", 12.5, color=MU)
    # 비교 막대
    f.text(40, 770, "이동량 비교 (Full의 KV 읽기 = 100%)", 16, weight=800)
    X0, PWb = 220, 1000
    f.text(X0 - 16, 812, "Full", 15, "end", 800)
    f.rect(X0, 794, PWb, 28, mr.BLUE, "none", 3)
    f.text(X0 + PWb + 10, 814, f"{full:,} B = 100%", 14, weight=800)
    f.text(X0 - 16, 856, "DSA", 15, "end", 800)
    x = X0
    for k, c, t in (("kv", READ_C, "KV 2줄"), ("idx", mr.ORANGE, "색인 키 8개"), ("score", PINK, ""), ("pos", PINK, "")):
        w = PWb * P[k] / full
        f.rect(x, 838, w, 28, c, "none", 2)
        if t:
            f.text(x + w / 2, 857, f"{t} {P[k] / full:.0%}", 12.5, "middle", 800, "#ffffff")
        x += w
    f.text(x + 10, 858, f"{tot:,} B = {tot / full:.0%}", 14, weight=800)
    f.text(x + 150, 858, f"(점수 · 위치 {(P['score'] + P['pos']) / full:.1%})", 13, color=MU)
    f.raw(f'<line x1="{X0 + PWb * TOY_K / TOY_T:.1f}" y1="786" x2="{X0 + PWb * TOY_K / TOY_T:.1f}" y2="876" stroke="#8a90a2" '
          f'stroke-width="1.6" stroke-dasharray="5 4"/>')
    f.text(X0 + PWb * TOY_K / TOY_T, 898, "기대: 2/8 = 25%", 13, "middle", 700, MU)
    f.text(1420, 800, "+ 시간에는 바이트 말고도", 14, weight=700)
    f.text(1420, 826, "② top-k 비교 시간", 14, color=INK)
    f.text(1420, 852, "①→②→③ 차례로 기다리는 시간", 14, color=INK)
    f.text(1420, 878, "③ 흩어진 2줄을 따로 읽는 비용", 14, color=INK)
    mr.takeaway(f, 960, "줄어든 것은 '큰 KV 배열에서 읽는 양'뿐 — 그 위치를 알아내는 이동(색인 키 · 점수 · 위치)과 시간(top-k · 기다림)이 새로 생김")
    mr.save(f)


def e3():
    f = mr.Fig("e3-fusion", W, 860)
    mr.title(f, "같은 알고리즘, 다른 실행 ① — 점수를 메모리에 남기면(커널 2개) 왕복이 생기고, 합치면(커널 1개) 사라짐",
             "DSA 색인 점수 → top-k · 결과(고른 위치)는 같음 · 문맥 128K 기준 · % = Full MLA의 KV 읽기 바이트 대비")
    # A
    f.rect(40, 116, W - 80, 360, "#f6f7fb", "none", 10)
    f.text(60, 148, "A. 커널 2개 — 지금 엔진의 보통 구현 (dataflow 장부 기준)", 17, weight=800)
    f.rect(330, 170, 760, 50, HBM_BG, "#c9ccd6", 8, 1.2)
    f.text(350, 201, "HBM", 15, weight=800)
    f.text(710, 201, "L2에서 밀려나면 여기까지 감", 13, "middle", 600, MU)
    f.rect(330, 250, 760, 56, "#fff7e0", "#eda100", 8, 1.2)
    f.text(350, 284, "L2 캐시 50 MB", 15, weight=800)
    f.raw('<rect x="600" y="260" width="220" height="36" rx="6" fill="#ffffff" stroke="#eda100" stroke-width="1.8" stroke-dasharray="5 3"/>')
    f.text(710, 284, "점수 배열 128K개 (512 KB)", 13, "middle", 800)
    dash(f, 710, 248, 710, 222)
    op_box(f, 100, 360, 360, 92, "색인 점수 커널", [], "tensor core FP8")
    op_box(f, 960, 360, 360, 92, "top-k 커널", [], "비교 · 선택", PINK)
    arrow(f, 420, 356, 600, 300, WRITE_C, 4)
    f.text(470, 318, "쓰기 0.6%", 14, "end", 800, WRITE_C)
    arrow(f, 820, 300, 1000, 356, READ_C, 4)
    f.text(950, 318, "읽기 0.6%", 14, "start", 800, READ_C)
    f.raw('<line x1="710" y1="318" x2="710" y2="388" stroke="#b42318" stroke-width="2" stroke-dasharray="7 5"/>')
    f.text(710, 410, "커널 경계", 14, "middle", 800, MISS_C)
    f.text(710, 432, "앞 커널이 끝나고 결과를 써야", 12.5, "middle", 500, MISS_C)
    f.text(710, 450, "다음 커널이 시작", 12.5, "middle", 500, MISS_C)
    xr = 1370
    f.text(xr, 196, "커널이 쓰고 읽는 배열", 15, weight=800)
    f.text(xr, 222, "점수 512 KB 쓰기 + 읽기", 14, color=INK)
    f.text(xr, 246, "(Full KV의 0.6% + 0.6%)", 13, color=MU)
    f.text(xr, 290, "실제 HBM을 오간 양", 15, weight=800)
    f.text(xr, 316, "L2에 남아 있으면 더 작음", 14, color=INK)
    f.text(xr, 340, "→ 프로파일러(ncu)로만 앎", 13, color=MU)
    f.text(xr, 384, "커널 2개 → 시작 비용 2번", 15, weight=800)
    f.text(xr, 410, "+ ②는 ①이 끝날 때까지 기다림", 13, color=MU)
    # B
    f.rect(40, 496, W - 80, 230, "#f6f7fb", "none", 10)
    f.text(60, 528, "B. 커널 1개로 합침 (fusion)", 17, weight=800)
    f.rect(100, 556, 1220, 140, SM_BG, "#b8c7e0", 10, 1.4)
    f.text(120, 584, "SM — 커널 1개", 15, weight=800)
    steps = [("색인 점수", "#dbe8fb"), ("점수는 공유 메모리에", "#fff1c7"), ("top-k", "#fde7f0")]
    for i, (t, c) in enumerate(steps):
        x = 180 + i * 380
        box(f, x, 604, 300, 64, [(t, 15, 800, INK)], fill=c, stroke="none", rx=8)
        if i < 2:
            arrow(f, x + 304, 636, x + 376, 636, mr.AXIS, 2.2)
    f.text(xr, 576, "줄어드는 것", 15, weight=800, color=mr.GREEN)
    f.text(xr, 602, "점수 왕복 0 · 커널 시작 1번", 14, color=INK)
    f.text(xr, 646, "제약", 15, weight=800, color=MISS_C)
    f.text(xr, 672, "점수 1행 512 KB > 공유 메모리 228 KB", 13.5, color=INK)
    f.text(xr, 696, "→ 여러 SM이 나눠 고른 뒤 합치는 구현 필요", 13, color=MU)
    # 아래
    f.rect(40, 746, W - 80, 64, "#eaf1fb", "none", 10)
    f.text(60, 776, "시뮬레이터: ⑤ op 사이 중간값 바이트를 넣고 '메모리 왕복 여부'를 켜고 끔 · ⑨ op 수(커널 수)만큼 시작 비용", 15, weight=700, color=DONE_C)
    f.text(60, 798, "둘 다 알고리즘이 아니라 '구현에 따라 달라지는 값' — 엔진 코드를 보고 정함", 13, color=MU)
    mr.takeaway(f, 846, "결과가 같아도 커널을 어떻게 나누느냐에 따라 중간값 이동과 커널 수가 바뀜 — 구현 값을 따로 둬야 최적화 효과를 시뮬레이터로 비교 가능")
    mr.save(f)


def e4():
    d, ref, _ = dsa_layer()
    sw_b, g_b = d["split_w"], d["gather"]
    sch = st.M("dsa-v32")["map"]["sched"]
    n_sm = HW["n_sm"]
    hb = sch["parts_div"]                        # q head 묶음 수 (128 head ÷ 64)
    S = 32
    f = mr.Fig("e4-split", W, 1000)
    mr.title(f, "같은 알고리즘, 다른 실행 ② split — 문맥을 조각내면 SM을 더 쓰지만, 조각별 결과를 쓰고 합치는 비용이 생김",
             f"DSA 골라 읽기 attention · 요청 1개 · 문맥 128K · 고른 줄 2,048개 · 조각 수 = FlashMLA 스케줄러 규칙(이 조건 {S}개) · "
             "아래 시간 막대는 개념도 (실측 아님)")
    for x, t, sub in ((40, "split 없음", "요청 1개 = 일거리 1개"), (900, f"split {S}조각", "요청 1개를 문맥 방향으로 32개로 나눔")):
        f.rect(x, 116, 820, 600, ms.FAM_BG["sparse"], "none", 10)
        f.text(x + 20, 150, t, 20, weight=800)
        f.text(x + 20, 176, sub, 14, color=MU)
    # 왼쪽
    x = 40
    f.text(x + 20, 214, f"HBM — 고른 KV 2,048줄 ({kb(g_b)})", 13.5, weight=700, color=mr.BLUE)
    f.rect(x + 20, 224, 760, 30, READ_C, "none", 4)
    arrow(f, x + 120, 258, x + 120, 330, READ_C, 6)
    f.text(x + 140, 300, "SM 2개가 2,048줄을 차례로 읽음", 14, weight=700, color=READ_C)
    f.text(x + 20, 354, f"SM {n_sm}개 중 {hb}개만 일함 (q head 128개를 64개씩 {hb}묶음)", 14, weight=700)
    sm_grid(f, x + 20, 370, hb)
    f.text(x + 260, 410, "→ SM 몇 개로는 HBM 대역폭을", 14, weight=700)
    f.text(x + 260, 434, "다 못 씀 (SM 하나의 읽기 속도 한계)", 14, weight=700)
    f.text(x + 260, 470, "부분합 없음 · 커널 1개", 14, color=MU)
    f.text(x + 20, 618, "시간 (개념)", 14, weight=800, color=MU)
    f.rect(x + 20, 632, 620, 34, READ_C, "none", 4)
    f.text(x + 330, 655, "attention — SM 2개", 14, "middle", 800, "#ffffff")
    # 오른쪽
    x = 900
    f.text(x + 20, 214, f"HBM — 같은 2,048줄을 64줄씩 {S}조각", 13.5, weight=700, color=mr.BLUE)
    for i in range(S):
        f.rect(x + 20 + i * 23.75, 224, 21, 30, READ_C, "none", 2)
    for i in range(0, S, 6):
        arrow(f, x + 30 + i * 23.75, 258, x + 30 + i * 23.75, 330, READ_C, 2.2)
    f.text(x + 20, 354, f"SM {S * hb}개가 동시에 읽음 ({S}조각 × head {hb}묶음)", 14, weight=700)
    sm_grid(f, x + 20, 370, S * hb)
    f.raw(f'<rect x="{x + 270}" y="380" width="250" height="56" rx="8" fill="#ffffff" stroke="{mr.YELLOW}" stroke-width="2" stroke-dasharray="6 4"/>')
    f.text(x + 395, 404, f"부분합 {S}조각 (중간값)", 14, "middle", 800)
    f.text(x + 395, 424, "조각마다 출력 · softmax 합계 (FP32)", 11.5, "middle", 500, MU)
    arrow(f, x + 244, 420, x + 266, 410, WRITE_C, 3)
    f.text(x + 540, 404, f"쓰기 {kb(sw_b)}", 14, weight=800, color=WRITE_C)
    f.text(x + 540, 428, f"읽기 {kb(sw_b)}", 14, weight=800, color=READ_C)
    f.text(x + 540, 452, f"(고른 KV의 {sw_b / g_b:.0f}배씩)", 12.5, color=MU)
    f.text(x + 270, 480, "→ 합치기 커널이 읽어서 출력 1개로 합침", 14, weight=700)
    f.text(x + 20, 618, "시간 (개념)", 14, weight=800, color=MU)
    f.rect(x + 20, 632, 220, 34, READ_C, "none", 4)
    f.text(x + 130, 655, f"attention — SM {S * hb}개", 13, "middle", 800, "#ffffff")
    f.rect(x + 244, 632, 90, 34, WRITE_C, "none", 4)
    f.text(x + 289, 655, "부분합 쓰기", 11.5, "middle", 800, "#ffffff")
    f.raw(f'<line x1="{x + 344}" y1="624" x2="{x + 344}" y2="676" stroke="#b42318" stroke-width="2" stroke-dasharray="5 4"/>')
    f.rect(x + 354, 632, 150, 34, mr.GREEN, "none", 4)
    f.text(x + 429, 655, "합치기 커널", 13, "middle", 800, "#ffffff")
    f.text(x + 520, 655, "← 커널 경계", 12.5, weight=700, color=MISS_C)
    # 아래 세 칸
    cols = [("빨라질 수 있는 것", mr.GREEN, ["KV 읽기를 SM 64개가 나눠 함", "→ 실효 대역폭이 올라감"], "⑧ 병렬 행 수 → SM 채움 비율",
             "행 수는 config · 'SM 몇 개면 대역폭이 차나'는 측정"),
            ("추가되는 비용", MISS_C, [f"부분합 쓰기 + 읽기 {kb(sw_b)}씩 (배열 기준)", "합치기 커널 1개 (시작 비용 + 기다림)"],
             "⑤ 중간값 바이트 · ⑨ op 수", "조각 수 = 엔진 규칙 (구현 값)"),
            ("언제 생기나", DONE_C, ["요청이 적어 SM이 남을 때만", "요청 64개면 요청마다 SM 2개씩 128개 → 조각 1개"],
             "split 수를 엔진 규칙대로 계산", "지금 N13 경로는 탐색으로 고름")]
    for i, (h, c, lines, pt, src) in enumerate(cols):
        x = 40 + i * 567
        f.rect(x, 736, 547, 190, "#ffffff", "#dfe2ec", 10, 1.4)
        f.text(x + 20, 768, h, 16, weight=800, color=c)
        for j, t in enumerate(lines):
            f.text(x + 20, 798 + j * 24, t, 14, weight=600)
        f.text(x + 20, 868, "시뮬레이터: " + pt, 14, weight=800, color=DONE_C)
        f.text(x + 20, 894, src, 13, color=MU)
    mr.takeaway(f, 970, "split의 이득(SM 채움)과 비용(부분합 왕복 · 커널 1개)은 서로 다른 항 — 둘 다 있어야 '요청이 적을 때 split이 이득인지'를 시뮬레이터가 판단 가능")
    mr.save(f)


def show():
    d, ref, t = dsa_layer()
    print("DSA B1 128K (Full KV 대비):", {k: round(v / ref * 100, 3) for k, v in d.items()}, "합",
          round(sum(d.values()) / ref * 100, 1), "% · top-k 바이트 시간", round(t, 3), "us")
    d64, ref64, t64 = dsa_layer(64, 32768)
    print("DSA B64 32K:", {k: round(v / ref64 * 100, 3) for k, v in d64.items()}, "top-k", round(t64, 2), "us")
    r, L = kda_ratio()
    print("KDA state 왕복 / 층 가중치 (요청 1개):", round(r * 100, 2), "% · B* =", round(1 / r, 1))
    for B, T in ((1, 131072), (64, 32768)):
        full = sum(step_mix("mla-v31", B, T).values())
        for m in MODELS:
            mix = step_mix(m, B, T)
            tot = sum(mix.values())
            print(f"B{B} T{T} {NAME[m]:<10} Full의 {tot / full:.0%}", {k: f"{v / tot:.0%}" for k, v in mix.items() if v})


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "print":
        show()
    else:
        only = sys.argv[1:]
        for g in (m1, m2, m3, m4, m5, m6, m7, o1, o2, o3, e1, e2, e3, e4):
            if only and g.__name__ not in only:
                continue
            g()
