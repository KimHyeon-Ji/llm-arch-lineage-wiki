"""쉬운 정리(guide.md) 그림 — synthesis-compute.md와 같은 양식 (dataflow-claude/report의 그림 도구 재사용).

  <venv python> tools/make_guide_figs.py         → figures/g*.svg · *.png
  <venv python> tools/make_guide_figs.py print   본문 수치 출력

수치는 sim_terms.py (dataflow 장부 + 현재 시뮬레이터 근사)에서 가져옴 — 손으로 쓰지 않음.

g1-sim-today     지금 시뮬레이터: 'KV 1줄 × 토큰 수'가 시간(roofline) · 메모리(저장량) 양쪽에 들어감
g2-three-types   층 종류마다 스텝마다 읽고 쓰는 것 (Full · Sparse · Hybrid linear)
g3-store-read    저장량 대비 스텝당 읽기 · 쓰기 (요청 1개, 문맥 8K · 128K)          — 의견 1
g4-store-mix     요청 1개 저장량 구성: 토큰에 비례 vs 요청당 고정                    — 의견 1
g5-sim-gap       지금 시뮬레이터 ÷ 실제 (저장량 · 스텝당 읽기 쓰기)                  — 의견 1
g6-access        읽는 모양: page 단위 full vs 토큰 sparse vs 블록 sparse             — 의견 2
g7-chunks        덩어리 크기 · 개수 (층 1개 · 요청 1개 · 128K)                       — 의견 2 · 3
g8-granularity   토큰 단위 ↔ 블록 단위 (DSA 차원에서 블록 크기만 바꾼 가정)           — 의견 3
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(HERE, "..", "..", "dataflow-claude", "report")
sys.path.insert(0, HERE)
sys.path.insert(0, REPORT)

import sim_terms as st          # noqa: E402  (dataflow tools 경로도 여기서 잡힘)
import make_report as mr        # noqa: E402
import make_synthesis_report as ms  # noqa: E402

mr.FIG = os.path.join(HERE, "..", "figures")       # 저장 위치만 이 폴더로
W = ms.W
MODELS = ms.MODELS
NAME = ms.NAME
READ_C, WRITE_C = "#2f4b8c", "#7d93cf"
KV_L = "#d6e6f8"
DASH = "#8a90a2"


# ------------------------------------------------------------------ 그리기 도구
def box(f, x, y, w, h, lines, fill=mr.BOX[0], stroke=mr.BOX[1], rx=10, sw=1.5):
    f.rect(x, y, w, h, fill, stroke, rx, sw)
    tot = sum(s * 1.5 for _, s, _, _ in lines)
    yy = y + (h - tot) / 2
    for t, s, wt, c in lines:
        yy += s * 1.5
        f.text(x + w / 2, yy - s * 0.38, t, s, "middle", wt, c)


def arrow(f, x1, y1, x2, y2, color=mr.AXIS, sw=2.2):
    f.line(x1, y1, x2, y2, color, sw)
    a = math.atan2(y2 - y1, x2 - x1)
    p = [(x2, y2), (x2 - 11 * math.cos(a - 0.42), y2 - 11 * math.sin(a - 0.42)),
         (x2 - 11 * math.cos(a + 0.42), y2 - 11 * math.sin(a + 0.42))]
    f.raw('<polygon points="' + " ".join(f"{px:.1f},{py:.1f}" for px, py in p) + f'" fill="{color}"/>')


def dash(f, x1, y1, x2, y2, color=DASH):
    f.raw(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
          f'stroke-width="1.6" stroke-dasharray="5 4"/>')


def lx(v, lo, hi, x0, w):
    return x0 + w * (math.log10(max(v, lo)) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))


def pct(v):
    return f"{v:.0%}"


def kb(v):
    return f"{v:,.0f} B" if v < 1000 else f"{v / 1000:.3g} KB" if v < 1e6 else f"{v / 1e6:.3g} MB"


def pill(f, x, y, label, fill, size=14):
    pw = mr.text_w(label, size) + 22
    f.rect(x, y - 13, pw, 26, fill, "none", 13)
    f.text(x + pw / 2, y + 5, label, size, "middle", 800, "#ffffff")
    return pw


# ------------------------------------------------------------------ 수치
def store_rw(mid, T):
    _, s, r, w = st.per_request(mid, 1, T)
    return s, r, w


def fixed_part(mid):
    _, s1, _, _ = st.per_request(mid, 1, 65536)
    _, s2, _, _ = st.per_request(mid, 1, 131072)
    a = (s2 - s1) / 65536
    return a, s1 - a * 65536


def gap(mid):
    out = {}
    for T in (2048, 131072):
        _, s, _, _ = st.per_request(mid, 1, T)
        c = st.current(mid, 1, T)
        out[("store", T)] = c["store"] / s if c else None
    for B, T in ((1, 131072), (256, 8192)):
        _, _, r, w = st.per_request(mid, B, T)
        c = st.current(mid, B, T)
        out[("rw", B, T)] = (c["read"] + c["write"]) / (r + w) if c else None
    return out


def chunks():
    """층 1개 · 요청 1개 · 128K: (덩어리 바이트, 개수, 설명)."""
    T = 131072
    d = st.D("dsa-v32", 1, T)
    c = st.D("csa-v4flash", 1, T)
    q = st.D("qsa-qwen38", 1, T)
    return {
        "mla-v31": (64 * 656, T // 64, "page 1개 = 64토큰 × 656 B", "KV 전부 — page를 하나씩 통째로"),
        "dsa-v32": (d["kv_row"], d["k"], "토큰 1줄", "고른 토큰 2,048줄"),
        "csa-v4flash": (c["kv_row"], c["k"], "압축 엔트리 1줄 (4토큰을 합친 줄)", "고른 엔트리 512줄 (+ 최근 창 128줄은 연속)"),
        "kda-k3": (1152, 2048, "토큰 1줄 (BF16)", "DSA 층 — 고른 토큰 2,048줄"),
        "qsa-qwen38": (q["b"] * q["kv_row"], q["k"] // q["b"], "4토큰 블록 (K · V)", "QSA 층 — 고른 블록 512개"),
    }


# ------------------------------------------------------------------ g1 지금 시뮬레이터
def g1():
    f = mr.Fig("g1-sim-today", W, 700)
    mr.title(f, "지금 시뮬레이터의 attention — 'KV 1줄 × 토큰 수' 하나로 시간과 메모리를 같이 셈",
             "Full attention 기준 · 층마다 같은 식 · roofline = 읽는 시간과 계산 시간 중 긴 쪽")
    INK, MU = mr.INK, mr.MUTED
    box(f, 40, 250, 250, 170, [("스케줄러가 고른 배치", 17, 800, INK), ("요청 B개", 16, 500, INK),
                               ("요청마다 문맥 T토큰", 16, 500, INK)])
    box(f, 350, 280, 290, 110, [("KV 1줄 크기 × 토큰 수", 18, 800, "#ffffff"), ("(층마다)", 14, 500, "#e8eefb")],
        fill=mr.BLUE, stroke="none")
    arrow(f, 290, 335, 348, 335)
    # 위 — 시간
    f.text(700, 150, "① 시간 — roofline", 17, weight=800, color=READ_C)
    box(f, 700, 170, 330, 120, [("읽는 양", 16, 800, INK), ("B × T × 층 × KV 1줄", 15, 500, INK),
                               ("+ 계산량 (head × 폭 × T × 2)", 13, 500, MU)])
    box(f, 1080, 170, 330, 120, [("시간 = 둘 중 긴 쪽", 16, 800, INK), ("읽는 양 ÷ 메모리 대역폭", 15, 500, INK),
                                ("계산량 ÷ 계산 피크", 15, 500, INK)])
    box(f, 1460, 170, 260, 120, [("+ 고정 비용", 16, 800, INK), ("준비 · 커널 실행 등", 14, 500, MU),
                                ("→ 스텝 시간 · 처리량", 15, 700, READ_C)])
    arrow(f, 640, 320, 698, 250)
    arrow(f, 1030, 230, 1078, 230)
    arrow(f, 1410, 230, 1458, 230)
    # 아래 — 메모리
    f.text(700, 400, "② 메모리 — 저장량", 17, weight=800, color=mr.GREEN)
    box(f, 700, 420, 330, 120, [("저장량", 16, 800, INK), ("토큰 수 × 층 × KV 1줄", 15, 500, INK),
                               ("요청이 끝날 때까지 쌓임", 13, 500, MU)])
    box(f, 1080, 420, 330, 120, [("KV 풀에 몇 요청이 들어가나", 16, 800, INK), ("남은 HBM ÷ 요청 저장량", 15, 500, INK)])
    box(f, 1460, 420, 260, 120, [("→ 배치 크기 상한", 15, 700, mr.GREEN), ("선점 · P/D 전송량", 15, 700, mr.GREEN)])
    arrow(f, 640, 350, 698, 480)
    arrow(f, 1030, 480, 1078, 480)
    arrow(f, 1410, 480, 1458, 480)
    f.text(40, 600, "Full attention에서는 저장한 KV = 매 스텝 읽는 KV → 숫자 하나로 ①② 모두 충분", 16, weight=700)
    f.text(40, 630, "지금 근사: sparse 층 = 전부 읽는 것으로 셈 · hybrid linear 층 = 4토큰(또는 128토큰)짜리 attention으로 대신, state 저장은 0",
           15, color=MU)
    mr.takeaway(f, 676, "sparse · hybrid에서는 ① 읽는 양과 ② 저장량이 갈라짐 — 두 숫자를 따로 두는 것이 출발점")
    mr.save(f)


# ------------------------------------------------------------------ g2 세 종류
def g2():
    f = mr.Fig("g2-three-types", W, 880)
    mr.title(f, "층 종류마다 스텝마다 읽고 쓰는 것 — 저장한 것과 읽는 것이 달라짐",
             "decode 1스텝 · 요청 1개 · 층 1개 개념도 (길이는 비율이 아님)")
    INK, MU = mr.INK, mr.MUTED
    X0, X1 = 330, 1230
    rows = [("full", "Full attention", "기준선"), ("sparse", "Sparse (DSA · QSA 등)", "Sparse"),
            ("hybrid", "Hybrid의 linear 층 (GDN · KDA)", "Hybrid")]
    y = 120
    H = 210
    right = {
        "full": [("읽는 양 = 저장량", 16, 800), ("지금 식 그대로", 15, 500)],
        "sparse": [("읽는 양 ≪ 저장량 (저장은 그대로)", 16, 800), ("+ 색인 키 읽기 · top-k 단계", 15, 500),
                   ("+ 흩어진 읽기 효율", 15, 500)],
        "hybrid": [("저장량 = 요청당 고정 (문맥 무관)", 16, 800), ("읽기 = 쓰기 = state 전부", 15, 500),
                   ("요청 수에 비례", 15, 500)],
    }
    for k, label, fam in rows:
        f.rect(40, y, W - 80, H, ms.FAM_BG[k], "none", 8)
        f.rect(40, y, 6, H, ms.FAM_ACC[k], "none", 3)
        pill(f, 60, y + 34, fam, ms.FAM_ACC[k])
        f.text(60, y + 76, label, 16, weight=800)
        f.text(1290, y + 34, "시뮬레이터에 필요한 숫자", 13, weight=700, color=MU)
        yy = y + 70
        for t, s, wt in right[k]:
            f.text(1290, yy, t, s, weight=wt)
            yy += 32
        if k == "full":
            f.text(X0, y + 52, "KV cache — 문맥 T줄 (저장)", 14, color=MU)
            f.rect(X0, y + 66, X1 - X0, 40, mr.BLUE, "none", 4)
            f.text((X0 + X1) / 2, y + 92, "매 스텝 T줄 전부 읽음 (page 단위로 길게 이어서)", 15, "middle", 700, "#ffffff")
            f.rect(X1 + 4, y + 66, 14, 40, "#ffffff", READ_C, 3, 2)
            f.text(X1 + 11, y + 128, "새 1줄", 12, "middle", color=MU)
            f.text(X0, y + 160, "읽는 양 = 저장량 · 문맥에 비례", 15, weight=700, color=READ_C)
        elif k == "sparse":
            f.text(X0, y + 40, "색인 키 — 토큰마다 작은 키 (저장)", 13, color=MU)
            f.rect(X0, y + 48, 520, 16, mr.ORANGE, "none", 3)
            f.text(X0 + 530, y + 61, "전부 읽음 (연속) — 문맥에 비례", 13, weight=700, color=mr.ORANGE)
            box(f, X0 + 760, y + 40, 140, 40, [("top-k: 2,048개", 14, 800, "#ffffff")], fill="#e87ba4", stroke="none", rx=8)
            arrow(f, X0 + 740, y + 56, X0 + 758, y + 58, "#e87ba4")
            f.text(X0, y + 104, "KV cache — 문맥 T줄 (저장은 Full과 같음)", 13, color=MU)
            f.rect(X0, y + 112, X1 - X0, 40, KV_L, "none", 4)
            import random
            rnd = random.Random(7)
            for _ in range(46):
                xx = X0 + rnd.random() * (X1 - X0 - 6)
                f.rect(xx, y + 112, 4, 40, READ_C, "none", 1)
            arrow(f, X0 + 830, y + 82, X0 + 830, y + 110, "#e87ba4")
            f.text(X0, y + 180, "고른 줄만 읽음 (흩어짐) — 문맥과 무관하게 일정", 15, weight=700, color=READ_C)
        else:
            box(f, X0 + 250, y + 60, 300, 90, [("state", 18, 800, "#ffffff"), ("요청마다 고정 크기", 14, 500, "#e6f7ef")],
                fill=mr.GREEN, stroke="none")
            arrow(f, X0 + 40, y + 90, X0 + 248, y + 90, READ_C)
            f.text(X0 + 40, y + 80, "전부 읽기", 14, weight=700, color=READ_C)
            arrow(f, X0 + 552, y + 120, X0 + 760, y + 120, WRITE_C)
            f.text(X0 + 600, y + 110, "전부 다시 쓰기", 14, weight=700, color=WRITE_C)
            f.text(X0, y + 185, "KV cache 없음 · 문맥 T와 무관 · 요청이 많을수록 그대로 늘어남", 15, weight=700, color=mr.GREEN)
        y += H + 16
    mr.takeaway(f, 840, "sparse는 '읽는 양'만 줄고, hybrid는 '저장 구조'가 바뀜 — 저장량 · 읽는 양 · 읽는 모양을 따로 알아야 함")
    mr.save(f)


# ------------------------------------------------------------------ g3 저장량 대비 읽기 · 쓰기
def g3():
    RH, FG, TOP = 46, 10, 300
    f = mr.Fig("g3-store-read", W, TOP + 5 * RH + 2 * FG + 190)
    mr.title(f, "저장량 대비 스텝마다 읽고 쓰는 양 — Full만 둘이 같음 (요청 1개)",
             "막대 = 요청 1개의 스텝당 읽기(진한) · 쓰기(옅은) ÷ 그 요청의 저장량 · 점선 = 100%(저장한 만큼 읽음) · 요청마다 쌓이는 데이터만")
    mr.legend(f, [("스텝당 읽기", READ_C), ("스텝당 쓰기 (state 다시 쓰기 등)", WRITE_C)], 40, 130)
    ms.fam_legend(f, 40, 172)
    PX = [(400, 8192, "문맥 8K"), (1080, 131072, "문맥 128K")]
    PW = 560
    for x0, T, lab in PX:
        f.text(x0, TOP - 40, lab, 17, weight=800)
    y_end = None

    def row(mid, y):
        for x0, T, _ in PX:
            dash(f, x0 + PW / 2, y + 2, x0 + PW / 2, y + RH - 2)
            s, r, w = store_rw(mid, T)
            sc = PW / 2.0
            rw_, ww_ = r / s * sc, w / s * sc
            f.rect(x0, y + 8, rw_, RH - 16, READ_C, "none", 3)
            if ww_ > 1:
                f.rect(x0 + rw_, y + 8, ww_, RH - 16, WRITE_C, "none", 3)
            lab = pct(r / s) + (f" + {pct(w / s)}" if w / s >= 0.01 else "")
            f.text(x0 + rw_ + ww_ + 8, y + RH / 2 + 6, lab, 14, weight=800)

    y_end = ms.fam_rows(f, TOP, RH, FG, W - 40, row)
    for x0, T, _ in PX:
        f.text(x0 + PW / 2, y_end + 26, "100%", 13, "middle", color=mr.MUTED)
        f.text(x0, y_end + 26, "0", 13, "middle", color=mr.MUTED)
        f.text(x0 + PW, y_end + 26, "200%", 13, "middle", color=mr.MUTED)
    s8 = {m: store_rw(m, 131072) for m in MODELS}
    sub = " · ".join(f"{NAME[m]} {pct(s8[m][1] / s8[m][0])}" + (f" + {pct(s8[m][2] / s8[m][0])}" if s8[m][2] / s8[m][0] >= 0.01 else "")
                     for m in MODELS[1:])
    mr.takeaway(f, y_end + 86, "sparse는 읽는 양만 줄고(저장은 그대로), hybrid는 state를 다시 쓰는 양이 더해짐",
                f"128K: {sub} / 문맥이 고르는 수(2,048토큰)보다 짧으면 sparse도 전부 읽음")
    mr.save(f)


# ------------------------------------------------------------------ g4 저장량 구성
def g4():
    RH, FG, TOP = 46, 10, 300
    f = mr.Fig("g4-store-mix", W, TOP + 5 * RH + 2 * FG + 190)
    mr.title(f, "요청 1개 저장량의 구성 — hybrid · 압축형은 문맥과 무관한 고정분이 큼",
             "100% = 요청 1개 저장량 · 토큰에 비례(KV · 색인 키) vs 요청당 고정(state · conv state · 최근 창 · 압축기 state)")
    mr.legend(f, [("토큰에 비례 — 문맥이 길수록 늘어남", mr.BLUE), ("요청당 고정 — 문맥과 무관", mr.GREEN)], 40, 130)
    ms.fam_legend(f, 40, 172)
    TS = (2048, 8192, 32768, 131072)
    PW, X0, GAPX = 290, 400, 40
    for i, T in enumerate(TS):
        f.text(X0 + i * (PW + GAPX), TOP - 40, f"문맥 {st.fk(T)}", 17, weight=800)

    def row(mid, y):
        a, c = fixed_part(mid)
        for i, T in enumerate(TS):
            x0 = X0 + i * (PW + GAPX)
            s = a * T + c
            fx = c / s if s else 0
            wf = PW * (1 - fx)
            f.rect(x0, y + 8, wf, RH - 16, mr.BLUE, "none", 3)
            if fx <= 0.002:
                f.text(x0 + PW / 2, y + RH / 2 + 5, "고정분 0", 13, "middle", 700, "#ffffff")
            if fx > 0.002:
                f.rect(x0 + wf, y + 8, PW - wf, RH - 16, mr.GREEN, "none", 3)
                if PW - wf > 46:
                    f.text(x0 + wf + (PW - wf) / 2, y + RH / 2 + 5, pct(fx), 13, "middle", 800, "#ffffff")
                else:
                    f.text(x0 + PW + 6, y + RH / 2 + 5, pct(fx), 12, weight=700, color=mr.GREEN)

    y_end = ms.fam_rows(f, TOP, RH, FG, W - 40, row)
    eq = []
    for m in ("kda-k3", "qsa-qwen38", "csa-v4flash"):
        a, c = fixed_part(m)
        eq.append(f"{NAME[m]} {pct(c / (a * 2048 + c))} (KV {c / a:,.0f}토큰 분량)")
    mr.takeaway(f, y_end + 70, "메모리 모델에 '토큰당 바이트'와 '요청당 고정 바이트' 두 칸이 필요 — 지금 시뮬레이터는 고정 칸이 0",
                "2K 요청의 고정분: " + " · ".join(eq))
    mr.save(f)


# ------------------------------------------------------------------ g5 지금 시뮬레이터 ÷ 실제
def g5():
    RH, FG, TOP = 52, 10, 290
    f = mr.Fig("g5-sim-gap", W, TOP + 5 * RH + 2 * FG + 190)
    mr.title(f, "지금 시뮬레이터 값 ÷ 실제 — 저장량은 작게, 읽는 양은 조건에 따라 크게도 작게도",
             "100% = 실제(dataflow 장부) · 요청마다 쌓이는 데이터만 · 지금 식(sparse 층 전부 읽음, linear 층 짧은 창, state 저장 0)을 같은 조건에 적용")
    ms.fam_legend(f, 40, 140)
    P = [(400, "요청 1개 저장량", 1.2, [("store", 2048), ("store", 131072)], ("문맥 2K", "문맥 128K")),
         (1000, "스텝마다 읽고 쓰는 양", 9.0, [("rw", 1, 131072), ("rw", 256, 8192)], ("요청 1개 · 128K", "요청 256개 · 8K"))]
    PW = 600
    for x0, lab, _, _, caps in P:
        f.text(x0, TOP - 62, lab, 17, weight=800)
        xx = x0
        for c, col in zip(caps, (READ_C, WRITE_C)):
            f.rect(xx, TOP - 40, 15, 15, col, "none", 3)
            f.text(xx + 22, TOP - 27, c, 14, color=mr.MUTED)
            xx += 22 + mr.text_w(c, 14) + 24
    G = {m: gap(m) for m in MODELS}

    def row(mid, y):
        for x0, _, mx, keys, _ in P:
            pw = PW - 90 if mx > 2 else 480
            dash(f, x0 + pw / mx, y + 2, x0 + pw / mx, y + RH - 2)
            for j, key in enumerate(keys):
                v = G[mid][key]
                yy = y + 6 + j * (RH - 12) / 2
                hh = (RH - 12) / 2 - 2
                if v is None:
                    if j == 0:
                        f.text(x0, y + RH / 2 + 5, "현재 브랜치 미지원", 13, color=mr.MUTED)
                    continue
                w = v / mx * pw
                f.rect(x0, yy, w, hh, READ_C if j == 0 else WRITE_C, "none", 2)
                f.text(x0 + w + 6, yy + hh - 3, pct(v), 12.5, weight=800)

    y_end = ms.fam_rows(f, TOP, RH, FG, W - 40, row)
    for x0, _, mx, _, _ in P:
        pw = PW - 90 if mx > 2 else 480
        f.text(x0 + pw / mx, y_end + 26, "100% = 실제", 13, "middle", color=mr.MUTED)
    mr.takeaway(f, y_end + 76, "상수 하나로 못 맞춤 — 저장량과 읽는 양을 구조대로 따로 세야 함",
                "긴 문맥은 sparse 층을 전부 읽어 과대(DSA 405%), 요청이 많으면 state가 빠져 과소(KDA + DSA 23%) · Full MLA 88%는 FP8 scale 바이트 누락")
    mr.save(f)


# ------------------------------------------------------------------ g6 읽는 모양
def g6():
    f = mr.Fig("g6-access", W, 820)
    mr.title(f, "읽는 모양 — full도 page 단위로 흩어져 있지만, page 하나는 길게 이어져 있음",
             "KV cache는 page(예: 64토큰) 단위로 빈 곳에 저장 → page 순서는 흩어짐 · 차이는 '한 번에 이어서 읽는 크기(덩어리)'")
    INK, MU = mr.INK, mr.MUTED
    NP, PWD, GP, NC = 12, 64, 10, 8
    X0 = 360
    mine = {1, 4, 6, 9, 11}                       # 이 요청의 page (page 표가 가리킴)
    cw = (PWD - 4) / NC
    tok = {1: [2], 4: [0, 5], 6: [3], 9: [1, 6], 11: [4]}
    blk = {1: [2], 4: [5], 6: [0], 9: [3], 11: [6]}

    def strip(y, mode):
        for p in range(NP):
            x = X0 + p * (PWD + GP)
            own = p in mine
            f.rect(x, y, PWD, 40, mr.BOX[0] if not own else (KV_L if mode != "full" else mr.BLUE),
                   mr.BOX[1] if not own else "none", 4, 1.2)
            for c in range(NC):
                cx = x + 2 + c * cw
                hit = own and ((mode == "tok" and c in tok[p]) or (mode == "blk" and (c in blk[p] or c - 1 in blk[p])))
                if hit:
                    f.rect(cx + 0.5, y + 3, cw - 1, 34, READ_C, "none", 1)
                elif own and mode != "full":
                    f.line(cx + cw, y + 6, cx + cw, y + 34, "#ffffff", 1)
                elif own and mode == "full":
                    f.line(cx + cw, y + 6, cx + cw, y + 34, "#5b98e3", 1)
    xe = X0 + NP * (PWD + GP)
    f.text(X0, 140, "HBM — 여러 요청의 page가 섞여 있음 (색 칸 = 이 요청의 page — 빈 곳마다 하나씩 받아 여기저기 흩어짐)", 14, color=MU)
    rows = [
        ("full", "Full attention", "기준선", "full",
         [("덩어리 = page 1개", 16, 800), ("MLA: 64토큰 × 656 B ≈ 42 KB", 14, 500), ("page 순서만 흩어짐 → 연속에 가까움", 14, 500)]),
        ("sparse", "Sparse · 토큰 단위 (DSA)", "Sparse", "tok",
         [("덩어리 = KV 1줄", 16, 800), ("656 B × 2,048개", 14, 500), ("작은 조각을 많이 — 효율 확인 필요", 14, 500)]),
        ("sparse", "Sparse · 블록 단위 (QSA · MSA)", "Sparse", "blk",
         [("덩어리 = 블록 1개", 16, 800), ("4토큰 ≈ 8 KB · 128토큰 ≈ 수십 KB", 14, 500), ("토큰 단위와 page 사이", 14, 500)]),
    ]
    y = 170
    for k, lab, fam, mode, right in rows:
        f.rect(40, y, W - 80, 170, ms.FAM_BG[k], "none", 8)
        f.rect(40, y, 6, 170, ms.FAM_ACC[k], "none", 3)
        pill(f, 60, y + 34, fam, ms.FAM_ACC[k])
        for i, line in enumerate(lab.split(" · ", 1)):
            f.text(60, y + 78 + i * 24, line, 15, weight=800)
        strip(y + 60, mode)
        txt = {"full": "이 요청의 page를 통째로 읽음", "tok": "page 안에서 고른 줄만 한 칸씩", "blk": "page 안에서 고른 블록만 몇 칸씩"}[mode]
        f.text(X0, y + 128, txt, 14, weight=700, color=READ_C)
        yy = y + 52
        for t, s, wt in right:
            f.text(xe + 50, yy, t, s, weight=wt, color=INK if wt == 800 else MU)
            yy += 30
        y += 186
    mr.takeaway(f, y + 36, "'연속 vs 흩어짐' 대신 '덩어리 크기'로 정의 — full = 큰 덩어리(page), 토큰 sparse = 작은 덩어리, 블록 sparse = 그 사이",
                "확인할 것: 엔진의 page 크기 · KV 배치(K · V 따로 저장 여부)와, dense · sparse attention 커널이 실제로 내는 메모리 대역폭")
    mr.save(f)


# ------------------------------------------------------------------ g7 덩어리 크기 · 개수
def g7():
    RH, FG, TOP = 56, 10, 300
    f = mr.Fig("g7-chunks", W, TOP + 5 * RH + 2 * FG + 200)
    mr.title(f, "한 번에 이어서 읽는 크기(덩어리)와 개수 — 층 1개 · 요청 1개 · 문맥 128K",
             "덩어리 = 고르는 단위 1개의 KV 바이트 (Full MLA는 page 64토큰) · 막대 = 로그 눈금 · 실제 메모리 배치에 따라 더 잘게 나뉠 수 있음")
    mr.legend(f, [("덩어리 크기", mr.BLUE), ("덩어리 개수", READ_C)], 40, 130)
    ms.fam_legend(f, 40, 172)
    C = chunks()
    XA, WA, XB, WB = 400, 520, 1150, 380
    f.text(XA, TOP - 40, "덩어리 크기", 17, weight=800)
    f.text(XB, TOP - 40, "덩어리 개수 (= 고른 단위 수)", 17, weight=800)

    def row(mid, y):
        sz, n, what, note = C[mid]
        w = lx(sz, 100, 100000, XA, WA) - XA
        f.rect(XA, y + 8, w, 22, mr.BLUE, "none", 3)
        f.text(XA + w + 8, y + 25, kb(sz), 14, weight=800)
        f.text(XA, y + 48, what, 12.5, color=mr.MUTED)
        w2 = lx(n, 100, 10000, XB, WB) - XB
        f.rect(XB, y + 8, w2, 22, READ_C, "none", 3)
        f.text(XB + w2 + 8, y + 25, f"{n:,}개", 14, weight=800)
        f.text(XB, y + 48, note, 12.5, color=mr.MUTED)

    y_end = ms.fam_rows(f, TOP, RH, FG, W - 40, row)
    for v, t in ((100, "100 B"), (1000, "1 KB"), (10000, "10 KB"), (100000, "100 KB")):
        xx = lx(v, 100, 100000, XA, WA)
        f.line(xx, y_end + 6, xx, y_end + 12)
        f.text(xx, y_end + 30, t, 13, "middle", color=mr.MUTED)
    for v, t in ((100, "100"), (1000, "1천"), (10000, "1만")):
        xx = lx(v, 100, 10000, XB, WB)
        f.line(xx, y_end + 6, xx, y_end + 12)
        f.text(xx, y_end + 30, t, 13, "middle", color=mr.MUTED)
    arrow(f, XA + 300, y_end + 50, XA + 10, y_end + 50, mr.MUTED, 1.6)
    f.text(XA + 310, y_end + 55, "작을수록 같은 바이트를 더 잘게 나눠 읽음 → 대역폭 효율이 떨어질 수 있음 (얼마나는 측정)", 13, color=mr.MUTED)
    r1 = C["mla-v31"][0] / C["dsa-v32"][0]
    r2 = C["mla-v31"][0] / C["csa-v4flash"][0]
    mr.takeaway(f, y_end + 100, f"토큰 단위 sparse의 덩어리는 Full page보다 {r1:.0f} ~ {r2:.0f}배 작음 — 블록 단위(GDN + QSA)는 그 사이",
                "Full은 덩어리가 커서 지금처럼 '연속 읽기'로 두어도 무리가 적고, 토큰 단위 sparse부터 덩어리 크기별 효율이 필요")
    mr.save(f)


# ------------------------------------------------------------------ g8 토큰 ↔ 블록
def g8():
    d = st.D("dsa-v32", 1, 131072)
    T, row, idx, budget = 131072, d["kv_row"], d["idx_row"], d["k"]
    BS = [(1, "1토큰 — 토큰 단위 (DSA)"), (4, "4토큰 — QSA와 같은 블록 크기"), (16, "16토큰"), (64, "64토큰 — page 크기")]
    RH, TOP = 64, 260
    f = mr.Fig("g8-granularity", W, TOP + len(BS) * RH + 230)
    mr.title(f, "토큰 단위 ↔ 블록 단위 — 블록을 키우면 덩어리는 커지고 색인은 줄지만, 고르는 위치는 거칠어짐",
             f"가정: DSA 차원(KV 1줄 {row} B · 색인 키 {idx} B) · 문맥 128K · 읽는 예산 {budget:,}토큰 고정 · 블록 크기만 바꿈 · 블록마다 색인 키 1개")
    mr.legend(f, [("덩어리 크기 (로그)", mr.BLUE), ("색인 키 읽기 · top-k 후보 수", mr.ORANGE), ("고를 수 있는 위치 수", "#e87ba4")], 40, 130)
    XL, XA, WA, XB, WB, XC, WC = 60, 470, 330, 900, 260, 1440, 190
    for x, t in ((XA, "덩어리 크기"), (XB, "색인 키 읽기 (층 1개 · 요청 1개)"), (XC, "고를 수 있는 위치 수")):
        f.text(x, TOP - 30, t, 16, weight=800)
    f.rect(40, TOP - 6, W - 80, len(BS) * RH + 12, ms.FAM_BG["sparse"], "none", 8)
    f.rect(40, TOP - 6, 6, len(BS) * RH + 12, ms.FAM_ACC["sparse"], "none", 3)
    for i, (b, lab) in enumerate(BS):
        y = TOP + i * RH
        f.text(XL, y + RH / 2 + 6, lab, 15, weight=800)
        sz = b * row
        w = lx(sz, 100, 100000, XA, WA) - XA
        f.rect(XA, y + 14, w, RH - 28, mr.BLUE, "none", 3)
        f.text(XA + w + 8, y + RH / 2 + 6, kb(sz), 14, weight=800)
        ib = T / b * idx
        w2 = WB * ib / (T * idx)
        f.rect(XB, y + 14, max(w2, 2), RH - 28, mr.ORANGE, "none", 3)
        f.text(XB + max(w2, 2) + 8, y + RH / 2 + 6, f"{kb(ib)} · 후보 {T // b:,}개", 14, weight=800)
        npos = budget // b
        w3 = WC * npos / budget
        f.rect(XC, y + 14, max(w3, 2), RH - 28, "#e87ba4", "none", 3)
        f.text(XC + max(w3, 2) + 8, y + RH / 2 + 6, f"{npos:,}곳", 14, weight=800)
    y = TOP + len(BS) * RH + 30
    f.text(40, y, "블록이 page만큼 크고 전부 고르면 = full attention → 토큰 sparse와 full은 '고르는 단위 크기 · 고르는 비율' 축의 양 끝", 15, weight=700)
    f.text(40, y + 30, "블록 안의 필요 없는 토큰도 같이 읽음 — 정확도 쪽 대가는 알고리즘이 정함 (같은 예산에서 블록 수가 줄어듦)", 14, color=mr.MUTED)
    mr.takeaway(f, y + 92, "시뮬레이터에는 '고르는 단위(토큰 수)'를 sparse 층 파라미터로 — 덩어리 크기 · 색인 키 수 · top-k 후보 수가 같이 바뀜")
    mr.save(f)


def show():
    for m in MODELS:
        print(NAME[m], {T: tuple(round(v / 1e6, 2) for v in store_rw(m, T)) for T in (2048, 8192, 131072)},
              "fixed", round(fixed_part(m)[1] / 1e6, 2), "MB", gap(m))
    print(chunks())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "print":
        show()
    else:
        for g in (g1, g2, g3, g4, g5, g6, g7, g8):
            g()
