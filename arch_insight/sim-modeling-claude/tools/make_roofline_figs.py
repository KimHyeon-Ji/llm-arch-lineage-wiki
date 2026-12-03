"""roofline 수식 정리(guide-roofline.md) 그림 — 1장 (sparse = make_sparse_frames.py, linear = make_linear_frames.py).

  <venv python> tools/make_roofline_figs.py [r1]   → figures/r*.svg · *.png
  <venv python> tools/make_roofline_figs.py print     본문 수치 출력

r1-roofline       roofline 식 + 두 예 (계산 항이 큰 경우 · 메모리 항이 큰 경우)
색 · 그리기 도구 · 수치 함수(full_terms · dsa_terms · dsa_prefill · dsa_layer)는 make_sparse_frames.py ·
make_linear_frames.py도 씀.
수치는 sim_terms.py (dataflow-claude yaml 장부), 그림 틀은 dataflow-claude/report/make_report.py.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "dataflow-claude", "report"))

import sim_terms as st      # noqa: E402  (dataflow tools 경로도 여기서 잡힘)
import make_report as mr    # noqa: E402

mr.FIG = os.path.join(HERE, "..", "figures")       # 저장 위치만 이 폴더로
W = 1760                                            # dataflow-claude 보고서 그림과 같은 폭
INK, MU = mr.INK, mr.MUTED
READ_C, WRITE_C = "#2f4b8c", "#7d93cf"
KV_L = "#d6e6f8"
PINK, TEAL = "#e87ba4", "#0e7490"
DONE_C, MISS_C = "#1f4fa3", "#b42318"          # roofline이 세는 것 / 못 세는 것 표시
HBM_BG, SM_BG = "#f3f4f7", "#eef3f8"
DASH = "#8a90a2"
HW = st.M("dsa-v32")["map"]["hw"]
BW, P16, P8, PV = HW["hbm_bw"], HW["peak"]["bf16"], HW["peak"]["fp8"], HW["peak"]["vec"]
MEM_C, CMP_C = "#2f4b8c", "#e07b39"
T0 = 131072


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


def dash_arrow(f, x1, y, x2, color=DASH):
    """점선 화살표 — op 사이 순서."""
    f.raw(f'<line x1="{x1:.1f}" y1="{y:.1f}" x2="{x2 - 10:.1f}" y2="{y:.1f}" stroke="{color}" '
          f'stroke-width="1.6" stroke-dasharray="5 4"/>')
    f.raw(f'<polygon points="{x2:.1f},{y:.1f} {x2 - 11:.1f},{y - 6:.1f} {x2 - 11:.1f},{y + 6:.1f}" fill="{color}"/>')


def marker(f, x, y, n, color):
    f.raw(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="15" fill="{color}"/>')
    f.text(x, y + 6, str(n), 16, "middle", 800, "#ffffff")


def kb(v):
    return f"{v:,.0f} B" if v < 1000 else f"{v / 1000:.3g} KB" if v < 1e6 else f"{v / 1e6:.3g} MB"


# ------------------------------------------------------------------ 수치
def full_terms(T=T0):
    d = st.D("mla-v31", 1, T)
    r = d["kv_row"]
    F = 2 * d["n_h"] * (d["c_kv"] + d["d_rope"] + d["c_kv"]) * T
    return dict(r=r, B=T * r + r, F=F, M=T * r, tm=(T * r + r) / BW, tc=F / P16)


def gqa_terms(T=T0):
    d = st.D("qsa-qwen38", 1, T)
    r = d["kv_row"]
    F = 4 * d["n_q"] * d["d_h"] * T
    return dict(r=r, B=T * r, F=F, tm=T * r / BW, tc=F / P16)


def dsa_terms(T=T0):
    d = st.D("dsa-v32", 1, T)
    r, ri, k = d["kv_row"], d["idx_row"], d["k"]
    keff = min(T, k)
    F1 = 2 * d["n_I"] * d["d_I"] * T + 2 * d["n_I"] * T
    B1 = T * ri + 4 * T
    B2 = 4 * T + 4 * k
    F3 = 2 * d["n_h"] * (d["c_kv"] + d["d_rope"] + d["c_kv"]) * keff
    B3 = keff * r + 4 * k
    o = st.ops_layer("dsa-v32", 1, T)
    Bsum = sum(o.get(x, 0) for x in ("idx_r", "idx_w", "select_r", "select_w", "kv_gather", "kv_w"))
    return dict(r=r, ri=ri, k=k, B1=B1, F1=F1, t1=max(B1 / BW, F1 / P8), B2=B2, t2=B2 / BW,
                B3=B3, F3=F3, t3=max(B3 / BW, F3 / P16), M=T * (r + ri), B=Bsum)


def dsa_prefill(T=T0):
    """prefill 1번 (요청 1개 · 층 1개 · causal) 계산 항 — 새 토큰 T개가 각자 앞 토큰을 봄.
    색인 점수: 쌍 T²/2개 × 2·H_I·d_I (FP8) · 골라 읽기: 토큰마다 min(t, k)줄 × 2·H·(d_qk + d_v) (BF16, MQA 모드)
    Full MLA prefill: KV를 펼쳐 head별 계산 (d_qk = d_nope + d_rope = 192 · d_v = 128), 쌍 T²/2개."""
    d, m = st.D("dsa-v32", 1, T), st.D("mla-v31", 1, T)
    k = d["k"]
    pairs = T * T / 2
    sel = k * T - k * k / 2 if T > k else pairs                  # Σ min(t, k)
    Fi = 2 * d["n_I"] * d["d_I"] * pairs
    Fa = 2 * d["n_h"] * (d["c_kv"] + d["d_rope"] + d["c_kv"]) * sel
    Ff = 2 * m["n_h"] * (m["d_nope"] + m["d_rope"] + m["d_v"]) * pairs
    return dict(T=T, Fi=Fi, Fa=Fa, Ff=Ff, ti=Fi / P8, ta=Fa / P16, tf=Ff / P16,
                Ba=sel * d["kv_row"], tba=sel * d["kv_row"] / BW)


def dsa_cross():
    """prefill에서 색인 점수 시간 = 골라 읽기 시간이 되는 문맥 길이 (토큰)."""
    d = st.D("dsa-v32", 1, T0)
    per_tok = 2 * d["n_h"] * (d["c_kv"] + d["d_rope"] + d["c_kv"]) * d["k"] / P16   # 골라 읽기, 토큰당
    return per_tok / (d["n_I"] * d["d_I"] / P8)                                     # 색인: T/2 쌍 × 2·H_I·d_I


def kda_terms(T=T0):
    d = st.D("kda-k3", 1, T)
    S = d["state_b"] * d["n_h"] * d["d_k"] * d["d_v"]
    o = st.ops_layer("kda-k3", 1, T)
    B = o["state_r"] + o["state_w"] + o["conv_r"] + o["conv_w"]
    F = 7 * d["n_h"] * d["d_k"] * d["d_v"]
    return dict(S=S, B=B, F=F, H=d["n_h"], dk=d["d_k"], dv=d["d_v"])


def dsa_layer(B=1, T=T0):
    """DSA 층 1개의 op별 바이트 (요청별 데이터 + 중간값) · Full KV 읽기 기준값 · top-k 예측 시간."""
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


def us(t):
    return f"{t * 1e6:.1f} µs" if t * 1e6 >= 1 else f"{t * 1e6:.2f} µs"


def fbox(f, x, y, w, h, lines, fill="#f3f6fc"):
    """수식 카드: [(텍스트, 크기, 굵기, 색)]."""
    f.rect(x, y, w, h, fill, "none", 12)
    yy = y + 34
    for t, s, wt, c in lines:
        f.text(x + 22, yy, t, s, weight=wt, color=c)
        yy += s * 1.75


# ------------------------------------------------------------------ r1 roofline
def r1():
    fu, gq = full_terms(), gqa_terms()
    f = mr.Fig("r1-roofline", W, 640)
    mr.title(f, "Roofline — op 하나의 시간 = 메모리 시간과 계산 시간 중 긴 쪽",
             f"H200 · 메모리 대역폭 BW = 4.8 TB/s · 계산 피크 P = BF16 {P16 / 1e12:,.0f} TFLOPS (FP8 {P8 / 1e12:,.0f})")
    f.rect(40, 110, W - 80, 104, "#f3f6fc", "none", 12)
    f.text(W / 2, 166, "t  =  max(  B ÷ BW ,   F ÷ P  )  +  t_고정", 30, "middle", 800)
    f.text(W / 2, 198, "B = HBM ↔ SM 사이에서 옮기는 바이트 (읽기 + 쓰기) · F = 계산량(FLOPs) · t_고정 = 커널 시작 등", 15, "middle", 500, MU)
    mr.legend(f, [("메모리 시간 B ÷ BW", MEM_C), ("계산 시간 F ÷ P", CMP_C)], 40, 262)
    X0, PW, mx = 470, 860, 60e-6
    rows = [("Full MLA attention", "head 128개가 KV 1줄을 같이 씀", fu, "1바이트당 계산 425회 > 경계 206회", "→ 계산이 시간을 정함"),
            ("GQA attention", "QSA 층 KV를 전부 읽는다고 가정", gq, "1바이트당 계산 12회 < 경계 206회", "→ 메모리가 시간을 정함")]
    for i, (name, sub, t, n1, n2) in enumerate(rows):
        y = 300 + i * 130
        f.text(40, y + 26, name, 17, weight=800)
        f.text(40, y + 50, sub, 13.5, color=MU)
        for j, (v, c) in enumerate(((t["tm"], MEM_C), (t["tc"], CMP_C))):
            w = PW * v / mx
            yy = y + 6 + j * 40
            f.rect(X0, yy, w, 30, c, "none", 4)
            big = v == max(t["tm"], t["tc"])
            f.text(X0 + w + 10, yy + 21, us(v) + ("  ← 긴 쪽 = 시간" if big else ""), 15, weight=800 if big else 500)
        f.text(1500, y + 30, n1, 14, weight=700)
        f.text(1500, y + 54, n2, 14, weight=700, color=DONE_C)
    mr.takeaway(f, 590, "어느 항이 큰지는 '1바이트당 계산 횟수 F ÷ B'와 경계 P ÷ BW(BF16 206회)로 정해짐",
                "문맥 128K · 요청 1개 · 층 1개 · 예측값")
    mr.save(f)


def show():
    fu, gq, ds, kd = full_terms(), gqa_terms(), dsa_terms(), kda_terms()
    print("Full", {k: (round(v * 1e6, 2) if k in ("tm", "tc") else v) for k, v in fu.items()})
    print("GQA", {k: (round(v * 1e6, 2) if k in ("tm", "tc") else v) for k, v in gq.items()})
    print("DSA", {k: (round(v * 1e6, 3) if k.startswith("t") else v) for k, v in ds.items()},
          "M/Full", round(ds["M"] / fu["M"], 3), "B/Full", round(ds["B"] / fu["M"], 3),
          "B식/Full", round((T0 * ds["ri"] + ds["k"] * ds["r"]) / fu["M"], 3))
    t = ds["t1"] + ds["t2"] + ds["t3"]
    print("DSA decode 시간 (op 합)", round(t * 1e6, 2), "us · Full의", round(t / fu["tc"], 3), "· Full ÷ DSA", round(fu["tc"] / t, 1))
    pf = dsa_prefill()
    print("DSA prefill 128K (ms): 색인", round(pf["ti"] * 1e3, 1), "골라 읽기", round(pf["ta"] * 1e3, 1),
          "Full", round(pf["tf"] * 1e3, 1), "→ Full의", round((pf["ti"] + pf["ta"]) / pf["tf"], 3),
          "· 골라 읽기 메모리", round(pf["tba"] * 1e3, 1), "· 색인 = 골라 읽기 문맥", round(dsa_cross()))
    print("KDA", kd)


ALL = (r1,)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "print":
        show()
    else:
        only = sys.argv[1:]
        for g in ALL:
            if not only or g.__name__ in only:
                g()
