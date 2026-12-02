"""roofline 수식 정리(guide-roofline.md) 그림 — 1장 · 4장 (sparse 부분은 make_sparse_frames.py).

  <venv python> tools/make_roofline_figs.py [r1 r8 ...]   → figures/r*.svg · *.png
  <venv python> tools/make_roofline_figs.py print          본문 수치 출력

r1-roofline       roofline 식 + 두 예 (계산 항이 큰 경우 · 메모리 항이 큰 경우)
r8-linear         Linear: state S 읽기 · 쓰기
r9-scaling        문맥 T에 따른 층 1개 이동량 (Full · DSA · KDA)
r10-linear-knobs  linear 종류를 나눠 구현: 공통 op + 손잡이 5개
수치 함수(full_terms · dsa_terms · kda_terms)는 make_sparse_frames.py도 씀
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import make_dataflow_figs as df   # noqa: E402  (그리기 도구 · 수치 경로 재사용)

st, mr, ms, gf = df.st, df.mr, df.ms, df.gf
W, INK, MU = df.W, df.INK, df.MU
READ_C, WRITE_C, KV_L, PINK, TEAL = df.READ_C, df.WRITE_C, df.KV_L, df.PINK, df.TEAL
HBM_BG, SM_BG, DONE_C, MISS_C = df.HBM_BG, df.SM_BG, df.DONE_C, df.MISS_C
arrow, box, chip, band, kb = df.arrow, df.box, df.chip, df.band, df.kb
HW = df.HW
BW, P16, P8, PV = HW["hbm_bw"], HW["peak"]["bf16"], HW["peak"]["fp8"], HW["peak"]["vec"]
MEM_C, CMP_C = "#2f4b8c", "#e07b39"
T0 = 131072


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


def kda_terms(T=T0):
    d = st.D("kda-k3", 1, T)
    S = d["state_b"] * d["n_h"] * d["d_k"] * d["d_v"]
    o = st.ops_layer("kda-k3", 1, T)
    B = o["state_r"] + o["state_w"] + o["conv_r"] + o["conv_w"]
    F = 7 * d["n_h"] * d["d_k"] * d["d_v"]
    return dict(S=S, B=B, F=F, H=d["n_h"], dk=d["d_k"], dv=d["d_v"])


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


# ------------------------------------------------------------------ r10 linear 손잡이
def chunk_flops(dk, dv, C, delta):
    """prefill chunk 계산량 (토큰 · head당). 더하기형: QS + KᵀV + QKᵀ + ×V. delta형: sim_terms 식 (WY · 삼각 역행렬 포함)."""
    if delta:
        return st.chunk_flops_per_token_head(dk, dv, C)
    return 4 * dk * dv + 2 * C * (dk + dv)


def r10():
    ratio = chunk_flops(128, 128, 64, True) / chunk_flops(128, 128, 64, False)
    f = mr.Fig("r10-linear-knobs", W, 720)
    mr.title(f, "Linear attention 종류를 나눠 구현하기 — 공통 op 하나 + 손잡이 5개",
             "RetNet · Mamba2 · GLA · GDN · KDA · Mamba1은 모두 'state를 줄이고(감쇠) 새 값을 더하는(갱신)' 같은 틀 — 종류 = 손잡이 값의 조합")
    box(f, 40, 120, 400, 470, [("state 갱신 op", 20, 800, INK), ("(모든 linear attention 공통)", 14, 500, MU), ("", 10, 400, INK),
                               ("S ← 감쇠 · S", 18, 800, INK), ("    + 갱신(k, v)", 18, 800, INK), ("o = q · S", 18, 800, INK)],
        fill=SM_BG, stroke="#b8c7e0", rx=12)
    knobs = [("① state 모양 · 정밀도", "H × d_k × d_v × 바이트  (Mamba1: d_inner × 16)", "B = 2S · M = S", READ_C),
             ("② 갱신 규칙", "더하기 (RetNet · Mamba2 · GLA)  /  delta rule (GDN · KDA)", f"decode F/원소 ≈ 5 vs 7 · prefill F 약 {ratio:.1f}배", CMP_C),
             ("③ 감쇠 단위", "고정 (RetNet) / head마다 스칼라 (Mamba2 · GDN) / 채널마다 (GLA · KDA)", "감쇠 투영 가중치 바이트 · F 조금", mr.GRAY),
             ("④ 짧은 합성곱", "있음 (K = 4, GDN · KDA · Mamba) / 없음", "+ conv state (K−1)줄 읽기 · 쓰기", PINK),
             ("⑤ prefill 방식", "chunk 크기 C (보통 64) · 더하기형 / delta형 chunk 식", "prefill F (tensor core) — decode와 다른 식", CMP_C)]
    for i, (name, opts, term, c) in enumerate(knobs):
        y = 120 + i * 96
        f.rect(470, y, 760, 84, "#ffffff", "#dfe2ec", 10, 1.4)
        f.text(490, y + 34, name, 17, weight=800)
        f.text(490, y + 62, opts, 14, weight=500, color=MU)
        arrow(f, 1236, y + 42, 1300, y + 42, mr.AXIS, 2.2)
        f.rect(1306, y + 8, 414, 68, "#f3f6fc", "none", 10)
        f.rect(1306, y + 8, 6, 68, c, "none", 3)
        f.text(1326, y + 49, term, 15, weight=800, color=DONE_C)
    f.text(470, 112, "손잡이 (종류마다 다른 값)", 14, weight=800, color=MU)
    f.text(1306, 112, "roofline 식에서 바뀌는 곳", 14, weight=800, color=MU)
    f.text(40, 630, "decode는 어떤 종류든 1바이트당 계산 1회 미만 → 시간 ≈ 2S ÷ BW. 종류 차이는 주로 S 크기 · 추가 가중치 · prefill 계산에서 드러남", 16, weight=700)
    mr.takeaway(f, 690, "시뮬레이터에 종류마다 따로 짤 필요 없음 — state 갱신 op 하나에 손잡이 5개 값만 넣으면 됨")
    mr.save(f)


# ------------------------------------------------------------------ r8 linear
def r8():
    kd = kda_terms()
    f = mr.Fig("r8-linear", W, 560)
    mr.title(f, "Linear attention을 roofline에 넣기 — state S를 읽고 S를 씀, 문맥 T가 식에 없음",
             f"KDA 층 · 요청 1개 · decode 1스텝 · S = head {kd['H']} × {kd['dk']} × {kd['dv']} × 4 B = {kb(kd['S'])}")
    f.rect(40, 116, 440, 340, HBM_BG, "#c9ccd6", 12, 1.4)
    f.text(60, 148, "HBM", 18, weight=800)
    box(f, 80, 200, 360, 150, [("state S", 22, 800, "#ffffff"), ("요청마다 고정 크기", 15, 600, "#e6f7ef"),
                                ("문맥이 길어도 그대로", 14, 500, "#e6f7ef")], fill=mr.GREEN, stroke="none", rx=10)
    arrow(f, 486, 240, 896, 240, READ_C, 12)
    f.text(690, 214, "B_read = S", 22, "middle", 800, READ_C)
    arrow(f, 896, 380, 486, 380, WRITE_C, 12)
    f.text(690, 354, "B_write = S", 22, "middle", 800, WRITE_C)
    f.text(690, 420, "(KV처럼 1줄이 아니라 전부 다시 씀)", 14, "middle", 600, MU)
    f.rect(900, 116, 400, 340, SM_BG, "#b8c7e0", 12, 1.4)
    f.text(920, 148, "SM", 18, weight=800)
    box(f, 930, 180, 340, 100, [("S ← S · 감쇠 + k ⊗ v", 17, 800, INK), ("o = q · S", 17, 800, INK)], fill="#ffffff")
    f.text(1100, 330, "F ≈ 7 · H · d_k · d_v", 19, "middle", 800, CMP_C)
    f.text(1100, 362, "1바이트당 계산 1회 미만", 15, "middle", 700, MU)
    f.text(1100, 392, "(일반 연산기 FP32)", 14, "middle", 500, MU)
    fbox(f, 1340, 116, 380, 340, [("roofline", 15, 800, DONE_C), ("t = 2S ÷ BW", 24, 800, READ_C),
                                  ("(F ÷ P는 훨씬 작음)", 14, 600, MU), ("", 8, 400, INK),
                                  ("저장량  M = S", 20, 800, mr.GREEN), ("T와 무관", 15, 700, MU),
                                  ("요청 B개 → 2·B·S", 17, 800, INK)])
    mr.takeaway(f, 520, "읽기 = 쓰기 = S — 저장량 S, 이동량 2S. 지금 시뮬레이터는 이 층을 '짧은 창 attention'으로 대신 세서 S가 빠짐")
    mr.save(f)


# ------------------------------------------------------------------ r9 문맥에 따른 이동량
def r9():
    f = mr.Fig("r9-scaling", W, 670)
    mr.title(f, "문맥이 길어질 때 층 하나가 옮기는 양 — Full은 가파른 직선, Sparse는 완만한 직선, Linear는 평평",
             "층 1개 · 요청 1개 · decode 1스텝 · 읽기 + 쓰기 (가중치 · split 부분합 제외) · 세로축 MB")
    X0, Y0, PW, PH = 130, 520, 1300, 380
    Tmax, Ymax = 131072, 90e6
    xs = [int(Tmax * i / 64) for i in range(1, 65)]

    def ser(fn):
        return [(t, fn(t)) for t in xs]

    full = ser(lambda t: full_terms(t)["B"])
    dsa = ser(lambda t: dsa_terms(t)["B"])
    kda = ser(lambda t: kda_terms(t)["B"])
    for v in range(0, 91, 15):
        y = Y0 - PH * v * 1e6 / Ymax
        f.line(X0, y, X0 + PW, y, mr.GRID, 1)
        f.text(X0 - 12, y + 5, f"{v}", 13, "end", color=MU)
    for t in (0, 32768, 65536, 98304, 131072):
        x = X0 + PW * t / Tmax
        f.text(x, Y0 + 28, f"{t // 1024}K", 13, "middle", color=MU)
    f.text(X0 + PW / 2, Y0 + 56, "문맥 T (토큰)", 14, "middle", 700, MU)
    for pts, c, lab in ((full, mr.BLUE, "Full MLA 층"), (dsa, TEAL, "DSA 층"), (kda, mr.GREEN, "KDA 층 (linear)")):
        d = " ".join(f"{X0 + PW * t / Tmax:.1f},{Y0 - PH * v / Ymax:.1f}" for t, v in [(0, pts[0][1] if c == mr.GREEN else 0)] + pts)
        f.raw(f'<polyline points="{d}" fill="none" stroke="{c}" stroke-width="4"/>')
        t, v = pts[-1]
        f.text(X0 + PW + 12, Y0 - PH * v / Ymax + 5, f"{lab}  {v / 1e6:.0f} MB", 15, weight=800, color=c)
    for a, b, lab in ((full, kda, "Full = KDA"), (dsa, kda, "DSA = KDA")):
        for (t1, v1), (t2, v2) in zip(a, b):
            if v1 >= v2:
                x, y = X0 + PW * t1 / Tmax, Y0 - PH * v1 / Ymax
                f.raw(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="#fff" stroke="{INK}" stroke-width="2"/>')
                full_lab = lab.startswith("Full")
                f.text(x + (-16 if full_lab else 14), y - 14, f"{lab} ≈ {t1 / 1000:.0f}K", 14, "end" if full_lab else "start", 800)
                break
    mr.takeaway(f, 646, "Full: B = T·r (기울기 r) · Sparse: B ≈ T·r_I + k·r (기울기 r_I, 약 5분의 1) · Linear: B = 2S (기울기 0)")
    mr.save(f)


def show():
    fu, gq, ds, kd = full_terms(), gqa_terms(), dsa_terms(), kda_terms()
    print("Full", {k: (round(v * 1e6, 2) if k in ("tm", "tc") else v) for k, v in fu.items()})
    print("GQA", {k: (round(v * 1e6, 2) if k in ("tm", "tc") else v) for k, v in gq.items()})
    print("DSA", {k: (round(v * 1e6, 3) if k.startswith("t") else v) for k, v in ds.items()},
          "M/Full", round(ds["M"] / fu["M"], 3), "B/Full", round(ds["B"] / fu["M"], 3))
    print("KDA", kd)


ALL = (r1, r8, r9, r10)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "print":
        show()
    else:
        only = sys.argv[1:]
        for g in ALL:
            if not only or g.__name__ in only:
                g()
