"""roofline 수식 정리(guide-roofline.md) 그림의 공통 도구 · 수치 (sparse = make_sparse_frames.py, linear = make_linear_frames.py).

  <venv python> tools/make_roofline_figs.py print     본문 수치 출력

1장(roofline 식)은 그림 없이 글로만 씀. 여기에는 색 · 그리기 도구(CropFig · arrow · dash_arrow) ·
수치 함수(full_terms · dsa_terms · kda_terms · dsa_layer)만 둠.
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
W = 1760                                            # 그리는 좌표계 폭 (그림은 CropFig로 필요한 부분만 잘라 씀)
INK, MU = mr.INK, mr.MUTED
READ_C, WRITE_C = "#2f4b8c", "#7d93cf"
KV_L = "#d6e6f8"
PINK, TEAL = "#e87ba4", "#0e7490"
DONE_C, MISS_C = "#1f4fa3", "#b42318"
HBM_BG, SM_BG = "#f3f4f7", "#eef3f8"
DASH = "#8a90a2"
HW = st.M("dsa-v32")["map"]["hw"]
BW, P16, P8, PV = HW["hbm_bw"], HW["peak"]["bf16"], HW["peak"]["fp8"], HW["peak"]["vec"]
MEM_C, CMP_C = "#2f4b8c", "#e07b39"
T0 = 131072


# ------------------------------------------------------------------ 그리기 도구
class CropFig(mr.Fig):
    """같은 좌표로 그리고 (x0, y0)부터 w × h만 잘라 저장 — 그림 안 글을 줄이고 폭을 좁혀 글씨가 크게 보이게."""

    def __init__(self, name, x0, y0, w, h):
        super().__init__(name, w, h)
        self.x0, self.y0 = x0, y0

    def svg(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{self.x0} {self.y0} {self.w} {self.h}" '
                f'width="{self.w}" height="{self.h}"><rect x="{self.x0}" y="{self.y0}" width="{self.w}" '
                f'height="{self.h}" fill="#ffffff"/>' + "".join(self.o) + "</svg>")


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


def kb(v):
    return f"{v:,.0f} B" if v < 1000 else f"{v / 1000:.3g} KB" if v < 1e6 else f"{v / 1e6:.3g} MB"


# ------------------------------------------------------------------ 수치
def full_terms(T=T0):
    d = st.D("mla-v31", 1, T)
    r = d["kv_row"]
    F = 2 * d["n_h"] * (d["c_kv"] + d["d_rope"] + d["c_kv"]) * T
    return dict(r=r, B=T * r + r, F=F, M=T * r, tm=(T * r + r) / BW, tc=F / P16)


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


def show():
    fu, ds, kd = full_terms(), dsa_terms(), kda_terms()
    print("Full", {k: (round(v * 1e6, 2) if k in ("tm", "tc") else v) for k, v in fu.items()})
    print("DSA", {k: (round(v * 1e6, 3) if k.startswith("t") else v) for k, v in ds.items()},
          "M/Full", round(ds["M"] / fu["M"], 3), "B/Full", round(ds["B"] / fu["M"], 3))
    print("KDA", kd)
    for g in (32, 64, 4096):
        print(f"c 656 B, g {g} B: c/(c+g) = {656 / (656 + g):.2f}")


if __name__ == "__main__":
    show()
