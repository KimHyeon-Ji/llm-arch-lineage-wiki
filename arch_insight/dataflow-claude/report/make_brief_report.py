"""회의 공유용 요약(synthesis-brief.md) 그림 — 메모리 · 연산 종합 보고서를 세 질문으로 줄임.

  <venv python> report/make_brief_report.py            그림 생성
  <venv python> report/make_brief_report.py print      본문 수치 출력

brief-1-att-moe     1. attention vs MoE — 저장량 · 읽기·쓰기량 · 계산량 · 이론 시간 (요청 32 · 256개, 128K)
brief-2-in-att      2. attention 안 — 데이터(와 그 연산)별 몫 (같은 조건)
3장(HW 요구)은 본문 표 — print로 근거 수치만 (요청을 모을 때 토큰당 이론 시간, 구성 장수 HBM에 담기는 요청 수)

수치는 tools/traits.py(저장량 · 읽기·쓰기량)와 tools/ops.py(계산량 · 이론 시간) — 두 종합 보고서와 같은 계산.
묶음: attention = attention 층의 가중치 · 투영 + KV · 색인 키 · state(와 그 연산) · 커널 사이 중간값
      MoE = MoE expert · router · dense FFN / 기타 = LM head · 임베딩 · hyper-connection · PLE
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
sys.path.insert(0, HERE)

import make_report as mr  # noqa: E402
import make_criteria_figs as cf  # noqa: E402
import make_synthesis_report as ms  # noqa: E402
import traits as tr  # noqa: E402
import ops  # noqa: E402

W = cf.W
MODELS, NAME = ms.MODELS, ms.NAME
T128 = 131072
CONDS = [(32, T128, "32개"), (256, T128, "256개")]
NONATT = {"hc", "ple"}            # attention 층 밖의 투영 (Qwen3.8 hyper-connection · PLE)

# ------------------------------------------------------------------ 묶음
A_REQ, A_W, MOE, ETC = "#2f4b8c", "#8fa6d8", mr.GRAY, mr.LMH
TOP_G = [("Ar", "attention — KV · 색인 키 · state와 그 연산 (요청마다 쌓이는 데이터)", A_REQ),
         ("Aw", "attention — 가중치 · 투영", A_W),
         ("MoE", "MoE · FFN", MOE),
         ("etc", "기타 (LM head · 임베딩 등)", ETC)]
SUB_G = [("kv", "KV · attention 본체", mr.BLUE),
         ("idx", "색인 키 · 색인 점수 · top-k", mr.ORANGE),
         ("state", "state · state 갱신", mr.GREEN),
         ("w", "attention 가중치 · 투영", A_W),
         ("etc", "기타 (최근 창 · 중간값 · KV 쓰기)", "#f3c55b")]
WHITE_TXT = {A_REQ, mr.BLUE, mr.ORANGE, mr.GREEN}
METRICS = [("store", "저장량", "HBM에 저장해 둔 양"),
           ("move", "읽기·쓰기량", "스텝마다 HBM에서 읽고 쓰는 양"),
           ("flops", "계산량", "곱셈 · 덧셈 횟수"),
           ("t", "이론 시간 (latency 하한)", "계산 · 읽기 중 긴 쪽의 합")]


def d_top(r):
    k = ms.kkey(r)
    return {"w_attn": "Aw", "w_moe": "MoE", "w_etc": "etc"}.get(k, "Ar")


def d_sub(r):
    k = ms.kkey(r)
    return {"w_attn": "w", "kv": "kv", "idx": "idx", "state": "state", "ring": "etc", "temp": "etc"}.get(k)


def o_top(r):
    if r["cat"] == "moe":
        return "MoE"
    if r["cat"] == "head" or r["id"] in NONATT:
        return "etc"
    return "Aw" if r["cat"] == "proj" else "Ar"


def o_sub(r):
    if o_top(r) == "Aw":
        return "w"
    return {"attn": "kv", "idx": "idx", "topk": "idx", "state": "state", "misc": "etc"}.get(r["cat"])


_C = {}


def parts(mid, B, T, sub=False):
    """{지표: {묶음: 값}} — sub = attention 안 묶음만."""
    key = (mid, B, T, sub)
    if key not in _C:
        it = tr.items(ms.M_(mid), B, T, "model")
        rs = ops.rows(mid, B, T)
        gd, go = (d_sub, o_sub) if sub else (d_top, o_top)
        out = {}
        for met, rows, g in (("store", it, gd), ("move", it, gd), ("flops", rs, go), ("t", rs, go)):
            d = {}
            for r in rows:
                k = g(r)
                if k:
                    d[k] = d.get(k, 0) + r[met]
            out[met] = d
        _C[key] = out
    return _C[key]


def share(mid, B, T, met, sub=False):
    d = parts(mid, B, T, sub)[met]
    s = sum(d.values())
    return {k: v / s for k, v in d.items()}


def att(mid, B, T, met):
    s = share(mid, B, T, met)
    return s.get("Ar", 0) + s.get("Aw", 0)


def pc(v):
    return f"{v:.0%}" if v >= 0.095 else f"{v:.1%}" if v >= 0.001 else "0%"


# ------------------------------------------------------------------ 공통 — 지표 4칸 × 모델 5줄
X0, BW, STRIDE = 400, 262, 340


def stack(f, x, y, h, w, sh, cats, lab_min=30):
    for k, _, c in cats:
        v = sh.get(k, 0)
        ww = w * v
        if ww > 0.6:
            f.rect(x, y, max(ww - 1.5, 0.8), h, c, "#c9ccd6" if c == ETC else "none", 2, 1)
            t = pc(v)
            if ww >= max(lab_min, mr.text_w(t, 12.5) + 8):
                f.text(x + ww / 2 - 1, y + h / 2 + 4.5, t, 12.5, "middle", 700,
                       "#ffffff" if c in WHITE_TXT else mr.INK)
        x += ww


def heads(f, top):
    for i, (_, h, s) in enumerate(METRICS):
        x = X0 + i * STRIDE
        f.text(x, top - 44, h, 18, weight=800)
        f.text(x, top - 20, s, 13, color=mr.MUTED)


def grid_fig(name, ttl, sub, cats, note, sub_mode, right_label, take):
    BH, GAPB, PAD, FG, TOP = 22, 6, 9, 10, 300
    RH = PAD * 2 + BH * 2 + GAPB
    H = TOP + 5 * RH + 2 * FG
    f = mr.Fig(name, W, H + 125)
    mr.title(f, ttl, sub)
    mr.legend(f, [(c[1], c[2]) for c in cats], 40, 128, 26)
    ms.fam_legend(f, 40, 168)
    f.text(40, 206, note, 14, color=mr.MUTED)
    heads(f, TOP)

    def row(mid, y):
        for j, (B, T, lab) in enumerate(CONDS):
            yy = y + PAD + j * (BH + GAPB)
            f.text(X0 - 12, yy + BH / 2 + 5, lab, 12.5, "end", 700, mr.MUTED)
            for i, (met, _, _) in enumerate(METRICS):
                x = X0 + i * STRIDE
                sh = share(mid, B, T, met, sub_mode)
                stack(f, x, yy, BH, BW, sh, cats)
                if right_label:
                    f.text(x + BW + 8, yy + BH / 2 + 5, pc(att(mid, B, T, met)), 14, weight=800, color=A_REQ)
    ms.fam_rows(f, TOP, RH, FG, W - 40, row)
    mr.takeaway(f, H + 52, *take)
    mr.save(f)


def fig_att_moe():
    grid_fig("brief-1-att-moe", "모델 전체에서 attention과 MoE가 차지하는 몫 — 지표 4개 (decode 1스텝 · 문맥 128K)",
             "지표마다 100%를 묶음으로 나눔 · 저장량 · 읽기·쓰기량은 데이터, 계산량 · 이론 시간은 그 데이터를 쓰는 연산 · 이론 시간 = H200 기준 하한(실행 · 동기화 지연 빠짐)",
             TOP_G, "막대 2줄 = 위 요청 32개 · 아래 요청 256개 (256개 · 128K는 다섯 모델 모두 구성 장수로는 HBM 초과) · 막대 오른쪽 숫자 = attention 몫(파랑 두 칸 합)",
             False, True, TAKE["b1"])


def fig_in_att():
    grid_fig("brief-2-in-att", "attention 안에서 데이터별로 차지하는 몫 — 저장량 · 읽기·쓰기량 · 계산량 · 이론 시간 (문맥 128K)",
             "attention 몫만 100%로 놓고 데이터(와 그 데이터를 쓰는 연산)로 나눔 · KV ↔ attention 본체, 색인 키 ↔ 색인 점수 · top-k, state ↔ state 갱신, 가중치 ↔ 투영",
             SUB_G, "막대 2줄 = 위 요청 32개 · 아래 요청 256개 · 같은 색 = 같은 데이터와 그 연산",
             True, False, TAKE["b2"])


# ------------------------------------------------------------------ 3장 본문 수치 (그림 없음) — 요청을 모을 때 · HBM 한계


def per_tok(mid, B, T=T128):
    """요청 B개일 때 토큰 1개당 이론 시간 묶음 (요청 1개 합 = 1)."""
    b = max(1, round(B))
    t1 = sum(parts(mid, 1, T)["t"].values())
    d = parts(mid, b, T)["t"]
    return {k: v / b / t1 for k, v in d.items()}


def b_max(mid, T=T128):
    """모델별 구성 장수 HBM(장수 × 141 GB)에 담기는 최대 요청 수."""
    M = ms.M_(mid)
    cap = M["model"]["deploy"]["n_gpu"] * 141e9
    lo, hi = 0, 4096
    while lo < hi:
        m = (lo + hi + 1) // 2
        lo, hi = (m, hi) if sum(r["store"] for r in tr.items(M, m, T, "model")) <= cap else (lo, m - 1)
    return lo


# ------------------------------------------------------------------ 그림 아래 한 줄 결론 (print로 확인한 값)
TAKE = {
    "b1": ("sparse · hybrid는 attention의 읽기·쓰기 · 시간 몫이 작고 대부분을 MoE가 차지함 — 계산량에서만 attention 몫이 크게 남음",
           "요청이 많아지면 attention 저장량 몫이 빠르게 커짐 (KV를 골라 읽어도 그대로 저장) · Full MLA만 attention이 시간의 큰 몫을 차지"),
    "b2": ("attention 안에서 저장량은 KV, 시간은 sparse는 색인 키 · hybrid는 state와 투영이 차지함",
           "요청이 많아질수록 색인 키 · state 몫이 커져 attention 시간의 절반을 넘음"),
}


# ------------------------------------------------------------------ 본문 수치
def show():
    for B, T, lab in CONDS + [(1, T128, "1개"), (256, 8192, "256개 · 8K")]:
        print(f"===== 요청 {lab} ({T // 1024}K)")
        for mid in MODELS:
            print(f"  {NAME[mid]:10s}", " | ".join(
                f"{met}: A {att(mid, B, T, met):.0%} (req {share(mid, B, T, met).get('Ar', 0):.0%}) MoE {share(mid, B, T, met).get('MoE', 0):.0%}"
                for met, _, _ in METRICS))
            print(f"  {'':10s}  in-att", " | ".join(
                f"{met}: " + " ".join(f"{k} {v:.0%}" for k, v in sorted(share(mid, B, T, met, True).items(), key=lambda x: -x[1]))
                for met, _, _ in METRICS))
    print("===== batch (128K)")
    for mid in MODELS:
        bm = b_max(mid)
        print(f"  {NAME[mid]:10s} n_gpu {ms.M_(mid)['model']['deploy']['n_gpu']} b_max {bm} tok@bmax {sum(per_tok(mid, bm).values()):.1%}",
              {B: f"{sum(per_tok(mid, B).values()):.0%}" for B in (32, 256)}, f"Ar {per_tok(mid, 1).get('Ar', 0):.1%}",
              f"time share @bmax A {att(mid, bm, T128, 't'):.0%} MoE {share(mid, bm, T128, 't').get('MoE', 0):.0%}",
              f"store A @bmax {att(mid, bm, T128, 'store'):.0%}")


if __name__ == "__main__":
    if sys.argv[1:] == ["print"]:
        show()
    else:
        fig_att_moe()
        fig_in_att()
