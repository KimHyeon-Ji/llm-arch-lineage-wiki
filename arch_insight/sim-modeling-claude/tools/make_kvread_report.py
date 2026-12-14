"""sparse-kv-read-report-claude.md 3장 — decode 1스텝 latency 중 흩어진 KV 읽기 비중 (roofline).

  python tools/make_kvread_report.py          수치 표 출력 + 그림 kvr-1 ~ kvr-3 저장
  python tools/make_kvread_report.py print    수치 표만

계산 (dataflow-claude/tools/ops.py와 같은 식):
- 모델 전체 decode 1스텝 = 연산 줄(커널 · op)마다 max(HBM 바이트 ÷ 대역폭, FLOP ÷ 연산기 피크)의 합. H200 스펙 1장 기준.
  여러 GPU에 가중치 · 요청을 고르게 나누면 장당 시간은 같은 비율로 줄어 비중은 그대로 (B = 모델 1벌의 전체 동시 요청 수).
- 흩어진 KV 읽기 = map-gpu.yaml에서 pat: gather인 읽기 + ops.yaml의 gather 항목 (선택한 KV 행 · 블록).
  시간 = 그 바이트 ÷ 대역폭 (read_efficiency = 1). attention 줄 시간에서 이 몫을 떼어 따로 표시.
- read_efficiency = e: attention 줄의 메모리 시간에 gather 바이트 ÷ 대역폭 × (1/e − 1)을 더해 다시 max.
- ISL/OSL: 문맥 T = ISL → ISL + OSL 동안 32점 평균. top-k 개수는 min(k, 문맥)으로 자름.
- 필요 H200 수 = (가중치 + 요청 B개의 보관량(마지막 토큰 기준)) ÷ 141 GB, 올림.

torch 없이 돌도록 dflow의 torch import만 빈 모듈로 막음 (yaml 식 계산 ev만 씀).
"""
import math
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
sys.path.insert(0, os.path.join(HERE, "..", "..", "dataflow-claude", "tools"))

_t = types.ModuleType("torch")
_t.ops = types.SimpleNamespace(aten=types.SimpleNamespace())
_pd = types.ModuleType("torch.utils._python_dispatch")
_pd.TorchDispatchMode = object
sys.modules.update({"torch": _t, "torch.utils": types.ModuleType("torch.utils"), "torch.utils._python_dispatch": _pd})

import buildlib as bl  # noqa: E402
import ops             # noqa: E402
import traits as tr    # noqa: E402
from dflow import ev   # noqa: E402

MODELS = [  # (id, 이름, 모델)
    ("mla-v31",     "Full MLA",  "DeepSeek-V3.1"),
    ("dsa-v32",     "DSA",       "DeepSeek-V3.2"),
    ("csa-v4flash", "CSA + HCA", "DeepSeek-V4-Flash"),
    ("kda-k3",      "KDA + DSA", "Kimi K3.1 Pro"),
    ("qsa-qwen38",  "GDN + QSA", "Qwen3.8-Flash-Next"),
]
SPARSE = [m for m in MODELS if m[0] != "mla-v31"]
NAME = {m[0]: m[1] for m in MODELS}
SCEN = [(1024, 1024), (1024, 8192), (8192, 1024), (32768, 4096), (131072, 4096)]
BS = [1, 8, 32, 128, 512, 2048]
REF = (32768, 4096)      # 그림 기준 ISL/OSL
REF_B = 128              # 그림 1 · 3 기준 배치
HBM_CAP = 141e9

_dims = ops.dims


def capped(M, B, T):
    """top-k 개수를 문맥 길이로 자름 (문맥이 k보다 짧으면 전부 읽음)."""
    d = _dims(M, B, T)
    if "k_sel" in d:
        d["k_sel"] = min(d["k_sel"], T)
    if "m" in d and "k" in d:                      # CSA — 압축 엔트리 단위
        d["k"] = min(d["k"], max(1, T // d["m"]))
        d["W"] = min(d["W"], T)
    elif "k" in d and "k_sel" not in d:
        d["k"] = min(d["k"], T)
    return d


ops.dims = capped


def gather_bytes(mid, B, T):
    """연산 줄 id → 흩어진 KV 읽기 바이트 (모델 전체)."""
    M = ops.load(mid)
    d = capped(M, B, T)
    tens, _ = bl.merged(M["algo"], M["map"])
    L = ev(M["ops"]["layers"], d)
    out = {}
    for k in M["map"]["kernels"]:
        g = sum(ev(tens[e.get("via", e["t"])]["bytes"], d) for e in k["hbm_read"] if e.get("pat") == "gather")
        if g:
            out[k["id"]] = g * L
    for o in M["ops"]["ops"]:
        if "gather" in o:
            out[o["id"]] = ev(o["gather"]["rows"], d) * ev(o["gather"]["row"], d) * ev(o["layers"], d)
    return out


PARTS = [  # (키, 이름, 색) — 그림 1 순서
    ("w",     "가중치 읽기 · 계산 (투영 · MoE · LM head)", "#c9ced6"),
    ("attn",  "attention (연속 KV 읽기 · 계산)",          "#257de0"),
    ("state", "state 갱신 (linear 층)",                   "#00b894"),
    ("sel",   "선택 비용 (색인 점수 · top-k)",            "#f2a600"),
    ("misc",  "기타 (KV 쓰기 · 정규화)",                  "#e6e8ec"),
    ("gat",   "흩어진 KV 읽기",                           "#ec4647"),
]
CAT2PART = {"proj": "w", "moe": "w", "head": "w", "attn": "attn", "state": "state",
            "idx": "sel", "topk": "sel", "misc": "misc"}


def step(mid, B, T, eff=1.0):
    """decode 1스텝 이론 시간과 부분별 시간 (초)."""
    bw = ops.load(mid)["hw"]["hbm_bw"]
    gat = gather_bytes(mid, B, T)
    parts = {p[0]: 0.0 for p in PARTS}
    attn_bound = {"cmp": 0.0, "mem": 0.0}
    for r in ops.rows(mid, B, T):
        g = gat.get(r["id"], 0)
        tm = r["t_mem"] + g / bw * (1 / eff - 1)
        t = max(tm, r["t_cmp"])
        if g:
            parts["gat"] += g / bw / eff if tm >= r["t_cmp"] else min(g / bw / eff, t)
            parts[CAT2PART[r["cat"]]] += t - min(g / bw / eff, t)
            attn_bound["cmp" if r["t_cmp"] > tm else "mem"] += t
        else:
            parts[CAT2PART[r["cat"]]] += t
    return {"total": sum(parts.values()), "parts": parts, "gbytes": sum(gat.values()), "bound": attn_bound}


def avg(mid, B, isl, osl, eff=1.0, n=32):
    acc = {"total": 0.0, "gbytes": 0.0, "parts": {p[0]: 0.0 for p in PARTS}}
    for j in range(n):
        s = step(mid, B, isl + int((j + 0.5) * osl / n), eff)
        acc["total"] += s["total"] / n
        acc["gbytes"] += s["gbytes"] / n
        for k, v in s["parts"].items():
            acc["parts"][k] += v / n
    return acc


def share(mid, B, isl, osl):
    a = avg(mid, B, isl, osl)
    return a["parts"]["gat"] / a["total"]


def slowdown(mid, B, isl, osl, eff):
    return avg(mid, B, isl, osl, eff)["total"] / avg(mid, B, isl, osl)["total"] - 1


def n_gpu(mid, B, T):
    M = tr.load(mid)
    return math.ceil(sum(x["store"] for x in tr.items(M, B, T)) / HBM_CAP)


def chunk(mid):
    """흩어진 읽기 한 덩어리 바이트 (요청 1개 · 층 1개 기준)."""
    irr = ops.irregular(mid)
    return [(x["layer"], x["chunk"], x["row"], x["pick"]) for x in irr]


# ------------------------------------------------------------------ 표 출력
def tables():
    isl, osl = REF
    print(f"\n## 덩어리 크기 · attention 병목 ({isl // 1024}K/{osl // 1024}K, B = {REF_B}, 문맥 중간)")
    for mid, nm, _ in SPARSE:
        s = step(mid, REF_B, isl + osl // 2)
        b = s["bound"]
        print(f"{nm:10s} 덩어리 {chunk(mid)}  sparse attention 줄: 계산 병목 {b['cmp'] * 1e3:.2f} ms · 메모리 병목 {b['mem'] * 1e3:.2f} ms")

    print("\n## 흩어진 KV 읽기 비중 (%) — 모델 × ISL/OSL × B")
    print("| 모델 | ISL/OSL | " + " | ".join(f"B {b}" for b in BS) + " |")
    print("|---|---|" + "---:|" * len(BS))
    for mid, nm, _ in SPARSE:
        for isl, osl in SCEN:
            print(f"| {nm} | {isl // 1024}K / {osl // 1024}K | " +
                  " | ".join(f"{100 * share(mid, b, isl, osl):.1f}" for b in BS) + " |")

    print("\n## 효율이 떨어질 때 스텝 latency 증가 (%) — 32K/4K")
    print("| 모델 | B | 효율 0.5 | 효율 0.25 |")
    for mid, nm, _ in SPARSE:
        for b in (8, 128, 2048):
            print(f"| {nm} | {b} | +{100 * slowdown(mid, b, *REF, 0.5):.1f} | +{100 * slowdown(mid, b, *REF, 0.25):.1f} |")

    print("\n## 스텝 latency (ms) · 필요 H200 수 (가중치 + 보관, 마지막 토큰 기준)")
    for isl, osl in SCEN:
        row = []
        for mid, nm, _ in MODELS:
            row.append(nm + ": " + ", ".join(f"B{b} {avg(mid, b, isl, osl)['total'] * 1e3:.0f}ms/{n_gpu(mid, b, isl + osl)}장"
                                              for b in (8, 128, 2048)))
        print(f"{isl // 1024}K/{osl // 1024}K  " + " || ".join(row))

    print("\n## Full MLA(V3.1) → DSA(V3.2): 스텝 latency 비율 · KV 읽기 비중")
    for isl, osl in SCEN:
        for b in (8, 128, 2048):
            f = avg("mla-v31", b, isl, osl)
            s = avg("dsa-v32", b, isl, osl)
            print(f"{isl // 1024}K/{osl // 1024}K B{b}: V3.2/V3.1 = {s['total'] / f['total']:.2f}  "
                  f"Full attention 비중 {100 * f['parts']['attn'] / f['total']:.0f}%  DSA 흩어진 읽기 {100 * s['parts']['gat'] / s['total']:.1f}%")


# ------------------------------------------------------------------ 그림
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Malgun Gothic", "font.size": 10.5, "axes.unicode_minus": False,
                         "axes.edgecolor": "#9aa0aa", "axes.linewidth": 0.8, "xtick.color": "#555b66",
                         "ytick.color": "#555b66", "text.color": "#191919"})
    return plt


INK, MUTED, GRID = "#191919", "#666666", "#e6e8ec"


def fig_breakdown(plt):
    """kvr-1: 모델별 decode 1스텝 구성 (100%) — 32K/4K, 배치 128 · 2048 두 칸."""
    isl, osl = REF
    bs = [REF_B, 2048]
    fig, axs = plt.subplots(2, 1, figsize=(8.6, 5.6), dpi=200)
    for ax, b in zip(axs, bs):
        rows = [(nm, avg(mid, b, isl, osl)) for mid, nm, _ in MODELS]
        for i, (nm, a) in enumerate(rows):
            y = len(rows) - 1 - i
            left = 0.0
            for key, _, col in PARTS:
                v = 100 * a["parts"][key] / a["total"]
                if v <= 0:
                    continue
                ax.barh(y, v, left=left, height=0.62, color=col, edgecolor="white", linewidth=1.5)
                if v >= 6 and key != "gat":
                    ax.text(left + v / 2, y, f"{v:.0f}%", ha="center", va="center", fontsize=9,
                            color="white" if key == "attn" else INK)
                left += v
            if nm != "Full MLA":
                g = 100 * a["parts"]["gat"] / a["total"]
                ax.text(101.5, y, f"{g:.1f}%", va="center", fontsize=10, color=INK, fontweight="bold")
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([nm for nm, _ in rows][::-1], fontsize=10)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0", "25", "50", "75", "100%"], fontsize=9)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"배치 {b}", fontsize=10.5, loc="left", x=-0.14)
        ax.text(101.5, len(rows) - 0.35, "흩어진 KV 읽기", fontsize=9, color=MUTED, va="bottom")
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in PARTS]
    fig.legend(hs, [n for _, n, _ in PARTS], ncol=3, loc="lower center", bbox_to_anchor=(0.47, 0.0),
               frameon=False, fontsize=9, handlelength=1.2, columnspacing=1.2)
    fig.subplots_adjust(left=0.14, right=0.86, top=0.94, bottom=0.15, hspace=0.42)
    fig.savefig(os.path.join(FIG, "kvr-1-breakdown.png"))
    plt.close(fig)
    for b in bs:
        for mid, nm, _ in MODELS:
            a = avg(mid, b, isl, osl)
            print(f"[kvr-1] B{b} {nm}: " + " · ".join(f"{k} {100 * v / a['total']:.1f}%" for k, v in a["parts"].items()))


COL = {"dsa-v32": "#257de0", "csa-v4flash": "#f47230", "kda-k3": "#00b894", "qsa-qwen38": "#6a4ce2"}


def fig_share(plt):
    """kvr-2: 배치별 흩어진 KV 읽기 비중 — ISL/OSL 3개 작은 그림."""
    scen = [(1024, 8192), (32768, 4096), (131072, 4096)]
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.3), dpi=200, sharey=True)
    data = {(mid, s): [100 * share(mid, b, *s) for b in BS] for mid, _, _ in SPARSE for s in scen}
    top = max(max(v) for v in data.values())
    ymax = 2 * math.ceil(top / 2 + 0.5)
    x = list(range(len(BS)))
    for ax, s in zip(axs, scen):
        for mid, nm, _ in SPARSE:
            v = data[(mid, s)]
            ax.plot(x, v, color=COL[mid], lw=2, marker="o", ms=4.5, markeredgecolor="white", markeredgewidth=1)
        ax.set_title(f"ISL {s[0] // 1024}K / OSL {s[1] // 1024}K", fontsize=10.5, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([str(b) for b in BS], fontsize=9)
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_xlabel("배치 (동시 요청 수)", fontsize=9.5, color=MUTED)
    axs[0].set_ylabel("decode 1스텝 중 비중 (%)", fontsize=9.5, color=MUTED)
    hs = [plt.Line2D([0], [0], color=COL[m], lw=2, marker="o", ms=4.5) for m, _, _ in SPARSE]
    fig.legend(hs, [nm for _, nm, _ in SPARSE], ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               frameon=False, fontsize=9.5)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.80, bottom=0.17, wspace=0.08)
    fig.savefig(os.path.join(FIG, "kvr-2-share.png"))
    plt.close(fig)


def fig_impact(plt):
    """kvr-3: 효율이 떨어질 때 스텝 latency 증가 — 32K/4K, B 128 · 2048."""
    bs = [REF_B, 2048]
    effs = [(0.5, "#9db9e8"), (0.25, "#257de0")]
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 2.9), dpi=200, sharey=True)
    vals = {(mid, b, e): 100 * slowdown(mid, b, *REF, e) for mid, _, _ in SPARSE for b in bs for e, _ in effs}
    ymax = 5 * math.ceil(max(vals.values()) / 5 + 0.3)
    w = 0.36
    for ax, b in zip(axs, bs):
        for j, (e, c) in enumerate(effs):
            xs = [i + (j - 0.5) * w for i in range(len(SPARSE))]
            vs = [vals[(mid, b, e)] for mid, _, _ in SPARSE]
            ax.bar(xs, vs, width=w - 0.04, color=c, edgecolor="white", linewidth=1)
            for xx, vv in zip(xs, vs):
                ax.text(xx, vv + ymax * 0.015, f"+{vv:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_xticks(range(len(SPARSE)))
        ax.set_xticklabels([nm for _, nm, _ in SPARSE], fontsize=9.5)
        ax.set_title(f"배치 {b}", fontsize=10.5)
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("스텝 latency 증가 (%)", fontsize=9.5, color=MUTED)
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in effs]
    fig.legend(hs, ["read_efficiency 0.5 (절반 속도)", "read_efficiency 0.25 (4분의 1 속도)"], ncol=2,
               loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=9.5)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.78, bottom=0.12, wspace=0.08)
    fig.savefig(os.path.join(FIG, "kvr-3-impact.png"))
    plt.close(fig)


if __name__ == "__main__":
    tables()
    if "print" not in sys.argv[1:]:
        plt = _mpl()
        fig_breakdown(plt)
        fig_share(plt)
        fig_impact(plt)
        print("\n그림 저장:", os.path.abspath(FIG))
