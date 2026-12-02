"""시뮬레이터 모델링 수치 — ../numbers.md 생성.

기준값: dataflow-claude의 yaml 장부 (tools/traits.items · buildlib.kernel_numbers).
  - 층 1개 커널별 HBM 읽기 · 쓰기 = map-gpu.yaml, 모델 전체 = model.yaml
이 스크립트가 따로 세우는 것:
  1) 제안 op 식 (02 · 03 · 04 문서의 표) — 같은 조건에서 장부와 같은지 대조
  2) 현재 시뮬레이터 근사 (LLMServingSim rebuttal-minimax-eagle3 브랜치 기준) — 장부와의 차이
  3) 장부에 없는 조건: 배치 길이 섞임(대표값 vs 요청별 합) · prefill · verify · top-k 작업량

실행 (dataflow-claude/tools/dflow.py가 torch를 import → torch 있는 venv):
  <op-extraction-project>/llm-arch-tracer/.venv/Scripts/python.exe tools/sim_terms.py
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "dataflow-claude", "tools"))

import buildlib as bl   # noqa: E402
import traits as tr     # noqa: E402

OUT = os.path.join(HERE, "..", "numbers.md")

NAME = {   # attention 이름 (위키 종합 보고서와 같은 이름)
    "mla-v31": "Full MLA (DeepSeek-V3.1)",
    "dsa-v32": "DSA (DeepSeek-V3.2)",
    "csa-v4flash": "CSA + HCA (DeepSeek-V4-Flash)",
    "kda-k3": "KDA + DSA (Kimi K3.1 Pro)",
    "qsa-qwen38": "GDN + QSA (Qwen3.8-Flash-Next)",
    "gdn-qwen36": "GDN + GQA (Qwen3.6-27B)",
}
MODELS = list(NAME)
COND = [(1, 131072), (64, 32768)]   # (요청 수 B, 문맥 T)


# ---------------------------------------------------------------- 단위 · 표
def fb(x):
    x = float(x)
    for u, s in ((1e12, "TB"), (1e9, "GB"), (1e6, "MB"), (1e3, "KB")):
        if abs(x) >= u:
            return f"{x / u:,.2f} {s}"
    return f"{x:,.0f} B"


def ff(x):
    x = float(x)
    for u, s in ((1e15, "PFLOP"), (1e12, "TFLOP"), (1e9, "GFLOP"), (1e6, "MFLOP"), (1e3, "KFLOP")):
        if abs(x) >= u:
            return f"{x / u:,.2f} {s}"
    return f"{x:,.0f} FLOP"


def fn(x):
    return f"{x:,.0f}"


def fk(t):
    return f"{t // 1024}K" if t >= 1024 else str(t)


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# ---------------------------------------------------------------- 장부 읽기
_M = {}


def M(mid):
    if mid not in _M:
        _M[mid] = tr.load(mid)
    return _M[mid]


def D(mid, B, T):
    return tr.dims(M(mid), B, T)


def ledger_layer(mid, B, T):
    """층 1개 · decode 1스텝 HBM 이동을 시뮬레이터 비용 분류로 나눈다 (map-gpu.yaml의 kind · pat 기준)."""
    m, d = M(mid), D(mid, B, T)
    out = {}

    def add(k, v):
        out[k] = out.get(k, 0) + v

    for k in m["map"]["kernels"]:
        for side, key in (("r", "hbm_read"), ("w", "hbm_write")):
            for e in k.get(key, []):
                t = e.get("via", e["t"])
                kind, pat = m["tens"][e["t"]]["kind"], e.get("pat", "")
                v = bl.ev(m["tens"][t]["bytes"], d)
                if kind == "weight":
                    add("weight", v)
                elif e["t"].startswith("o_acc"):
                    add("split_" + side, v)
                elif kind == "kv" and side == "r" and pat in ("stream", "gather"):
                    add("kv_" + pat, v)
                elif kind == "kv" and side == "w" and pat == "row":
                    add("kv_w", v)
                elif kind == "idxk":
                    add("idx_" + side, v)
                elif kind == "state":
                    add("state_" + side, v)
                elif kind == "conv" and pat != "small":
                    add("conv_" + side, v)
                elif kind == "cst":
                    add("cst_" + side, v)
                elif kind in ("inter", "sel") and e["t"] in ("s", "idx"):
                    add("select_" + side, v)   # 색인 점수 · 선택 위치 (top-k 앞뒤)
                else:
                    add("act", v)
    return out


# ---------------------------------------------------------------- 제안 op 식 (decode, q = 1)
def ops_layer(mid, B, T):
    """02 · 03 · 04 문서의 op 표를 식으로 — 장부와 같은 분류 키로 돌려준다 (가중치 · 활성값 제외)."""
    d = D(mid, B, T)
    g = lambda k: d[k]                       # noqa: E731
    o = {}
    if mid in ("mla-v31",):
        o["kv_stream"] = B * T * g("kv_row")
        o["kv_w"] = B * g("kv_row")
    elif mid == "dsa-v32":
        o["kv_w"] = B * g("kv_row")
        o["idx_w"] = B * g("idx_row")
        o["idx_r"] = B * T * g("idx_row")                         # 색인 점수: 색인 키 전부 연속 읽기
        o["select_w"] = 4 * B * T + 4 * B * g("k")                # 점수 쓰기 + 선택 위치 쓰기
        o["select_r"] = 4 * B * T + 4 * B * g("k")                # top-k가 점수 읽기 + attention이 위치 읽기
        o["kv_gather"] = B * min(T, g("k")) * g("kv_row")         # 고른 줄만 흩어진 읽기
    elif mid == "csa-v4flash":
        m_, W, k = g("m"), g("W"), g("k")
        o["kv_w"] = B * g("kv_row") * (1 + 1 / m_)                # 창 1줄 + 압축 엔트리 1/m줄
        o["idx_w"] = B * g("idx_row") / m_
        o["idx_r"] = B * (T / m_) * g("idx_row")
        o["select_w"] = 4 * B * T / m_ + 4 * B * k
        o["select_r"] = 4 * B * T / m_ + 4 * B * k
        o["kv_gather"] = B * min(T / m_, k) * g("kv_row")
        o["kv_stream"] = B * min(T, W) * g("kv_row")              # 최근 창 연속 읽기
        o["cst_w"] = 4 * B * 2 * 2 * (g("d_h") + g("d_I"))        # 압축기 state 1줄 쓰기 (kv · score, KV · 색인)
        o["cst_r"] = 4 * B * 2 * 2 * (g("d_h") + g("d_I"))        # m토큰마다 2m줄 읽기 ÷ m스텝
    elif mid == "qsa-qwen38":
        b_, k = g("b"), g("k")
        o["kv_w"] = B * g("kv_row")
        o["idx_w"] = B * g("idx_row") / b_
        o["idx_r"] = B * (T / b_) * g("idx_row")
        o["select_w"] = 4 * B * T / b_ + 4 * B * k / b_
        o["select_r"] = 4 * B * T / b_ + 4 * B * k / b_
        o["kv_gather"] = B * min(T, k) * g("kv_row")
    elif mid in ("gdn-qwen36", "kda-k3"):
        heads = g("n_v") if mid == "gdn-qwen36" else g("n_h")
        S = g("state_b") * heads * g("d_k") * g("d_v")
        o["state_r"] = B * S
        o["state_w"] = B * S
        o["conv_r"] = 2 * B * g("C") * (g("d_conv") - 1)
        o["conv_w"] = 2 * B * g("C") * (g("d_conv") - 1)
    return o


# ---------------------------------------------------------------- 현재 시뮬레이터 근사
# 요청별 데이터(KV · 색인 키 · state)만. 가중치는 템플릿 투영 모양이 달라 따로 적는다.
#   - MLA 템플릿: kvcache [Batch, KVSeq, Dckv+Drope] × KV_BYTES (FP8 scale 바이트 없음)
#   - hybrid: full_attention_interval → linear 층을 KVSeq → KVSeqLocal = min(kv_bucket, linear_conv_kernel_dim)
#   - memory_model: n_kv_layers = n_layer // interval, request_state_bytes() = 0
CUR = {
    # mid: (설명, 층 그룹 목록 [(층 수, 스텝당 읽는 토큰 수 식, 토큰당 바이트)], 토큰당 저장 바이트)
}


def current(mid, B, T):
    d = D(mid, B, T)
    if mid in ("mla-v31", "dsa-v32"):
        row = d["c_kv"] + d["d_rope"]                 # FP8 KV 1 B/원소, scale 없음
        L = d["n_layer"]
        return dict(read=L * B * T * row, write=L * B * row, store=L * B * T * row, state=0,
                    note="R1 MLA 템플릿 — 전 층이 KV 전부 읽음, 색인 키 없음")
    if mid == "gdn-qwen36":
        row = 2 * d["n_kv_f"] * d["d_hf"] * 2         # full 층 GQA KV, BF16
        Lf, Ll = d["L_full"], d["n_lin"]
        win = min(T, 4)                               # linear_conv_kernel_dim
        return dict(read=Lf * B * T * row + Ll * B * win * row, write=(Lf + Ll) * B * row,
                    store=Lf * B * T * row, state=0,
                    note="linear 48층 = full 층 모양 attention이 4토큰 창만 읽음")
    if mid == "qsa-qwen38":
        row = d["kv_row"]                             # QSA 층 KV (KV head 2 × 256 × K · V, BF16)
        Lq, Lg = d["n_qsa"], d["L_gdn"]
        return dict(read=Lq * B * T * row + Lg * B * min(T, 4) * row, write=(Lq + Lg) * B * row,
                    store=Lq * B * T * row, state=0,
                    note="QSA 12층 = full attention(전부 읽음), GDN 36층 = 4토큰 창")
    if mid == "kda-k3":
        row = 2 * (512 + 64)                          # MLA latent BF16 (Kimi-K3 config)
        n = 93
        full = sum(1 for i in range(n) if (i + 1) % 4 == 0)          # _attn_local_plan 규칙 → 23
        lin = n - full
        return dict(read=full * B * T * row + lin * B * min(T, 128) * row, write=n * B * row,
                    store=full * B * T * row, state=0, full=full, lin=lin,
                    note=f"interval 4 규칙 → full {full}층 · linear {lin}층, linear = MLA 128토큰 창")
    return None


# ---------------------------------------------------------------- 모델 전체 장부 (데이터 그룹별)
def model_groups(mid, B, T):
    rows = tr.items(M(mid), B, T, "model")
    out = {}
    for r in rows:
        g = r["group"]
        a = out.setdefault(g, {"store": 0, "read": 0, "write": 0, "life": r["life"]})
        for f in ("store", "read", "write"):
            a[f] += r[f]
    return out


def per_request(mid, B, T):
    """요청마다 쌓이는 데이터(가중치 · 커널 사이 값 제외)의 저장 · 스텝당 읽기 · 쓰기."""
    g = model_groups(mid, B, T)
    keep = {k: v for k, v in g.items() if v["life"] == "req"}
    return keep, sum(v["store"] for v in keep.values()), sum(v["read"] for v in keep.values()), \
        sum(v["write"] for v in keep.values())


# ---------------------------------------------------------------- 섹션들
def sec_check():
    keys = [("kv_stream", "KV 연속 읽기"), ("kv_gather", "KV 골라 읽기"), ("kv_w", "KV 쓰기"),
            ("idx_r", "색인 키 읽기"), ("idx_w", "색인 키 쓰기"), ("select_r", "점수 · 위치 읽기"),
            ("select_w", "점수 · 위치 쓰기"), ("state_r", "state 읽기"), ("state_w", "state 쓰기"),
            ("conv_r", "conv state 읽기"), ("conv_w", "conv state 쓰기"),
            ("cst_r", "압축기 state 읽기"), ("cst_w", "압축기 state 쓰기")]
    out = ["## A. 제안 op 식 ↔ dataflow 장부 대조 (층 1개 · decode 1스텝)", "",
           "- 장부 = `dataflow-claude/models/<id>/map-gpu.yaml` 커널별 HBM 읽기 · 쓰기를 데이터 종류 · 접근 모양(stream · gather · row)으로 나눈 합",
           "- 제안 식 = 이 스크립트 `ops_layer()` — 03 · 04 문서 op 표의 식. 가중치 · 토큰 벡터(활성값)는 대조에서 뺌",
           "- 일치 = 상대 차이 0.1% 이내", ""]
    for mid in ["dsa-v32", "csa-v4flash", "qsa-qwen38", "gdn-qwen36", "kda-k3", "mla-v31"]:
        lay = M(mid)["model"].get("layer_label", "attention 층 1개")
        out.append(f"### {NAME[mid]} — {lay}")
        out.append("")
        rows = []
        bad = 0
        for B, T in COND:
            L, O = ledger_layer(mid, B, T), ops_layer(mid, B, T)
            for k, lab in keys:
                a, b = L.get(k, 0), O.get(k, 0)
                if a == 0 and b == 0:
                    continue
                ok = abs(a - b) <= 1e-3 * max(a, b)
                bad += not ok
                rows.append([f"B {B} · T {fk(T)}", lab, fb(a), fb(b), "일치" if ok else "**차이**"])
            if "split_w" in L:
                rows.append([f"B {B} · T {fk(T)}", "split 부분 출력 쓰기 + 읽기", fb(L["split_w"] + L.get("split_r", 0)),
                             "select_plan 분할 탐색", "엔진 스케줄 규칙"])
        out.append(table(["조건", "항목", "장부", "제안 식", "판정"], rows))
        out.append("")
        if bad:
            print(f"[경고] {mid}: 장부와 다른 항목 {bad}개", file=sys.stderr)
    return out


def sec_storage():
    out = ["## B. 저장량 — 토큰당 · 요청당 고정 (메모리 모델 입력)", "",
           "- 장부 = 모델 전체 `model.yaml` 저장량을 문맥 64K · 128K 두 점에서 계산 → 기울기(토큰당) · 절편(요청당 고정)",
           "- 현재 시뮬레이터 = `memory_model.get_kv(1)` 식 (TP1) · `request_state_bytes() = 0`", ""]
    rows = []
    for mid in MODELS:
        T1, T2 = 65536, 131072
        _, s1, _, _ = per_request(mid, 1, T1)
        _, s2, _, _ = per_request(mid, 1, T2)
        slope = (s2 - s1) / (T2 - T1)
        fixed = s1 - slope * T1
        cur = current(mid, 1, T2)
        if cur is None:
            cs, cf = "미지원 (현재 브랜치)", "—"
        else:
            cs, cf = fb(cur["store"] / T2), "0"
        eq = f"{fixed / slope:,.0f}토큰" if fixed > 1 and slope else "—"
        rows.append([NAME[mid], fb(slope), fb(fixed) if fixed > 1 else "0", eq, cs, cf])
    out.append(table(["모델", "토큰당 (장부)", "요청당 고정 (장부)", "고정분 = KV 몇 토큰", "토큰당 (현재 sim)", "요청당 고정 (현재 sim)"], rows))
    out.append("")
    out.append("요청 1개 저장량 — 짧은 요청에서 고정분 비중")
    out.append("")
    rows = []
    for mid in ["gdn-qwen36", "qsa-qwen38", "kda-k3", "csa-v4flash", "dsa-v32"]:
        for T in (2048, 8192, 32768, 131072):
            _, s, _, _ = per_request(mid, 1, T)
            cur = current(mid, 1, T)
            c = fb(cur["store"]) if cur else "—"
            r = f"{cur['store'] / s:.0%}" if cur else "—"
            rows.append([NAME[mid], fk(T), fb(s), c, r])
    out.append(table(["모델", "문맥", "장부", "현재 sim", "현재 ÷ 장부"], rows))
    out.append("")
    return out


def sec_step():
    out = ["## C. 스텝당 요청별 데이터 읽기 · 쓰기 — 장부 vs 현재 시뮬레이터 (모델 전체 · decode 1스텝)", "",
           "- 요청별 데이터 = KV · 색인 키 · state · conv state · 압축기 state (가중치 · 커널 사이 값 제외)",
           "- 현재 sim = `current()` — R1 MLA 템플릿 · `_attn_local_window` 근사를 같은 조건에 적용", ""]
    rows = []
    for mid in MODELS:
        for B, T in COND + [(256, 8192)]:
            g, s, r, w = per_request(mid, B, T)
            cur = current(mid, B, T)
            if cur:
                cm = cur["read"] + cur["write"]
                rows.append([NAME[mid], f"B {B} · T {fk(T)}", fb(r + w), fb(cm), f"{cm / (r + w):.2f}배"])
            else:
                rows.append([NAME[mid], f"B {B} · T {fk(T)}", fb(r + w), "미지원", "—"])
    out.append(table(["모델", "조건", "장부", "현재 sim", "현재 ÷ 장부"], rows))
    out.append("")
    out.append("데이터 그룹별 장부 (B 64 · T 32K)")
    out.append("")
    rows = []
    for mid in MODELS:
        g, _, _, _ = per_request(mid, 64, 32768)
        for name, v in g.items():
            rows.append([NAME[mid], name, fb(v["store"]), fb(v["read"]), fb(v["write"])])
    out.append(table(["모델", "데이터", "저장", "스텝당 읽기", "스텝당 쓰기"], rows))
    out.append("")
    return out


def sec_meanfield():
    out = ["## D. 배치 길이 대표값 — 요청별 합 vs mean-field (decode, 선택 줄 수)", "",
           "- mean-field = `stage_backend._varlen_mean_shape`: KVSeq = Σ q·kv ÷ Σ q (decode q = 1이면 평균 문맥)",
           "- 고른 줄 수는 min(T, k)라 문맥에 대해 꺾인 함수 → 평균 문맥에 식을 적용하면 짧은 요청을 k로 셈",
           "- 색인 키 읽기(∝ T)는 선형이라 mean-field가 합을 보존 (KV 256 버킷 올림만 남음)", ""]
    k = 2048
    cases = [("1K 1개 + 128K 1개", [1024, 131072]), ("512 8개 + 128K 1개", [512] * 8 + [131072]),
             ("4K 32개", [4096] * 32), ("1K 16개 + 32K 16개", [1024] * 16 + [32768] * 16)]
    rows = []
    for lab, ts in cases:
        exact = sum(min(t, k) for t in ts)
        mean = sum(t + 1 for t in ts) / len(ts)
        mf = len(ts) * min(math.ceil(mean), k)
        rows.append([lab, fn(exact), fn(mf), f"{mf / exact:.2f}배"])
    out.append(table(["배치 (문맥)", "요청별 합 Σ min(T, 2,048)", "mean-field", "mean-field ÷ 합"], rows))
    out.append("")
    return out


def sec_topk():
    out = ["## E. top-k 작업량 (모델 전체 · decode 1스텝)", "",
           "- 행 = 독립 top-k 문제 수 (DSA · CSA · QSA = query 토큰 1개당 1행, head 점수를 합친 뒤 고름)",
           "- n = 행 하나의 후보 수, 원소 = 행 × n × 층. 시간 식은 03 문서 3.4절 (행이 적으면 행 하나의 지연이, 많으면 전체 처리량이 정함)",
           "- 예전 V4 경로: CSA 층마다 15 µs 고정 (`STAGE_V4_TOPK_US`) — B · T와 무관", ""]
    spec = [("dsa-v32", "DSA 61층", 61, lambda d, T: T, "k"),
            ("csa-v4flash", "CSA 21층", 21, lambda d, T: T / d["m"], "k"),
            ("qsa-qwen38", "QSA 12층", 12, lambda d, T: T / d["b"], "k"),
            ("kda-k3", "DSA 24층", 24, lambda d, T: T, None)]
    rows = []
    for mid, lab, L, nfun, kk in spec:
        for B, T in ((1, 131072), (64, 131072), (64, 32768)):
            d = D(mid, B, T)
            n = nfun(d, T)
            sel = d["k"] if kk else 2048
            if mid == "qsa-qwen38":
                sel = d["k"] / d["b"]
            rows.append([NAME[mid], lab, f"B {B} · T {fk(T)}", fn(B), fn(n), fn(sel), fn(B * n * L), fb(4 * B * n * L)])
    out.append(table(["모델", "층", "조건", "층당 행", "n (후보)", "고르는 수", "원소 (전체)", "점수 읽기 (1회 통과)"], rows))
    out.append("")
    return out


def chunk_flops_per_token_head(dk, dv, C):
    """chunk delta rule (fla chunk_gated_delta_rule 구조) 토큰 · head당 FLOP.
    chunk(C토큰) · head 하나: KKᵀ · W = A⁻¹(βK) · QKᵀ → 3 × 2C²d_k, U = A⁻¹(βV) · O_intra → 2 × 2C²d_v,
    V' = U − WSᵀ · O_inter = QS · S += KᵀV' → 3 × 2Cd_kd_v, 삼각 역행렬 ≈ (2/3)C³. ÷ C."""
    return 6 * dk * dv + C * (6 * dk + 4 * dv) + 2 * C * C / 3


def sec_prefill():
    out = ["## F. prefill — 색인 점수 vs sparse attention 계산량 (query 토큰 1개, 문맥 위치 t)", "",
           "- 색인: 위치 t의 query가 색인 키 전부와 내적 → 토큰당 FLOP ∝ t, prefill 전체 ∝ T² (causal)",
           "- sparse attention: 고른 줄 수 고정 → 토큰당 FLOP 일정 (t ≥ 선택 수)",
           "- 같아지는 위치 t* = sparse attention FLOP ÷ (색인 FLOP / t). prefill 전체(평균 위치 T/2)로는 2 t*",
           "- 시간 기준은 정밀도 차이 반영 필요 (색인 FP8 · attention BF16이면 색인이 2배 빠름 → 시간 역전은 약 2 t*)", ""]
    rows = []
    d = D("dsa-v32", 1, 131072)
    idx = 2 * d["n_I"] * d["d_I"] + 2 * d["n_I"]
    att = 2 * d["n_h"] * (d["c_kv"] + d["d_rope"]) * d["k"] + 2 * d["n_h"] * d["c_kv"] * d["k"]
    rows.append([NAME["dsa-v32"], f"{fn(idx)} × t", ff(att), fn(att / idx), fn(2 * att / idx)])
    d = D("csa-v4flash", 1, 131072)
    idx = (2 * d["n_I"] * d["d_I"] + 2 * d["n_I"]) / d["m"]
    att = 2 * 2 * d["n_h"] * d["d_h"] * (d["k"] + d["W"])
    rows.append([NAME["csa-v4flash"] + " CSA 층", f"{fn(idx)} × t", ff(att), fn(att / idx), fn(2 * att / idx)])
    d = D("qsa-qwen38", 1, 131072)
    idx = (2 * d["n_I"] * d["d_I"] + 2 * d["n_I"]) / d["b"]
    att = 2 * 2 * d["n_q"] * d["d_h"] * d["k"]
    rows.append([NAME["qsa-qwen38"] + " QSA 층", f"{fn(idx)} × t", ff(att), fn(att / idx), fn(2 * att / idx)])
    out.append(table(["모델", "색인 FLOP / 토큰", "sparse attention FLOP / 토큰", "t* (위치)", "prefill 전체 T (평균 위치 T/2)"], rows))
    out.append("")
    # GDN chunk prefill
    out.append("### GDN · KDA chunk prefill — 층 1개 · 요청 1개 · prefill 토큰 T")
    out.append("")
    out.append("- chunk 식 (C = 64): 토큰 · head당 FLOP ≈ 6·d_k·d_v + C·(6·d_k + 4·d_v) + (2/3)·C² — 02 문서 2.4 (e)")
    out.append("- chunk 경계 state h를 chunk마다 HBM에 썼다가 출력 커널이 다시 읽음 (fla chunk 구조, h는 입력 dtype BF16 가정)")
    out.append("")
    rows = []
    for mid, heads_key in (("gdn-qwen36", "n_v"), ("kda-k3", "n_h")):
        d = D(mid, 1, 8192)
        H, dk, dv, C = d[heads_key], d["d_k"], d["d_v"], 64
        for T in (2048, 8192, 32768):
            scan = T * H * chunk_flops_per_token_head(dk, dv, C)
            if mid == "gdn-qwen36":
                proj = 2 * T * d["d"] * (d["C"] + d["n_v"] * d["d_v"] + 2 * d["n_v"]) + 2 * T * d["n_v"] * d["d_v"] * d["d"]
            else:
                proj = 2 * T * d["d"] * (d["C"] + d["d_k"] + d["n_h"] + d["n_h"] * d["d_v"]) \
                    + 2 * T * d["d_k"] * d["n_h"] * d["d_k"] + 2 * T * d["n_h"] * d["d_v"] * d["d"]
            h_bytes = 2 * (T / C) * H * dk * dv * 2
            S = d["state_b"] * H * dk * dv
            rows.append([NAME[mid], fk(T), ff(proj), ff(scan), f"{scan / proj:.1%}", fb(h_bytes), fb(S)])
    out.append(table(["모델", "prefill T", "투영 GEMM FLOP", "chunk scan FLOP", "scan ÷ 투영", "chunk state h 쓰기 + 읽기", "최종 state 1개"], rows))
    out.append("")
    return out


def sec_hybrid():
    out = ["## G. hybrid linear 층 — state 왕복 vs 층 가중치 (decode, 층 1개)", "",
           "- state 왕복 = 요청마다 state 전부 읽기 + 다시 쓰기 (FP32). 가중치 = 그 층 attention 가중치 1회 읽기 (요청 수와 무관)",
           "- B* = state 왕복이 층 가중치와 같아지는 요청 수 — 이보다 많으면 linear 층 이동량의 절반 이상이 state", ""]
    rows = []
    for mid, hk in (("gdn-qwen36", "n_v"), ("kda-k3", "n_h")):
        d = D(mid, 1, 131072)
        L = ledger_layer(mid, 1, 131072)
        S2 = L["state_r"] + L["state_w"]
        w = L["weight"]
        rows.append([NAME[mid], fb(w), fb(S2), f"{w / S2:,.0f}", fb(64 * S2), fb(256 * S2)])
    d = D("qsa-qwen38", 1, 131072)
    S2 = 2 * d["g_v"] * d["g_d"] ** 2 * 4
    w = 2 * (d["d"] * (d["g_C"] + d["g_v"] * d["g_d"] + 2 * d["g_v"]) + d["g_v"] * d["g_d"] * d["d"] + 4 * d["g_C"])
    rows.append([NAME["qsa-qwen38"] + " GDN 층", fb(w), fb(S2), f"{w / S2:,.0f}", fb(64 * S2), fb(256 * S2)])
    out.append(table(["모델 (linear 층)", "층 가중치", "state 왕복 / 요청", "B*", "B 64", "B 256"], rows))
    out.append("")
    # 현재 근사 vs 제안 — 층 1개
    out.append("### 현재 근사 vs 제안 — linear 층 1개의 요청별 이동 (decode)")
    out.append("")
    rows = []
    d = D("gdn-qwen36", 1, 131072)
    cur = 4 * 2 * d["n_kv_f"] * d["d_hf"] * 2
    L = ledger_layer("gdn-qwen36", 1, 131072)
    ref = L["state_r"] + L["state_w"] + L["conv_r"] + L["conv_w"]
    rows.append([NAME["gdn-qwen36"], "full 층 모양 GQA, 4토큰 창", fb(cur), fb(ref), f"{ref / cur:,.0f}배"])
    cur = 128 * 2 * (512 + 64)
    L = ledger_layer("kda-k3", 1, 131072)
    ref = L["state_r"] + L["state_w"] + L["conv_r"] + L["conv_w"]
    rows.append([NAME["kda-k3"], "MLA latent, 128토큰 창 (Kimi-K3 config)", fb(cur), fb(ref), f"{ref / cur:,.0f}배"])
    out.append(table(["모델", "현재 근사", "현재 / 요청", "장부 (state + conv 왕복) / 요청", "장부 ÷ 현재"], rows))
    out.append("")
    # 가중치 투영 모양
    out.append("### 현재 근사의 linear 층 투영 가중치 — 템플릿 모양 vs 실제")
    out.append("")
    rows = []
    d = D("gdn-qwen36", 1, 131072)
    cur_p = d["d"] * d["d_hf"] * (d["n_q"] + 2 * d["n_kv_f"]) + d["d_hf"] * d["n_q"] * d["d"]
    ref_p = d["d"] * (d["C"] + d["n_v"] * d["d_v"] + 2 * d["n_v"]) + d["n_v"] * d["d_v"] * d["d"]
    rows.append([NAME["gdn-qwen36"], "llama 템플릿 (Head 24 · KVHead 4 · 256)", fn(cur_p), fn(ref_p), "BF16 2 B", "BF16 2 B",
                 f"{cur_p / ref_p:.0%}"])
    d = D("kda-k3", 1, 131072)
    h, cq, ckv, nh = d["d"], 1536, 512, 96
    cur_p = h * cq + cq * nh * (128 + 64) + h * (ckv + 64) + ckv * nh * 128 * 2 + 128 * nh * h
    ref_p = h * (d["C"] + d["d_k"] + d["n_h"] + d["n_h"] * d["d_v"]) + d["d_k"] * d["n_h"] * d["d_k"] + d["n_h"] * d["d_v"] * h
    rows.append([NAME["kda-k3"], "MLA 템플릿 (q_lora 1536 · kv_lora 512 · head 96)", fn(cur_p), fn(ref_p),
                 "MXFP4 0.5 B (quant_method 하나)", "BF16 2 B (양자화 제외 목록)", f"{cur_p * 0.5 / (ref_p * 2):.0%}"])
    out.append(table(["모델", "현재 템플릿", "현재 파라미터 수", "실제 파라미터 수", "현재 바이트/값", "실제 바이트/값", "현재 ÷ 실제 (바이트)"], rows))
    out.append("")
    return out


def sec_verify():
    out = ["## H. 추측 디코딩 verify — 1 + K query의 선택 합집합 (sparse 층 1개 · 요청 1개)", "",
           "- query마다 따로 고름 → 실제로 읽는 줄 = 합집합. ρ = 이웃 query 선택이 겹치는 비율 (측정 필요한 파라미터)",
           "- 읽는 줄 ≈ k · (1 + K · (1 − ρ)), 범위 k (전부 겹침) ~ (1 + K) · k (안 겹침)", ""]
    rows = []
    for mid, kk in (("dsa-v32", 2048), ("csa-v4flash", 512), ("qsa-qwen38", 2048)):
        d = D(mid, 1, 131072)
        row = d["kv_row"]
        for K in (3,):
            r = [NAME[mid], f"K {K}"]
            for rho in (1.0, 0.9, 0.5, 0.0):
                r.append(fb(kk * (1 + K * (1 - rho)) * row))
            rows.append(r)
    out.append(table(["모델", "draft 수", "ρ = 1", "ρ = 0.9", "ρ = 0.5", "ρ = 0"], rows))
    out.append("")
    return out


def sec_m3():
    """시뮬레이터에 이미 있는 MSA(MiniMax-M3) 저장 식 점검 — config 값은 LLMServingSim
    configs/model/MiniMaxAI/MiniMax-M3-MXFP8.json (60층 · KV head 4 · head 128 · MSA 57층 · 색인 폭 128)."""
    L, kh_rank, d, L_sparse, d_idx = 60, 1, 128, 57, 128   # TP4 · TP8 모두 GPU당 KV head 1개 (복제)
    out = ["## I. 기존 MSA (MiniMax-M3) — 토큰당 KV 저장 식 점검 (GPU 1장)", "",
           "- 현재 `minimax_m3_memory.kv_bytes_per_token` = (2 · 층 · KV head · head 폭 + MSA 층 · 색인 폭) × KV 바이트 — 색인 캐시도 KV dtype을 따름",
           "- 조사 문서(EAGLE-3/MiniMax-M3/01_target_모델.md) · InferenceX 주석 = 색인 캐시는 KV dtype과 무관하게 BF16", ""]
    rows = []
    for lab, kb in (("BF16 KV", 2), ("FP8 KV", 1)):
        cur = (2 * L * kh_rank * d + L_sparse * d_idx) * kb
        ref = 2 * L * kh_rank * d * kb + L_sparse * d_idx * 2
        rows.append([lab, fn(cur), fn(ref), f"{cur / ref:.0%}"])
    out.append(table(["KV 형식", "현재 식 (B/토큰)", "색인 BF16 고정 (B/토큰)", "현재 ÷ 고정"], rows))
    out.append("")
    return out


def sec_sparse_intensity():
    """골라 읽기 attention의 1바이트당 계산 횟수 — query 1개 기준이라 B와 무관."""
    hw = M("dsa-v32")["map"]["hw"]
    bw, bf16, fp8 = hw["hbm_bw"], hw["peak"]["bf16"], hw["peak"]["fp8"]
    out = ["## J. 골라 읽기 attention — 1바이트당 계산 횟수 (query 1개, decode)", "",
           f"- H200 기준 경계: BF16 {bf16 / bw:,.0f} FLOP/B · FP8 {fp8 / bw:,.0f} FLOP/B (피크 ÷ HBM 4.8 TB/s)",
           "- 1줄을 여러 q head가 같이 씀 → MQA(KV head 1개)는 줄당 계산이 많고, GQA는 KV head마다 줄을 읽어 적음",
           "- 경계보다 크면 계산이 병목 → attention 연산 효율(tile 채움 · split)이, 작으면 골라 읽기 효율(η_g)이 시간을 정함", ""]
    rows = []
    d = D("dsa-v32", 1, 131072)
    f = 2 * d["n_h"] * (d["c_kv"] + d["d_rope"]) + 2 * d["n_h"] * d["c_kv"]
    rows.append([NAME["dsa-v32"], "MQA · head 128", fb(d["kv_row"]), fn(f), f"{f / d['kv_row']:,.0f}"])
    f = 2 * 96 * (512 + 64) + 2 * 96 * 512
    rows.append([NAME["kda-k3"] + " DSA 층", "MQA · head 96", fb(1152), fn(f), f"{f / 1152:,.0f}"])
    d = D("csa-v4flash", 1, 131072)
    f = 2 * 2 * d["n_h"] * d["d_h"]
    rows.append([NAME["csa-v4flash"] + " CSA 층", "MQA · head 64", fb(d["kv_row"]), fn(f), f"{f / d['kv_row']:,.0f}"])
    d = D("qsa-qwen38", 1, 131072)
    f = 2 * 2 * d["n_q"] * d["d_h"]
    rows.append([NAME["qsa-qwen38"] + " QSA 층", "GQA · q 24 / KV 2", fb(d["kv_row"]), fn(f), f"{f / d['kv_row']:,.0f}"])
    f = 2 * 2 * 64 * 128
    rows.append(["MSA (MiniMax-M3)", "GQA · q 64 / KV 4", fb(2 * 4 * 128 * 2), fn(f), f"{f / (2 * 4 * 128 * 2):,.0f}"])
    out.append(table(["모델", "attention 모양", "줄 1개 (토큰 · 엔트리)", "줄 1개당 FLOP", "FLOP / B"], rows))
    out.append("")
    return out


# ---------------------------------------------------------------- 층 종류별 op 목록 (decode, 요청 B개가 모두 문맥 T)
# 시뮬레이터 STAGE 그래프 operations()의 시제품. 바이트 키 = 02 문서 2.3절 분류.
# 가중치 정밀도: 각 모델 algo.yaml · model.yaml의 바이트 식과 같게.
REQ_KEYS = ("kv_stream", "kv_gather", "kv_w", "idx_r", "idx_w", "state_r", "state_w",
            "conv_r", "conv_w", "cst_r", "cst_w")


def _op(name, kind, unit, flops=0, rows=0, **by):
    return dict(name=name, kind=kind, unit=unit, flops=flops, rows=rows, bytes=by)


def _gemm(name, B, w_elems, w_bytes, k_in, n_out, unit):
    return _op(name, "gemm", unit, 2 * B * w_elems, B, weight=w_elems * w_bytes, act=2 * B * (k_in + n_out))


def layers_dsa(d, B, T, kv_row, n_h, c_q, c_kv, d_r, d_nope, d_v, n_I, d_I, k, idx_row, wb, gate=False, split=None):
    """DSA 층 (V3.2: FP8 투영 · BF16 흡수 · FP32 색인 w / K3.1: BF16 전부 + 출력 gate)."""
    D_ = d["d"]
    keff = min(T, k)
    w8 = 1 if wb == "fp8" else 2
    ops = [
        _gemm("q_a · kv_a 투영", B, D_ * (c_q + c_kv + d_r), w8, D_, c_q + c_kv + d_r, "tensor_" + wb),
        _gemm("q 업투영", B, c_q * n_h * (d_nope + d_r), w8, c_q, n_h * (d_nope + d_r), "tensor_" + wb),
        _gemm("W_UK 흡수", B, n_h * d_nope * c_kv, 2, n_h * d_nope, n_h * c_kv, "tensor_bf16"),
        _op("색인 투영 (q · k · w)", "gemm", "tensor_" + wb, 2 * B * (c_q * n_I * d_I + D_ * d_I + D_ * n_I), B,
            weight=c_q * n_I * d_I * w8 + D_ * d_I * w8 + D_ * n_I * (4 if wb == "fp8" else 2), act=2 * B * (c_q + D_ + n_I * d_I)),
        _op("KV · 색인 키 쓰기", "cache_write", "-", 0, B, kv_w=B * kv_row, idx_w=B * idx_row),
        _op("색인 점수", "idx_score", "tensor_fp8", 2 * B * n_I * d_I * T + 2 * B * n_I * T, B,
            idx_r=B * T * idx_row, select_w=4 * B * T),
        _op("top-k", "topk", "select", 0, B, select_r=4 * B * T, select_w=4 * B * k),
        _op("골라 읽기 attention", "sparse_attn", "tensor_bf16",
            2 * B * n_h * (c_kv + d_r) * keff + 2 * B * n_h * c_kv * keff, B,
            kv_gather=B * keff * kv_row, select_r=4 * B * k),
    ]
    if split:
        S = split
        ops.append(_op("split 합치기", "combine", "simt_fp32", 3 * S * n_h * c_kv, B,
                       split_w=S * n_h * (c_kv + 1) * 4, split_r=S * n_h * (c_kv + 1) * 4))
    ops.append(_gemm("W_UV 풀기", B, n_h * c_kv * d_v, 2, n_h * c_kv, n_h * d_v, "tensor_bf16"))
    if gate:
        ops.append(_gemm("출력 gate 투영", B, D_ * n_h * d_v, 2, D_, n_h * d_v, "tensor_bf16"))
    ops.append(_gemm("출력 투영", B, n_h * d_v * D_, w8, n_h * d_v, D_, "tensor_" + wb))
    return ops


def layers_linear(B, D_, H, dk, dv, C, d_conv, state_b, kind):
    """GDN · KDA 층 decode."""
    if kind == "gdn":
        w_in = D_ * (C + H * dv + 2 * H)
        ops = [_gemm("입력 투영 (qkv · z · β · a)", B, w_in, 2, D_, C + H * dv + 2 * H, "tensor_bf16")]
    else:
        w_in = D_ * (C + dk + H + H * dv)
        ops = [_gemm("입력 투영 (qkv · f_a · β · g)", B, w_in, 2, D_, C + dk + H + H * dv, "tensor_bf16"),
               _gemm("감쇠 업투영 f_b", B, dk * H * dk, 2, dk, H * dk, "tensor_bf16")]
    S = state_b * H * dk * dv
    ops += [
        _op("짧은 합성곱", "conv_update", "simt_fp32", 2 * B * C * d_conv, B * C,
            conv_r=2 * B * C * (d_conv - 1), conv_w=2 * B * C * (d_conv - 1), act=4 * B * C),
        _op("state 갱신", "state_update", "simt_fp32", 7 * B * H * dk * dv, B * H,
            state_r=B * S, state_w=B * S, act=4 * B * H * (2 * dk + dv)),
        _op("gate 정규화", "gated_norm", "simt_fp32", 8 * B * H * dv, B * H, act=2 * B * H * dv * 3),
        _gemm("출력 투영", B, H * dv * D_, 2, H * dv, D_, "tensor_bf16"),
    ]
    return ops


def layer_types(mid, B, T):
    """모델별 [(층 종류 이름, 층 수, op 목록)]."""
    d = D(mid, B, T)
    if mid == "dsa-v32":
        S_acc, _ = bl.flashmla_sched(B, d["k"], M(mid)["map"]["hw"]["n_sm"], M(mid)["map"]["sched"])
        return [("DSA 층", d["n_layer"], layers_dsa(d, B, T, d["kv_row"], d["n_h"], d["c_q"], d["c_kv"], d["d_rope"],
                                                  d["d_nope"], d["d_v"], d["n_I"], d["d_I"], d["k"], d["idx_row"], "fp8",
                                                  split=S_acc))]
    if mid == "kda-k3":
        dsa = layers_dsa(d, B, T, 2 * (d["c_kv"] + d["d_r"]), d["n_h"], d["c_q"], d["c_kv"], d["d_r"], d["d_k"],
                         d["d_v"], d["n_i"], d["d_i"], d["k_sel"], d["idx_row"], "bf16", gate=True)
        kda = layers_linear(B, d["d"], d["n_h"], d["d_k"], d["d_v"], d["C"], d["d_conv"], d["state_b"], "kda")
        return [("KDA 층", d["n_kda"], kda), ("Gated DSA 층", d["L_dsa"], dsa)]
    if mid == "qsa-qwen38":
        D_, b, k = d["d"], d["b"], d["k"]
        keff = min(T, k)
        qsa = [
            _gemm("q · gate · KV 투영", B, D_ * (2 * d["n_q"] * d["d_h"] + 2 * d["n_kv"] * d["d_h"]), 2, D_,
                  2 * d["n_q"] * d["d_h"] + 2 * d["n_kv"] * d["d_h"], "tensor_bf16"),
            _gemm("색인 q · k 투영", B, D_ * (d["n_I"] * d["d_I"] + d["d_I"]), 2, D_, d["n_I"] * d["d_I"] + d["d_I"], "tensor_bf16"),
            _op("KV · 블록 키 쓰기", "cache_write", "-", 0, B, kv_w=B * d["kv_row"], idx_w=B * d["idx_row"] / b),
            _op("블록 점수", "idx_score", "tensor_bf16", 2 * B * d["n_I"] * d["d_I"] * T / b + 2 * B * d["n_I"] * T / b, B,
                idx_r=B * (T / b) * d["idx_row"], select_w=4 * B * T / b),
            _op("top-k 블록", "topk", "select", 0, B, select_r=4 * B * T / b, select_w=4 * B * k / b),
            _op("블록 attention", "sparse_attn", "tensor_bf16", 2 * 2 * B * d["n_q"] * d["d_h"] * keff, B,
                kv_gather=B * keff * d["kv_row"], select_r=4 * B * k / b),
            _op("출력 gate", "gated_norm", "simt_fp32", 4 * B * d["n_q"] * d["d_h"], B, act=2 * B * d["n_q"] * d["d_h"] * 3),
            _gemm("출력 투영", B, d["n_q"] * d["d_h"] * D_, 2, d["n_q"] * d["d_h"], D_, "tensor_bf16"),
        ]
        gdn = layers_linear(B, D_, d["g_v"], d["g_d"], d["g_d"], d["g_C"], 4, 4, "gdn")
        return [("GDN 층", d["L_gdn"], gdn), ("QSA 층", d["n_qsa"], qsa)]
    if mid == "csa-v4flash":
        D_, cq, nh, dh, co, go = d["d"], d["c_q"], d["n_h"], d["d_h"], d["c_o"], d["g_o"]
        m_, k, W, row = d["m"], d["k"], d["W"], d["kv_row"]
        mh = d["m_h"]

        def common(cmp_w):
            ops = [_op("q_a · 창 KV 투영", "gemm", "tensor_fp8", 2 * B * D_ * (cq + dh), B,
                       weight=D_ * (cq + dh), act=2 * B * (D_ + cq + dh))]
            if cmp_w:
                ops.append(_op("압축기 투영", "gemm", "tensor_bf16", 2 * B * D_ * cmp_w, B,
                               weight=2 * D_ * cmp_w, act=2 * B * D_))
            ops.append(_gemm("q 업투영", B, cq * nh * dh, 1, cq, nh * dh, "tensor_fp8"))
            return ops

        def out_lora():
            return [_gemm("출력 LoRA a (그룹)", B, nh * dh * co, 1, nh * dh, go * co, "tensor_fp8"),
                    _gemm("출력 LoRA b", B, go * co * D_, 1, go * co, D_, "tensor_fp8")]

        csa = common(4 * dh) + [
            _op("색인 투영 (q · 압축기 · w)", "gemm", "tensor_fp8", 2 * B * (cq * d["n_I"] * d["d_I"] + D_ * 4 * d["d_I"] + D_ * d["n_I"]), B,
                weight=cq * d["n_I"] * d["d_I"] + 2 * D_ * 4 * d["d_I"] + 2 * D_ * d["n_I"], act=2 * B * (cq + D_)),
            _op("창 쓰기 · 압축 · 색인 키", "compress", "simt_fp32", 6 * B * (dh + d["d_I"]), B,
                kv_w=B * row * (1 + 1 / m_), idx_w=B * d["idx_row"] / m_,
                cst_w=4 * B * 2 * 2 * (dh + d["d_I"]), cst_r=4 * B * 2 * 2 * (dh + d["d_I"])),
            _op("색인 점수", "idx_score", "tensor_fp8", 2 * B * d["n_I"] * d["d_I"] * T / m_ + 2 * B * d["n_I"] * T / m_, B,
                idx_r=B * (T / m_) * d["idx_row"], select_w=4 * B * T / m_),
            _op("top-k", "topk", "select", 0, B, select_r=4 * B * T / m_, select_w=4 * B * k),
            _op("골라 읽기 + 창 attention", "sparse_attn", "tensor_bf16",
                2 * 2 * B * nh * dh * (min(T / m_, k) + min(T, W)), B,
                kv_gather=B * min(T / m_, k) * row, kv_stream=B * min(T, W) * row, select_r=4 * B * k),
        ] + out_lora()
        hca = common(2 * dh) + [
            _op("창 쓰기 · 압축", "compress", "simt_fp32", 6 * B * dh, B,
                kv_w=B * row * (1 + 1 / mh), cst_w=4 * B * 2 * dh, cst_r=4 * B * 2 * dh),
            _op("압축 엔트리 + 창 attention", "attn_dense", "tensor_bf16", 2 * 2 * B * nh * dh * (T / mh + W), B,
                kv_stream=B * (T / mh + W) * row),
        ] + out_lora()
        swa = common(0) + [
            _op("창 쓰기", "cache_write", "-", 0, B, kv_w=B * row),
            _op("창 attention", "attn_dense", "tensor_bf16", 2 * 2 * B * nh * dh * W, B, kv_stream=B * W * row),
        ] + out_lora()
        return [("CSA 층", d["L_csa"], csa), ("HCA 층", d["L_hca"], hca), ("창 층", d["L_swa"], swa)]
    return []


def op_time_us(op, hw):
    """이론 하한 = max(바이트 ÷ HBM, FLOP ÷ 연산기 피크). top-k는 비교 연산이라 바이트만 (지연 식 별도)."""
    by = sum(op["bytes"].values())
    tm = by / hw["hbm_bw"]
    peak = {"tensor_fp8": hw["peak"]["fp8"], "tensor_bf16": hw["peak"]["bf16"], "simt_fp32": hw["peak"]["vec"]}.get(op["unit"])
    tc = op["flops"] / peak if peak else 0
    return max(tm, tc) * 1e6, ("계산" if tc > tm else "메모리")


def sec_model_ops():
    hw = M("dsa-v32")["map"]["hw"]
    out = ["## K. 모델별 층 종류 op 목록 (decode 1스텝, 요청 B개가 모두 문맥 T)", "",
           "- 시뮬레이터 STAGE 그래프 `operations()`의 시제품 — `layer_types()`. 바이트 분류는 02 문서 2.3절",
           "- 이론 하한 = max(바이트 ÷ 4.8 TB/s, FLOP ÷ 그 연산기 피크) — 효율 · 커널 gap · top-k 지연(02 문서 2.4 (c)) 미포함",
           "- 검사: 층 종류별 요청별 데이터 바이트 × 층 수의 합 = 장부(model.yaml) 요청별 데이터 읽기 + 쓰기", ""]
    for mid in ["dsa-v32", "csa-v4flash", "qsa-qwen38", "kda-k3"]:
        out.append(f"### {NAME[mid]}")
        out.append("")
        for B, T in COND:
            types = layer_types(mid, B, T)
            tot = sum(L * sum(op["bytes"].get(k2, 0) for op in ops for k2 in REQ_KEYS) for _, L, ops in types)
            _, _, r, w = per_request(mid, B, T)
            ok = abs(tot - (r + w)) <= 1e-3 * (r + w)
            if not ok:
                print(f"[경고] {mid} B{B} T{T}: op 합 {tot} vs 장부 {r + w}", file=sys.stderr)
            out.append(f"**B {B} · T {fk(T)}** — 요청별 데이터 op 합 {fb(tot)} / 장부 {fb(r + w)} → {'일치' if ok else '**차이**'}")
            out.append("")
            rows = []
            for name, L, ops in types:
                lay_t = 0
                for op in ops:
                    t, lim = op_time_us(op, hw)
                    lay_t += t
                    by = op["bytes"]
                    main = ", ".join(f"{k2} {fb(v)}" for k2, v in sorted(by.items(), key=lambda x: -x[1]) if v > 0 and k2 != "act")
                    rows.append([f"{name} ×{L}", op["name"], f"`{op['kind']}`", op["unit"], ff(op["flops"]) if op["flops"] else "—",
                                 main or "—", f"{t:,.2f}", lim])
                rows.append([f"{name} ×{L}", "**층 합**", "", "", "", "", f"**{lay_t:,.1f}**", f"모델 {lay_t * L / 1000:,.2f} ms"])
            out.append(table(["층 종류", "op", "kind", "연산기", "FLOP", "주요 바이트", "하한 µs", "병목"], rows))
            out.append("")
    return out


GRID_B, GRID_T = (1, 8, 64, 256), (2048, 8192, 32768, 131072)


def sec_grid():
    """격자 전체에서 두 검사를 다시 돌림 — 층 1개 op 식 (A절) · 모델 전체 op 합 (K절).
    장부 식은 T ≥ k (선택 수)를 전제로 함 (DSA · QSA k 2,048토큰, CSA 512엔트리 = 2,048토큰) → T 2K부터."""
    n_a = bad_a = n_k = bad_k = 0
    for B in GRID_B:
        for T in GRID_T:
            for mid in MODELS:
                L, O = ledger_layer(mid, B, T), ops_layer(mid, B, T)
                for key in set(L) | set(O):
                    if key in ("weight", "act") or key.startswith("split"):
                        continue
                    a, b = L.get(key, 0), O.get(key, 0)
                    n_a += 1
                    bad_a += abs(a - b) > 1e-3 * max(a, b, 1)
            for mid in ["dsa-v32", "csa-v4flash", "qsa-qwen38", "kda-k3"]:
                tot = sum(Ln * sum(op["bytes"].get(k2, 0) for op in ops for k2 in REQ_KEYS)
                          for _, Ln, ops in layer_types(mid, B, T))
                _, _, r, w = per_request(mid, B, T)
                n_k += 1
                bad_k += abs(tot - (r + w)) > 1e-3 * (r + w)
    if bad_a or bad_k:
        print(f"[경고] 격자 검사 실패: A {bad_a}/{n_a}, K {bad_k}/{n_k}", file=sys.stderr)
    return ["## L. 격자 검사", "",
            f"- 조건: B ∈ {{{', '.join(map(str, GRID_B))}}} × T ∈ {{{', '.join(fk(t) for t in GRID_T)}}} (16개)",
            f"- 층 1개 op 식 ↔ 장부 (A절 방식, 모델 6개 · 바이트 항목별): {n_a - bad_a} / {n_a} 일치",
            f"- 모델 전체 op 합 ↔ 장부 요청별 데이터 (K절 방식, 모델 4개): {n_k - bad_k} / {n_k} 일치",
            "- 장부 식은 문맥이 선택 수 이상(T ≥ k)이라고 전제 → 격자는 2K부터", ""]


def main():
    head = ["# 시뮬레이터 모델링 수치 (생성물)", "",
            "`tools/sim_terms.py`가 만든 파일 — 손으로 고치지 않음. 기준 장부는 `dataflow-claude` yaml.",
            "", "- 조건 표기: B = 동시 요청 수, T = 문맥 길이(토큰). decode 1스텝 = 요청마다 새 토큰 1개",
            "- 저장 형식은 dataflow 기본값 (DSA KV FP8 656 B · 색인 키 FP8 132 B · state FP32 등)",
            "- 현재 시뮬레이터 = LLMServingSim `rebuttal-minimax-eagle3` 브랜치 (2026-12-02 확인) 일반 경로 식을 같은 조건에 적용", ""]
    body = sec_check() + sec_storage() + sec_step() + sec_meanfield() + sec_topk() + sec_prefill() + sec_hybrid() + sec_verify() + sec_m3() + sec_sparse_intensity() + sec_model_ops() + sec_grid()
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(head + body) + "\n")
    print("wrote", os.path.normpath(OUT))


if __name__ == "__main__":
    main()
