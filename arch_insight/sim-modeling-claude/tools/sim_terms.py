"""guide-roofline.md 그림에 쓰는 수치 — dataflow-claude yaml 장부에서 읽음.

기준값: dataflow-claude의 yaml 장부 (tools/traits.dims · buildlib).
  - D(mid, B, T)       모델 차원 (KV 1줄 바이트 · head 수 · state 크기 등)
  - ops_layer          층 1개 · decode 1스텝 요청별 데이터 이동 (Full MLA · DSA · KDA)
  - layer_types        DSA 층 op 목록 (바이트 · FLOP · 연산기) — make_roofline_figs.dsa_layer가 씀
  - chunk_flops_per_token_head   linear prefill chunk 계산량

직접 실행하지 않음 — make_roofline_figs.py · make_sparse_frames.py · make_linear_frames.py가 import.
(dataflow-claude/tools/dflow.py가 torch를 import → torch 있는 venv로 그림 스크립트 실행)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "dataflow-claude", "tools"))

import buildlib as bl   # noqa: E402
import traits as tr     # noqa: E402


# ---------------------------------------------------------------- 장부 읽기
_M = {}


def M(mid):
    if mid not in _M:
        _M[mid] = tr.load(mid)
    return _M[mid]


def D(mid, B, T):
    return tr.dims(M(mid), B, T)


# ---------------------------------------------------------------- 층 1개 이동 (decode, q = 1)
def ops_layer(mid, B, T):
    """층 1개 · decode 1스텝 요청별 데이터 이동 — 장부와 같은 분류 키 (가중치 · 활성값 제외)."""
    d = D(mid, B, T)
    g = lambda k: d[k]                       # noqa: E731
    o = {}
    if mid == "mla-v31":
        o["kv_stream"] = B * T * g("kv_row")
        o["kv_w"] = B * g("kv_row")
    elif mid == "dsa-v32":
        o["kv_w"] = B * g("kv_row")
        o["idx_w"] = B * g("idx_row")
        o["idx_r"] = B * T * g("idx_row")                         # 색인 점수: 색인 키 전부 연속 읽기
        o["select_w"] = 4 * B * T + 4 * B * g("k")                # 점수 쓰기 + 선택 위치 쓰기
        o["select_r"] = 4 * B * T + 4 * B * g("k")                # top-k가 점수 읽기 + attention이 위치 읽기
        o["kv_gather"] = B * min(T, g("k")) * g("kv_row")         # 고른 줄만 흩어진 읽기
    elif mid == "kda-k3":
        S = g("state_b") * g("n_h") * g("d_k") * g("d_v")
        o["state_r"] = B * S
        o["state_w"] = B * S
        o["conv_r"] = 2 * B * g("C") * (g("d_conv") - 1)
        o["conv_w"] = 2 * B * g("C") * (g("d_conv") - 1)
    return o


def chunk_flops_per_token_head(dk, dv, C):
    """chunk delta rule (fla chunk_gated_delta_rule 구조) 토큰 · head당 FLOP.
    chunk(C토큰) · head 하나: KKᵀ · W = A⁻¹(βK) · QKᵀ → 3 × 2C²d_k, U = A⁻¹(βV) · O_intra → 2 × 2C²d_v,
    V' = U − WSᵀ · O_inter = QS · S += KᵀV' → 3 × 2Cd_kd_v, 삼각 역행렬 ≈ (2/3)C³. ÷ C."""
    return 6 * dk * dv + C * (6 * dk + 4 * dv) + 2 * C * C / 3


# ---------------------------------------------------------------- DSA 층 op 목록
def _op(name, kind, unit, flops=0, rows=0, **by):
    return dict(name=name, kind=kind, unit=unit, flops=flops, rows=rows, bytes=by)


def _gemm(name, B, w_elems, w_bytes, k_in, n_out, unit):
    return _op(name, "gemm", unit, 2 * B * w_elems, B, weight=w_elems * w_bytes, act=2 * B * (k_in + n_out))


def layers_dsa(d, B, T, kv_row, n_h, c_q, c_kv, d_r, d_nope, d_v, n_I, d_I, k, idx_row, wb, split=None):
    """DSA 층 (V3.2: FP8 투영 · BF16 흡수 · FP32 색인 w)."""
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
    ops.append(_gemm("출력 투영", B, n_h * d_v * D_, w8, n_h * d_v, D_, "tensor_" + wb))
    return ops


def layer_types(mid, B, T):
    """[(층 종류 이름, 층 수, op 목록)] — DSA (V3.2)만."""
    d = D(mid, B, T)
    if mid == "dsa-v32":
        S_acc, _ = bl.flashmla_sched(B, d["k"], M(mid)["map"]["hw"]["n_sm"], M(mid)["map"]["sched"])
        return [("DSA 층", d["n_layer"], layers_dsa(d, B, T, d["kv_row"], d["n_h"], d["c_q"], d["c_kv"], d["d_rope"],
                                                  d["d_nope"], d["d_v"], d["n_I"], d["d_I"], d["k"], d["idx_row"], "fp8",
                                                  split=S_acc))]
    return []


def op_time_us(op, hw):
    """이론 하한 = max(바이트 ÷ HBM, FLOP ÷ 연산기 피크). top-k는 비교 연산이라 바이트만 (지연 식 별도)."""
    by = sum(op["bytes"].values())
    tm = by / hw["hbm_bw"]
    peak = {"tensor_fp8": hw["peak"]["fp8"], "tensor_bf16": hw["peak"]["bf16"], "simt_fp32": hw["peak"]["vec"]}.get(op["unit"])
    tc = op["flops"] / peak if peak else 0
    return max(tm, tc) * 1e6, ("계산" if tc > tm else "메모리")
