# KDA + DSA — Kimi K3.1 Pro

> **요청당 state가 가장 큰 모델 (KV 1만 4천 토큰 분량). 지금 시뮬레이터의 Kimi-K3 설정은 KDA 층을 "MLA 128토큰 창 + MXFP4 가중치"로 계산해 state · 투영 가중치 · 저장량이 모두 크게 빠짐.**

- 차원 출처: [dataflow-claude/models/kda-k3](../../dataflow-claude/models/kda-k3/) (config · 체크포인트 shape 식, 참조 구현 검증 없음)
- 수치: [numbers.md](../numbers.md) K · B · C · G절
- K3.1 Pro = K3에서 full attention(Gated MLA) 24층을 Gated DSA로 바꾼 모델. KDA 층 · MoE는 K3와 같음

## 1. 구조

| 층 종류 | 층 수 | attention | 요청별 데이터 |
|---|---:|---|---|
| KDA | 69 | Kimi Delta Attention — head 96 × 128 (q · k · v 같음), 채널별 감쇠(low-rank), 출력 gate full-rank, conv 4탭 (채널 36,864) | state 6.29 MB + conv state 221 KB (층 · 요청당, FP32 state) |
| Gated DSA | 24 | 흡수형 MLA (head 96 · q latent 1,536 · KV latent 512 + 64) + 출력 gate + 색인(head 32 × 128) top-k 2,048 | KV 1,152 B/토큰 (BF16) + 색인 키 132 B/토큰 |

- 배치: 3 KDA + 1 DSA × 23회 + 마지막 DSA 1층 = 93층
- attention 가중치 BF16 (양자화 제외 목록), conv · 감쇠 파라미터 FP32
- MoE: LatentMoE — routed 896 중 16 (MXFP4), latent 폭 3,584 · expert 폭 3,072, shared 2 (BF16), 첫 1층 dense FFN

## 2. 층 종류별 op (decode)

| 층 | op | kind | 바이트 (요청 1개) | 연산기 |
|---|---|---|---|---|
| KDA | 입력 투영 (q · k · v · f_a · β · g) | `gemm` | 가중치 707.9 MB | BF16 |
| KDA | 감쇠 업투영 f_b (128 → 12,288) | `gemm` | 가중치 3.1 MB | BF16 |
| KDA | 짧은 합성곱 | `conv_update` | `conv_r` · `conv_w` 각 221 KB | 벡터 |
| KDA | state 갱신 (채널별 감쇠) | `state_update` | `state_r` · `state_w` 각 6.29 MB | CUDA core FP32 |
| KDA | gate 정규화 · 출력 투영 | `gated_norm` · `gemm` | 가중치 176.2 MB | 벡터 · BF16 |
| DSA | q_a · kv_a · q 업투영 · W_UK | `gemm` | 가중치 99.5 MB | BF16 |
| DSA | 색인 투영 · 키 쓰기 | `gemm` · `cache_write` | 가중치 14.9 MB · `kv_w` 1,152 B · `idx_w` 132 B | BF16 |
| DSA | 색인 점수 | `idx_score` | `idx_r` 132·T · `select_w` 4·T | FP8 |
| DSA | top-k | `topk` | `select_r` 4·T | 선택 (행 B, n = T, k 2,048) |
| DSA | 골라 읽기 attention | `sparse_attn` | `kv_gather` 1,152·min(T, 2,048) | BF16 (1바이트당 181 FLOP — 경계 근처) |
| DSA | W_UV · 출력 gate · 출력 투영 | `gemm` | 가중치 364.9 MB | BF16 |

**이론 하한으로 본 비중** ([numbers](../numbers.md) K절)

- **B 1 · 128K**: KDA 층 187.7 µs 중 입력 투영 147.5 (BF16 가중치 708 MB) · state 2.7, DSA 층 104.2 µs 중 출력 gate · 출력 투영 각 36.7 · 색인 점수 3.7
- **B 64 · 32K**: **KDA 층 365.8 µs 중 state 갱신 169.7 (46%)**, DSA 층 198.1 µs 중 색인 점수 59.4 · attention 31.6
- KDA B* = 71 → 요청 71개부터 state 왕복이 층 가중치보다 큼 ([numbers](../numbers.md) G절)

## 3. 저장량

| 항목 | 장부 | 현재 sim (Kimi-K3 config) |
|---|---:|---:|
| 토큰당 | 30.82 KB (DSA 24층 × (1,152 + 132) B) | 26.50 KB (MLA 23층 × 1,152 B) |
| 요청당 고정 | **449.37 MB** (KDA 69층 × (6.29 MB + 221 KB)) | 0 |
| 고정분 = KV 몇 토큰 | 1만 4,582 | — |
| 2K · 8K · 32K · 128K 요청 저장 비 | — | 11% · 31% · 60% · 77% |

- P/D 전송량도 같은 비율 — 2K 요청 512 MB(현재 54 MB의 약 9배)
- state BF16 경로(엔진 옵션)면 고정분이 절반 → `linear_state_bytes`

## 4. 현재 시뮬레이터(Kimi-K3 config)와의 차이

| 항목 | 현재 | 실제 | 결과 |
|---|---|---|---|
| layer plan | `full_attention_interval` 4 규칙 → linear 70 · full 23 | KDA 69 · DSA 24 | full 1층 누락 (토큰당 KV 4% 과소) |
| KDA 층 attention | MLA가 128토큰 창 읽기 (`linear_conv_kernel_dim` 128) — 147 KB/요청 | state + conv 왕복 13.03 MB/요청 | 88배 작게 셈 |
| KDA 층 투영 가중치 | MLA 모양 1억 4,400만 값 × MXFP4 0.5 B | 4억 4,400만 값 × BF16 2 B | 바이트 8% |
| DSA 층 | full MLA (전부 읽음), 색인 없음 | 2,048줄 + 색인 키 전부 | 긴 문맥 과대 |
| 요청별 데이터 이동 | — | — | 2.54배 (B 1 · 128K) → 0.83배 → **0.23배** (B 256 · 8K) |

- attention 밖 차이 (참고): 현재 MoE 템플릿은 expert 입력을 hidden(7,168)으로 둠 — LatentMoE는 latent(3,584) 입력 + latent down/up 투영(BF16) → expert 가중치 바이트 · 투영 GEMM이 다름

## 5. 시뮬레이터에 넣는 방법

**경로: 일반 CSV 경로** — DSA 층은 [dsa-v32](dsa-v32.md) 템플릿을 공유하고 KDA 층 템플릿만 새로 만듦 ([06](../06-plan.md) 6.1)

1. **layer plan**: config의 층 목록(K3 계열 config의 full attention 층 번호 목록 등)을 읽어 KDA · DSA 층 종류 목록 생성 — interval 규칙은 목록이 없을 때만
2. **템플릿** `kimi_kda_decoder_inference.csv`
   - `w_in [Dmodel, C + Dk + H + H*Dv]` → `in_proj` (M), `w_fb [Dk, H*Dk]` → `f_b`
   - `conv` CUSTOM (conv state 바이트), `state` CUSTOM → 새 분류 `_STATE_KERNELS` (바이트 = state 읽기 + 쓰기, 연산 = FP32 SIMT 피크로 시간)
   - `gnorm` · `w_out` → `out`
3. **Gated DSA 템플릿**: dsa-v32 템플릿 + 출력 gate GEMM, KV 형식 BF16 1,152 B
4. **정밀도**: 이름별 바이트 (`weight_bytes_by_name`: KDA · DSA 투영 BF16, expert MXFP4) — 예전 V4 경로 기능을 일반화
5. **접기**: 층 종류 2개 그룹으로 (KDA 대표 1층 × 69, DSA 대표 1층 × 24)
6. **메모리**: `request_state_bytes` = 69 × (H·d_k·d_v·state 바이트 + C·3·2 B) ÷ TP, 토큰당 = 24 × (1,152 + 132)
7. **config** `configs/model/moonshotai/Kimi-K3.1-Pro.json` 새로: HF config 그대로 + KDA head 수 · conv 크기 · state dtype · DSA 색인 키 (지금 Kimi-K3.json의 `linear_conv_kernel_dim` 128은 창 근사용 값이라 새 경로에서는 쓰지 않음)

## 6. 확인할 것

- KDA decode 커널(fla KDA 경로)의 state dtype · V tile — B 작을 때 SM 점유
- TP16 배치에서 head 96의 분할 (TP16이면 GPU당 6 head) — state · conv도 같이 나뉘는지
- K3.1 DSA 층의 KV 형식 (config에 없음 — BF16 가정) · 색인 키 형식 (V3.2 FP8 가정)
- LatentMoE 반영은 attention 작업과 별도 항목으로 관리
