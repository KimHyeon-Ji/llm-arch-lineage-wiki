# CSA + HCA — DeepSeek-V4-Flash

> **예전 브랜치의 V4-Pro 경로가 출발점. 창 층 템플릿 · top-k 식 · 압축기 state 이동을 더하면 V4-Flash를 돌릴 수 있음. 저장량이 작은 대신 요청당 고정분(창 + 압축기)이 KV 4천 토큰 분량.**

- 차원 출처: [dataflow-claude/models/csa-v4flash](../../dataflow-claude/models/csa-v4flash/) (config 식, 참조 구현 검증 없음)
- 수치: [numbers.md](../numbers.md) K · B · A절. 현재 브랜치는 V4를 지원하지 않아 C절 "현재 sim" 칸이 비어 있음

## 1. 구조

| 층 종류 | 층 수 | attention | 읽는 KV (요청 1개 · 스텝) |
|---|---:|---|---|
| 창 | 2 (앞 2층) | 최근 원본 128줄만 | W = 128줄 연속 |
| CSA | 21 | 4토큰 → 엔트리 1개 압축 + 색인(head 64 × 128) top-k 512 + 창 128 | 고른 엔트리 512 (흩어짐) + 창 128 (연속) |
| HCA | 20 | 128토큰 → 엔트리 1개 압축, 색인 없이 전부 + 창 128 | T/128 + 128줄 연속 |

- 공통: hidden 4,096 · head 64 × 512 (KV head 1개 공유 = MQA) · q latent 1,024 · 출력 그룹 LoRA (8그룹 × 1,024)
- KV 엔트리 584 B (vLLM FP8 형식), 색인 키 FP8 132 B (MXFP4 68 B 선택 가능)
- MoE routed 256 중 6 + shared 1, routed FP4

## 2. 층 종류별 op (decode)

| op | CSA | HCA | 창 |
|---|---|---|---|
| q_a · 창 KV 투영 `gemm` | ✓ | ✓ | ✓ |
| 압축기 투영 `gemm` (BF16) | kv · score 2 × 1,024폭 | 2 × 512폭 | — |
| q 업투영 `gemm` | ✓ | ✓ | ✓ |
| 색인 투영 `gemm` (q · 색인 압축기 · w) | ✓ | — | — |
| 창 쓰기 · 압축 `compress` | 창 1줄 + 압축기 state 1줄 쓰기 · 평균 1줄 읽기, 4토큰마다 엔트리 · 색인 키 1줄 | 창 1줄 + state 1줄, 128토큰마다 엔트리 1줄 | 창 1줄 |
| 색인 점수 `idx_score` | 2·B·64·128·T/4, `idx_r` 132·B·T/4 | — | — |
| top-k `topk` | 행 B, n = T/4, k 512 | — | — |
| attention | `sparse_attn`: 2·2·B·64·512·(min(T/4, 512) + 128), `kv_gather` 584·min(T/4, 512) + `kv_stream` 584·128 | `attn_dense`: 2·2·B·64·512·(T/128 + 128), `kv_stream` 584·(T/128 + 128) | `attn_dense`: 창 128줄 |
| 출력 LoRA a · b `gemm` | ✓ | ✓ | ✓ |

**이론 하한으로 본 비중** ([numbers](../numbers.md) K절)

- **B 1 · 128K**: 층마다 가중치 GEMM(q 업투영 · 출력 LoRA 각 7 µs)이 대부분 — CSA 층 29.6 µs 중 색인 점수 0.9, attention 0.08
- **B 64 · 32K**: CSA 층 52.3 µs 중 색인 점수 14.9 · attention 5.4(계산 병목, 1바이트당 224 FLOP) → 색인 키 읽기가 가장 큰 요청별 비용
- top-k 후보가 T/4라 DSA보다 4배 적음 → 행 1개 지연도 그만큼 짧을 것으로 보이나 측정 필요

## 3. 저장량

| 항목 | 장부 |
|---|---:|
| 토큰당 (모델 전체) | 3.85 KB — CSA (엔트리 + 색인 키) ÷ 4 + HCA 엔트리 ÷ 128 |
| 요청당 고정 | 15.42 MB — 창 128줄 × 43층 + 압축기 ring (FP32) |
| 고정분 = KV 몇 토큰 | 4,005 |

- 128K 요청 1개 520 MB, 2K 요청 23 MB → 짧은 요청은 고정분이 66% ([numbers](../numbers.md) B절)
- 압축기 ring 크기는 엔진 구현마다 다름 — 예전 V4 코드는 SGLang 기준(FP32 ring, online compress 옵션 시 1칸) · dataflow는 공개 참조 구현 버퍼 → `state_bytes_per_request` 옵션 유지

## 4. 예전 V4 경로와의 차이

| 항목 | 예전 V4-Pro 경로 | V4-Flash에 필요한 것 |
|---|---|---|
| 층 종류 | csa · hca만 템플릿 (swa는 `NotImplementedError`) | **창 층 템플릿** `deepseek_v4_swa_decoder_inference.csv` — 압축기 · 색인 없이 창 attention |
| 읽는 엔트리 | `entry_sums` 요청별 합 → `KVReadCSA` · `KVReadHCA` · `KVComp` | 그대로. CSA 읽기를 골라 읽기(엔트리) + 연속(창)으로 나눠 `kv_gather` · `kv_stream` 분류 |
| top-k | CSA 층마다 15 µs 고정 overhead | 층 안 `topk` 노드, 행 B · n = KVComp ([02](../02-op-model.md) 2.4 (c)) |
| 압축기 state | 저장량(`state_bytes_per_request`)만 | 스텝당 state 1줄 쓰기 · 평균 1줄 읽기 바이트 (`cst_w` · `cst_r`) — 템플릿의 `kv_pool`은 압축 계산만 셈 |
| 색인 키 형식 | FP4 (0.53 B/값) | config · 엔진 설정에서 FP8 · FP4 선택 |
| 엔트리 바이트 | 583 B (V4-Pro 계산) | 584 B (vLLM 형식, 패딩 1 B) — 엔진 형식 따름 |
| 커널 수 | `_v4_launch_ratio` (HCA 20 · CSA 26 노드) | 창 층 노드 수 추가 |

## 5. 시뮬레이터에 넣는 방법

1. `upstream-minimax-eagle3` 브랜치에서 `serving/core/v4_model.py` · `_build_v4_template` · V4 바인딩(`v4_tag`) · 메모리 분기 · 이름별 정밀도를 현재 브랜치로 옮김 (공통 코드 변경 → R1 결과 불변 확인)
2. `layer_plan`이 swa를 받도록 하고 창 층 템플릿 추가, 접기(folding) 그룹을 3종류로
3. top-k overhead 상수(`STAGE_V4_TOPK_US`)를 층 안 노드로 대체 — 기존 값은 τ(n) 한 점으로만 사용
4. `kv_pool` 옆에 압축기 state 왕복 바이트 노드 추가 (CSA: KV · 색인 압축기, HCA: KV 압축기)
5. config `configs/model/deepseek-ai/DeepSeek-V4-Flash.json` (예전 브랜치에 있음) 확인 — `compress_ratios` · `sliding_window` · `index_topk` · `index_head_dim`

## 6. 확인할 것

- 압축이 m스텝마다 몰려서 일어날 때 B 1 스텝 시간의 출렁임 — 평균으로 둔 근사가 TPOT 분포(p99)에 주는 영향
- 창 · 압축 엔트리를 한 커널에서 같이 읽는지(분기 없는 연결 읽기) 별도 커널인지
- InferenceX `dsv4_*` 레시피가 V4-Pro인지 Flash인지 — 검증 대상 선정
