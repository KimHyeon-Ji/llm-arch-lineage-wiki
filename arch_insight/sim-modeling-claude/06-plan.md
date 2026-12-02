# 06. 구현 계획

> **구조(op · 바이트 · 저장량)를 장부에 맞춰 먼저 고정하고, 그다음 측정으로 효율 · 지연을 붙임. 저장량 → hybrid decode → sparse 사슬 → prefill → verify · prefix 순서. 모든 신규 기능은 스위치로 끄면 기존 결과와 같아야 함.**

---

## 6.1 어느 경로에 넣나

| 모델 | 경로 | 이유 |
|---|---|---|
| DSA (V3.2) | 일반 CSV | R1 MLA · MoE · overhead 보정(86개 조건 검증)을 그대로 씀. sparse 노드만 추가 |
| CSA + HCA (V4-Flash) | 일반 CSV (예전 V4 경로 복원) | V4-Pro 구현이 이미 있음 — 창 층 · top-k · 압축기 바이트만 보강 |
| KDA + DSA (K3.1 Pro) | 일반 CSV | DSA 템플릿 공유, MLA 계열 MoE · 정밀도 처리 재사용 |
| GDN + QSA (Qwen3.8) · Qwen3.5 | N13 어댑터 | Qwen3 dense가 이미 N13, GQA attention 비용도 N13 식 |
| MSA (M3) | N13 (기존) | 다듬기만 ([03](03-sparse.md) 3.11절) |

**비용식은 한 모듈에 모음** — 새 파일 `serving/core/sparse_hybrid_work.py`

- `topk_ns(rows, n, k, device, profile)` · `gather_ns(rows, row_bytes, run_rows, …)` · `state_update_ns(B, H, d_k, d_v, state_bytes, …)` · `chunk_scan_ns(tokens, chunks, H, …)` · `sparse_rows(batch_rows, m, k, W)` (요청별 합)
- N13 경로는 직접 호출해 고정 시간 COMP로 씀
- 일반 경로는 두 가지로 씀
  - top-k: casys `_TOPK_KERNELS` 노드에 `duration_micros`를 적어 ASTRA가 재생 (roofline 아님)
  - state · gather: `tensor_size` = 시간 기준 바이트(바이트 ÷ η), `num_ops` = FLOP × (BF16 피크 ÷ SIMT 피크) — 모델 바이트 · FLOP은 관측 속성(`model_flops` 등)에 따로 남김 (지금 `num_ops` · `model_flops` 구분과 같은 방식)

## 6.2 단계

| 단계 | 목표 | 바꿀 곳 (요약) | 확인 | 결과가 바뀌는 곳 |
|---|---|---|---|---|
| **P0** | 장부 대조 테스트 — 구조 고정 | `tests/test_sparse_hybrid_work.py` | op 바이트 · FLOP = dataflow 장부 (B · T 격자) | 없음 |
| **P1** | 저장량 | `memory_model` · `minimax_m3_memory` · config | 토큰당 · 요청당 고정 = [numbers](numbers.md) B절 | hybrid admission · 선점 · P/D 전송 (크게) |
| **P2** | hybrid decode op | GDN · KDA op (N13 어댑터 · KDA 템플릿), layer plan 목록, 이름별 정밀도 | 장부 대조 + Qwen3.5 실측 | 많은 요청 decode |
| **P3** | sparse op 사슬 | DSA 템플릿, V4 복원 + 창 층, top-k · gather 식, 요청별 합 | 장부 대조 + 측정 | 긴 문맥 decode |
| **P4** | prefill · 혼합 배치 | `chunk_scan`, 색인 causal 합, sparse prefill, 묶음 분리 | prefill 실측 · TTFT | TTFT · chunked prefill |
| **P5** | verify · prefix · KV 계층 | 선택 겹침 ρ, state snapshot, prefix snapshot, sparse KV 계층 | 기능별 시나리오 | spec decode · 다회 대화 · offload |

- P1이 먼저인 이유: 코드 변경이 작고(`request_state_bytes` 값 채우기), hybrid 결과(동시 요청 수 · TTFT)에 미치는 영향이 가장 큼
- P2 · P3은 독립 — 관심 모델에 따라 순서를 바꿔도 됨

## 6.3 단계별 바꿀 파일

**P0**

- `tests/test_sparse_hybrid_work.py`: 이 폴더 `tools/sim_terms.py`의 `layer_types()` 기대값(또는 numbers.md 표)을 fixture로 — 시뮬레이터 그래프 op 바이트를 같은 분류 키(02 문서 2.3절)로 합쳐 비교

**P1**

- `serving/core/memory_model.py`
  - `request_state_bytes()`: linear 층 state + conv (TP 분할), 창 · 압축 층 고정분 (예전 V4 식)
  - `_target_kv`: DSA (KV + 색인 키) · QSA (KV + 블록 키 ÷ 4) · CSA/HCA (예전 V4 식), FP8 scale 포함 줄 바이트
  - `n_kv_layers`: config 층 목록에서 계산 (interval 규칙은 대체)
  - `full_cluster_kv_bytes_per_token`: 같은 규칙
  - state 풀 옵션 `hybrid_state_pool` (같은 풀 · 따로 예약)
- `serving/core/minimax_m3_memory.py`: 색인 캐시 BF16 고정
- `serving/core/speculative.py` · `memory_model.spec_lookahead_kv`: linear 층 K·S lookahead
- `configs/model/…`: DeepSeek-V3.2 · V4-Flash · Kimi-K3.1-Pro · Qwen3.8 (HF config 그대로 + 모델 type)

**P2**

- STAGE: `models/qwen_hybrid_work.py` (N13), `sharding_spreadsheets/inference/kimi_kda_decoder_inference.csv` (일반)
- casys backend: `_STATE_KERNELS` (`state`, `conv`), 이름별 정밀도 일반화
- `stage_backend`: 층 종류 목록 → 템플릿 선택 · 층 종류별 접기 그룹, `_attn_local_window` 근사는 새 경로가 꺼져 있을 때만
- `minimax_m3_stage.price_m3_operations` (또는 새 `sparse_hybrid_stage.py`): `state_update` · `conv_update` · `gated_norm` 분기

**P3**

- STAGE: `deepseek_dsa_decoder_inference.csv` (+ dense), `deepseek_v4_swa_decoder_inference.csv`
- casys backend: `_TOPK_KERNELS`, `_GATHER_ATTN_KERNELS` (골라 읽기 바이트 분류 · η)
- `stage_backend`: DSA 바인딩(요청별 합 · tag), V4 복원(`v4_model.py` · `_build_v4_template` · 바인딩 · 정밀도), `STAGE_V4_TOPK_US` 대체
- `sparse_hybrid_work.py`: top-k · gather 식
- M3: [03](03-sparse.md) 3.11절 1 · 3 · 6번

**P4**

- `chunk_scan` op (N13 · 일반 둘 다), 색인 점수 causal 합 (`Σ_t ⌊t/m⌋`), sparse prefill 줄 수 (`Σ_t min(⌊t/m⌋, k)`)
- 혼합 배치: decode · prefill 묶음 op 분리 (M3 `m3_step_shape` 방식)

**P5**

- `sparse_selection_overlap` ρ (attention kv · top-k 행), `linear_verify_mode`
- `RadixCache` snapshot 표시 · `prefix_match` 적중 길이 · snapshot 저장량
- sparse KV 계층: 놓친 줄 × 줄 바이트 × 층 → MEM_LOAD 노드 (CPU offload 경로 재사용)

## 6.4 측정 목록

| # | 대상 | 방법 | 얻는 값 | 단계 |
|---|---|---|---|---|
| 1 | top-k 커널 (DSA 토큰 · CSA 엔트리 · QSA 블록) | 단독 실행 — 행 R ∈ {1, 4, 16, 64, 256, 8K}, 후보 n ∈ {8K, 32K, 128K}, k ∈ {512, 2,048} | τ₀ · r_cta · c · 행 분할 정책 | P3 |
| 2 | 골라 읽기 attention (FlashMLA sparse decode 등) | k 고정, B · T 변화, split 수 기록 | η_g, attention 효율, split 규칙 | P3 |
| 3 | 색인 점수 커널 (FP8 MQA logits, paged) | T · B 격자 | 효율, head 합 융합 여부 (`select_w` 크기) | P3 |
| 4 | recurrent state 갱신 (GDN · KDA decode) | B 1~512, head 48 · 96 | η_state, B 작을 때 점유 (V tile) | P2 |
| 5 | chunk prefill (GDN · KDA) | T 1K~32K, chunk 64 | chunk GEMM 효율, h 왕복 | P4 |
| 6 | 커널 수 · eager | nsys로 decode · prefill 1스텝 | 층 종류별 `calls`, graph 밖 커널, launch 간격 | P2 · P3 |
| 7 | 선택 겹침 · 지속성 | 실제 서빙에서 top-k 결과 기록 (verify 1 + K, 연속 스텝) | ρ, 다음 스텝 재사용률 (KV 계층용) | P5 |
| 8 | state 풀 · snapshot 정책 | 엔진 설정 · 코드 확인 | 풀 방식, snapshot 위치 · 간격 | P1 · P5 |

- 측정 결과는 profile(`configs/calibration`) 키로 저장, 측정 전에는 [02](02-op-model.md) 2.9절 기본값
- 측정 GPU · 엔진 버전을 profile에 같이 기록 (커널 구현이 빨리 바뀜)

## 6.5 검증

**구조**

- P0 장부 대조 — decode B ∈ {1, 8, 64, 256} × T ∈ {2K, 8K, 32K, 128K}, 6개 모델. 이 폴더의 op 식(`tools/sim_terms.py`)은 같은 격자에서 장부와 전부 일치 ([numbers](numbers.md) L절: 층 op 식 496항목 · 모델 합 64건) → 시뮬레이터 그래프는 이 식과 같은지만 보면 됨

**기존 결과 불변 (스위치 끔)**

- R1 회귀 일부 조건, M3 EAGLE-3 결과(67개 점 중 대표), Qwen3 dense — byte 단위 같은 요약
- 스위치 켬 + 해당 구조 없는 모델(R1 · Llama) — 결과 불변

**작은 시나리오** (`Extension_work/LLMServingSim_Structure_Analysis/06_extension_points.md` 8절 방식)

| 시나리오 | 확인할 것 |
|---|---|
| 짧은 요청 · 긴 요청 섞인 배치 | 요청별 합 vs mean-field 차이가 [numbers](numbers.md) D절 비율대로 |
| 긴 요청 1개 decode | top-k 지연 구간 (B 1), split 합치기 |
| 짧은 요청 많이 (hybrid) | state 왕복 · 저장량 → 동시 요청 수 상한 |
| P/D 1P1D (hybrid) | 전송량에 state 포함 |
| 같은 prefix 2요청 (hybrid) | snapshot 위치에서만 적중 |
| EAGLE-3 verify (sparse) | ρ 0 · 1 양끝 결과 범위 |

**실측 대조**

- hybrid: InferenceX `qwen3.5` 레시피 + `experimental/token_position_decode_slo/qwen3.5` (문맥 위치별 decode 시간)
- V4: InferenceX `dsv4_*` 레시피 (Pro · Flash 확인)
- MSA: 기존 M3 실측 비교 그대로
- V3.2 · K3.1 · Qwen3.8: InferenceX에 레시피 없음 → 직접 측정 또는 공개 수치
- 구조를 가르는 지표: **문맥 위치별 decode 시간** — dense는 위치에 비례해 늘고, sparse는 색인 키만큼 완만히, hybrid linear 층은 평평함 → 시뮬레이터 곡선 모양이 맞는지로 구조 오류를 먼저 거름

## 6.6 ET 캐시 · 스위치 · 공통 경로 체크리스트

- [ ] ET를 바꾸는 값은 전부 cache key에: 요청별 합 tag(`KVReadDSA` · `KVIdx` · top-k max n), `split_policy`, ρ, η 값, state dtype, verify 방식
- [ ] 새 serving 파일을 내용 해시 목록에: `stage_backend._content_digest()`, M3 `source_hashes()`
- [ ] 새 profile 키를 `calibration.KEYS` · profile schema에 (모르는 키는 로드에서 거절됨)
- [ ] 신규 기능 기본값 끔 → 기존 결과 불변 (테스트)
- [ ] 배치 → 숫자 변환은 공통 함수(`iteration_shape` · `_bucket` · `_bucket_batch`) + 요청별 합 확장만 — 모델 전용 대표값 금지 (M3 검토 07 체크리스트)
- [ ] cluster · run 설정에 새 키를 만들지 않음 (모델 config · profile로 해결)
- [ ] 메모리 예산 · 통신 방식 같은 공통 가정을 새 모델만 다르게 잡지 않음
- [ ] decode fast-forward: 요청별 합 tag가 스텝마다 바뀌면 같은 ET 구간이 짧아짐 → 경계 계산(`_plan_decode_fast_forward`)이 tag 변화를 존중하는지 확인

## 6.7 HW 아이디어 평가로 확장 (이후)

op 단위로 나눠 두면 op마다 "어느 장치 · 어느 메모리에서 도는가"를 바꿔 [기준 보고서](../sparse-hybrid-hw-report-v2-refined.md) Ⅱ장의 HW 방향을 시뮬레이터에서 비교할 수 있음.

| HW 방향 (기준 보고서) | 바꿀 op | 시뮬레이터에서 바꾸는 것 |
|---|---|---|
| 계층형 KV (2.1) | `sparse_attn` 골라 읽기 | 놓친 줄을 tier-2 MEM_LOAD로 ([03](03-sparse.md) 3.12절) |
| 메모리 근처 색인 · gather (2.2) | `idx_score` · `sparse_attn` | 색인 키 · KV 읽기를 장치 내부 대역폭으로, GPU로는 점수 · 고른 줄만 이동 |
| top-k 전용 처리 (2.3) | `topk` | τ₀ · r_cta를 전용 장치 값으로 |
| state 갱신 PIM (2.4) | `state_update` | state 왕복을 PIM 내부 대역폭으로, GPU ↔ 메모리 이동은 q · k · v · 출력만 |
| 이종 가속기 (2.5) | 층 종류별 op 묶음 | 층 종류마다 다른 device spec (P/D 이종 HW 실험 방식) |

- LLMServingSim에는 attention을 PIM으로 넘기는 경로가 이미 있음 (`serving/core/pim_model.PIMModel.get_pim_latency`, DRAM 타이밍 기반) — 같은 방식으로 `state_update` · `idx_score`의 장치 배치를 바꾸는 형태로 확장 가능
- dataflow-claude의 "알고리즘(`algo.yaml`) ↔ 배치(`map-*.yaml`)" 분리와 같은 구조 — 시뮬레이터 op 목록이 알고리즘, 장치 배치 · 비용식이 map 역할

## 6.8 위험 · 가정

| 항목 | 내용 | 대응 |
|---|---|---|
| 장부의 확실성 | CSA · KDA · QSA 장부는 config 식 (참조 구현 검증 없음), DSA · GDN만 HF 출력 검증 | 검증된 DSA · GDN부터 구현, 나머지는 실측과 같이 |
| 측정 전 효율 | top-k · gather · state 효율은 측정 전 기본값 | 결과를 기본값 · 측정값 둘 다 보고, 범위로 해석 |
| 엔진 차이 | vLLM · SGLang의 커널 경계 · split 규칙 · state 풀이 다름 | profile에 엔진 · 버전 기록, 모델 config가 아니라 profile로 분기 |
| 커널 변화 | FlashMLA · fla 커널이 자주 바뀜 | 측정 버전 고정, 바뀌면 profile만 갱신 |
| 공통 코드 회귀 | `memory_model` · `stage_backend` 변경이 다른 모델에 영향 | P0 테스트 + R1 · M3 회귀를 단계마다 |
| 압축 주기 | CSA · HCA 압축이 m스텝마다 몰림 — 평균 근사 | TPOT p99 비교 시 주의 항목으로 표시 |
