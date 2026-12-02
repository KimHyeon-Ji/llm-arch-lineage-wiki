# 01. 현재 시뮬레이터가 attention · KV를 계산하는 방식

> **attention 비용은 "KV를 몇 토큰 읽고 FLOP이 얼마인 노드 1개"로 정해짐. sparse는 M3 MSA에만, hybrid는 "짧은 창 attention" 근사로만 들어가 있음.**

- 기준: LLMServingSim `rebuttal-minimax-eagle3` 브랜치 · STAGE `rebuttal-minimax-eagle3`(`9f009cf`) — 2026-12-02 확인
- 경로 표기: `~/vLLMsim/` 기준 상대 경로. 함수 이름 위주 (줄 번호는 바뀌기 쉬워 생략)
- 수치: [numbers.md](numbers.md) (생성물)

---

## 1.1 비용 경로 3개

`serving/core/stage_backend.py`의 `generate_stage_workload()`가 `model_type`으로 나눔.

| 경로 | 대상 | attention 비용을 정하는 곳 | 시간 계산 |
|---|---|---|---|
| **일반 CSV 템플릿** | DeepSeek-R1(MLA) · Llama · Qwen3.5(hybrid) · Kimi-K3 등 나머지 전부 | STAGE `sharding_spreadsheets/inference/*.csv`의 `attn` CUSTOM 노드 + casys backend `set_comp_attrs` | ASTRA roofline (`Roofline.cc`): max(FLOP ÷ 피크, 바이트 ÷ 대역폭) + 앞에 붙는 직렬 overhead 노드 |
| **N13 고정 시간** | MiniMax-M2.5 · MiniMax-M3 · Qwen3 dense | STAGE `models/minimax*.py` · `qwen3_work.py`의 `operations()` 목록 → `serving/core/minimax_m3_stage.py` `price_m3_operations` · `minimax_work/model.py` `price_operations` | Python에서 op마다 시간 계산 → 고정 시간 COMP 노드 (ASTRA는 재생만) |
| **V4 (예전 브랜치)** | DeepSeek-V4-Pro | `upstream-minimax-eagle3` · `servetwin-20260929` 브랜치의 `serving/core/v4_model.py` + STAGE `deepseek_v4_{csa,hca}_decoder_inference.csv` | 일반 경로와 같음. 현재 브랜치에서는 연결 코드가 빠짐 (STAGE 템플릿 · casys `_IDX_KERNELS`만 남음) |

- 일반 경로는 R1 86개 조건 검증(X/Y 10% 이내)이 쌓인 경로 — 바꿀 때 R1 결과 불변을 지켜야 함
- N13 경로는 op마다 연산기 · tile · 메모리 서비스를 따로 계산 — sparse · hybrid op를 넣기 쉬운 구조 ([06](06-plan.md) 6.1)

## 1.2 일반 경로: attention 노드 1개

**템플릿** (`llama_decoder_inference.csv`)

```text
kvcache: T  shape [Batch, KVSeq, Dhead, 2*KVHead/tp]
attn:    CUSTOM  FLOP식 2*Batch*(Head/tp)*Seq*(KVSeq-Seq/2)*Dhead,  x1 = kvcache
```

- MLA(`deepseek_mla_decoder_inference.csv`)는 kvcache `[Batch, KVSeq, Dckv+Drope]`, decode는 흡수형 식(`MLAAbsorb`)
- `KVSeq`는 배치 대표값 (2.3절) — 층마다 같은 값

**바이트 · FLOP** (casys backend `set_comp_attrs`)

| 노드 분류 | 바이트 | FLOP (시간용 `num_ops`) |
|---|---|---|
| `_ATTN_KERNELS` (`attn`) | x1(KV 원소) × `KV_BYTES` + 출력 × `ACT_BYTES` | 식 × `ATTN_OPS_SCALE` ÷ `ATTN_EFF` |
| `_IDX_KERNELS` (`idx_score`, V4 전용) | x1 × `IDX_BYTES`(0.5, FP4) + 출력 × 2 | 식 × `IDX_OPS_SCALE` ÷ `ATTN_EFF` |
| 그 밖 CUSTOM (예: V4 `topk_sel`, `kv_pool`) | (x1 + x2 + y) × `ACT_BYTES` | 식 그대로 (tensor core 피크로 나눔) |

- 대역폭은 하나 (`local-mem-bw` = 가중치 스트림 실효 대역폭). KV 스트림 효율 차이는 overhead의 `kv_bytes` 항으로 따로 보정
- 피크도 하나. FP8 · FP4는 `num_ops` 배율로 맞춤 → **CUDA core · 비교/선택 연산을 따로 표현할 자리가 없음**

## 1.3 N13 경로: attention · sparse 색인 op

**attention** (`calibrated_runtime/m08_attention_work.select_plan`)

- split-KV 수를 탐색 — 후보마다 tile 채움 · SM 점유 · KV 읽기 시간 · 부분 출력 쓰기/합치기 · metadata 시간을 계산해 최소 선택
- KV 읽기 = `2 · B · KV head · d · kv · kv_bytes · query_tiles` (GQA는 query tile마다 KV를 다시 읽음, `kv_reuse_rows`로 조정)
- KV 대역폭 = `mem_bw_spec × kv_stream_efficiency`, 유한 작업 포화(`gpu_memory_saturation_bytes_per_sm`) · issue 한계(`memory_issue_bytes_per_sm_cycle`) 적용

**M3 MSA** (STAGE `models/minimax_m3.py` → `minimax_m3_stage.price_m3_operations`)

| op | 그래프에서 | 비용 계산 |
|---|---|---|
| `index_cache_append` | `scalar` — 토큰마다 색인 키 1줄 쓰기 | 바이트 시간 |
| `index_score_topk` (`sparse_index`) | 색인 head(= KV head) × 문맥 전체 점수 + 블록 top-k (calls 2) | 점수 = GEMM 효율(`gemm_efficiency`)로 FLOP 시간 vs (색인 키 읽기 + 블록 점수 쓰기) 시간 중 큰 값. 선택 = `vector_cost`(행 = B·q·head, 폭 = 블록 수, row_reduce) |
| `attention` | `kv = selected_context()` — query마다 고른 토큰 수의 평균, `full_kv_tokens` 기록 | `select_plan` 그대로 (dense attention과 같은 식에 kv만 줄임) |

- 저장: `minimax_m3_memory.kv_bytes_per_token` — KV 전부 + 색인 키. "sparsity only reduces reads" (KV 삭제 없음)
- **잘 된 점:** 색인 · 선택 · 선택 블록 읽기를 따로 둠, causal 처리, 저장 ≠ 읽기 분리
- **다듬을 점** (03 문서 3.11)
  - 선택 비용에 병렬도 하한이 없음 — B 1이면 행이 4개(KV head)뿐이라 실제로는 행 하나의 처리 지연이 시간을 정함
  - 선택 블록 읽기를 연속 읽기 효율로 계산 — 128토큰 블록이라 오차는 작음. 토큰 단위(DSA)에 그대로 쓰면 안 됨
  - verify(1 + K query)에서 query마다 고른 블록의 겹침을 파라미터로 두지 않음 (`query_tiles`는 tile 재사용이지 선택 겹침이 아님)
  - 색인 캐시 바이트가 KV dtype을 따름 → FP8 KV에서 토큰당 저장이 BF16 고정 기준의 76% ([numbers](numbers.md) I절)
  - Hopper에서 색인 · top-k · sparse attention이 CUDA graph 밖(eager)에서 돈다는 조사 결과가 있으나 그래프에 eager 태그가 없고, 태그도 비용에 안 들어감 ("structural tag, not priced")

## 1.4 V4 경로 (예전 브랜치)

`upstream-minimax-eagle3` 브랜치 기준.

| 항목 | 구현 | 평가 |
|---|---|---|
| 층 구성 | `compress_ratios` → csa · hca · swa (`layer_plan`) | **swa(창만 있는 층) 템플릿 없음** → V4-Flash(앞 2층 창) 실행 불가 (`NotImplementedError`) |
| 읽는 엔트리 수 | `entry_sums(rows)` — 요청 · 위치마다 min(t//4, topk) + min(t, window) 등을 정확히 합산 → `KVReadCSA` · `KVReadHCA` · `KVComp`에 바인딩 (4 단위 버킷) | **요청별 합의 좋은 선례** — sparse 일반화에 그대로 씀 |
| 색인 점수 | `idx_score` 노드, 색인 키 FP4(`INDEX_KEY_BYTES_PER_ELEM` = 0.53 B) | 적절 |
| top-k | 노드는 있으나 시간은 **CSA 층마다 15 µs 고정** (`STAGE_V4_TOPK_US`, LMSYS 측정 B 1 기준) 직렬 overhead | B · T와 무관 → 요청 수 · 문맥이 바뀌면 틀림 |
| 저장 | 토큰당 = CSA (엔트리 + 색인 키)/4 + HCA 엔트리/128, 요청당 고정 = 창 + 압축기 ring (`state_bytes_per_request`) → `request_state_bytes()` | 적절 — hybrid state도 같은 훅에 넣으면 됨 |
| 커널 수 | `_v4_launch_ratio` — 템플릿 노드 수 비(R1 대비)로 launch 잔차를 늘림 | 구조에서 정한 값이라 적절. sparse · hybrid 층에도 같은 방식 가능 |
| 가중치 정밀도 | 이름별 바이트 · 피크 (`WEIGHT_BYTES_BY_NAME`, BF16 압축기 · 색인) | 일반 경로에 없는 기능 — KDA 등 BF16 제외 목록에 필요 |

## 1.5 hybrid: "짧은 창 attention" 근사

**ET** (`stage_backend._attn_local_plan` · `_attn_local_window`)

- `full_attention_interval`(= 4)이 있으면 `(i + 1) % 4 != 0`인 층을 linear로 표시
- linear 층은 full 층과 같은 템플릿을 쓰고 `KVSeq → KVSeqLocal = min(KV 버킷, linear_conv_kernel_dim)`만 바꿈
  - Qwen3.5: `linear_conv_kernel_dim` 4 → full 층 모양 GQA가 4토큰만 읽음
  - Kimi-K3: 같은 키를 128로 둠 → MLA가 128토큰만 읽음
- 빠지는 것: state 읽기 · 쓰기, conv state, linear 층 고유 투영(q · k · v · z · β · 감쇠 · gate), chunk prefill 계산
- Qwen3.5 config 주석에도 "linear layers approximated with the standard QKV/o projections … second-order"라고 적혀 있음

**메모리** (`serving/core/memory_model.py`)

- `n_kv_layers = n_layer // full_attention_interval` — 토큰당 KV에서 linear 층을 뺌 (맞음)
- `request_state_bytes()` = 0 ("No additional per-request state in the supported N13 model") — **state 저장 없음**
- 이 훅은 이미 `get_total_kv` · `get_block_kv`(첫 prefill chunk) · `get_evict_kv` · `kv_connector`(P/D 전송 크기)에서 더해짐 → 값만 채우면 admission · 선점 · P/D 전송에 같이 반영됨

## 1.6 빈틈 목록

| # | 항목 | 지금 | 결과에 미치는 영향 | 위치 | 다루는 곳 |
|---|---|---|---|---|---|
| 1 | linear 층 비용 | 짧은 창 attention (4 · 128토큰) | 요청별 이동이 층마다 88~392배 작게 잡힘 → 많은 요청에서 스텝 시간 과소 | `_attn_local_window` | [04](04-hybrid.md) 2~3절 |
| 2 | 요청당 state 저장 | 0 | 짧은 요청 저장량 11~47%로 과소 → 동시 요청 수 · 선점 낙관 | `request_state_bytes` | [04](04-hybrid.md) 7절 |
| 3 | layer plan | interval 규칙 | Kimi K3 계열 = 실제 KDA 69 · full 24, 규칙은 70 · 23 (full 1층 누락). config의 `layer_types` 목록을 안 읽음 | `_attn_local_plan`, `n_kv_layers` | [04](04-hybrid.md) 1절 |
| 4 | 가중치 정밀도 | `quant_method` 하나 | Kimi-K3: KDA 투영(BF16, 양자화 제외)을 MXFP4 0.5 B로 셈 + MLA 모양 → linear 층 가중치 바이트가 실제의 8% | `generate_stage_workload` 정밀도 블록 | [models/kda-k3](models/kda-k3.md) |
| 5 | sparse 템플릿 | DSA · QSA 없음 (V4는 예전 브랜치) | DSA를 R1 경로로 돌리면 KV 전부 읽음, 색인 키 저장 · 읽기 없음 → 긴 문맥 2~4배 과대 | `_build_model_template` | [03](03-sparse.md), [models/dsa-v32](models/dsa-v32.md) |
| 6 | top-k 비용 | 일반 = tensor 피크 FLOP(사실상 0), V4 = 15 µs 상수, M3 = 벡터 처리량 | B · T에 따른 변화와 B 1 지연 하한을 못 냄 | casys `set_comp_attrs`, `STAGE_V4_TOPK_US`, `price_m3_operations` | [02](02-op-model.md) 4절 (c), [03](03-sparse.md) 4절 |
| 7 | 골라 읽기 효율 | 연속 읽기와 같은 효율 | 토큰 단위 gather(656 B 줄)에서 과소 가능. 색인 · page table 바이트도 빠짐 (M3는 metadata만) | `select_plan` 입력 | [03](03-sparse.md) 5절 |
| 8 | 배치 대표값 | mean-field + KV 256 버킷 | min(T, k) · min(T, 창) 같은 꺾인 식에서 짧은 요청을 k로 셈 — 섞인 배치에서 1.3~3배 | `_varlen_mean_shape`, M3 `selected_context` | [02](02-op-model.md) 6절 |
| 9 | split 부분 출력 | N13 = 탐색으로 split 수 결정 | 엔진(FlashMLA)은 규칙으로 정함. DSA B 1에서 부분 출력 왕복 16.8 MB > 골라 읽기 1.34 MB | `select_plan` | [03](03-sparse.md) 5절 |
| 10 | prefill 항목 | 없음 (M3 색인만 causal) | 색인 점수의 T² 항, sparse prefill 줄 단위 gather, GDN · KDA chunk scan · chunk state 왕복 누락 | 템플릿 · 그래프 | [03](03-sparse.md) 9절, [04](04-hybrid.md) 4절 |
| 11 | verify | 선택 겹침 · state snapshot 없음 | EAGLE-3 · MTP에서 sparse 층 읽기와 linear 층 state 쓰기가 틀림 | M3 그래프, scheduler | [03](03-sparse.md) 10절, [04](04-hybrid.md) 6절 |
| 12 | prefix cache | 토큰 단위 적중 | hybrid는 state snapshot이 있는 위치에서만 이어 쓸 수 있음 → 적중률 · 저장량 과대 | `RadixCache`, `prefix_match` | [04](04-hybrid.md) 8절 |

## 1.7 수치로 본 차이

**스텝당 요청별 데이터 이동 (모델 전체 · decode, 현재 sim ÷ 장부)** — [numbers](numbers.md) C절

| 모델 | B 1 · 128K | B 64 · 32K | B 256 · 8K | 읽는 법 |
|---|---:|---:|---:|---|
| DSA | 4.05배 | 3.33배 | 1.95배 | sparse가 없어 KV 전부 읽음 → 문맥이 길수록 과대 |
| KDA + DSA | 2.54배 | 0.83배 | 0.23배 | 긴 문맥은 DSA 층 과대, 많은 요청은 KDA state 누락으로 과소 |
| GDN + QSA | 8.43배 | 2.63배 | 0.70배 | 같은 패턴 — QSA 층 전부 읽기 vs GDN state 누락 |
| GDN + GQA | 0.97배 | 0.88배 | 0.64배 | sparse 없음 → state 누락만 남아 요청이 많을수록 과소 |
| Full MLA | 0.88배 | 0.88배 | 0.88배 | FP8 KV scale(80 B/줄) 누락만 — 구조 오차 없음 |

- 요청별 데이터만의 비교. 가중치 · 활성값을 더한 스텝 전체 차이는 가중치 비중만큼 줄어듦
- 오차가 조건에 따라 부호가 바뀜 → **상수 하나로 보정 불가.** 구조를 고쳐야 함

**요청 1개 저장량 (현재 sim ÷ 장부)** — [numbers](numbers.md) B절

| 모델 | 2K | 8K | 32K | 128K |
|---|---:|---:|---:|---:|
| KDA + DSA | 11% | 31% | 60% | 77% |
| GDN + QSA | 30% | 62% | 85% | 94% |
| GDN + GQA | 47% | 78% | 93% | 98% |
| DSA | 73% | 73% | 73% | 73% |

- hybrid는 고정 state 때문에 짧은 요청일수록 차이가 큼 (KDA + DSA 요청당 state = KV 14,582토큰 분량)
- DSA는 색인 키(132 B/줄)와 KV scale이 빠져 문맥과 무관하게 73%
