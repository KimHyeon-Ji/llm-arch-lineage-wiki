# 03. Sparse attention 상세

> **sparse 층 비용 = 색인 키 전부 읽기(문맥에 비례) + top-k(행 수에 따라 지연 또는 처리량) + 고른 줄 읽기 · 계산(문맥과 무관) + split 합치기. 저장량은 그대로이거나(DSA · QSA · MSA) 압축만큼 줄어듦(CSA).**

- 식 기호: B 요청 수 · q 요청당 query 토큰 수(decode 1) · T 문맥 · m 색인 대상 압축 · 블록 크기(DSA 1) · k 고르는 수 · W 최근 창
- op 종류 · 시간식 · 기술자 필드는 [02](02-op-model.md), 수치는 [numbers.md](numbers.md)

---

## 3.1 sparse 방식 4가지

| 항목 | DSA (V3.2 · K3.1) | CSA (V4-Flash) | QSA (Qwen3.8) | MSA (M3 — 시뮬레이터에 있음) |
|---|---|---|---|---|
| 고르는 단위 | 토큰 | 압축 엔트리 (4토큰 학습 가중합) | 4토큰 블록 (색인 k 평균 → 블록 키) | 128토큰 블록 |
| 색인 키 수 (요청당) | T | T/4 | T/4 | T (토큰마다 점수 → 블록 max) |
| 색인 head × 폭 · 형식 | 64 × 128 · FP8 (K3.1: 32 × 128) | 64 × 128 · FP8 (FP4 가능) | 4 × 128 · BF16 | KV head(4) × 128 · BF16 |
| 고르는 수 | 2,048 토큰 | 512 엔트리 + 최근 창 128 | 512 블록 (= 2,048토큰) | 16 블록 (= 2,048토큰, local 1 포함) |
| top-k 행 | B·q | B·q | B·q | B·q·KV head |
| KV 저장 | 전부 (FP8 656 B · K3.1 BF16 1,152 B) | 압축 T/4 (584 B) + 창 128 | 전부 (BF16 2,048 B) | 전부 |
| attention 모양 | MQA (head 전부가 1줄 공유) | MQA (head 64, KV 512) | GQA (q 24 / KV 2) | GQA (q 64 / KV 4) |

## 3.2 op 사슬 (decode)

```mermaid
flowchart LR
  X[x] --> P[gemm q · KV 투영] --> KW[cache_write KV]
  X --> IP[gemm 색인 q · k · w] --> IW[cache_write 색인 키] --> SC
  IP --> SC[idx_score] --> TK[topk] --> SA[sparse_attn] --> CB[combine] --> O[gemm 출력]
  P --> SA
  KW --> SA
  X --> CP[compress · CSA만] --> SA
```

| op | kind | FLOP | 바이트 (종류) | 연산기 | 병렬 행 |
|---|---|---|---|---|---|
| 색인 투영 | `gemm` | 2·B·q·(입력 폭)·(n_I·d_I + d_I + n_I) | 가중치 + 활성값 | tensor | M = B·q |
| 색인 키 쓰기 | `cache_write` | — | `idx_w` B·q·idx_row ÷ m | — | B |
| 압축 (CSA) | `compress` | 약 6·B·폭 | `cst_w` · `cst_r` 4·B·2·2·(d_h + d_I) | 벡터 | B |
| 색인 점수 | `idx_score` | 2·B·q·n_I·d_I·(T/m) + 2·B·q·n_I·(T/m) | `idx_r` B·(T/m)·idx_row, `select_w` 4·B·q·(T/m) | tensor (FP8) | B × 키 tile 수 |
| top-k | `topk` | 비교 약 (통과 수)·B·q·(T/m) | `select_r` 4·B·q·(T/m), `select_w` 4·B·q·k | 비교 · 선택 | 행 B·q (MSA × KV head) |
| 골라 읽기 attention | `sparse_attn` | 2·B·q·n_h·(d_qk + d_v)·k_eff | `kv_gather` B·k_eff·kv_row, `select_r` 4·B·q·k, 창 `kv_stream` B·min(T, W)·kv_row | tensor + 벡터 | B × split |
| split 합치기 | `combine` | 3·S·n_h·d_v | `split_w` · `split_r` 4·S·n_h·(d_v + 1) | 벡터 | B·n_h |

- 색인 투영의 입력 폭은 구조마다 다름 — DSA는 색인 q를 q latent(c_q 1,536)에서, 색인 k · head 가중치를 hidden(d)에서 만듦
- k_eff = min(T/m, k) (+ 창 W) — 요청별 합으로 셈 (3.8절)
- MQA(DSA · CSA)는 1줄을 head 전부가 같이 쓰므로 query 1개당 한 번만 읽음. GQA(QSA · MSA)는 줄 하나에 KV head 전부가 들어 있고 q head 묶음마다 다시 읽지 않는다고 봄 (`kv_reuse_rows` 규칙과 같게)
- decode 바이트는 장부와 전 항목 일치 ([numbers](numbers.md) A절 — DSA · CSA · QSA)

## 3.3 색인 점수 (`idx_score`)

- **GEMM 모양:** 요청마다 [q·n_I] × [T/m], 안쪽 폭 d_I — decode DSA는 M = 64, N = 131,072 → tile이 많아 B 1에서도 SM을 다 씀
- **1바이트당 계산:** DSA 2·64·128 ÷ 132 ≈ 124 FLOP/B (FP8 경계 412의 30%) → 색인 키 읽기가 시간을 정함. QSA · MSA는 head 4개라 4 FLOP/B 수준 → 완전히 메모리 병목
- **head 합:** ReLU · head 가중합을 커널 안에서 끝내고 토큰당 점수 1개(FP32)만 씀 (dataflow 기본 배치). head별 점수를 HBM에 쓰는 구현이면 `select_w`가 n_I배 → 엔진 커널 확인
- **paged 색인 키:** 색인 키도 page 단위 저장 → page table 읽기 `meta` 바이트 추가 (B · ⌈T ÷ page⌉ · 4 B)
- **비용 계산:** M3와 같게 `gemm_efficiency(GemmShape(q·n_I, T/m, d_I, B))`로 연산 시간, `MemoryService(kv 효율)`로 읽기 시간 → 큰 값. 정밀도별 피크(FP8 · FP4 · BF16) 선택
- **causal (prefill):** 위치 t의 query는 키 ⌊t/m⌋개 → Σ_t로 셈 (3.9절)

## 3.4 top-k (`topk`)

**작업량** ([numbers](numbers.md) E절)

| 모델 · 층 | 행 (B 1) | n (128K) | 모델 전체 원소 B 1 → B 64 |
|---|---:|---:|---|
| DSA 61층 | 1 | 131,072 | 800만 → 5억 1,000만 (64배) |
| CSA 21층 | 1 | 32,768 | 69만 → 4,400만 |
| QSA 12층 | 1 | 32,768 | 39만 → 2,500만 |
| K3.1 DSA 24층 | 1 | 131,072 | 310만 → 2억 |

- 예전 V4 경로의 "CSA 층마다 15 µs 고정"은 이 64배 변화와 문맥 변화(32K ↔ 128K = 4배)를 못 냄
- M3의 선택 비용식(`vector_cost`, 작업 = b·q·h·(블록 수 + 블록 수 · min(블록 수, k)))은 후보 1,024블록 · k 16에 맞춘 부분 정렬 근사 → **토큰 단위 DSA(n 13만 · k 2,048)에 그대로 쓰면 n·k 항이 수천 배로 커짐** — 쓰지 않음

**시간식** ([02](02-op-model.md) 2.4 (c))

- t_topk = ⌈R ÷ (N·c)⌉ · τ(n), τ(n) = τ₀ + n ÷ r_cta, R < N이면 행 분할 s 탐색
- decode B ≤ 수십: 행이 SM보다 적어 τ(n)이 정함 → **문맥에 비례, 요청 수와 거의 무관** — 이 구간에서 top-k 비중이 가장 큼
- prefill · 큰 B: 처리량 구간 → 원소 수에 비례
- 고르는 수 k는 radix select 시간에 작게 영향 (출력 쓰기 · 동점 처리) — 측정 격자에 k 축을 2점 이상 넣음

**연결할 곳**

- N13 경로: 새 op kind `topk` → 위 식, `calls` 1 (점수 · 선택이 한 커널이면 `idx_score`에 합치고 calls 2 — M3 방식)
- 일반 경로: casys 새 이름 집합 `_TOPK_KERNELS` → FLOP 대신 위 식으로 고정 시간 노드 (`duration_micros`) — overhead 직렬 노드가 아니라 층 안 노드로 둠

## 3.5 골라 읽기 attention (`sparse_attn`) · split 합치기

**어느 쪽이 병목인가** ([numbers](numbers.md) J절, query 1개 기준이라 B와 무관)

| 모델 · 층 | 모양 | 1바이트당 FLOP | H200 BF16 경계 206 대비 | 시간을 정하는 것 |
|---|---|---:|---|---|
| DSA (V3.2) | MQA · head 128 | 425 | 2배 위 | attention 연산 효율 |
| CSA (V4-Flash) | MQA · head 64 | 224 | 경계 근처 | 둘 다 |
| K3.1 DSA 층 | MQA · head 96 · BF16 KV | 181 | 경계 근처 | 둘 다 |
| QSA (Qwen3.8) | GQA · q 24 / KV 2 | 12 | 17분의 1 | 골라 읽기 효율 η_g |
| MSA (M3) | GQA · q 64 / KV 4 | 16 | 13분의 1 | 골라 읽기 효율 η_g |

- MQA형은 head가 많아 줄 1개로 계산을 많이 함 → **gather 효율보다 attention tile 효율 · split이 중요**. FP8 attention 커널이면 경계가 412로 올라가 메모리 쪽으로 이동
- GQA형은 줄당 계산이 적어 **gather 실효 대역폭이 곧 시간**

**바이트**

- `kv_gather` = (k_eff ÷ r) · ⌈r·kv_row ÷ G⌉ · G (r 연속 줄, [02](02-op-model.md) 2.4 (b)) ÷ η_g로 시간 계산
- `select_r` = 위치 4 B × k, 위치 → 물리 주소 변환(page table) 바이트
- CSA: 창 W줄은 연속 읽기 (`kv_stream`)

**계산 효율**

- query 1개당 행 = q·n_h (MQA, DSA 128 · CSA 64), 열 = k_eff → `select_plan`의 tile 채움 식 그대로 사용
- split-KV: B가 작으면 k_eff를 SM 여러 개에 나눔 → 부분 출력(FP32) 왕복 + 합치기 커널
  - DSA B 1 · 128K 엔진 규칙(FlashMLA 스케줄러)대로면 부분 출력 왕복 16.8 MB — 골라 읽기 1.34 MB의 12배 ([numbers](numbers.md) A절)
  - B 64 · 32K는 split 없음 (0 B) → **B 작을 때만 큰 항** — `split_policy` 스위치로 `search` · `engine_rule` 비교 ([02](02-op-model.md) 2.4 (g))

## 3.6 쓰기 · 압축

| 구조 | 스텝마다 쓰는 것 | m스텝마다 하는 것 |
|---|---|---|
| DSA | KV 1줄 (656 B) + 색인 키 1줄 (132 B) | — |
| CSA | 창 1줄 (ring 덮어쓰기) + 압축기 state 1줄 (FP32 kv · score, KV 압축기 · 색인 압축기) | 4토큰마다 state 8줄 가중합 → 압축 엔트리 1줄 + 색인 키 1줄 |
| HCA | 창 1줄 + 압축기 state 1줄 | 128토큰마다 엔트리 1줄 |
| QSA | KV 1줄 (2,048 B) | 4토큰마다 블록 키 1줄 (256 B) |
| MSA | KV 1줄 + 색인 키 1줄 (BF16) | — |

- decode는 m스텝 평균으로 씀 (장부와 같음). prefill은 chunk 안 엔트리 수 ⌊(a..b) ÷ m⌋를 정확히 셈
- 대부분 앞 투영 · 정규화 커널에 합쳐짐 → `calls` 0으로 두고 바이트만 셈 (엔진별 확인)

## 3.7 저장량

| 구조 | 토큰당 (층 1개) | 요청당 고정 (층 1개) |
|---|---|---|
| DSA | kv_row + idx_row (656 + 132 B) | 0 |
| CSA | (엔트리 584 + 색인 키 132) ÷ 4 | 창 128 × 584 B + 압축기 ring (KV · 색인, FP32) |
| HCA | 엔트리 584 ÷ 128 | 창 128 × 584 B + 압축기 ring |
| 창만 있는 층 | 0 | 창 128 × 584 B |
| QSA | kv_row + 블록 키 ÷ 4 (2,048 + 64 B) | 0 |
| MSA | KV + 색인 키 (BF16 고정) | 0 |

- 모델 전체 ([numbers](numbers.md) B절): DSA 48.07 KB/토큰 (현재 sim 35.14 KB — 색인 키 · scale 누락, 73%), CSA + HCA 3.85 KB/토큰 + 요청당 15.42 MB (= KV 4,005토큰 분량)
- 저장 형식은 엔진 설정 따름 — 색인 키 FP8 · FP4, KV FP8 scale 포함 여부를 config에서 읽음 (M3 색인 캐시 dtype 문제와 같은 종류, 3.11절)
- sparse 층은 KV를 지우지 않음 → admission · 선점 · P/D 전송 크기는 dense와 같은 토큰 수 기준 (CSA만 압축률만큼 작음)

## 3.8 배치 길이 — 요청별 합

- 꺾인 항: min(T/m, k), min(T, W) → mean-field는 짧은 요청도 k줄을 읽는다고 셈 ([numbers](numbers.md) D절)
  - 512 문맥 8개 + 128K 1개: 실제 6,144줄, mean-field 18,432줄 (3배)
  - 문맥이 고른 배치(4K 32개)는 차이 없음 → 실험 워크로드가 섞인 길이일수록 중요
- 구현: 예전 V4 `entry_sums`를 일반화
  - `sparse_rows(rows, m, k, W)` → Σ min(⌊t/m⌋, k) + Σ min(t, W) (decode는 t = T_i + 1, prefill은 t = a..b 합 — 닫힌 식 `_sum_min_floor` · `_sum_min` 재사용)
  - 색인 점수는 Σ ⌊t/m⌋, top-k는 합 · max n
  - rectangle(Batch × Seq)로 나눠 바인딩, 4 단위 버킷, ET 캐시 tag (`_v4r…_k…`와 같은 형식)
- CUDA graph pad 행: V4처럼 "pad 행은 아무것도 안 읽음"으로 둘지, `STAGE_PAD_KV_FREE` 규칙을 따를지 공통 규칙과 맞춤 — `Extension_work/LLMServingSim_Structure_Analysis/07_M3구현_공통경로_이탈_검토.md` 체크리스트와 같은 원칙 (모델 효과와 정책 효과를 섞지 않음)

## 3.9 prefill

**색인 점수의 T² 항** ([numbers](numbers.md) F절)

| 모델 | 색인 FLOP / 토큰 | sparse attention FLOP / 토큰 | FLOP이 같아지는 위치 t* | prefill 길이 기준 (평균 위치 T/2) |
|---|---|---|---:|---:|
| DSA | 16,512 × t | 570 MFLOP | 3만 4,546 | 6만 9,092 |
| CSA 층 | 4,128 × t | 84 MFLOP | 2만 321 | 4만 642 |
| QSA 층 | 258 × t | 50 MFLOP | 19만 5,084 | 39만 168 |

- 색인은 위치마다 키 전부와 비교 → prefill 전체는 T²에 비례. sparse attention은 위치마다 고정
- DSA는 약 7만 토큰 prefill부터 색인 FLOP이 attention보다 많음. 색인이 FP8(2배 빠름)이면 시간 역전은 약 14만 토큰
- QSA는 색인 head 4개라 prefill 전체 기준 역전이 39만 토큰 — 최대 문맥(26만) 밖 → 모델마다 prefill 병목 위치가 다름

**sparse prefill의 attention**

- query마다 자기 k줄을 고름 → query 사이 재사용이 보장되지 않음 → KV 읽기 = Σ_query k_eff × 줄 (L2 재사용은 측정 파라미터)
- MQA형(DSA · CSA)은 계산이 병목이라 읽기 재사용보다 tensor 효율이 중요 — chunk 4K · head 128이면 행이 충분해 tile 채움이 높음
- top-k 행 = chunk 토큰 수 → 처리량 구간
- 짧은 문맥(T ≤ k)에서 엔진이 dense 경로로 바꾸는지 확인 필요 — 바꾸면 그 구간은 dense 식

**chunked prefill과 섞임**

- 한 스텝에 prefill chunk와 decode 행이 같이 있으면 `idx_score` · `topk` · `sparse_attn`을 decode 묶음 · prefill 묶음으로 따로 둠 (커널 호출이 나뉘는 엔진 기준) — M3 `m3_step_shape` 방식

## 3.10 추측 디코딩 verify

- verify query 1 + K개가 각자 고름 → 읽는 줄 = 합집합 ≈ k · (1 + K · (1 − ρ)) ([numbers](numbers.md) H절)
  - DSA K 3: ρ 1 → 1.34 MB, ρ 0.5 → 3.36 MB, ρ 0 → 5.37 MB (층 1개 · 요청 1개)
- ρ(이웃 query 선택이 겹치는 비율)는 측정 전까지 범위로 둠 → 결과를 ρ 0 · 1 양끝으로 같이 보고
- 색인 점수 · top-k도 1 + K행 → 행 수 늘어남 (top-k는 B 작을 때 지연이 같아 거의 공짜, 클 때 비례)
- M3 현재: attention kv = query당 평균 선택 수 × `query_tiles` — 합집합 개념 없음 → `sparse_selection_overlap` 추가 (3.11절)
- DSA 계열 MTP(V3.2 MTP 1층)도 같은 식 — draft 층 attention이 sparse인지 dense인지 엔진 확인

## 3.11 기존 M3 MSA 구현 다듬기

| # | 할 것 | 위치 | 효과 |
|---|---|---|---|
| 1 | 선택 비용을 3.4절 top-k 식으로 (행 = B·q·KV head, 후보 = 블록 수) — 지금 `vector_cost`는 병렬도 하한 없음 | `minimax_m3_stage.price_m3_operations` `sparse_index` 분기 | B 작을 때 선택 지연 |
| 2 | 색인 캐시 바이트를 BF16 고정으로 (KV dtype과 분리) | `minimax_m3_memory.kv_bytes_per_token`, `minimax_m3.py` `index_cache_append` · `sparse_index` `kv_bytes` | FP8 KV에서 토큰당 저장 24% 과소 해소 ([numbers](numbers.md) I절) |
| 3 | `selected_context()`를 요청별 합으로 | `minimax_m3.py` (지금 대표 kv에 적용) | 섞인 길이 배치 |
| 4 | verify 합집합 ρ | `minimax_m3.py` attention `kv` | EAGLE-3 verify |
| 5 | eager 태그 + `eager_launch_us_per_call` | 그래프 · `price_m3_operations` | Hopper에서 graph 밖 커널 launch |
| 6 | 선택 블록 읽기 `kv_gather` 분류 (η_g, 128토큰이라 기본 1.0) | attention 분기 | 결과 분해 · 다른 구조와 같은 틀 |

- 1 · 3 · 4는 결과가 바뀜 → M3 기존 결과(EAGLE-3 보고서 67개 점)와 ON/OFF 비교 필요. 2 · 5 · 6은 BF16 KV · 기본값에서 결과 불변

## 3.12 KV 계층과 연결 (후순위)

- sparse는 스텝마다 k줄만 읽음 → 전체 KV를 CPU · CXL에 두고 자주 쓰는 줄만 HBM에 두는 배치가 가능 ([기준 보고서](../sparse-hybrid-hw-report-v2-refined.md) 2.1절, [HiSparse 정리](../references/paper-hisparse-claude.md))
- 시뮬레이터에는 CPU KV offload(MEM_LOAD · MEM_STORE 노드, ASTRA `remote_mem`)와 KVBM 경로가 있음 → 스텝마다 **놓친 줄 × 줄 바이트 × 층**을 MEM_LOAD로 추가하는 형태로 연결 가능
- 놓치는 비율은 선택 위치의 시간 상관(이번 스텝 선택이 다음 스텝에 얼마나 남는가)에 달림 → 실제 실행에서 선택 위치를 기록해 얻어야 함 (3.10절 ρ와 같은 기록으로 같이 얻음)
