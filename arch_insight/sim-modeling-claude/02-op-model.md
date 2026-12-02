# 02. 공통 모델링 틀 — attention을 op 사슬로

> **attention 노드 1개를 엔진 커널 단위 op 여러 개로 나누고, op마다 "데이터 종류별 바이트 · 접근 모양 · 연산기 · 병렬 행 수"를 적음. 시간식은 op 종류별로 다르게 두되, roofline + 고정 비용이라는 시뮬레이터 구조는 그대로 유지함.**

- MoE를 router · expand · expert GEMM · finalize로 나눈 M3 그래프와 같은 방식 — attention도 같은 수준으로 쪼갬
- 이 문서의 식은 [tools/sim_terms.py](tools/sim_terms.py) `ops_layer()`와 같고, decode 바이트는 dataflow 장부와 전 항목 일치 ([numbers.md](numbers.md) A절)

---

## 2.1 원칙

1. **op 하나 = 엔진 커널 하나.** 커널 경계를 넘는 값은 HBM을 오감 — 점수 · 선택 위치 · split 부분 출력 · chunk state처럼 attention 안에서 생기는 이동도 op 사이 바이트로 드러남
2. **바이트를 데이터 종류 · 접근 모양별로 적음.** 가중치 · KV 연속 · KV 골라 읽기 · 색인 키 · state · 커널 사이 값을 따로 셈 → 종류마다 다른 실효 대역폭을 씀
3. **FLOP을 연산기별로 적음.** tensor core(FP4 · FP8 · BF16) · CUDA core FP32 · 비교/선택을 구분 → 피크 하나로 나누지 않음
4. **병렬 행 수를 적음.** 독립 작업 단위 수(요청 × head × tile 등)가 SM 수보다 적으면 대역폭 · 연산기를 다 못 씀 — B 1 decode의 top-k · state 갱신이 대표 사례
5. **배치 작업량은 요청별 합으로 셈.** min(T, k)처럼 꺾인 식은 대표 길이 하나에 적용하지 않음
6. **저장량과 읽는 양을 나눔.** sparse는 읽는 양만, hybrid는 저장 구조 자체를 바꿈 — 메모리 모델 식과 op 바이트를 따로 관리
7. **장부와 대조함.** op 바이트 · FLOP을 dataflow 장부(B · T 격자)와 맞춘 뒤에 효율 · 고정 비용을 붙임 — 구조 오차와 보정 오차를 섞지 않음

## 2.2 op 종류

| kind | 하는 일 | 주요 바이트 | 연산기 | 병렬 행 | 쓰는 구조 |
|---|---|---|---|---|---|
| `gemm` | 가중치 투영 (q · KV · 색인 · gate · 출력) | 가중치 연속 + 활성값 | tensor (가중치 dtype) | M 행 tile × N tile | 전부 |
| `attn_dense` | 연속 KV attention | KV 연속 | tensor + 벡터(softmax) | B × KV head × query tile × split | full · 최근 창 · HCA |
| `cache_write` | KV · 색인 키 · 블록 키 1줄 쓰기 (끝에 추가 · ring 덮어쓰기) | 쓰기 | 메모리 | B | 전부 |
| `compress` | 압축기 state 1줄 쓰기, m토큰마다 2m줄 가중합 → 엔트리 1줄 | 압축기 state | 벡터 | B × 폭 | CSA · HCA |
| `idx_score` | 색인 q × 색인 키 전부 → (ReLU · head 가중합) 점수 | 색인 키 연속 + 점수 쓰기 | tensor (FP8 등) | B × 키 tile | DSA · CSA · QSA · MSA |
| `topk` | 점수에서 상위 k 위치 | 점수 읽기 (여러 번 통과) + 위치 쓰기 | 비교 · 선택 (CUDA core, 정수) | 행 = 독립 선택 문제 수 | sparse 전부 |
| `sparse_attn` | 고른 줄 gather + QK · softmax · PV | KV 골라 읽기 + 위치 · 주소 변환 | tensor + 벡터 | B × split | sparse 전부 |
| `combine` | split 부분 출력 합치기 | 부분 출력 FP32 왕복 | 벡터 | B × head | split-KV 쓸 때 |
| `conv_update` | 짧은 합성곱 + conv state 한 칸 밀기 | conv state 왕복 | 벡터 | B × 채널 | GDN · KDA |
| `state_update` | 감쇠 · 기억 읽기 · delta 기록 · 출력 읽기 (한 커널) | state 읽기 + 쓰기 | CUDA core FP32 (GEMV · 원소별) | B × state head × V tile | GDN · KDA (decode) |
| `chunk_scan` | prefill chunk 단위 delta rule | chunk state h 왕복 + 중간값 | tensor BF16 (작은 GEMM) | B × head × chunk | GDN · KDA (prefill) |
| `gated_norm` | head RMSNorm × gate | 활성값 | 벡터 | B × head | GDN · KDA · gate 있는 attention |

## 2.3 op 기술자 필드

STAGE 그래프(구조)가 만들고 serving 쪽 비용 모델이 시간을 붙이는 경계는 M3와 같게 둠.

```python
dict(kind='sparse_attn', name='layer7.attn', category='attention',
     phase='decode',                        # decode | prefill | verify
     shape=dict(batch=B, query_tokens=q, heads=128, kv_heads=1, d_qk=576, d_v=512),
     work=dict(selected_rows=SEL,           # 요청별 합 (2.6절)
               row_bytes=656, run_rows=1,   # 줄 크기 · 연속 줄 수 (블록 선택이면 블록 크기)
               full_rows=T_SUM),            # 저장된 줄 수 (관측용)
     bytes={'kv_gather': SEL*656, 'select_r': 4*SEL, 'act_r': ..., 'act_w': ...},
     flops={'tensor_bf16': 2*B*q*128*(576+512)*k_eff},
     parallel=dict(units=B*splits),         # SM 점유 계산용 독립 작업 수
     depends=['layer7.topk'], calls=1, eager=False)
```

| 필드 | 값 | 쓰임 |
|---|---|---|
| `bytes` 키 | `weight` · `kv_stream` · `kv_gather` · `kv_w` · `idx_r` · `idx_w` · `select_r` · `select_w` · `state_r` · `state_w` · `conv_r` · `conv_w` · `cst_r` · `cst_w` · `split_r` · `split_w` · `act_r` · `act_w` · `meta` | 종류별 실효 대역폭 · 장부 대조 · 결과 분해 |
| `flops` 키 | `tensor_fp4` · `tensor_fp8` · `tensor_bf16` · `simt_fp32` · `select` | 연산기별 피크 |
| `parallel.units` | 독립 작업 수 | `MemoryService` active fraction · tile 점유 |
| `work.row_bytes` · `run_rows` | gather 단위 | gather 효율 |
| `depends` · `calls` · `eager` | 앞 op · 커널 수 · CUDA graph 밖 실행 | 직렬 사슬 · gap · host launch |

- `bytes` 키 이름은 [numbers.md](numbers.md) A절 대조 키와 같음 → 그래프만 만들어도 장부 대조 테스트 가능
- 일반 CSV 경로에 넣을 때는 노드 이름 집합(casys `_ATTN_KERNELS` 등)이 이 분류 역할을 함 — 새 이름 집합 `_TOPK_KERNELS` · `_GATHER_ATTN_KERNELS` · `_STATE_KERNELS` 필요 ([06](06-plan.md) 6.1)

## 2.4 op 종류별 시간 식

공통: **t_op = max(t_연산, t_메모리) + 고정 비용**, 스텝 = Σ t_op + gap + 직렬 overhead (현재 구조 그대로).

- t_메모리 = Σ_종류 `MemoryService(BW × η_종류).time_ns(바이트_종류, a)` — N13 `gpu_work_model.MemoryService` 그대로 (유한 작업 포화 · issue 한계 포함)
- a (active fraction) = min(1, `parallel.units` ÷ SM 수) — tile 점유와 같은 정의
- η_종류: 가중치 `weight_stream_efficiency` · KV/색인 키 `kv_stream_efficiency` · state `state_stream_efficiency`(신규, 기본값 = KV 효율) · 골라 읽기 = KV 효율 × η_g (아래 b)

### (a) 연속 읽기 — 가중치 · 색인 키 · 최근 창 · HCA 엔트리

- 지금 식 그대로. 색인 키는 형식별 바이트(FP8 + scale 132 B, FP4 + scale 68 B 등)를 줄 크기로 씀

### (b) 골라 읽기 — top-k가 고른 KV 줄

- 고른 줄 N_sel개가 r줄씩 이어져 있고 줄 크기가 s일 때, 이어진 묶음 하나는 ⌈r·s ÷ G⌉·G 바이트를 옮김 (G = HBM 접근 단위, 기본 64 B)
- **실효 바이트 = (N_sel ÷ r) · ⌈r·s ÷ G⌉ · G**, 크기 효율 η_size = r·s ÷ (⌈r·s/G⌉·G)
- 주소가 앞 op(top-k) 결과에 달려 있어 동시에 띄울 수 있는 요청 수가 줄어듦 → 측정한 η_g(줄 크기 · 묶음 크기의 함수)를 대역폭에 곱함
- 덧붙는 바이트: 선택 위치 읽기 4 B × N_sel, 위치 → 물리 주소 변환 (page table 조회 — 엔진에 따라 별도 커널)

| 구조 | 줄 단위 | s (줄 크기) | r (연속 줄) | η_size (G 64 B) |
|---|---|---|---|---|
| DSA (V3.2 · K3.1) | 토큰 | 656 B (FP8) · 1,152 B (BF16) | 1 | 93% · 100% |
| CSA (V4-Flash) | 압축 엔트리 | 584 B | 1 | 91% |
| QSA (Qwen3.8) | 4토큰 블록 | K 또는 V, head당 512 B | 4 | 100% |
| MSA (M3) | 128토큰 블록 | head당 256 B (BF16) | 128 | 100% |

- 크기 효율만으로는 토큰 단위 gather 차이가 작음 → 차이의 대부분은 η_g(의존 주소 · 동시성)에서 나옴 → **마이크로벤치로 정함** ([06](06-plan.md) 6.4)

### (c) top-k — 행이 적으면 지연, 많으면 처리량

- 입력: 행 R (독립 선택 문제 수), 행당 후보 n, 고르는 수 k
  - DSA · CSA · QSA: R = B × q (head 점수를 합친 뒤 고름), MSA: R = B × q × KV head
- 행 하나를 CTA 1개가 맡을 때 처리 시간 **τ(n) = τ₀ + n ÷ r_cta** (r_cta는 radix 통과 횟수까지 포함한 측정값)
- 행 R개를 SM N개에 나눔 (SM당 동시 CTA c): **t_topk = ⌈R ÷ (N·c)⌉ · τ(n)**
  - R ≪ N (B 1 decode): 한 줄의 지연 τ(n)이 시간을 정함 — 문맥 길이에 비례, 요청 수와 무관
  - R ≫ N (큰 B · prefill): 전체 원소 R·n ÷ (N·c·r_cta)에 비례
- 행 분할: R < N이면 행을 s조각으로 나눠 조각마다 top-k → 후보 s·k개를 합침
  - τ_split(n, s) = τ₀ + n ÷ (s·r_cta) + τ_merge(s·k), s는 시간이 가장 짧은 값 — split-KV 탐색(`select_plan`)과 같은 방식
- 점수가 SMEM에 다 안 들어가면(대략 행당 5만 개 이상) 통과마다 L2 · HBM에서 다시 읽음 → 메모리 하한 R·n·4 B·통과 수 ÷ BW를 같이 봄
- 파라미터 τ₀ · r_cta · c · 분할 정책은 엔진 커널 측정으로 정함. 예전 V4의 15 µs(B 1)는 τ(n) 한 점으로만 씀

### (d) state 갱신 — linear 층 decode

- 바이트: 요청마다 state 읽기 S + 쓰기 S, S = head · d_k · d_v · state 바이트 (FP32 = 4)
- FLOP (CUDA core FP32): head당 약 7·d_k·d_v (감쇠 1 + 기억 읽기 2 + delta 기록 2 + 출력 읽기 2), + O(d) 항
- 1바이트당 0.9 FLOP 미만 → H200(FP32 67 TFLOP/s ÷ 4.8 TB/s ≈ 14 FLOP/B) 기준 메모리 읽기가 시간을 정함
- 병렬 행 = B × head × ⌈d_v ÷ V tile⌉ → B 1 · head 48이면 SM 132개 중 일부만 씀 → `MemoryService` active fraction이 그대로 반영
- KDA는 감쇠가 채널별일 뿐 같은 식 (head 96 → state 2배)

### (e) chunk scan — linear 층 prefill

chunk 크기 C(기본 64) · head 하나 · chunk 하나에서 (fla `chunk_gated_delta_rule` 구조):

| 단계 | GEMM | FLOP |
|---|---|---|
| A = β·K·Kᵀ, W = A⁻¹·(βK), O_intra 점수 Q·Kᵀ | C × C × d_k, 3회 | 6·C²·d_k |
| U = A⁻¹·(βV), O_intra = (QKᵀ ⊙ mask)·V′ | C × C × d_v, 2회 | 4·C²·d_v |
| V′ = U − W·Sᵀ, O_inter = Q·S, S ← S·감쇠 + Kᵀ·V′ | C × d_k × d_v, 3회 | 6·C·d_k·d_v |
| (I + A)⁻¹ 삼각 풀이 | — | 약 (2/3)·C³ |

- **토큰 · head당 FLOP ≈ 6·d_k·d_v + C·(6·d_k + 4·d_v) + (2/3)·C²** — 투영 GEMM의 2~4% ([numbers](numbers.md) F절)
- 바이트: chunk 경계 state h를 chunk마다 HBM에 쓰고 출력 커널이 다시 읽음 → **2 · (T ÷ C) · head · d_k · d_v · h 바이트** (h = 입력 dtype, BF16 가정 — 구현 확인 필요)
  - Qwen3.6-27B 8K prefill: 층당 h 왕복 403 MB — 그 층 가중치(232 MB)보다 큼
- + 중간값 w · u · v′ (T × head × (d_k + 2·d_v) × 2 B), 시작 state 읽기 · 마지막 state 쓰기 (각 S)
- chunk GEMM은 M = C(64) 크기라 tile 채움이 낮음 → `gemm_efficiency`에 C를 행 수로 넣어 계산

### (f) 쓰기 · 압축

- `cache_write`: 바이트 시간 + 커널 1개 (대부분 앞 커널에 합쳐짐 — 엔진별 `calls` 0 또는 1)
- `compress` (CSA m = 4 · HCA m = 128): 토큰마다 1줄 쓰기, m토큰마다 2m줄 읽기 → decode는 스텝 평균(1/m)으로 씀
  - 요청이 적으면 m스텝 중 1번 몰아서 함 → B 1에서 스텝 시간이 m 주기로 출렁임. 평균으로 두고 주기는 관측 항목으로만 남김

### (g) split 합치기

- 부분 출력 = 4 · B · head · split · (d_v + 1) 바이트를 쓰고 다시 읽음
- split 수 정책을 스위치로 둠: `search`(지금 `select_plan` — 시간 최소) · `engine_rule`(FlashMLA 스케줄러 규칙 — dataflow `buildlib.flashmla_sched`와 같음)
- DSA B 1 · 128K: 규칙대로면 부분 출력 왕복 16.8 MB > 골라 읽기 1.34 MB ([numbers](numbers.md) A절) → 정책 차이가 B 작을 때 큼

## 2.5 직렬 의존 · 커널 수

```mermaid
flowchart LR
  subgraph S[sparse 층]
    P[gemm 투영] --> IP[gemm 색인 투영] --> IW[cache_write 색인 키]
    IP --> SC[idx_score] --> TK[topk] --> SA[sparse_attn] --> CB[combine] --> O[gemm 출력]
    P --> KW[cache_write KV] --> SA
  end
  subgraph H[hybrid linear 층]
    P2[gemm 입력 투영] --> CV[conv_update] --> SU[state_update] --> GN[gated_norm] --> O2[gemm 출력]
  end
```

- 같은 GPU의 COMP 노드는 한 번에 하나씩 실행된다고 보는 것이 안전 (ASTRA 자원 검사) → sparse 사슬의 직렬성은 노드 합으로 반영됨
- 의존을 정확히 적어야 하는 곳은 통신(TP all-reduce · EP all-to-all)과 겹칠 수 있는 구간뿐
- **커널 수**: sparse 층은 MLA 대비 색인 투영 · 색인 점수 · top-k · (위치 변환) · combine이 늘고, linear 층은 conv · state · gate 커널이 따로 있음
  - N13 경로: `graph_gap_us_per_call × calls` — op마다 `calls`를 정확히 적으면 됨
  - 일반 경로: launch 잔차를 층 종류별 커널 수 비로 늘림 (예전 `_v4_launch_ratio`와 같은 방식)
- **eager 커널** (CUDA graph 밖): 커널마다 host launch 비용 → 신규 키 `eager_launch_us_per_call` × eager 커널 수를 직렬 overhead로 더함

## 2.6 배치 → 숫자: 요청별 합

op 작업량을 요청마다 계산해 더한 뒤, 템플릿 rectangle(Batch × Seq)로 나눈 값을 바인딩함 — 예전 V4 `entry_sums` 방식.

| op | 요청 i의 양 (decode, 문맥 T_i) | prefill chunk (위치 a..b) | 문맥에 선형? |
|---|---|---|---|
| `attn_dense` (full) | T_i | Σ_t t | 예 — mean-field로 충분 |
| 최근 창 · HCA | min(T_i, W) · T_i/128 + min(T_i, W) | Σ_t min(t, W) 등 | 창은 아님 |
| `idx_score` | T_i ÷ m (m = 압축 · 블록 크기, DSA는 1) | Σ_t ⌊t/m⌋ | 예 |
| `topk` | 행 1개, n = T_i/m | 행 (b − a + 1)개 | 처리량은 합, **지연은 max n** |
| `sparse_attn` | min(T_i/m, k) (+ 창) | Σ_t min(⌊t/m⌋, k) | **아님 — 합 필요** |
| `state_update` | 1 | — | 문맥 무관 (요청 수) |
| `chunk_scan` | — | ⌈q_i ÷ C⌉ chunk | 요청마다 올림 |

- mean-field(`_varlen_mean_shape`)를 꺾인 식에 쓰면 섞인 배치에서 1.33~3.00배 과대 ([numbers](numbers.md) D절)
- 구현: `batch.prefill_q_list` · `prefill_k_list` · `decode_k_list`로 합을 구함 (V4 `batch_rows`) → 값마다 4 · 256 단위 버킷 → **ET 캐시 key tag에 넣음** (빠지면 이전 ET 재사용으로 조용히 틀림)
- top-k는 합(처리량) · max n(지연) 두 값을 같이 tag에 넣음

## 2.7 단계별 차이

| op | decode | prefill chunk | 혼합 배치 | verify (1 + K) |
|---|---|---|---|---|
| `idx_score` | q 1, 키 T/m | q = chunk, causal (키 수가 위치마다 다름) | decode 행 · prefill 행을 한 op로 (행 합) | q = 1 + K |
| `topk` | 행 B | 행 = chunk 토큰 수 — 처리량 구간 | 행 합 | 행 B·(1 + K) |
| `sparse_attn` | 행마다 k줄 | query마다 k줄 — query 사이 재사용 거의 없음 (계산이 병목) | 따로 두 op | 합집합 k·(1 + K·(1 − ρ)) ([03](03-sparse.md) 10절) |
| `state_update` / `chunk_scan` | recurrent 커널 | chunk 커널 (h 왕복) | **커널이 달라 op 2개** (decode 행 · prefill 행) | 위치마다 state 저장 또는 다시 계산 ([04](04-hybrid.md) 6절) |
| `conv_update` | state 왕복 | 합성곱 T토큰 + 마지막 state 쓰기 | op 2개 | 1 + K 위치 |

- M3도 decode · prefill 묶음을 따로 바인딩함 (`m3_step_shape`) → 같은 원칙을 sparse · hybrid 전부에 적용

## 2.8 저장량 모델

| 항목 | 식 | 시뮬레이터 자리 |
|---|---|---|
| 토큰당 | Σ_층 종류 (층 수 × 줄 바이트): full · MLA = KV 줄, DSA = KV 줄 + 색인 키 줄, CSA = (엔트리 + 색인 키) ÷ 4, HCA = 엔트리 ÷ 128, QSA = KV 줄 + 블록 키 ÷ 4, MSA = KV + 색인 키(BF16), linear = 0 | `memory_model._target_kv` · `full_cluster_kv_bytes_per_token` |
| 요청당 고정 | linear 층: head·d_k·d_v·state 바이트 + 채널·(d_conv − 1)·2 B, 창 층: W × 엔트리, 압축기 ring | `request_state_bytes()` (이미 admission · 선점 · P/D 전송에 연결됨) |
| 일시 (스텝 동안) | verify state snapshot K × S, prefill chunk h · 중간값 | KV 풀 밖 활성값 예산 — `max_num_batched_tokens` 상한 판단에만 |
| prefix cache | 토큰당 바이트 + snapshot당 state | `RadixCache(kv_size=…)` + snapshot 수 ([04](04-hybrid.md) 8절) |

- TP: KV head 수 · state head 수를 TP로 나눔, 나눠지지 않으면 복제 (M3 `rank_mapping`과 같은 규칙). MLA 계열 latent · 색인 키는 TP rank마다 복제, DP attention은 요청을 나눔
- 저장 형식(FP8 scale · 패딩)을 바이트에 포함 — 현재 MLA 경로는 FP8 scale 80 B를 빼서 12% 작게 셈 ([numbers](numbers.md) B절)

## 2.9 보정 파라미터 (신규)

| 키 | 뜻 | 기본값 · 선례 | 정하는 법 |
|---|---|---|---|
| `kv_gather_efficiency` | 골라 읽기 대역폭 배율 η_g (줄 크기 · 연속 줄 수의 표 또는 함수) | 1.0 | gather 마이크로벤치 |
| `gather_granularity_bytes` | HBM 접근 단위 G | 64 | 장치 사양 |
| `topk_fixed_us` · `topk_cta_rate` · `topk_ctas_per_sm` · `topk_split` | τ₀ · r_cta · c · 행 분할 정책 | V4 prior: B 1에서 15 µs | 엔진 top-k 커널 (R, n, k) 격자 측정 |
| `state_stream_efficiency` | state 왕복 대역폭 효율 | = `kv_stream_efficiency` | recurrent 커널 측정 |
| `linear_state_bytes` | state 원소 바이트 | config `mamba_ssm_dtype` (FP32 = 4) | config |
| `chunk_size` · `chunk_state_bytes` | C · h 바이트 | 64 · 2 | 엔진 코드 확인 |
| `sparse_selection_overlap` | verify 선택 겹침 ρ | 측정 전에는 0 · 1 양끝으로 범위 | 실제 실행에서 선택 위치 기록 |
| `split_policy` | split 수 정책 | `search` | 엔진 규칙 대조 |
| `eager_launch_us_per_call` | CUDA graph 밖 커널 host launch | 0 | nsys |
| `prefix_state_snapshot_tokens` | hybrid prefix cache snapshot 간격 | 끔 | 엔진 설정 |

- 새 키는 `calibration.KEYS` · profile schema · ET signature에 같이 넣음 ([06](06-plan.md) 6.6)
- 측정 전 기본값은 "기능을 꺼도 기존 결과와 같음"이 되도록 둠 (η 1.0, 신규 비용 0) — 단, 구조 변경(op 분리 · state 저장)은 기능 스위치로 켜고 끔
