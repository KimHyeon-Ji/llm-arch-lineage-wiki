# GDN + QSA — Qwen3.8-Flash-Next

> **hybrid(GDN 36층)와 블록 sparse(QSA 12층)를 같이 가진 모델. 요청이 적으면 가중치, 많으면 GDN state 왕복과 QSA 골라 읽기가 주된 비용. 지금의 Qwen3.5 근사로는 두 방향 오차(긴 문맥 과대 · 많은 요청 과소)가 겹침.**

- 차원 출처: [dataflow-claude/models/qsa-qwen38](../../dataflow-claude/models/qsa-qwen38/) (config 식) · GDN 층 식은 [gdn-qwen36](../../dataflow-claude/models/gdn-qwen36/) (참조 구현 검증)과 같음
- 수치: [numbers.md](../numbers.md) K · B · C · G절

## 1. 구조

| 층 종류 | 층 수 | attention | 요청별 데이터 |
|---|---:|---|---|
| GDN | 36 | Gated DeltaNet — q · k head 16, v head 48 × 128, conv 4탭 (채널 10,240) | state 3.15 MB + conv state 61 KB (층 · 요청당) |
| QSA | 12 | GQA (q 24 / KV 2 · head 256 · 출력 gate) + 4토큰 블록 색인(head 4 × 128) top-k 512블록 | KV 2,048 B/토큰 + 블록 키 256 B/4토큰 |

- 3 GDN + 1 QSA 반복 · hidden 2,560 · MoE routed 512 중 10 + shared 1 (BF16)
- hyper-connection · PLE 투영 · n-gram 임베딩 표(host 메모리, 스텝마다 B × 128 × 160 × 2 B를 GPU로)는 attention 밖 — 5절에 메모

## 2. 층 종류별 op (decode)

| 층 | op | kind | 바이트 (요청 1개) | 연산기 |
|---|---|---|---|---|
| GDN | 입력 투영 (qkv · z · β · a) | `gemm` | 가중치 84.4 MB | BF16 |
| GDN | 짧은 합성곱 | `conv_update` | `conv_r` · `conv_w` 각 61 KB | 벡터 |
| GDN | state 갱신 | `state_update` | `state_r` · `state_w` 각 3.15 MB | CUDA core FP32 |
| GDN | gate 정규화 · 출력 투영 | `gated_norm` · `gemm` | 가중치 31.5 MB | 벡터 · BF16 |
| QSA | q · gate · KV 투영 | `gemm` | 가중치 68.2 MB | BF16 |
| QSA | 색인 q · k 투영 | `gemm` | 가중치 3.3 MB | BF16 |
| QSA | KV · 블록 키 쓰기 | `cache_write` | `kv_w` 2,048 B · `idx_w` 64 B (평균) | — |
| QSA | 블록 점수 | `idx_score` | `idx_r` 256·T/4 · `select_w` 4·T/4 | BF16 (head 4 — 메모리 병목) |
| QSA | top-k 블록 | `topk` | `select_r` 4·T/4 | 선택 (행 B, n = T/4, k 512) |
| QSA | 블록 attention | `sparse_attn` | `kv_gather` 2,048·min(T, 2,048) (4줄씩 연속) | BF16 (1바이트당 12 FLOP — 메모리 병목) |
| QSA | 출력 gate · 투영 | `gated_norm` · `gemm` | 가중치 31.5 MB | 벡터 · BF16 |

**이론 하한으로 본 비중** ([numbers](../numbers.md) K절)

- **B 1 · 128K**: GDN 층 25.5 µs 중 입력 투영 17.6 · state 1.3, QSA 층 24.1 µs 중 투영 14.2 · 블록 점수 1.8 · attention 0.9
- **B 64 · 32K**: **GDN 층 112.4 µs 중 state 갱신 84.9 (76%)**, QSA 층 107.5 µs 중 블록 attention 56.0 · 블록 점수 28.4
  - GDN 층의 B* = 18 (state 왕복 = 층 가중치) → 요청 18개부터 state가 GDN 층의 주된 비용 ([numbers](../numbers.md) G절)
  - QSA attention은 GQA라 골라 읽기 효율 η_g가 곧 시간 — 4토큰 연속이라 크기 효율은 높지만 블록 512개가 흩어짐

## 3. 저장량

| 항목 | 장부 | 현재 sim |
|---|---:|---:|
| 토큰당 | 25.34 KB (QSA 12층 × (2,048 + 64) B) | 24.58 KB (블록 키 없음) |
| 요청당 고정 | 115.46 MB (GDN 36층 × (state 3.15 MB + conv 61 KB)) | 0 |
| 고정분 = KV 몇 토큰 | 4,556 | — |
| 2K · 8K · 32K 요청 저장 비 | — | 30% · 62% · 85% |

## 4. 현재 시뮬레이터와의 차이

- Qwen3.5 방식 적용 시: GDN 36층 = 4토큰 창 attention, QSA 12층 = full attention (전부 읽음)
- 요청별 데이터 이동 (현재 ÷ 장부): **8.43배** (B 1 · 128K, QSA 전부 읽기) → 2.63배 (B 64 · 32K) → **0.70배** (B 256 · 8K, GDN state 누락) ([numbers](../numbers.md) C절)
- GDN 층 투영도 full 층 모양으로 셈 → 가중치 바이트가 다름 (Qwen3.6 예: 63%)

## 5. 시뮬레이터에 넣는 방법

**경로: N13 어댑터** — Qwen3 dense가 이미 N13(`minimax_stage` + STAGE `qwen3_work.py`)으로 돌고, GQA attention 비용도 N13 식 ([06](../06-plan.md) 6.1)

1. STAGE `models/qwen_hybrid_work.py` (M3 그래프 구조를 따름)
   - 층마다 config 층 목록으로 GDN · QSA 분기
   - GDN: `gemm` 입력 투영 → `conv_update` → `state_update` → `gated_norm` → `gemm` 출력 (prefill 행은 `chunk_scan`)
   - QSA: `gemm` → `cache_write` → `sparse_index`(블록 점수 + top-k, M3 op 재사용, 블록 크기 4) → `attention`(kv = 요청별 Σmin(T, 2,048), `kv_gather` 분류) → gate → `gemm`
2. 비용: `price_m3_operations`에 `state_update` · `conv_update` · `chunk_scan` · `topk` 분기 추가 ([02](../02-op-model.md) 2.4 (c)~(e))
3. 메모리: `memory_model`에 Qwen hybrid 분기 — 토큰당 QSA 층 (KV + 블록 키 ÷ 4), `request_state_bytes` = GDN 층 state + conv
4. config: HF config의 층 목록 · linear head 수(16 · 48) · conv 크기 · `mamba_ssm_dtype` · 색인 키(head 4 · 128 · 블록 4 · 예산 2,048) — 키 이름은 HF config 그대로 두고 어댑터에서 해석 (M3 방식)
5. n-gram 표 조회: 스텝마다 host → GPU B × 41 KB — CPU offload 경로의 MEM_LOAD로 넣을 수 있음 (크기가 작아 후순위)

## 6. 확인할 것

- QSA 블록 키 형식(BF16 256 B는 배포 선택으로 가정) · 블록 점수 커널이 GEMM인지 GEMV형인지
- GDN state 풀 방식 (같은 풀 · 따로 예약) — admission 상한이 바뀜 ([04](../04-hybrid.md) 4.7절)
- prefix cache snapshot 정책 — 같은 시스템 프롬프트를 쓰는 워크로드에서 적중률 차이
- Qwen3.5-122B(시뮬레이터에 있는 config)로 먼저 검증하고 같은 어댑터에 QSA만 더하는 순서가 안전 — InferenceX `qwen3.5` 레시피 · token-position decode 실험 폴더가 검증 자료 후보
