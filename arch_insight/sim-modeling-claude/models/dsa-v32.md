# DSA — DeepSeek-V3.2

> **R1 MLA 경로에 색인 점수 · top-k · 골라 읽기 attention 노드를 더한 템플릿 하나로 표현 가능. 요청 수가 적으면 split 합치기와 top-k 지연이, 많으면 색인 키 읽기와 attention 계산 효율이 주된 비용.**

- 차원 출처: [dataflow-claude/models/dsa-v32](../../dataflow-claude/models/dsa-v32/) (참조 구현으로 HF 출력 검증됨)
- 수치: [numbers.md](../numbers.md) — K절(op 목록) · B절(저장량) · C절(현재 sim 차이) · A절(장부 대조)

## 1. 구조

| 항목 | 값 |
|---|---|
| 층 | 61 = dense FFN 3 + MoE 58, attention은 전부 DSA |
| MLA | hidden 7,168 · head 128 · q latent 1,536 · KV latent 512 + RoPE 64 · 흡수형 (decode · prefill 모두 latent 공간) |
| 색인 | head 64 × 128, FP8 + scale (132 B/토큰), 색인 q는 q latent에서 · 색인 k · head 가중치는 hidden에서 |
| 선택 | 토큰 단위 top-k 2,048 |
| KV | FP8 656 B/토큰 (512 FP8 + scale 16 B + RoPE 64 BF16) |
| MoE | routed 256 중 8 + shared 1 |

## 2. 층 1개 op (decode)

| op | kind | FLOP | 바이트 | 연산기 |
|---|---|---|---|---|
| q_a · kv_a 투영 | `gemm` | 2·B·7,168·2,112 | 가중치 15.1 MB | FP8 |
| q 업투영 | `gemm` | 2·B·1,536·128·192 | 가중치 37.7 MB | FP8 |
| W_UK 흡수 | `gemm` | 2·B·128·128·512 | 가중치 16.8 MB | BF16 |
| 색인 투영 (q · k · w) | `gemm` | 2·B·(1,536·64·128 + 7,168·128 + 7,168·64) | 가중치 15.3 MB (w는 FP32) | FP8 |
| KV · 색인 키 쓰기 | `cache_write` | — | `kv_w` 656·B · `idx_w` 132·B | — |
| 색인 점수 | `idx_score` | 2·B·64·128·T + 2·B·64·T | `idx_r` 132·B·T · `select_w` 4·B·T | FP8 |
| top-k | `topk` | 비교 | `select_r` 4·B·T · `select_w` 4·B·2,048 | 선택 (행 B, n = T) |
| 골라 읽기 attention | `sparse_attn` | 2·B·128·(576 + 512)·min(T, 2,048) | `kv_gather` 656·Σmin(T_i, 2,048) | BF16 (MQA) |
| split 합치기 | `combine` | 3·S·128·512 | `split_w` · `split_r` 4·S·128·513 각각 | FP32 (S = split 수, B 작을 때만) |
| W_UV 풀기 | `gemm` | 2·B·128·512·128 | 가중치 16.8 MB | BF16 |
| 출력 투영 | `gemm` | 2·B·16,384·7,168 | 가중치 117.4 MB | FP8 |

**이론 하한으로 본 비중** ([numbers](../numbers.md) K절, 효율 1.0 · top-k 지연 미포함)

- **B 1 · 128K** (층 53.7 µs): 출력 투영 24.5 · 색인 점수 3.7 · split 합치기 3.5 · 골라 읽기 attention 0.6
  - top-k는 바이트만 보면 0.1 µs. 실제 커널은 행 1개라 지연이 시간을 정함 — 예전 V4 prior(15 µs) 수준이면 층 시간의 2할 이상 → **측정 없이는 이 구간 결과를 믿기 어려움**
  - split 부분 출력 왕복(16.8 MB)이 고른 KV(1.34 MB)의 12배 → `split_policy` 결과 차이가 큼
- **B 64 · 32K** (층 150.3 µs): 색인 점수 59.4 · 골라 읽기 attention 36.9(계산 병목) · 출력 투영 25.1
  - attention은 1바이트당 425 FLOP (MQA head 128) → gather 효율보다 **attention tensor 효율**이 중요 ([03](../03-sparse.md) 3.5절)

## 3. 저장량

| 항목 | 장부 | 현재 sim |
|---|---:|---:|
| 토큰당 (61층) | 48.07 KB (KV 656 B + 색인 키 132 B, 층마다) | 35.14 KB (latent 576 B만) |
| 요청당 고정 | 0 | 0 |
| 요청 저장량 비 | — | 73% (문맥 무관) |

## 4. 현재 시뮬레이터와의 차이

- DSA 템플릿이 없어 R1 MLA 경로로 돌리면 전 층이 KV를 전부 읽음 → 요청별 데이터 이동이 장부의 4.05배(B 1 · 128K) · 3.33배(B 64 · 32K) · 1.95배(B 256 · 8K)
- 색인 키 저장 · 읽기 · top-k · split 합치기 없음
- 저장량 73% → admission이 낙관적

## 5. 시뮬레이터에 넣는 방법

**경로: 일반 CSV 경로** — R1 보정(MLA · MoE · overhead)을 그대로 쓰고 sparse 노드만 더함 ([06](../06-plan.md) 6.1)

1. **템플릿** `deepseek_dsa_decoder_inference.csv` (+ dense FFN 판) — `deepseek_mla_decoder_inference.csv` 복사 후
   - 가중치 노드: `widx_q [Dqlora, IdxD, IdxH/tp]` → `idx_q`, `widx_kv [Dmodel, IdxD]` → `idx_kv`, `widx_w [Dmodel, IdxH/tp]` → `idx_w` (세 이름은 casys `_WEIGHT_GEMMS`에 이미 있음 — V4가 넣음)
   - `idxcache [Batch, KVIdx, IdxD]`, `idx_score` CUSTOM `Batch*Seq*(IdxH/tp)*IdxD*KVIdx` (`_IDX_KERNELS`에 이미 있음)
   - `topk_sel` CUSTOM → 새 분류 `_TOPK_KERNELS` (2.4 (c) 식으로 고정 시간 노드)
   - `kvcache [Batch, KVReadDSA, Dckv+Drope]`, `attn` FLOP식의 `KVSeq` → `KVReadDSA`, `data_deps`에 `topk_sel` 추가
   - (선택) `o_comb` CUSTOM — split 부분 출력 바이트, `split_policy`
2. **바인딩** (`generate_stage_workload`): `dsa = "index_topk" in config`
   - 예전 V4 `entry_sums`처럼 요청 · 위치마다 `KVReadDSA = Σmin(t, k) ÷ rect`, `KVIdx = Σ t ÷ rect` → 4 단위 버킷 → `_dsa{KVReadDSA}_{KVIdx}` cache tag
   - top-k 노드 시간은 행 수(B·q)와 max n을 같이 넘겨 계산
3. **정밀도** (`make_precision_backend`): `idx_bytes` = 132/128 (FP8 + scale), `idx_ops_scale` = BF16 ÷ FP8 피크, W_Iw FP32는 `weight_bytes_by_name`
4. **메모리** (`memory_model._target_kv`): `dsa`이면 토큰당 (KV 줄 656 + 색인 키 132) × 층 — FP8 scale 포함한 줄 바이트를 config의 KV 형식에서 계산 (예전 V4 `ENTRY_BYTES_PER_ELEM`과 같은 방식)
5. **config** `configs/model/deepseek-ai/DeepSeek-V3.2.json`: HF config 그대로 + `index_n_heads` · `index_head_dim` · `index_topk` (HF 키 이름 확인)

## 6. 확인할 것

- top-k 커널 (vLLM · SGLang V3.2 경로) 시간 — 행 1 · 64 · 수백, n 8K~128K 격자
- FlashMLA sparse decode의 split 규칙 · combine 커널 시간 — dataflow `flashmla_sched`(SM100 규칙을 H200에 대입한 가정)와 실제 H200 스케줄 차이
- 짧은 문맥(T ≤ 2,048)에서 엔진이 dense 경로로 바꾸는지 — 바꾸면 그 구간은 R1 식
- prefill sparse 커널의 query 간 KV 재사용(L2) 정도 — [03](../03-sparse.md) 3.9절
- V3.2 MTP 1층: 시뮬레이터는 MTP 실행을 뺐음(EAGLE-3만 지원) → spec decode는 범위 밖, verify 식만 [03](../03-sparse.md) 3.10절에 준비
