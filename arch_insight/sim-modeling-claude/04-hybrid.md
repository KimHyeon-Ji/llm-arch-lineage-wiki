# 04. Hybrid attention 상세

> **linear 층(GDN · KDA)은 KV 대신 요청마다 고정 크기 state를 둠. decode 비용 = state 전부 읽고 다시 쓰기(요청 수에 비례, 문맥 무관), prefill 비용 = chunk scan + chunk 경계 state 왕복. 메모리는 요청당 고정 state가 KV 수천~수만 토큰 분량.**

- 기호: B 요청 수 · H state head 수 · d_k · d_v head 폭 · S = H·d_k·d_v·state 바이트(요청 · 층당 state) · C conv 채널 수 · d_conv conv 탭 · C_chunk chunk 크기
- op · 시간식은 [02](02-op-model.md), 수치는 [numbers.md](numbers.md), full · sparse 층은 [03](03-sparse.md)

---

## 4.1 층 구성 · layer plan

| 모델 | linear 층 | full · sparse 층 | 실제 배치 | 현재 sim 규칙 |
|---|---|---|---|---|
| GDN + GQA (Qwen3.6-27B) | GDN 48 | GQA 16 | 3 GDN + 1 GQA 반복 | `full_attention_interval` 4 → 같음 |
| GDN + QSA (Qwen3.8) | GDN 36 | QSA 12 | 3 + 1 반복 | 같음 (QSA는 full로 처리) |
| KDA + DSA (K3.1 Pro) | KDA 69 | Gated DSA 24 | 3 + 1 반복 23회 + 마지막 DSA | interval 규칙 → linear 70 · full 23 (**full 1층 누락**) |

- **층 종류 목록을 config에서 직접 읽음** — 모델마다 키 이름이 다름 (`layer_types` 목록, `full_attn_layers` 번호 목록 등). 목록이 없을 때만 interval 규칙
- 층 종류별 op 묶음이 달라 "같은 층 N번" 접기(collapse)를 그대로 못 씀 → **층 종류별로 접음** (예전 V4의 "several folded groups"와 같은 방식: 대표 층 하나씩 그리고 층 수만큼 배수)
- Qwen3.5-122B(시뮬레이터 config)는 linear head 수 키가 없음 (`linear_key_head_dim` · `linear_value_head_dim`만 있음) → HF config의 linear head 수 · conv 크기 · state dtype을 그대로 옮겨야 GDN op를 만들 수 있음

## 4.2 linear 층 decode op 사슬

```mermaid
flowchart LR
  X[x] --> P[gemm 입력 투영<br/>q·k·v · gate · β · 감쇠] --> CV[conv_update<br/>conv state 왕복] --> SU[state_update<br/>state 읽기 + 쓰기] --> GN[gated_norm] --> O[gemm 출력 투영]
  P --> SU
  P --> GN
```

| op | kind | FLOP | 바이트 (종류) | 연산기 | 병렬 행 |
|---|---|---|---|---|---|
| 입력 투영 | `gemm` | GDN 2·B·d·(C + H·d_v + 2·H) · KDA 2·B·d·(C + d_k + H + H·d_v) + 감쇠 업투영 2·B·d_k·H·d_k | `weight` + `act` | tensor (BF16) | M = B |
| 짧은 합성곱 | `conv_update` | 2·B·C·d_conv | `conv_r` · `conv_w` 각 2·B·C·(d_conv − 1) | 벡터 | B × C |
| state 갱신 | `state_update` | 약 7·B·H·d_k·d_v (+ q · k 정규화 · gate O(H·d)) | `state_r` · `state_w` 각 B·S | CUDA core FP32 | B × H × V tile |
| gate 정규화 | `gated_norm` | 8·B·H·d_v | `act` | 벡터 | B × H |
| 출력 투영 | `gemm` | 2·B·H·d_v·d | `weight` + `act` | tensor (BF16) | M = B |

- state · conv 바이트는 장부와 전 항목 일치 ([numbers](numbers.md) A절 — GDN + GQA · KDA + DSA)
- 커널 수: 투영 2 · conv 1 · state 1 · norm 1 (엔진이 conv · state를 합치면 줄어듦) → `calls`로 반영

**GDN과 KDA 차이**

| 항목 | GDN (Qwen3.6 · Qwen3.8) | KDA (K3.1 Pro) | 시뮬레이터에 주는 차이 |
|---|---|---|---|
| head | q · k 16, v 48 (k를 v head 3개가 공유) | q · k · v 96 | state 크기 = v head 수 × 128 × 128 |
| 감쇠 | head마다 값 1개 | 채널(key 차원)마다 다름 — low-rank 투영 (128 → 12,288) | 투영 GEMM 1개 추가, state 갱신 식은 같음 |
| 출력 gate | z, full-rank [d, 6,144] | g, full-rank [7,168, 12,288] | 투영 폭 |
| conv 채널 | 10,240 | 36,864 | conv state 크기 |
| state (층 1개 · 요청 1개, FP32) | 3.15 MB | 6.29 MB | 2배 |
| 가중치 정밀도 | BF16 | BF16 (양자화 제외 목록), conv · 감쇠 파라미터 FP32 | **이름별 정밀도 필요** (expert는 MXFP4) |

## 4.3 state 갱신 비용

- 1바이트당 0.9 FLOP 미만 → 메모리 읽기가 시간을 정함 ([02](02-op-model.md) 2.4 (d))
- **요청 수에 비례, 문맥과 무관** — full · sparse 층과 반대 성질 → 많은 요청 · 짧은 문맥에서 커짐

**층 가중치와 같아지는 요청 수 B*** ([numbers](numbers.md) G절)

| linear 층 | 층 가중치 (1회 읽기) | state 왕복 / 요청 | B* | B 256일 때 state 왕복 |
|---|---:|---:|---:|---:|
| GDN (Qwen3.6-27B) | 232 MB | 6.29 MB | 37 | 1.61 GB (가중치의 7배) |
| GDN (Qwen3.8) | 116 MB | 6.29 MB | 18 | 1.61 GB (14배) |
| KDA (K3.1 Pro) | 888 MB | 12.58 MB | 71 | 3.22 GB (3.6배) |

- B*보다 요청이 많으면 linear 층 이동량의 절반 이상이 state → **처리량 실험 구간(요청 수십~수백)에서 state가 주된 비용**

**SM 점유 (B 작을 때)**

- 병렬 행 = B × H × ⌈d_v ÷ V tile⌉ — B 1 · H 48 · V tile 128이면 48개 → SM 132개의 36%
- `MemoryService`의 active fraction · issue 한계로 그대로 반영 → B 1에서 state 읽기 실효 대역폭이 낮아짐
- V tile 크기는 엔진 커널(fla `fused_recurrent_gated_delta_rule` 등) grid 설정 확인 필요

**정밀도 · TP**

- state FP32(config `mamba_ssm_dtype`)가 기본. BF16이면 바이트 절반 → `linear_state_bytes`
- TP: state head를 TP로 나눔 (H ÷ TP), 나눠지지 않으면 복제 — GPU당 S ÷ TP

## 4.4 prefill — chunk scan

| op | kind | FLOP | 바이트 | 비고 |
|---|---|---|---|---|
| 입력 · 출력 투영 | `gemm` | decode 식 × T | 가중치 + 활성값 T × (C + H·d_v + …) | prefill 계산의 대부분 |
| 합성곱 | `conv_update` (prefill) | 2·T·C·d_conv | 활성값 T × C 읽기 · 쓰기, 마지막 conv state 쓰기 | 투영 커널에 합쳐질 수 있음 |
| chunk scan | `chunk_scan` | T·H·[6·d_k·d_v + C_chunk·(6·d_k + 4·d_v) + (2/3)·C_chunk²] | chunk state h 왕복 2·(T ÷ C_chunk)·H·d_k·d_v·h바이트 + 중간값 + 시작 state 읽기 · 마지막 state 쓰기 | [02](02-op-model.md) 2.4 (e) |

**수치** ([numbers](numbers.md) F절, 층 1개 · 요청 1개)

| 모델 | prefill T | chunk scan ÷ 투영 FLOP | chunk state h 왕복 | 비교 |
|---|---:|---:|---:|---|
| GDN (Qwen3.6-27B) | 8K | 3.8% | 403 MB | 층 가중치 232 MB보다 큼 |
| KDA (K3.1 Pro) | 8K | 2.0% | 805 MB | 층 가중치 888 MB와 비슷 |

- prefill에서 FLOP은 투영이 대부분 → **현재 근사의 prefill 오차는 주로 투영 모양에서 나옴** (4.9절). chunk scan은 FLOP 2~4%지만 C_chunk = 64짜리 작은 GEMM이라 tile 효율이 낮고, h 왕복이 큼
- chunked prefill: chunk마다 시작 state 읽기 + 마지막 state 쓰기 (첫 chunk는 읽기 없음) → 요청 · chunk마다 2·S
- chunk 수는 요청마다 ⌈q_i ÷ C_chunk⌉로 올림 ([02](02-op-model.md) 2.6절)

## 4.5 혼합 배치

- 한 스텝에 decode 요청(recurrent 커널)과 prefill 요청(chunk 커널)이 같이 있으면 **op가 2개** — `state_update`(decode 행) + `chunk_scan`(prefill 행), conv도 2개
- 투영 GEMM은 행을 합쳐 1개 (M = decode 행 + prefill 토큰)
- M3의 decode · prefill 묶음 분리(`m3_step_shape`)와 같은 구조로 바인딩
- verify 요청이 섞이면 3번째 묶음 (4.6절)

## 4.6 추측 디코딩 verify

- linear 층은 1 + K 토큰을 요청마다 순서대로 처리 → draft 일부가 거절되면 state를 채택 위치로 되돌려야 함
- 엔진 구현 두 가지 (실제 엔진 구현 확인 필요)

| 방식 | state 쓰기 | 일시 메모리 | 거절 시 |
|---|---|---|---|
| 위치별 저장 (snapshot) | 위치마다 1개 → (1 + K)·S | 요청 · 층당 K·S 추가 | 채택 위치 state를 고름 |
| 다시 계산 (recompute) | S | 없음 | 다음 스텝에 채택 토큰만 다시 처리 → 추가 state 왕복 |

- 스위치 `linear_verify_mode`(snapshot · recompute)로 두고 기본은 snapshot
- FLOP · state 읽기는 decode × (1 + K) (recurrent) 또는 chunk 커널 1회 (엔진에 따라)
- 메모리: 현재 `spec_lookahead_kv`는 KV page만 셈 → linear 층 K·S를 lookahead 예약에 더함

## 4.7 저장량 · admission · 선점 · P/D

**요청당 고정 state** — `request_state_bytes()`에 넣을 값

```text
request_state_bytes = Σ_linear 층 [ H·d_k·d_v·state바이트 + C·(d_conv − 1)·conv바이트 ] ÷ (TP 분할)
                    + Σ_창 · 압축 층 [ 창 W × 엔트리 + 압축기 ring ]   # CSA · HCA (예전 V4와 같음)
```

| 모델 | 토큰당 (KV · 색인) | 요청당 고정 | 고정분 = KV 몇 토큰 | 2K 요청 저장량 (현재 sim ÷ 실제) |
|---|---:|---:|---:|---:|
| KDA + DSA (K3.1 Pro) | 30.82 KB | 449.37 MB | 1만 4,582 | 11% |
| GDN + QSA (Qwen3.8) | 25.34 KB | 115.46 MB | 4,556 | 30% |
| GDN + GQA (Qwen3.6-27B) | 65.54 KB | 153.94 MB | 2,349 | 47% |

- 모델 전체 · TP1 기준 ([numbers](numbers.md) B절)
- 이 훅은 이미 `get_block_kv`(첫 prefill chunk에서 1번) · `get_total_kv` · `get_evict_kv` · `kv_connector`(P/D 전송 크기)에 연결됨 → **값만 채우면 admission · 선점 · P/D 전송량이 같이 바뀜**

**엔진의 state 풀 방식** (엔진별 확인 필요)

| 방식 | 내용 | 메모리 모델 |
|---|---|---|
| 같은 풀 | state를 KV page와 같은 풀에서 요청마다 고정 크기로 잡음 | 지금 훅 그대로 — 요청 admission 때 KV + state를 같이 확인 |
| 따로 예약 | 시작 때 state 칸 N개를 미리 잡음 (예: 최대 동시 요청 수만큼) | KV 풀 = 전체 − N·state, 동시 요청 수 상한 = N → `hybrid_state_pool: reserved(N)` 옵션 |

**선점**

- recompute 선점: linear 층 state는 처음부터 다시 prefill해야 복원 (중간 snapshot이 없으면) → 재계산 길이 = 전체 처리 토큰
- swap 선점: KV + state를 옮김 — `get_evict_kv`가 이미 state를 더함

**P/D 전송**

- 전송량 = KV(full · sparse 층) + state(linear 층) — KDA + DSA 2K 요청은 512 MB로 현재 계산(54 MB)의 약 9배 ([numbers](numbers.md) B절)
- state는 크기가 고정이라 짧은 요청일수록 전송 시간 비중이 큼 → P/D 실험(1P1D 등) 결과가 많이 바뀜

## 4.8 prefix cache — state snapshot

- linear 층 state는 앞 토큰 전부가 누적된 값 → prefix L토큰을 이어 쓰려면 **정확히 위치 L의 state**가 있어야 함
- 엔진은 일부 위치에서만 state를 남김 (프롬프트 끝, 일정 간격, page 경계 등 — 엔진 설정 확인 필요)
- 현재 sim의 `RadixCache`는 토큰 단위로 맞으면 적중 → hybrid에서 적중 길이 과대 · snapshot 저장 과소

| 모델링 항목 | 식 |
|---|---|
| 적중 길이 | min(토큰 적중 길이, 그 이하에서 가장 가까운 snapshot 위치) |
| snapshot 저장량 | snapshot 수 × Σ_linear 층 (S + conv state) |
| snapshot 위치 | `prefix_state_snapshot_tokens` 간격 또는 "요청 끝만" |
| 퇴출 | snapshot이 없어진 구간은 KV가 남아 있어도 이어 쓸 수 없음 |

- 구현: radix 노드에 "state 있음" 표시 + `prefix_match`가 표시된 가장 깊은 노드까지만 적중 처리
- agentic · 다회 대화 워크로드(시뮬레이터에 `agentic-sessions` 있음)에서 차이가 큼

## 4.9 현재 근사의 오차

| 항목 | 현재 | 실제 | 차이 | 출처 |
|---|---|---|---|---|
| decode 요청별 이동 (linear 층 1개) | GDN: 4토큰 창 16 KB · KDA: 128토큰 창 147 KB | state + conv 왕복 6.41 MB · 13.03 MB | 392배 · 88배 작게 셈 | [numbers](numbers.md) G절 |
| linear 층 투영 가중치 바이트 | GDN: llama 모양 7,340만 값 · KDA: MLA 모양 1억 4,400만 값 × MXFP4 | GDN 1억 1,600만 값 · KDA 4억 4,400만 값 × BF16 | 63% · 8% | G절 |
| 스텝당 요청별 데이터 (모델 전체) | — | — | GDN + GQA B 256 · 8K 0.64배, KDA + DSA 0.23배 | C절 |
| 요청 저장량 | KV만 | KV + state | 2K 요청 11~47% | B절 |
| prefill | 4토큰 창 attention (사실상 0) | chunk scan FLOP 2~4% + h 왕복 + 투영 | 투영 모양 오차가 대부분 | F절 |

- 오차가 요청 수 · 문맥 · 단계에 따라 다르게 움직임 → 보정 상수로 못 맞춤. op 구조를 바꿔야 함

## 4.10 sparse 층과 같이 쓸 때

- GDN + QSA · KDA + DSA는 층 종류마다 [03](03-sparse.md) op 사슬과 이 문서 op 사슬을 각각 둠
- 두 종류 비용이 다른 축으로 커짐 → 조건마다 주된 비용이 바뀜 (KDA + DSA, [numbers](numbers.md) C절 그룹별 장부)
  - B 64 · 32K: KDA state 왕복 55.6 GB > DSA 색인 키 6.64 GB > 고른 KV 3.62 GB
  - 둘 다 요청 수에 비례 → 비율은 문맥으로만 정해짐. 색인 키는 문맥에 비례하므로 128K에서 state가 색인 키의 약 2배, 약 27만 토큰부터 색인 키가 더 큼
- 저장량은 "토큰당(sparse 층 KV · 색인 키) + 요청당 고정(linear 층 state)" 두 항 → admission이 짧은 요청에서는 state로, 긴 요청에서는 KV로 막힘
