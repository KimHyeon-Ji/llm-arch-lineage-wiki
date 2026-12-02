# 시뮬레이터 모델링 수치 (생성물)

`tools/sim_terms.py`가 만든 파일 — 손으로 고치지 않음. 기준 장부는 `dataflow-claude` yaml.

- 조건 표기: B = 동시 요청 수, T = 문맥 길이(토큰). decode 1스텝 = 요청마다 새 토큰 1개
- 저장 형식은 dataflow 기본값 (DSA KV FP8 656 B · 색인 키 FP8 132 B · state FP32 등)
- 현재 시뮬레이터 = LLMServingSim `rebuttal-minimax-eagle3` 브랜치 (2026-12-02 확인) 일반 경로 식을 같은 조건에 적용

## A. 제안 op 식 ↔ dataflow 장부 대조 (층 1개 · decode 1스텝)

- 장부 = `dataflow-claude/models/<id>/map-gpu.yaml` 커널별 HBM 읽기 · 쓰기를 데이터 종류 · 접근 모양(stream · gather · row)으로 나눈 합
- 제안 식 = 이 스크립트 `ops_layer()` — 03 · 04 문서 op 표의 식. 가중치 · 토큰 벡터(활성값)는 대조에서 뺌
- 일치 = 상대 차이 0.1% 이내

### DSA (DeepSeek-V3.2) — attention 층 1개

| 조건 | 항목 | 장부 | 제안 식 | 판정 |
|---|---:|---:|---:|---:|
| B 1 · T 128K | KV 골라 읽기 | 1.34 MB | 1.34 MB | 일치 |
| B 1 · T 128K | KV 쓰기 | 656 B | 656 B | 일치 |
| B 1 · T 128K | 색인 키 읽기 | 17.30 MB | 17.30 MB | 일치 |
| B 1 · T 128K | 색인 키 쓰기 | 132 B | 132 B | 일치 |
| B 1 · T 128K | 점수 · 위치 읽기 | 532.48 KB | 532.48 KB | 일치 |
| B 1 · T 128K | 점수 · 위치 쓰기 | 532.48 KB | 532.48 KB | 일치 |
| B 1 · T 128K | split 부분 출력 쓰기 + 읽기 | 16.81 MB | select_plan 분할 탐색 | 엔진 스케줄 규칙 |
| B 64 · T 32K | KV 골라 읽기 | 85.98 MB | 85.98 MB | 일치 |
| B 64 · T 32K | KV 쓰기 | 41.98 KB | 41.98 KB | 일치 |
| B 64 · T 32K | 색인 키 읽기 | 276.82 MB | 276.82 MB | 일치 |
| B 64 · T 32K | 색인 키 쓰기 | 8.45 KB | 8.45 KB | 일치 |
| B 64 · T 32K | 점수 · 위치 읽기 | 8.91 MB | 8.91 MB | 일치 |
| B 64 · T 32K | 점수 · 위치 쓰기 | 8.91 MB | 8.91 MB | 일치 |
| B 64 · T 32K | split 부분 출력 쓰기 + 읽기 | 0 B | select_plan 분할 탐색 | 엔진 스케줄 규칙 |

### CSA + HCA (DeepSeek-V4-Flash) — CSA 층 1개

| 조건 | 항목 | 장부 | 제안 식 | 판정 |
|---|---:|---:|---:|---:|
| B 1 · T 128K | KV 연속 읽기 | 74.75 KB | 74.75 KB | 일치 |
| B 1 · T 128K | KV 골라 읽기 | 299.01 KB | 299.01 KB | 일치 |
| B 1 · T 128K | KV 쓰기 | 730 B | 730 B | 일치 |
| B 1 · T 128K | 색인 키 읽기 | 4.33 MB | 4.33 MB | 일치 |
| B 1 · T 128K | 색인 키 쓰기 | 33 B | 33 B | 일치 |
| B 1 · T 128K | 점수 · 위치 읽기 | 133.12 KB | 133.12 KB | 일치 |
| B 1 · T 128K | 점수 · 위치 쓰기 | 133.12 KB | 133.12 KB | 일치 |
| B 1 · T 128K | 압축기 state 읽기 | 10.24 KB | 10.24 KB | 일치 |
| B 1 · T 128K | 압축기 state 쓰기 | 10.24 KB | 10.24 KB | 일치 |
| B 64 · T 32K | KV 연속 읽기 | 4.78 MB | 4.78 MB | 일치 |
| B 64 · T 32K | KV 골라 읽기 | 19.14 MB | 19.14 MB | 일치 |
| B 64 · T 32K | KV 쓰기 | 46.72 KB | 46.72 KB | 일치 |
| B 64 · T 32K | 색인 키 읽기 | 69.21 MB | 69.21 MB | 일치 |
| B 64 · T 32K | 색인 키 쓰기 | 2.11 KB | 2.11 KB | 일치 |
| B 64 · T 32K | 점수 · 위치 읽기 | 2.23 MB | 2.23 MB | 일치 |
| B 64 · T 32K | 점수 · 위치 쓰기 | 2.23 MB | 2.23 MB | 일치 |
| B 64 · T 32K | 압축기 state 읽기 | 655.36 KB | 655.36 KB | 일치 |
| B 64 · T 32K | 압축기 state 쓰기 | 655.36 KB | 655.36 KB | 일치 |

### GDN + QSA (Qwen3.8-Flash-Next) — QSA 층 1개

| 조건 | 항목 | 장부 | 제안 식 | 판정 |
|---|---:|---:|---:|---:|
| B 1 · T 128K | KV 골라 읽기 | 4.19 MB | 4.19 MB | 일치 |
| B 1 · T 128K | KV 쓰기 | 2.05 KB | 2.05 KB | 일치 |
| B 1 · T 128K | 색인 키 읽기 | 8.39 MB | 8.39 MB | 일치 |
| B 1 · T 128K | 색인 키 쓰기 | 64 B | 64 B | 일치 |
| B 1 · T 128K | 점수 · 위치 읽기 | 133.12 KB | 133.12 KB | 일치 |
| B 1 · T 128K | 점수 · 위치 쓰기 | 133.12 KB | 133.12 KB | 일치 |
| B 64 · T 32K | KV 골라 읽기 | 268.44 MB | 268.44 MB | 일치 |
| B 64 · T 32K | KV 쓰기 | 131.07 KB | 131.07 KB | 일치 |
| B 64 · T 32K | 색인 키 읽기 | 134.22 MB | 134.22 MB | 일치 |
| B 64 · T 32K | 색인 키 쓰기 | 4.10 KB | 4.10 KB | 일치 |
| B 64 · T 32K | 점수 · 위치 읽기 | 2.23 MB | 2.23 MB | 일치 |
| B 64 · T 32K | 점수 · 위치 쓰기 | 2.23 MB | 2.23 MB | 일치 |

### GDN + GQA (Qwen3.6-27B) — linear attention 층 1개

| 조건 | 항목 | 장부 | 제안 식 | 판정 |
|---|---:|---:|---:|---:|
| B 1 · T 128K | state 읽기 | 3.15 MB | 3.15 MB | 일치 |
| B 1 · T 128K | state 쓰기 | 3.15 MB | 3.15 MB | 일치 |
| B 1 · T 128K | conv state 읽기 | 61.44 KB | 61.44 KB | 일치 |
| B 1 · T 128K | conv state 쓰기 | 61.44 KB | 61.44 KB | 일치 |
| B 64 · T 32K | state 읽기 | 201.33 MB | 201.33 MB | 일치 |
| B 64 · T 32K | state 쓰기 | 201.33 MB | 201.33 MB | 일치 |
| B 64 · T 32K | conv state 읽기 | 3.93 MB | 3.93 MB | 일치 |
| B 64 · T 32K | conv state 쓰기 | 3.93 MB | 3.93 MB | 일치 |

### KDA + DSA (Kimi K3.1 Pro) — KDA 층 1개

| 조건 | 항목 | 장부 | 제안 식 | 판정 |
|---|---:|---:|---:|---:|
| B 1 · T 128K | state 읽기 | 6.29 MB | 6.29 MB | 일치 |
| B 1 · T 128K | state 쓰기 | 6.29 MB | 6.29 MB | 일치 |
| B 1 · T 128K | conv state 읽기 | 221.18 KB | 221.18 KB | 일치 |
| B 1 · T 128K | conv state 쓰기 | 221.18 KB | 221.18 KB | 일치 |
| B 64 · T 32K | state 읽기 | 402.65 MB | 402.65 MB | 일치 |
| B 64 · T 32K | state 쓰기 | 402.65 MB | 402.65 MB | 일치 |
| B 64 · T 32K | conv state 읽기 | 14.16 MB | 14.16 MB | 일치 |
| B 64 · T 32K | conv state 쓰기 | 14.16 MB | 14.16 MB | 일치 |

### Full MLA (DeepSeek-V3.1) — MLA 층 1개

| 조건 | 항목 | 장부 | 제안 식 | 판정 |
|---|---:|---:|---:|---:|
| B 1 · T 128K | KV 연속 읽기 | 85.98 MB | 85.98 MB | 일치 |
| B 1 · T 128K | KV 쓰기 | 656 B | 656 B | 일치 |
| B 64 · T 32K | KV 연속 읽기 | 1.38 GB | 1.38 GB | 일치 |
| B 64 · T 32K | KV 쓰기 | 41.98 KB | 41.98 KB | 일치 |

## B. 저장량 — 토큰당 · 요청당 고정 (메모리 모델 입력)

- 장부 = 모델 전체 `model.yaml` 저장량을 문맥 64K · 128K 두 점에서 계산 → 기울기(토큰당) · 절편(요청당 고정)
- 현재 시뮬레이터 = `memory_model.get_kv(1)` 식 (TP1) · `request_state_bytes() = 0`

| 모델 | 토큰당 (장부) | 요청당 고정 (장부) | 고정분 = KV 몇 토큰 | 토큰당 (현재 sim) | 요청당 고정 (현재 sim) |
|---|---:|---:|---:|---:|---:|
| Full MLA (DeepSeek-V3.1) | 40.02 KB | 0 | — | 35.14 KB | 0 |
| DSA (DeepSeek-V3.2) | 48.07 KB | 0 | — | 35.14 KB | 0 |
| CSA + HCA (DeepSeek-V4-Flash) | 3.85 KB | 15.42 MB | 4,005토큰 | 미지원 (현재 브랜치) | — |
| KDA + DSA (Kimi K3.1 Pro) | 30.82 KB | 449.37 MB | 14,582토큰 | 26.50 KB | 0 |
| GDN + QSA (Qwen3.8-Flash-Next) | 25.34 KB | 115.46 MB | 4,556토큰 | 24.58 KB | 0 |
| GDN + GQA (Qwen3.6-27B) | 65.54 KB | 153.94 MB | 2,349토큰 | 65.54 KB | 0 |

요청 1개 저장량 — 짧은 요청에서 고정분 비중

| 모델 | 문맥 | 장부 | 현재 sim | 현재 ÷ 장부 |
|---|---:|---:|---:|---:|
| GDN + GQA (Qwen3.6-27B) | 2K | 288.16 MB | 134.22 MB | 47% |
| GDN + GQA (Qwen3.6-27B) | 8K | 690.81 MB | 536.87 MB | 78% |
| GDN + GQA (Qwen3.6-27B) | 32K | 2.30 GB | 2.15 GB | 93% |
| GDN + GQA (Qwen3.6-27B) | 128K | 8.74 GB | 8.59 GB | 98% |
| GDN + QSA (Qwen3.8-Flash-Next) | 2K | 167.36 MB | 50.33 MB | 30% |
| GDN + QSA (Qwen3.8-Flash-Next) | 8K | 323.08 MB | 201.33 MB | 62% |
| GDN + QSA (Qwen3.8-Flash-Next) | 32K | 945.93 MB | 805.31 MB | 85% |
| GDN + QSA (Qwen3.8-Flash-Next) | 128K | 3.44 GB | 3.22 GB | 94% |
| KDA + DSA (Kimi K3.1 Pro) | 2K | 512.48 MB | 54.26 MB | 11% |
| KDA + DSA (Kimi K3.1 Pro) | 8K | 701.82 MB | 217.06 MB | 31% |
| KDA + DSA (Kimi K3.1 Pro) | 32K | 1.46 GB | 868.22 MB | 60% |
| KDA + DSA (Kimi K3.1 Pro) | 128K | 4.49 GB | 3.47 GB | 77% |
| CSA + HCA (DeepSeek-V4-Flash) | 2K | 23.31 MB | — | — |
| CSA + HCA (DeepSeek-V4-Flash) | 8K | 46.96 MB | — | — |
| CSA + HCA (DeepSeek-V4-Flash) | 32K | 141.59 MB | — | — |
| CSA + HCA (DeepSeek-V4-Flash) | 128K | 520.08 MB | — | — |
| DSA (DeepSeek-V3.2) | 2K | 98.44 MB | 71.96 MB | 73% |
| DSA (DeepSeek-V3.2) | 8K | 393.77 MB | 287.83 MB | 73% |
| DSA (DeepSeek-V3.2) | 32K | 1.58 GB | 1.15 GB | 73% |
| DSA (DeepSeek-V3.2) | 128K | 6.30 GB | 4.61 GB | 73% |

## C. 스텝당 요청별 데이터 읽기 · 쓰기 — 장부 vs 현재 시뮬레이터 (모델 전체 · decode 1스텝)

- 요청별 데이터 = KV · 색인 키 · state · conv state · 압축기 state (가중치 · 커널 사이 값 제외)
- 현재 sim = `current()` — R1 MLA 템플릿 · `_attn_local_window` 근사를 같은 조건에 적용

| 모델 | 조건 | 장부 | 현재 sim | 현재 ÷ 장부 |
|---|---:|---:|---:|---:|
| Full MLA (DeepSeek-V3.1) | B 1 · T 128K | 5.25 GB | 4.61 GB | 0.88배 |
| Full MLA (DeepSeek-V3.1) | B 64 · T 32K | 83.92 GB | 73.69 GB | 0.88배 |
| Full MLA (DeepSeek-V3.1) | B 256 · T 8K | 83.93 GB | 73.69 GB | 0.88배 |
| DSA (DeepSeek-V3.2) | B 1 · T 128K | 1.14 GB | 4.61 GB | 4.05배 |
| DSA (DeepSeek-V3.2) | B 64 · T 32K | 22.13 GB | 73.69 GB | 3.33배 |
| DSA (DeepSeek-V3.2) | B 256 · T 8K | 37.88 GB | 73.69 GB | 1.95배 |
| CSA + HCA (DeepSeek-V4-Flash) | B 1 · T 128K | 112.91 MB | 미지원 | — |
| CSA + HCA (DeepSeek-V4-Flash) | B 64 · T 32K | 2.29 GB | 미지원 | — |
| CSA + HCA (DeepSeek-V4-Flash) | B 256 · T 8K | 4.23 GB | 미지원 | — |
| KDA + DSA (Kimi K3.1 Pro) | B 1 · T 128K | 1.37 GB | 3.48 GB | 2.54배 |
| KDA + DSA (Kimi K3.1 Pro) | B 64 · T 32K | 67.79 GB | 56.23 GB | 0.83배 |
| KDA + DSA (Kimi K3.1 Pro) | B 256 · T 8K | 251.23 GB | 58.24 GB | 0.23배 |
| GDN + QSA (Qwen3.8-Flash-Next) | B 1 · T 128K | 381.94 MB | 3.22 GB | 8.43배 |
| GDN + QSA (Qwen3.8-Flash-Next) | B 64 · T 32K | 19.61 GB | 51.56 GB | 2.63배 |
| GDN + QSA (Qwen3.8-Flash-Next) | B 256 · T 8K | 73.62 GB | 51.64 GB | 0.70배 |
| GDN + GQA (Qwen3.6-27B) | B 1 · T 128K | 8.90 GB | 8.59 GB | 0.97배 |
| GDN + GQA (Qwen3.6-27B) | B 64 · T 32K | 157.15 GB | 137.51 GB | 0.88배 |
| GDN + GQA (Qwen3.6-27B) | B 256 · T 8K | 216.28 GB | 137.71 GB | 0.64배 |

데이터 그룹별 장부 (B 64 · T 32K)

| 모델 | 데이터 | 저장 | 스텝당 읽기 | 스텝당 쓰기 |
|---|---:|---:|---:|---:|
| Full MLA (DeepSeek-V3.1) | KV cache | 83.92 GB | 83.92 GB | 2.56 MB |
| DSA (DeepSeek-V3.2) | KV cache | 83.92 GB | 5.24 GB | 2.56 MB |
| DSA (DeepSeek-V3.2) | 색인 K cache | 16.89 GB | 16.89 GB | 515.33 KB |
| CSA + HCA (DeepSeek-V4-Flash) | KV cache (압축) | 6.62 GB | 593.23 MB | 202.06 KB |
| CSA + HCA (DeepSeek-V4-Flash) | 최근 창 KV | 205.72 MB | 205.72 MB | 1.61 MB |
| CSA + HCA (DeepSeek-V4-Flash) | 색인 K cache | 1.45 GB | 1.45 GB | 44.35 KB |
| CSA + HCA (DeepSeek-V4-Flash) | 압축기 state | 781.19 MB | 19.01 MB | 19.01 MB |
| KDA + DSA (Kimi K3.1 Pro) | KV cache (DSA 24층) | 57.98 GB | 3.62 GB | 1.77 MB |
| KDA + DSA (Kimi K3.1 Pro) | 색인 K cache | 6.64 GB | 6.64 GB | 202.75 KB |
| KDA + DSA (Kimi K3.1 Pro) | recurrent state | 27.78 GB | 27.78 GB | 27.78 GB |
| KDA + DSA (Kimi K3.1 Pro) | conv state | 976.75 MB | 976.75 MB | 976.75 MB |
| GDN + QSA (Qwen3.8-Flash-Next) | KV cache | 51.54 GB | 3.22 GB | 1.57 MB |
| GDN + QSA (Qwen3.8-Flash-Next) | 블록 키 | 1.61 GB | 1.61 GB | 49.15 KB |
| GDN + QSA (Qwen3.8-Flash-Next) | recurrent state | 7.25 GB | 7.25 GB | 7.25 GB |
| GDN + QSA (Qwen3.8-Flash-Next) | conv state | 141.56 MB | 141.56 MB | 141.56 MB |
| GDN + GQA (Qwen3.6-27B) | KV cache (full 16층) | 137.44 GB | 137.44 GB | 4.19 MB |
| GDN + GQA (Qwen3.6-27B) | recurrent state | 9.66 GB | 9.66 GB | 9.66 GB |
| GDN + GQA (Qwen3.6-27B) | conv state | 188.74 MB | 188.74 MB | 188.74 MB |

## D. 배치 길이 대표값 — 요청별 합 vs mean-field (decode, 선택 줄 수)

- mean-field = `stage_backend._varlen_mean_shape`: KVSeq = Σ q·kv ÷ Σ q (decode q = 1이면 평균 문맥)
- 고른 줄 수는 min(T, k)라 문맥에 대해 꺾인 함수 → 평균 문맥에 식을 적용하면 짧은 요청을 k로 셈
- 색인 키 읽기(∝ T)는 선형이라 mean-field가 합을 보존 (KV 256 버킷 올림만 남음)

| 배치 (문맥) | 요청별 합 Σ min(T, 2,048) | mean-field | mean-field ÷ 합 |
|---|---:|---:|---:|
| 1K 1개 + 128K 1개 | 3,072 | 4,096 | 1.33배 |
| 512 8개 + 128K 1개 | 6,144 | 18,432 | 3.00배 |
| 4K 32개 | 65,536 | 65,536 | 1.00배 |
| 1K 16개 + 32K 16개 | 49,152 | 65,536 | 1.33배 |

## E. top-k 작업량 (모델 전체 · decode 1스텝)

- 행 = 독립 top-k 문제 수 (DSA · CSA · QSA = query 토큰 1개당 1행, head 점수를 합친 뒤 고름)
- n = 행 하나의 후보 수, 원소 = 행 × n × 층. 시간 식은 03 문서 3.4절 (행이 적으면 행 하나의 지연이, 많으면 전체 처리량이 정함)
- 예전 V4 경로: CSA 층마다 15 µs 고정 (`STAGE_V4_TOPK_US`) — B · T와 무관

| 모델 | 층 | 조건 | 층당 행 | n (후보) | 고르는 수 | 원소 (전체) | 점수 읽기 (1회 통과) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DSA (DeepSeek-V3.2) | DSA 61층 | B 1 · T 128K | 1 | 131,072 | 2,048 | 7,995,392 | 31.98 MB |
| DSA (DeepSeek-V3.2) | DSA 61층 | B 64 · T 128K | 64 | 131,072 | 2,048 | 511,705,088 | 2.05 GB |
| DSA (DeepSeek-V3.2) | DSA 61층 | B 64 · T 32K | 64 | 32,768 | 2,048 | 127,926,272 | 511.71 MB |
| CSA + HCA (DeepSeek-V4-Flash) | CSA 21층 | B 1 · T 128K | 1 | 32,768 | 512 | 688,128 | 2.75 MB |
| CSA + HCA (DeepSeek-V4-Flash) | CSA 21층 | B 64 · T 128K | 64 | 32,768 | 512 | 44,040,192 | 176.16 MB |
| CSA + HCA (DeepSeek-V4-Flash) | CSA 21층 | B 64 · T 32K | 64 | 8,192 | 512 | 11,010,048 | 44.04 MB |
| GDN + QSA (Qwen3.8-Flash-Next) | QSA 12층 | B 1 · T 128K | 1 | 32,768 | 512 | 393,216 | 1.57 MB |
| GDN + QSA (Qwen3.8-Flash-Next) | QSA 12층 | B 64 · T 128K | 64 | 32,768 | 512 | 25,165,824 | 100.66 MB |
| GDN + QSA (Qwen3.8-Flash-Next) | QSA 12층 | B 64 · T 32K | 64 | 8,192 | 512 | 6,291,456 | 25.17 MB |
| KDA + DSA (Kimi K3.1 Pro) | DSA 24층 | B 1 · T 128K | 1 | 131,072 | 2,048 | 3,145,728 | 12.58 MB |
| KDA + DSA (Kimi K3.1 Pro) | DSA 24층 | B 64 · T 128K | 64 | 131,072 | 2,048 | 201,326,592 | 805.31 MB |
| KDA + DSA (Kimi K3.1 Pro) | DSA 24층 | B 64 · T 32K | 64 | 32,768 | 2,048 | 50,331,648 | 201.33 MB |

## F. prefill — 색인 점수 vs sparse attention 계산량 (query 토큰 1개, 문맥 위치 t)

- 색인: 위치 t의 query가 색인 키 전부와 내적 → 토큰당 FLOP ∝ t, prefill 전체 ∝ T² (causal)
- sparse attention: 고른 줄 수 고정 → 토큰당 FLOP 일정 (t ≥ 선택 수)
- 같아지는 위치 t* = sparse attention FLOP ÷ (색인 FLOP / t). prefill 전체(평균 위치 T/2)로는 2 t*
- 시간 기준은 정밀도 차이 반영 필요 (색인 FP8 · attention BF16이면 색인이 2배 빠름 → 시간 역전은 약 2 t*)

| 모델 | 색인 FLOP / 토큰 | sparse attention FLOP / 토큰 | t* (위치) | prefill 전체 T (평균 위치 T/2) |
|---|---:|---:|---:|---:|
| DSA (DeepSeek-V3.2) | 16,512 × t | 570.43 MFLOP | 34,546 | 69,092 |
| CSA + HCA (DeepSeek-V4-Flash) CSA 층 | 4,128 × t | 83.89 MFLOP | 20,321 | 40,642 |
| GDN + QSA (Qwen3.8-Flash-Next) QSA 층 | 258 × t | 50.33 MFLOP | 195,084 | 390,168 |

### GDN · KDA chunk prefill — 층 1개 · 요청 1개 · prefill 토큰 T

- chunk 식 (C = 64): 토큰 · head당 FLOP ≈ 6·d_k·d_v + C·(6·d_k + 4·d_v) + (2/3)·C² — 02 문서 2.4 (e)
- chunk 경계 state h를 chunk마다 HBM에 썼다가 출력 커널이 다시 읽음 (fla chunk 구조, h는 입력 dtype BF16 가정)

| 모델 | prefill T | 투영 GEMM FLOP | chunk scan FLOP | scan ÷ 투영 | chunk state h 쓰기 + 읽기 | 최종 state 1개 |
|---|---:|---:|---:|---:|---:|---:|
| GDN + GQA (Qwen3.6-27B) | 2K | 474.46 GFLOP | 17.99 GFLOP | 3.8% | 100.66 MB | 3.15 MB |
| GDN + GQA (Qwen3.6-27B) | 8K | 1.90 TFLOP | 71.94 GFLOP | 3.8% | 402.65 MB | 3.15 MB |
| GDN + GQA (Qwen3.6-27B) | 32K | 7.59 TFLOP | 287.76 GFLOP | 3.8% | 1.61 GB | 3.15 MB |
| KDA + DSA (Kimi K3.1 Pro) | 2K | 1.82 TFLOP | 35.97 GFLOP | 2.0% | 201.33 MB | 6.29 MB |
| KDA + DSA (Kimi K3.1 Pro) | 8K | 7.27 TFLOP | 143.88 GFLOP | 2.0% | 805.31 MB | 6.29 MB |
| KDA + DSA (Kimi K3.1 Pro) | 32K | 29.07 TFLOP | 575.53 GFLOP | 2.0% | 3.22 GB | 6.29 MB |

## G. hybrid linear 층 — state 왕복 vs 층 가중치 (decode, 층 1개)

- state 왕복 = 요청마다 state 전부 읽기 + 다시 쓰기 (FP32). 가중치 = 그 층 attention 가중치 1회 읽기 (요청 수와 무관)
- B* = state 왕복이 층 가중치와 같아지는 요청 수 — 이보다 많으면 linear 층 이동량의 절반 이상이 state

| 모델 (linear 층) | 층 가중치 | state 왕복 / 요청 | B* | B 64 | B 256 |
|---|---:|---:|---:|---:|---:|
| GDN + GQA (Qwen3.6-27B) | 231.75 MB | 6.29 MB | 37 | 402.65 MB | 1.61 GB |
| KDA + DSA (Kimi K3.1 Pro) | 887.80 MB | 12.58 MB | 71 | 805.31 MB | 3.22 GB |
| GDN + QSA (Qwen3.8-Flash-Next) GDN 층 | 115.92 MB | 6.29 MB | 18 | 402.65 MB | 1.61 GB |

### 현재 근사 vs 제안 — linear 층 1개의 요청별 이동 (decode)

| 모델 | 현재 근사 | 현재 / 요청 | 장부 (state + conv 왕복) / 요청 | 장부 ÷ 현재 |
|---|---:|---:|---:|---:|
| GDN + GQA (Qwen3.6-27B) | full 층 모양 GQA, 4토큰 창 | 16.38 KB | 6.41 MB | 392배 |
| KDA + DSA (Kimi K3.1 Pro) | MLA latent, 128토큰 창 (Kimi-K3 config) | 147.46 KB | 13.03 MB | 88배 |

### 현재 근사의 linear 층 투영 가중치 — 템플릿 모양 vs 실제

| 모델 | 현재 템플릿 | 현재 파라미터 수 | 실제 파라미터 수 | 현재 바이트/값 | 실제 바이트/값 | 현재 ÷ 실제 (바이트) |
|---|---:|---:|---:|---:|---:|---:|
| GDN + GQA (Qwen3.6-27B) | llama 템플릿 (Head 24 · KVHead 4 · 256) | 73,400,320 | 115,834,880 | BF16 2 B | BF16 2 B | 63% |
| KDA + DSA (Kimi K3.1 Pro) | MLA 템플릿 (q_lora 1536 · kv_lora 512 · head 96) | 144,113,664 | 443,580,416 | MXFP4 0.5 B (quant_method 하나) | BF16 2 B (양자화 제외 목록) | 8% |

## H. 추측 디코딩 verify — 1 + K query의 선택 합집합 (sparse 층 1개 · 요청 1개)

- query마다 따로 고름 → 실제로 읽는 줄 = 합집합. ρ = 이웃 query 선택이 겹치는 비율 (측정 필요한 파라미터)
- 읽는 줄 ≈ k · (1 + K · (1 − ρ)), 범위 k (전부 겹침) ~ (1 + K) · k (안 겹침)

| 모델 | draft 수 | ρ = 1 | ρ = 0.9 | ρ = 0.5 | ρ = 0 |
|---|---:|---:|---:|---:|---:|
| DSA (DeepSeek-V3.2) | K 3 | 1.34 MB | 1.75 MB | 3.36 MB | 5.37 MB |
| CSA + HCA (DeepSeek-V4-Flash) | K 3 | 299.01 KB | 388.71 KB | 747.52 KB | 1.20 MB |
| GDN + QSA (Qwen3.8-Flash-Next) | K 3 | 4.19 MB | 5.45 MB | 10.49 MB | 16.78 MB |

## I. 기존 MSA (MiniMax-M3) — 토큰당 KV 저장 식 점검 (GPU 1장)

- 현재 `minimax_m3_memory.kv_bytes_per_token` = (2 · 층 · KV head · head 폭 + MSA 층 · 색인 폭) × KV 바이트 — 색인 캐시도 KV dtype을 따름
- 조사 문서(EAGLE-3/MiniMax-M3/01_target_모델.md) · InferenceX 주석 = 색인 캐시는 KV dtype과 무관하게 BF16

| KV 형식 | 현재 식 (B/토큰) | 색인 BF16 고정 (B/토큰) | 현재 ÷ 고정 |
|---|---:|---:|---:|
| BF16 KV | 45,312 | 45,312 | 100% |
| FP8 KV | 22,656 | 29,952 | 76% |

## J. 골라 읽기 attention — 1바이트당 계산 횟수 (query 1개, decode)

- H200 기준 경계: BF16 206 FLOP/B · FP8 412 FLOP/B (피크 ÷ HBM 4.8 TB/s)
- 1줄을 여러 q head가 같이 씀 → MQA(KV head 1개)는 줄당 계산이 많고, GQA는 KV head마다 줄을 읽어 적음
- 경계보다 크면 계산이 병목 → attention 연산 효율(tile 채움 · split)이, 작으면 골라 읽기 효율(η_g)이 시간을 정함

| 모델 | attention 모양 | 줄 1개 (토큰 · 엔트리) | 줄 1개당 FLOP | FLOP / B |
|---|---:|---:|---:|---:|
| DSA (DeepSeek-V3.2) | MQA · head 128 | 656 B | 278,528 | 425 |
| KDA + DSA (Kimi K3.1 Pro) DSA 층 | MQA · head 96 | 1.15 KB | 208,896 | 181 |
| CSA + HCA (DeepSeek-V4-Flash) CSA 층 | MQA · head 64 | 584 B | 131,072 | 224 |
| GDN + QSA (Qwen3.8-Flash-Next) QSA 층 | GQA · q 24 / KV 2 | 2.05 KB | 24,576 | 12 |
| MSA (MiniMax-M3) | GQA · q 64 / KV 4 | 2.05 KB | 32,768 | 16 |

## K. 모델별 층 종류 op 목록 (decode 1스텝, 요청 B개가 모두 문맥 T)

- 시뮬레이터 STAGE 그래프 `operations()`의 시제품 — `layer_types()`. 바이트 분류는 02 문서 2.3절
- 이론 하한 = max(바이트 ÷ 4.8 TB/s, FLOP ÷ 그 연산기 피크) — 효율 · 커널 gap · top-k 지연(02 문서 2.4 (c)) 미포함
- 검사: 층 종류별 요청별 데이터 바이트 × 층 수의 합 = 장부(model.yaml) 요청별 데이터 읽기 + 쓰기

### DSA (DeepSeek-V3.2)

**B 1 · T 128K** — 요청별 데이터 op 합 1.14 GB / 장부 1.14 GB → 일치

| 층 종류 | op | kind | 연산기 | FLOP | 주요 바이트 | 하한 µs | 병목 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DSA 층 ×61 | q_a · kv_a 투영 | `gemm` | tensor_fp8 | 30.28 MFLOP | weight 15.14 MB | 3.16 | 메모리 |
| DSA 층 ×61 | q 업투영 | `gemm` | tensor_fp8 | 75.50 MFLOP | weight 37.75 MB | 7.88 | 메모리 |
| DSA 층 ×61 | W_UK 흡수 | `gemm` | tensor_bf16 | 16.78 MFLOP | weight 16.78 MB | 3.53 | 메모리 |
| DSA 층 ×61 | 색인 투영 (q · k · w) | `gemm` | tensor_fp8 | 27.92 MFLOP | weight 15.34 MB | 3.20 | 메모리 |
| DSA 층 ×61 | KV · 색인 키 쓰기 | `cache_write` | - | — | kv_w 656 B, idx_w 132 B | 0.00 | 메모리 |
| DSA 층 ×61 | 색인 점수 | `idx_score` | tensor_fp8 | 2.16 GFLOP | idx_r 17.30 MB, select_w 524.29 KB | 3.71 | 메모리 |
| DSA 층 ×61 | top-k | `topk` | select | — | select_r 524.29 KB, select_w 8.19 KB | 0.11 | 메모리 |
| DSA 층 ×61 | 골라 읽기 attention | `sparse_attn` | tensor_bf16 | 570.43 MFLOP | kv_gather 1.34 MB, select_r 8.19 KB | 0.58 | 계산 |
| DSA 층 ×61 | split 합치기 | `combine` | simt_fp32 | 6.29 MFLOP | split_w 8.40 MB, split_r 8.40 MB | 3.50 | 메모리 |
| DSA 층 ×61 | W_UV 풀기 | `gemm` | tensor_bf16 | 16.78 MFLOP | weight 16.78 MB | 3.53 | 메모리 |
| DSA 층 ×61 | 출력 투영 | `gemm` | tensor_fp8 | 234.88 MFLOP | weight 117.44 MB | 24.48 | 메모리 |
| DSA 층 ×61 | **층 합** |  |  |  |  | **53.7** | 모델 3.27 ms |

**B 64 · T 32K** — 요청별 데이터 op 합 22.13 GB / 장부 22.13 GB → 일치

| 층 종류 | op | kind | 연산기 | FLOP | 주요 바이트 | 하한 µs | 병목 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DSA 층 ×61 | q_a · kv_a 투영 | `gemm` | tensor_fp8 | 1.94 GFLOP | weight 15.14 MB | 3.40 | 메모리 |
| DSA 층 ×61 | q 업투영 | `gemm` | tensor_fp8 | 4.83 GFLOP | weight 37.75 MB | 8.56 | 메모리 |
| DSA 층 ×61 | W_UK 흡수 | `gemm` | tensor_bf16 | 1.07 GFLOP | weight 16.78 MB | 5.68 | 메모리 |
| DSA 층 ×61 | 색인 투영 (q · k · w) | `gemm` | tensor_fp8 | 1.79 GFLOP | weight 15.34 MB | 3.65 | 메모리 |
| DSA 층 ×61 | KV · 색인 키 쓰기 | `cache_write` | - | — | kv_w 41.98 KB, idx_w 8.45 KB | 0.01 | 메모리 |
| DSA 층 ×61 | 색인 점수 | `idx_score` | tensor_fp8 | 34.63 GFLOP | idx_r 276.82 MB, select_w 8.39 MB | 59.42 | 메모리 |
| DSA 층 ×61 | top-k | `topk` | select | — | select_r 8.39 MB, select_w 524.29 KB | 1.86 | 메모리 |
| DSA 층 ×61 | 골라 읽기 attention | `sparse_attn` | tensor_bf16 | 36.51 GFLOP | kv_gather 85.98 MB, select_r 524.29 KB | 36.91 | 계산 |
| DSA 층 ×61 | W_UV 풀기 | `gemm` | tensor_bf16 | 1.07 GFLOP | weight 16.78 MB | 5.68 | 메모리 |
| DSA 층 ×61 | 출력 투영 | `gemm` | tensor_fp8 | 15.03 GFLOP | weight 117.44 MB | 25.09 | 메모리 |
| DSA 층 ×61 | **층 합** |  |  |  |  | **150.3** | 모델 9.17 ms |

### CSA + HCA (DeepSeek-V4-Flash)

**B 1 · T 128K** — 요청별 데이터 op 합 112.91 MB / 장부 112.91 MB → 일치

| 층 종류 | op | kind | 연산기 | FLOP | 주요 바이트 | 하한 µs | 병목 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CSA 층 ×21 | q_a · 창 KV 투영 | `gemm` | tensor_fp8 | 12.58 MFLOP | weight 6.29 MB | 1.31 | 메모리 |
| CSA 층 ×21 | 압축기 투영 | `gemm` | tensor_bf16 | 16.78 MFLOP | weight 16.78 MB | 3.50 | 메모리 |
| CSA 층 ×21 | q 업투영 | `gemm` | tensor_fp8 | 67.11 MFLOP | weight 33.55 MB | 7.00 | 메모리 |
| CSA 층 ×21 | 색인 투영 (q · 압축기 · w) | `gemm` | tensor_fp8 | 21.50 MFLOP | weight 13.11 MB | 2.73 | 메모리 |
| CSA 층 ×21 | 창 쓰기 · 압축 · 색인 키 | `compress` | simt_fp32 | 3.84 KFLOP | cst_w 10.24 KB, cst_r 10.24 KB, kv_w 730 B, idx_w 33 B | 0.00 | 메모리 |
| CSA 층 ×21 | 색인 점수 | `idx_score` | tensor_fp8 | 541.07 MFLOP | idx_r 4.33 MB, select_w 131.07 KB | 0.93 | 메모리 |
| CSA 층 ×21 | top-k | `topk` | select | — | select_r 131.07 KB, select_w 2.05 KB | 0.03 | 메모리 |
| CSA 층 ×21 | 골라 읽기 + 창 attention | `sparse_attn` | tensor_bf16 | 83.89 MFLOP | kv_gather 299.01 KB, kv_stream 74.75 KB, select_r 2.05 KB | 0.08 | 계산 |
| CSA 층 ×21 | 출력 LoRA a (그룹) | `gemm` | tensor_fp8 | 67.11 MFLOP | weight 33.55 MB | 7.01 | 메모리 |
| CSA 층 ×21 | 출력 LoRA b | `gemm` | tensor_fp8 | 67.11 MFLOP | weight 33.55 MB | 7.00 | 메모리 |
| CSA 층 ×21 | **층 합** |  |  |  |  | **29.6** | 모델 0.62 ms |
| HCA 층 ×20 | q_a · 창 KV 투영 | `gemm` | tensor_fp8 | 12.58 MFLOP | weight 6.29 MB | 1.31 | 메모리 |
| HCA 층 ×20 | 압축기 투영 | `gemm` | tensor_bf16 | 8.39 MFLOP | weight 8.39 MB | 1.75 | 메모리 |
| HCA 층 ×20 | q 업투영 | `gemm` | tensor_fp8 | 67.11 MFLOP | weight 33.55 MB | 7.00 | 메모리 |
| HCA 층 ×20 | 창 쓰기 · 압축 | `compress` | simt_fp32 | 3.07 KFLOP | cst_w 4.10 KB, cst_r 4.10 KB, kv_w 589 B | 0.00 | 메모리 |
| HCA 층 ×20 | 압축 엔트리 + 창 attention | `attn_dense` | tensor_bf16 | 150.99 MFLOP | kv_stream 672.77 KB | 0.15 | 계산 |
| HCA 층 ×20 | 출력 LoRA a (그룹) | `gemm` | tensor_fp8 | 67.11 MFLOP | weight 33.55 MB | 7.01 | 메모리 |
| HCA 층 ×20 | 출력 LoRA b | `gemm` | tensor_fp8 | 67.11 MFLOP | weight 33.55 MB | 7.00 | 메모리 |
| HCA 층 ×20 | **층 합** |  |  |  |  | **24.2** | 모델 0.48 ms |
| 창 층 ×2 | q_a · 창 KV 투영 | `gemm` | tensor_fp8 | 12.58 MFLOP | weight 6.29 MB | 1.31 | 메모리 |
| 창 층 ×2 | q 업투영 | `gemm` | tensor_fp8 | 67.11 MFLOP | weight 33.55 MB | 7.00 | 메모리 |
| 창 층 ×2 | 창 쓰기 | `cache_write` | - | — | kv_w 584 B | 0.00 | 메모리 |
| 창 층 ×2 | 창 attention | `attn_dense` | tensor_bf16 | 16.78 MFLOP | kv_stream 74.75 KB | 0.02 | 계산 |
| 창 층 ×2 | 출력 LoRA a (그룹) | `gemm` | tensor_fp8 | 67.11 MFLOP | weight 33.55 MB | 7.01 | 메모리 |
| 창 층 ×2 | 출력 LoRA b | `gemm` | tensor_fp8 | 67.11 MFLOP | weight 33.55 MB | 7.00 | 메모리 |
| 창 층 ×2 | **층 합** |  |  |  |  | **22.3** | 모델 0.04 ms |

**B 64 · T 32K** — 요청별 데이터 op 합 2.29 GB / 장부 2.29 GB → 일치

| 층 종류 | op | kind | 연산기 | FLOP | 주요 바이트 | 하한 µs | 병목 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CSA 층 ×21 | q_a · 창 KV 투영 | `gemm` | tensor_fp8 | 805.31 MFLOP | weight 6.29 MB | 1.46 | 메모리 |
| CSA 층 ×21 | 압축기 투영 | `gemm` | tensor_bf16 | 1.07 GFLOP | weight 16.78 MB | 3.60 | 메모리 |
| CSA 층 ×21 | q 업투영 | `gemm` | tensor_fp8 | 4.29 GFLOP | weight 33.55 MB | 7.89 | 메모리 |
| CSA 층 ×21 | 색인 투영 (q · 압축기 · w) | `gemm` | tensor_fp8 | 1.38 GFLOP | weight 13.11 MB | 2.87 | 메모리 |
| CSA 층 ×21 | 창 쓰기 · 압축 · 색인 키 | `compress` | simt_fp32 | 245.76 KFLOP | cst_w 655.36 KB, cst_r 655.36 KB, kv_w 46.72 KB, idx_w 2.11 KB | 0.28 | 메모리 |
| CSA 층 ×21 | 색인 점수 | `idx_score` | tensor_fp8 | 8.66 GFLOP | idx_r 69.21 MB, select_w 2.10 MB | 14.85 | 메모리 |
| CSA 층 ×21 | top-k | `topk` | select | — | select_r 2.10 MB, select_w 131.07 KB | 0.46 | 메모리 |
| CSA 층 ×21 | 골라 읽기 + 창 attention | `sparse_attn` | tensor_bf16 | 5.37 GFLOP | kv_gather 19.14 MB, kv_stream 4.78 MB, select_r 131.07 KB | 5.43 | 계산 |
| CSA 층 ×21 | 출력 LoRA a (그룹) | `gemm` | tensor_fp8 | 4.29 GFLOP | weight 33.55 MB | 8.08 | 메모리 |
| CSA 층 ×21 | 출력 LoRA b | `gemm` | tensor_fp8 | 4.29 GFLOP | weight 33.55 MB | 7.32 | 메모리 |
| CSA 층 ×21 | **층 합** |  |  |  |  | **52.3** | 모델 1.10 ms |
| HCA 층 ×20 | q_a · 창 KV 투영 | `gemm` | tensor_fp8 | 805.31 MFLOP | weight 6.29 MB | 1.46 | 메모리 |
| HCA 층 ×20 | 압축기 투영 | `gemm` | tensor_bf16 | 536.87 MFLOP | weight 8.39 MB | 1.86 | 메모리 |
| HCA 층 ×20 | q 업투영 | `gemm` | tensor_fp8 | 4.29 GFLOP | weight 33.55 MB | 7.89 | 메모리 |
| HCA 층 ×20 | 창 쓰기 · 압축 | `compress` | simt_fp32 | 196.61 KFLOP | cst_w 262.14 KB, cst_r 262.14 KB, kv_w 37.67 KB | 0.12 | 메모리 |
| HCA 층 ×20 | 압축 엔트리 + 창 attention | `attn_dense` | tensor_bf16 | 3.22 GFLOP | kv_stream 14.35 MB | 3.26 | 계산 |
| HCA 층 ×20 | 출력 LoRA a (그룹) | `gemm` | tensor_fp8 | 4.29 GFLOP | weight 33.55 MB | 8.08 | 메모리 |
| HCA 층 ×20 | 출력 LoRA b | `gemm` | tensor_fp8 | 4.29 GFLOP | weight 33.55 MB | 7.32 | 메모리 |
| HCA 층 ×20 | **층 합** |  |  |  |  | **30.0** | 모델 0.60 ms |
| 창 층 ×2 | q_a · 창 KV 투영 | `gemm` | tensor_fp8 | 805.31 MFLOP | weight 6.29 MB | 1.46 | 메모리 |
| 창 층 ×2 | q 업투영 | `gemm` | tensor_fp8 | 4.29 GFLOP | weight 33.55 MB | 7.89 | 메모리 |
| 창 층 ×2 | 창 쓰기 | `cache_write` | - | — | kv_w 37.38 KB | 0.01 | 메모리 |
| 창 층 ×2 | 창 attention | `attn_dense` | tensor_bf16 | 1.07 GFLOP | kv_stream 4.78 MB | 1.09 | 계산 |
| 창 층 ×2 | 출력 LoRA a (그룹) | `gemm` | tensor_fp8 | 4.29 GFLOP | weight 33.55 MB | 8.08 | 메모리 |
| 창 층 ×2 | 출력 LoRA b | `gemm` | tensor_fp8 | 4.29 GFLOP | weight 33.55 MB | 7.32 | 메모리 |
| 창 층 ×2 | **층 합** |  |  |  |  | **25.8** | 모델 0.05 ms |

### GDN + QSA (Qwen3.8-Flash-Next)

**B 1 · T 128K** — 요청별 데이터 op 합 381.94 MB / 장부 381.94 MB → 일치

| 층 종류 | op | kind | 연산기 | FLOP | 주요 바이트 | 하한 µs | 병목 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GDN 층 ×36 | 입력 투영 (qkv · z · β · a) | `gemm` | tensor_bf16 | 84.38 MFLOP | weight 84.38 MB | 17.59 | 메모리 |
| GDN 층 ×36 | 짧은 합성곱 | `conv_update` | simt_fp32 | 81.92 KFLOP | conv_r 61.44 KB, conv_w 61.44 KB | 0.03 | 메모리 |
| GDN 층 ×36 | state 갱신 | `state_update` | simt_fp32 | 5.51 MFLOP | state_r 3.15 MB, state_w 3.15 MB | 1.33 | 메모리 |
| GDN 층 ×36 | gate 정규화 | `gated_norm` | simt_fp32 | 49.15 KFLOP | — | 0.01 | 메모리 |
| GDN 층 ×36 | 출력 투영 | `gemm` | tensor_bf16 | 31.46 MFLOP | weight 31.46 MB | 6.56 | 메모리 |
| GDN 층 ×36 | **층 합** |  |  |  |  | **25.5** | 모델 0.92 ms |
| QSA 층 ×12 | q · gate · KV 투영 | `gemm` | tensor_bf16 | 68.16 MFLOP | weight 68.16 MB | 14.21 | 메모리 |
| QSA 층 ×12 | 색인 q · k 투영 | `gemm` | tensor_bf16 | 3.28 MFLOP | weight 3.28 MB | 0.68 | 메모리 |
| QSA 층 ×12 | KV · 블록 키 쓰기 | `cache_write` | - | — | kv_w 2.05 KB, idx_w 64 B | 0.00 | 메모리 |
| QSA 층 ×12 | 블록 점수 | `idx_score` | tensor_bf16 | 33.82 MFLOP | idx_r 8.39 MB, select_w 131.07 KB | 1.77 | 메모리 |
| QSA 층 ×12 | top-k 블록 | `topk` | select | — | select_r 131.07 KB, select_w 2.05 KB | 0.03 | 메모리 |
| QSA 층 ×12 | 블록 attention | `sparse_attn` | tensor_bf16 | 50.33 MFLOP | kv_gather 4.19 MB, select_r 2.05 KB | 0.87 | 메모리 |
| QSA 층 ×12 | 출력 gate | `gated_norm` | simt_fp32 | 24.58 KFLOP | — | 0.01 | 메모리 |
| QSA 층 ×12 | 출력 투영 | `gemm` | tensor_bf16 | 31.46 MFLOP | weight 31.46 MB | 6.56 | 메모리 |
| QSA 층 ×12 | **층 합** |  |  |  |  | **24.1** | 모델 0.29 ms |

**B 64 · T 32K** — 요청별 데이터 op 합 19.61 GB / 장부 19.61 GB → 일치

| 층 종류 | op | kind | 연산기 | FLOP | 주요 바이트 | 하한 µs | 병목 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GDN 층 ×36 | 입력 투영 (qkv · z · β · a) | `gemm` | tensor_bf16 | 5.40 GFLOP | weight 84.38 MB | 18.09 | 메모리 |
| GDN 층 ×36 | 짧은 합성곱 | `conv_update` | simt_fp32 | 5.24 MFLOP | conv_r 3.93 MB, conv_w 3.93 MB | 2.18 | 메모리 |
| GDN 층 ×36 | state 갱신 | `state_update` | simt_fp32 | 352.32 MFLOP | state_r 201.33 MB, state_w 201.33 MB | 84.87 | 메모리 |
| GDN 층 ×36 | gate 정규화 | `gated_norm` | simt_fp32 | 3.15 MFLOP | — | 0.49 | 메모리 |
| GDN 층 ×36 | 출력 투영 | `gemm` | tensor_bf16 | 2.01 GFLOP | weight 31.46 MB | 6.79 | 메모리 |
| GDN 층 ×36 | **층 합** |  |  |  |  | **112.4** | 모델 4.05 ms |
| QSA 층 ×12 | q · gate · KV 투영 | `gemm` | tensor_bf16 | 4.36 GFLOP | weight 68.16 MB | 14.62 | 메모리 |
| QSA 층 ×12 | 색인 q · k 투영 | `gemm` | tensor_bf16 | 209.72 MFLOP | weight 3.28 MB | 0.77 | 메모리 |
| QSA 층 ×12 | KV · 블록 키 쓰기 | `cache_write` | - | — | kv_w 131.07 KB, idx_w 4.10 KB | 0.03 | 메모리 |
| QSA 층 ×12 | 블록 점수 | `idx_score` | tensor_bf16 | 541.07 MFLOP | idx_r 134.22 MB, select_w 2.10 MB | 28.40 | 메모리 |
| QSA 층 ×12 | top-k 블록 | `topk` | select | — | select_r 2.10 MB, select_w 131.07 KB | 0.46 | 메모리 |
| QSA 층 ×12 | 블록 attention | `sparse_attn` | tensor_bf16 | 3.22 GFLOP | kv_gather 268.44 MB, select_r 131.07 KB | 55.95 | 메모리 |
| QSA 층 ×12 | 출력 gate | `gated_norm` | simt_fp32 | 1.57 MFLOP | — | 0.49 | 메모리 |
| QSA 층 ×12 | 출력 투영 | `gemm` | tensor_bf16 | 2.01 GFLOP | weight 31.46 MB | 6.79 | 메모리 |
| QSA 층 ×12 | **층 합** |  |  |  |  | **107.5** | 모델 1.29 ms |

### KDA + DSA (Kimi K3.1 Pro)

**B 1 · T 128K** — 요청별 데이터 op 합 1.37 GB / 장부 1.37 GB → 일치

| 층 종류 | op | kind | 연산기 | FLOP | 주요 바이트 | 하한 µs | 병목 |
|---|---:|---:|---:|---:|---:|---:|---:|
| KDA 층 ×69 | 입력 투영 (qkv · f_a · β · g) | `gemm` | tensor_bf16 | 707.85 MFLOP | weight 707.85 MB | 147.49 | 메모리 |
| KDA 층 ×69 | 감쇠 업투영 f_b | `gemm` | tensor_bf16 | 3.15 MFLOP | weight 3.15 MB | 0.66 | 메모리 |
| KDA 층 ×69 | 짧은 합성곱 | `conv_update` | simt_fp32 | 294.91 KFLOP | conv_r 221.18 KB, conv_w 221.18 KB | 0.12 | 메모리 |
| KDA 층 ×69 | state 갱신 | `state_update` | simt_fp32 | 11.01 MFLOP | state_r 6.29 MB, state_w 6.29 MB | 2.65 | 메모리 |
| KDA 층 ×69 | gate 정규화 | `gated_norm` | simt_fp32 | 98.30 KFLOP | — | 0.02 | 메모리 |
| KDA 층 ×69 | 출력 투영 | `gemm` | tensor_bf16 | 176.16 MFLOP | weight 176.16 MB | 36.71 | 메모리 |
| KDA 층 ×69 | **층 합** |  |  |  |  | **187.7** | 모델 12.95 ms |
| Gated DSA 층 ×24 | q_a · kv_a 투영 | `gemm` | tensor_bf16 | 30.28 MFLOP | weight 30.28 MB | 6.31 | 메모리 |
| Gated DSA 층 ×24 | q 업투영 | `gemm` | tensor_bf16 | 56.62 MFLOP | weight 56.62 MB | 11.80 | 메모리 |
| Gated DSA 층 ×24 | W_UK 흡수 | `gemm` | tensor_bf16 | 12.58 MFLOP | weight 12.58 MB | 2.65 | 메모리 |
| Gated DSA 층 ×24 | 색인 투영 (q · k · w) | `gemm` | tensor_bf16 | 14.88 MFLOP | weight 14.88 MB | 3.10 | 메모리 |
| Gated DSA 층 ×24 | KV · 색인 키 쓰기 | `cache_write` | - | — | kv_w 1.15 KB, idx_w 132 B | 0.00 | 메모리 |
| Gated DSA 층 ×24 | 색인 점수 | `idx_score` | tensor_fp8 | 1.08 GFLOP | idx_r 17.30 MB, select_w 524.29 KB | 3.71 | 메모리 |
| Gated DSA 층 ×24 | top-k | `topk` | select | — | select_r 524.29 KB, select_w 8.19 KB | 0.11 | 메모리 |
| Gated DSA 층 ×24 | 골라 읽기 attention | `sparse_attn` | tensor_bf16 | 427.82 MFLOP | kv_gather 2.36 MB, select_r 8.19 KB | 0.49 | 메모리 |
| Gated DSA 층 ×24 | W_UV 풀기 | `gemm` | tensor_bf16 | 12.58 MFLOP | weight 12.58 MB | 2.65 | 메모리 |
| Gated DSA 층 ×24 | 출력 gate 투영 | `gemm` | tensor_bf16 | 176.16 MFLOP | weight 176.16 MB | 36.71 | 메모리 |
| Gated DSA 층 ×24 | 출력 투영 | `gemm` | tensor_bf16 | 176.16 MFLOP | weight 176.16 MB | 36.71 | 메모리 |
| Gated DSA 층 ×24 | **층 합** |  |  |  |  | **104.2** | 모델 2.50 ms |

**B 64 · T 32K** — 요청별 데이터 op 합 67.79 GB / 장부 67.79 GB → 일치

| 층 종류 | op | kind | 연산기 | FLOP | 주요 바이트 | 하한 µs | 병목 |
|---|---:|---:|---:|---:|---:|---:|---:|
| KDA 층 ×69 | 입력 투영 (qkv · f_a · β · g) | `gemm` | tensor_bf16 | 45.30 GFLOP | weight 707.85 MB | 148.98 | 메모리 |
| KDA 층 ×69 | 감쇠 업투영 f_b | `gemm` | tensor_bf16 | 201.33 MFLOP | weight 3.15 MB | 0.99 | 메모리 |
| KDA 층 ×69 | 짧은 합성곱 | `conv_update` | simt_fp32 | 18.87 MFLOP | conv_r 14.16 MB, conv_w 14.16 MB | 7.86 | 메모리 |
| KDA 층 ×69 | state 갱신 | `state_update` | simt_fp32 | 704.64 MFLOP | state_r 402.65 MB, state_w 402.65 MB | 169.74 | 메모리 |
| KDA 층 ×69 | gate 정규화 | `gated_norm` | simt_fp32 | 6.29 MFLOP | — | 0.98 | 메모리 |
| KDA 층 ×69 | 출력 투영 | `gemm` | tensor_bf16 | 11.27 GFLOP | weight 176.16 MB | 37.22 | 메모리 |
| KDA 층 ×69 | **층 합** |  |  |  |  | **365.8** | 모델 25.24 ms |
| Gated DSA 층 ×24 | q_a · kv_a 투영 | `gemm` | tensor_bf16 | 1.94 GFLOP | weight 30.28 MB | 6.56 | 메모리 |
| Gated DSA 층 ×24 | q 업투영 | `gemm` | tensor_bf16 | 3.62 GFLOP | weight 56.62 MB | 12.33 | 메모리 |
| Gated DSA 층 ×24 | W_UK 흡수 | `gemm` | tensor_bf16 | 805.31 MFLOP | weight 12.58 MB | 4.26 | 메모리 |
| Gated DSA 층 ×24 | 색인 투영 (q · k · w) | `gemm` | tensor_bf16 | 952.11 MFLOP | weight 14.88 MB | 3.44 | 메모리 |
| Gated DSA 층 ×24 | KV · 색인 키 쓰기 | `cache_write` | - | — | kv_w 73.73 KB, idx_w 8.45 KB | 0.02 | 메모리 |
| Gated DSA 층 ×24 | 색인 점수 | `idx_score` | tensor_fp8 | 17.31 GFLOP | idx_r 276.82 MB, select_w 8.39 MB | 59.42 | 메모리 |
| Gated DSA 층 ×24 | top-k | `topk` | select | — | select_r 8.39 MB, select_w 524.29 KB | 1.86 | 메모리 |
| Gated DSA 층 ×24 | 골라 읽기 attention | `sparse_attn` | tensor_bf16 | 27.38 GFLOP | kv_gather 150.99 MB, select_r 524.29 KB | 31.57 | 메모리 |
| Gated DSA 층 ×24 | W_UV 풀기 | `gemm` | tensor_bf16 | 805.31 MFLOP | weight 12.58 MB | 4.26 | 메모리 |
| Gated DSA 층 ×24 | 출력 gate 투영 | `gemm` | tensor_bf16 | 11.27 GFLOP | weight 176.16 MB | 37.22 | 메모리 |
| Gated DSA 층 ×24 | 출력 투영 | `gemm` | tensor_bf16 | 11.27 GFLOP | weight 176.16 MB | 37.22 | 메모리 |
| Gated DSA 층 ×24 | **층 합** |  |  |  |  | **198.1** | 모델 4.76 ms |

## L. 격자 검사

- 조건: B ∈ {1, 8, 64, 256} × T ∈ {2K, 8K, 32K, 128K} (16개)
- 층 1개 op 식 ↔ 장부 (A절 방식, 모델 6개 · 바이트 항목별): 496 / 496 일치
- 모델 전체 op 합 ↔ 장부 요청별 데이터 (K절 방식, 모델 4개): 64 / 64 일치
- 장부 식은 문맥이 선택 수 이상(T ≥ k)이라고 전제 → 격자는 2K부터

