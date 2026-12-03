# Sparse · Hybrid attention 시뮬레이터 모델링 — LLMServingSim 기준

LLMServingSim(ServeTwin)의 attention 비용을 sparse · hybrid 구조에 맞게 자세히 쪼개는 방안 정리.
roofline + HW/SW 오버헤드 구조는 그대로 두고, **KV 읽는 양 · 저장량 · 색인 · top-k · gather · state 갱신**을 op 단위로 나눠 계산하는 것이 목표.

> **먼저 읽을 것: [guide-roofline.md](guide-roofline.md) — roofline 수식으로 보는 sparse · linear attention (가장 짧은 버전, 그림 16장)**
> roofline 식 → Full → Sparse(저장량 vs 읽는 양 · 연속 vs 흩어진 읽기 · 블록 vs 토큰 · 그 밖의 갈래) → Linear(지금 근사 → state 읽기 · 쓰기 → 읽는 모양 · 연산기 → 종류별 손잡이 → 그 밖의 요소 → prefill)를 같은 틀(실제 연산 ↔ roofline 식) 그림으로, 식의 어디가 바뀌는지만
>
> **개념 정리: [guide.md](guide.md) — 쉬운 정리 (그림 8장)**
> 지금 시뮬레이터가 attention을 세는 방식 → sparse · hybrid에서 달라지는 것 → 동료 의견 3가지(저장량 ≠ 읽는 양 · 연속 vs 흩어진 읽기 · 토큰 vs 블록)를 개념 위주로. 아래 README 요약과 01 ~ 06은 코드 위치 · op 식까지 적은 자세한 버전
>
> **자세한 버전: [guide-dataflow.md](guide-dataflow.md) — GPU 데이터 이동으로 보는 모델링 (그림 14장)**
> 작은 예제(과거 토큰 8개)로 Full · DSA의 코드 한 줄이 무엇을 읽고 쓰고 기다리는지 손으로 셈 → 실제 128K 수치 → 같은 알고리즘의 다른 구현(커널 합침 · split) → 바이트로 설명 안 되는 top-k · 골라 읽기 → Hybrid state → 값의 출처(구조 · 구현 · 측정) → 동료 의견 → 구현 순서와 판단 기준. 모델링 포인트 9개 · 모델별 비교는 끝의 참조표

- 기준 시뮬레이터: `~/vLLMsim/LLMServingSim` `rebuttal-minimax-eagle3` 브랜치 + `~/vLLMsim/stage` (2026-12-02 확인)
- 기준 모델 · 수치: [dataflow-claude](../dataflow-claude/README.md)의 yaml 장부 (커널별 HBM 읽기 · 쓰기)
- 수치는 손으로 쓰지 않음 — [numbers.md](numbers.md)는 [tools/sim_terms.py](tools/sim_terms.py)가 생성

---

## 요약

> **지금 시뮬레이터는 attention을 "KV를 몇 토큰 읽는 노드 1개"로 계산함. sparse · hybrid가 새로 만든 비용 — 색인 키 전부 읽기 · top-k · 흩어진 읽기 · state 왕복 — 은 대부분 빠져 있음.**

- **스텝당 이동량 오차가 조건마다 반대 방향으로 생김** ([numbers.md](numbers.md) C절 — 요청별 데이터의 읽기 + 쓰기)
  - 긴 문맥은 과대: DSA를 지금처럼 MLA 경로로 돌리면 KV를 전부 읽어 요청별 데이터 이동이 장부의 2~4배 (B 1 · 128K에서 4.05배)
  - 많은 요청은 과소: hybrid linear 층의 state 왕복이 빠져 KDA + DSA는 B 256 · 8K에서 장부의 0.23배
- **메모리가 낙관적임** ([numbers.md](numbers.md) B절)
  - hybrid의 요청당 state(고정 크기)를 0으로 셈 → 2K 문맥 요청 1개의 저장량을 KDA + DSA는 실제의 11%, GDN + GQA는 47%로 셈
  - 결과적으로 동시 요청 수 · 선점 · TTFT가 실제보다 좋게 나옴
- **방향: attention을 op 사슬로 쪼갬**
  - sparse 층 = 색인 점수 → top-k → 골라 읽기 attention (→ split 합치기)
  - hybrid linear 층 = conv 갱신 → state 갱신 (decode) / chunk scan (prefill)
  - op마다 "데이터 종류별 바이트 · 접근 모양(연속 · 흩어짐) · 연산기 · 병렬 행 수 · 앞 op 의존"을 적고, 비용식을 op 종류별로 다르게 둠
- **측정으로 정해야 할 값이 구조마다 다름**
  - top-k: 요청이 적으면 행 하나의 처리 지연이 시간을 정함 — 이론 하한(바이트만)은 DSA 층당 0.1 µs지만 예전 V4 경로가 쓴 prior(LMSYS 측정)는 B 1에서 층당 15 µs → 측정 없이 B 1 결과를 믿기 어려움
  - 골라 읽기 attention: MQA형(DSA · CSA)은 1바이트당 계산이 많아 attention 계산 효율이, GQA형(QSA · MSA)은 gather 실효 대역폭이 시간을 정함 ([numbers.md](numbers.md) J절)
  - state 갱신: 요청 수에 비례하는 메모리 읽기 — B 작을 때 SM 점유만 확인하면 됨
- **기존 자산을 다시 씀**
  - MiniMax-M3 MSA 그래프(`sparse_index` op), 예전 V4 경로(`entry_sums` · `state_bytes_per_request`), `memory_model.request_state_bytes()` 훅, N13 GPU work model(`MemoryService` · tile 점유)
  - 새로 만들 것 = top-k · gather 효율 · state 갱신 · chunk scan 비용식, 요청별 합, 저장량 식
- **우선순위:** ① 저장량(state · 색인 키) → ② hybrid decode state op → ③ sparse op 사슬 + 요청별 합 → ④ prefill → ⑤ verify · prefix cache · KV 계층 ([06](06-plan.md))
- **이후:** op 단위로 나눠 두면 op마다 장치 배치를 바꿔 기준 보고서의 HW 방향(state 갱신 PIM · 메모리 근처 색인 · top-k 전용 처리 · 계층형 KV)을 같은 시뮬레이터에서 비교 가능 ([06](06-plan.md) 6.7절)

---

## 문서 목록

| 문서 | 내용 |
|---|---|
| **[guide-roofline.md](guide-roofline.md)** | **roofline 수식으로 보는 sparse · linear attention — 식의 어디가 바뀌는지만, 짧게 (먼저 읽기)**. 코드 [tools/make_roofline_figs.py](tools/make_roofline_figs.py) |
| **[guide.md](guide.md)** | **쉬운 정리 — 개념 · 그림 위주, 동료 의견 반영**. 그림 [figures/](figures/) · 코드 [tools/make_guide_figs.py](tools/make_guide_figs.py) |
| **[guide-dataflow.md](guide-dataflow.md)** | **데이터 이동으로 보는 모델링 — 작은 예제 · 구현 차이 · 구현 순서, 포인트 ① ~ ⑨ (자세한 버전)**. 코드 [tools/make_dataflow_figs.py](tools/make_dataflow_figs.py) |
| [01-sim-today.md](01-sim-today.md) | 현재 시뮬레이터가 attention · KV를 계산하는 세 경로, sparse · hybrid 관련 구현과 빈틈 12개 |
| [02-op-model.md](02-op-model.md) | 공통 틀 — op 종류, op 기술자 필드, op 종류별 시간 식, 직렬 의존, 요청별 합, 단계(decode · prefill · verify), 저장량, 보정 파라미터 |
| [03-sparse.md](03-sparse.md) | Sparse 상세 — 색인 점수 · top-k · 골라 읽기 · split 합치기 · 압축 · 저장량 · prefill · verify · 기존 M3 MSA 다듬기 |
| [04-hybrid.md](04-hybrid.md) | Hybrid 상세 — layer plan, conv · state 갱신, chunk prefill, 혼합 배치, verify, 저장량 · 선점 · P/D, prefix cache |
| [models/](models/) (05) | 모델별 적용 — 층 구성, 층 종류별 op 표(실제 차원), 저장량, 시뮬레이터에 넣는 방법, 확인할 것 |
| [06-plan.md](06-plan.md) | 구현 계획 — 넣을 경로, 단계 P0~P5, 바꿀 파일, 측정 목록, 검증, 위험 |
| [numbers.md](numbers.md) | 생성 수치 — A 장부 대조 · B 저장량 · C 스텝 이동 · D mean-field 오차 · E top-k 작업량 · F prefill · G hybrid · H verify · I M3 점검 · J 골라 읽기 병목 · K 모델별 op 목록 · L 격자 검사 |
| [tools/sim_terms.py](tools/sim_terms.py) | 수치 생성 + 층 종류별 op 목록 시제품(`layer_types()`) — 시뮬레이터 그래프가 맞춰야 할 기대값 |

읽는 순서: README → 01 → 02 → 03 · 04 (관심 구조) → models/ → 06

모델 문서: [DSA](models/dsa-v32.md) · [CSA + HCA](models/csa-v4flash.md) · [GDN + QSA](models/qsa-qwen38.md) · [KDA + DSA](models/kda-k3.md)

**수치 다시 만들기** — dataflow-claude 도구가 torch를 import하므로 torch 있는 venv 사용

```
<op-extraction-project>/llm-arch-tracer/.venv/Scripts/python.exe tools/sim_terms.py   # → numbers.md
```

- 검사 실패 시 stderr에 `[경고]` 출력. 현재 격자 16개 조건에서 op 식 ↔ 장부 전부 일치 (numbers L절)

---

## 대상 모델

dataflow-claude 기준 모델 6개 중 시뮬레이터 모델링 쟁점이 겹치지 않게 4개를 고름. 나머지 2개는 비교 · 검증용.

| attention 이름 | 모델 | 구조 | 고른 이유 | 시뮬레이터 현황 | 문서 |
|---|---|---|---|---|---|
| DSA | DeepSeek-V3.2 | 61층 전부 DSA (토큰 단위 top-k 2,048) | sparse 기본형 — 색인 키 전부 읽기 · 토큰 단위 gather · split 합치기 | R1 MLA 경로로만 가능 (전부 읽음) | [models/dsa-v32.md](models/dsa-v32.md) |
| CSA + HCA | DeepSeek-V4-Flash | 창 2 + CSA 21 + HCA 20 | 압축 + 선택 + 최근 창, 압축기 state | 예전 브랜치에 V4-Pro 경로 (창 층 미지원), 현재 브랜치에 없음 | [models/csa-v4flash.md](models/csa-v4flash.md) |
| GDN + QSA | Qwen3.8-Flash-Next | GDN 36 + QSA 12 | hybrid + 블록 단위 sparse | Qwen3.5 근사 (GDN = 4토큰 창 attention) | [models/qsa-qwen38.md](models/qsa-qwen38.md) |
| KDA + DSA | Kimi K3.1 Pro | KDA 69 + Gated DSA 24 | hybrid + 토큰 단위 sparse, 요청당 state 가장 큼 | Kimi-K3 config (KDA = MLA 128토큰 창) | [models/kda-k3.md](models/kda-k3.md) |
| Full MLA | DeepSeek-V3.1 | 61층 MLA | 기준선 — 현재 R1 경로와 같음 | 그대로 사용 | — |
| GDN + GQA | Qwen3.6-27B | GDN 48 + GQA 16 | 참조 구현으로 검증된 GDN 층 — hybrid 수치 예 | Qwen3.5 근사와 같은 방식 | 04 수치 예 |

시뮬레이터에 이미 있는 sparse 구현 = **MiniMax-M3 MSA** (128토큰 블록 top-16). 기준 모델은 아니지만 03 문서에서 출발점으로 씀.

---

## 이 문서에서 쓰는 말

| 말 | 뜻 |
|---|---|
| 장부 | dataflow-claude yaml에서 계산한 커널별 HBM 읽기 · 쓰기. 시뮬레이터 op가 맞춰야 할 기준값 |
| 현재 sim | 위 브랜치의 일반 경로 식을 같은 조건에 적용한 값 (`tools/sim_terms.py`의 `current()`) |
| 요청별 데이터 | 요청마다 쌓이는 데이터 — KV cache · 색인 키 · recurrent state · conv state · 압축기 state |
| 저장량 | 요청 데이터가 메모리에 차지하는 크기 (메모리 모델 · admission 입력) |
| 스텝당 읽기 · 쓰기 | decode 1스텝(요청마다 새 토큰 1개)에서 HBM을 오가는 바이트 |
| 연속 읽기 · 골라 읽기 | 주소가 이어진 읽기(stream) · top-k로 고른 흩어진 줄 읽기(gather) |
| state 왕복 | linear 층이 매 스텝 state 전부를 읽고 다시 쓰는 것 |
| 요청별 합 | 배치의 op 작업량을 요청마다 계산해 더한 값. 대표 길이 하나(mean-field)에 식을 적용한 값과 구분 |
| op | 시뮬레이터 그래프의 비용 단위 하나. 보통 엔진 커널 1개 (M3 그래프의 `operations()` 항목과 같은 수준) |
| B · T | 동시 요청 수 · 문맥 길이(토큰) |
