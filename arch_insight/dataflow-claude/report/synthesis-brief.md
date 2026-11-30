# Sparse · Hybrid attention 요약 — attention 몫 · 데이터별 몫 · HW 요구

회의 공유용 요약 · 2026.11 · 모델 5개(기준선 1 · sparse 2 · hybrid 2)의 decode 1스텝을 같은 틀로 비교 (H200 기준 이론 계산)

| 이름 | 모델 | 구조 |
|---|---|---|
| **Full MLA** (기준선) | DeepSeek-V3.1 | 저장한 KV를 매 스텝 전부 읽음 |
| **DSA** | DeepSeek-V3.2 | sparse — 작은 색인 키로 KV 2,048줄을 골라 읽음 |
| **CSA + HCA** | DeepSeek-V4-Flash | sparse + 압축 — KV를 압축해 저장하고, 일부 층은 골라 읽음 |
| **KDA + DSA** | Kimi K3.1 Pro | hybrid — linear attention(KDA) 69층 + DSA 24층 |
| **GDN + QSA** | Qwen3.8-Flash-Next | hybrid — linear attention(GDN) 36층 + 블록 단위로 골라 읽는 QSA 12층 |

> **이 자료에서 쓰는 말**
> - **attention 몫:** attention 층의 가중치 · 투영 + 요청마다 쌓이는 데이터(KV · 색인 키 · state)와 그 연산
> - **MoE 몫:** MoE expert · router · dense FFN. 기타 = LM head · 임베딩 등
> - **저장량 / 읽기·쓰기량:** HBM에 저장해 둔 양 / 스텝마다 HBM에서 읽고 쓰는 양
> - **이론 시간:** 커널마다 '계산 시간'과 'HBM 읽기·쓰기 시간' 중 긴 쪽을 더한 값. latency의 하한이며 실행 · 동기화 지연은 빠짐
> - **색인 키 · state:** 색인 키는 sparse가 고를 KV를 정하려고 따로 저장하는 작은 키, state는 linear attention이 요청마다 들고 있는 고정 크기 상태값

<sub>기본 조건 = 문맥 128K · 요청 32개. 요청 256개 · 128K는 다섯 모델 모두 구성 장수로는 HBM이 모자라는 조건 (예: Full MLA는 H200 8장 구성인데 15장 필요) — 같은 입력에서의 비교로만 읽음</sub>

---

## 요약

**1. 최신 sparse · hybrid는 attention의 읽기 · 시간 부담을 크게 줄여, decode 시간의 대부분을 다시 MoE가 차지함**

- 단, KV 저장량은 줄지 않아 요청이 많아지면 저장 공간에서는 attention 몫이 다시 커짐

**2. attention 부담의 중심이 'KV 읽기'에서 sparse는 '색인 키 읽기', hybrid는 'state 읽고 쓰기'로 옮겨감**

- KV는 읽는 양이 아니라 저장 공간 문제로 남음

**3. HW 요구는 'MoE 가중치를 빨리 읽는 대역폭'과 '긴 문맥 KV를 담는 용량'이 핵심 — 연산기는 크기보다 색인 · state 같은 특화 처리가 관건**

- 용량이 동시 요청 수를 정하고, 동시 요청 수가 MoE 가중치를 나눠 쓰는 효율을 정함

---

## 1. Attention vs MoE — 지표마다 몫이 다름

![모델 전체에서 attention과 MoE가 차지하는 몫](figures/brief-1-att-moe.png)

- **이론 시간:** sparse · hybrid로 가면서 attention 비중이 크게 줄고 MoE 비중이 늘어남 — 네 모델 모두 시간의 대부분이 MoE 가중치 읽기
- **읽기·쓰기량:** 같은 흐름 — attention이 매 스텝 읽는 양이 줄어 MoE 가중치가 대부분을 차지함
- **계산량:** attention 비중은 여전히 큼(DSA는 색인 계산) — 하지만 계산보다 메모리 읽기가 느려서 시간에는 거의 반영되지 않음
- **저장량:** 요청이 많아지면 attention 비중이 빠르게 커짐 — KV를 골라 읽을 뿐 전체를 그대로 저장하기 때문
- **Full MLA만 예외:** 저장한 KV를 매 스텝 다 읽어서 attention이 시간의 큰 몫을 차지함

| **핵심** — 최신 sparse · hybrid는 attention의 읽기 · 시간 부담을 크게 줄여 decode 시간의 대부분을 MoE가 차지하게 됨. 남은 attention 부담은 '저장 공간' |
|---|

---

## 2. Attention 안 — 데이터별 몫

![attention 안에서 데이터별로 차지하는 몫](figures/brief-2-in-att.png)

- **저장량:** attention 안에서는 KV가 대부분 — 골라 읽어도 전체를 저장하기 때문
- **읽기·쓰기량 · 이론 시간:** KV는 작은 몫으로 줄어듦 — 대신 sparse는 매 스텝 전부 읽는 색인 키, hybrid는 매 스텝 다시 쓰는 state와 투영 가중치가 시간을 차지
- **계산량:** sparse는 색인 계산, hybrid는 투영(가중치 곱)이 대부분 — attention 본체 계산은 작음
- **요청이 많고 문맥이 길수록:** 색인 키(sparse)와 state(hybrid)가 attention 시간의 절반을 넘음. 문맥이 짧으면 hybrid의 state가 더 두드러짐

| **핵심** — attention 부담의 중심이 'KV 읽기'에서 sparse는 '색인 키 읽기', hybrid는 'state 읽고 쓰기'로 옮겨감. KV는 저장 공간 문제로 남음 |
|---|

---

## 3. HW 요구 — 결과 정리

| HW 항목 (중요도) | 이유 | → 요구 |
|---|---|---|
| **메모리 대역폭** (가장 중요) | 읽기·쓰기의 대부분이 MoE 가중치 | **여전히 가장 중요 — 높을수록 좋음**<br>attention 대신 MoE 가중치 읽기가 대역폭을 씀 |
| **메모리 크기** (먼저 막힘) | KV가 문맥 × 요청만큼 쌓임 | **많을수록 좋음**<br>KV를 더 담아야 요청을 모을 수 있음 |
| **연산 성능** (후순위) | 계산기는 대부분 데이터를 기다림 | **크게 늘릴 필요 적음**<br>Tensor core를 키워도 줄어드는 시간 작음 |
| **기타 연산** (새로 필요) | 색인 · top-k · state가 시간의 최대 30% | **전용 기능이 새로 필요**<br>계산은 적지만 매 스텝 읽고 쓰는 양이 큼 |

#### 대응

- **메모리 대역폭:** 가중치를 FP4로 줄여 저장 · 요청을 모아 가중치를 같이 쓰기 (SW). HW 구조로는 메모리 안에서 expert 계산(PIM) · attention과 MoE를 다른 장치로 분리해 MoE 배치 키우기 · 칩 사이 연결을 넓혀 expert 분산
- **메모리 크기:** 계층형 KV — 전체 KV는 DRAM · flash 같은 아래 계층에, 고른 KV만 HBM에. 읽기만 하는 가중치도 flash 기반 고대역 메모리(HBF 등)로 옮길 후보
- **연산 성능:** 연산기보다 메모리 쪽 투자가 우선. 계산이 시간을 정하는 Full MLA의 attention만 연산 보강 대상
- **기타 연산:** 메모리 근처 색인 계산 · top-k 유닛(sparse), state PIM(hybrid), 블록 단위 gather · 커널 합치기

| **핵심** — sparse · hybrid 시대의 HW는 'MoE 가중치를 빨리 읽는 대역폭'과 '긴 문맥 KV를 담아 요청을 모으게 해 주는 용량'이 핵심이고, 연산은 Tensor core 증설보다 색인 · state 같은 특화 처리가 관건 |
|---|

<sub>업계도 같은 방향 — attention(KV를 담는 용량 쪽)과 MoE(큰 배치 · 가중치 대역폭 쪽)를 다른 장치에 나누는 구성, KV 전용 메모리 계층이 함께 나오는 중 (맨 아래 외부 자료)</sub>

#### 논의할 점

- **기준 조건:** 요청 수와 문맥에 따라 attention 몫이 몇 배씩 바뀜 — 우리가 볼 서빙 조건 합의 필요
- **한 장치 vs 나눈 장치:** attention · MoE 분리는 그 사이 연결 대역폭이 받쳐야 효과가 남 — 우리 HW 범위(칩 · 패키지 · 랙)를 어디로 둘지
- **실측이 필요한 값:** top-k · gather 처리 속도, 연속 스텝에서 고르는 KV가 겹치는 비율(계층형 KV 효과), 실제 MoE 라우팅 편중

---

## 분석 조건 · 한계

- **기준:** H200 (HBM 4.8 TB/s · 141 GB · FP8 1,979 · BF16 989 TFLOP/s), decode 1스텝, 이론 하한. 시간은 H200 1장 환산
- **구성 장수:** Full MLA · DSA 8장, KDA + DSA 16장, CSA + HCA · GDN + QSA 2장. 필요한 장수 = 저장량 ÷ 141 GB (GPU별 배치 · 복제 · 작업 공간 미반영)
- **이론 시간에 빠진 것:** 실행 · 동기화 지연, top-k 처리 속도, 흩어진 읽기(gather) 비효율, GPU 간 통신
- **MoE:** 균등 · 독립 라우팅 기댓값. CSA + HCA와 KDA + DSA의 FP4 expert는 H200에 FP4 Tensor core가 없어 BF16로 풀어 계산한다고 가정
- **검증:** 참조 구현 검증은 DSA(DeepSeek-V3.2)와 Qwen3.6 GDN만. 나머지는 config와 공개 코드로 세운 식
- **수치 · 그림:** make_brief_report.py (메모리 · 연산 종합 분석과 같은 계산)

## 외부 자료

| 관련 항목 | 자료 | 요점 |
|---|---|---|
| 대역폭 · 배치 | [MegaScale-Infer](https://arxiv.org/abs/2504.02263) (ByteDance, 2025) | attention과 expert를 다른 GPU에 두고 마이크로배치를 주고받음 — GPU당 decode 처리량 최대 1.90배 |
| 대역폭 · 배치 | [Step-3](https://arxiv.org/abs/2507.19427) (StepFun, 2025) | attention-FFN 분리(AFD)를 전제로 attention을 설계 — DeepSeek-V3 · Qwen3 MoE보다 decode 비용이 낮다고 보고 |
| 대역폭 · expert 분산 | [NVIDIA 블로그](https://blogs.nvidia.com/blog/mixture-of-experts-frontier-models/) (2025.12) | Kimi K2 Thinking · DeepSeek-R1 등 MoE 모델이 GB200 NVL72에서 H200 대비 10배 (업체 주장) |
| 연결 | [AFD 과제 분석](https://arxiv.org/abs/2602.09721) (2026.02) | 일반 클러스터는 연결 대역폭이 계산을 막아 MoE 장치를 늘려도 효과 없는 구간 — 연결이 넉넉한 superpod급에서 유리 |
| 특화 처리 | [SQD](https://arxiv.org/abs/2609.13134) (2026.09) | sparse · linear attention 모델은 문맥에 비례하는 부분(top-k 선택 등)과 나머지(attention + FFN)로 나눠 배치 — 에너지당 토큰 31 ~ 56% 향상 (8×B200 기반 프록시) |
| 용량 | [NVIDIA CMX (구 ICMS)](https://developer.nvidia.com/blog/introducing-nvidia-bluefield-4-powered-inference-context-memory-storage-platform-for-the-next-frontier-of-ai/) (2026.01) | GPU 메모리와 일반 스토리지 사이에 KV cache 전용 flash 계층(BlueField-4 관리)을 추가 |
| 용량 · 가중치 | [HBF 표준](https://www.trendforce.com/news/2026/08/04/sk-hynix-sandisk-debut-hbf-standard-to-challenge-ai-memory-bottlenecks-with-google-tenstorrent-support/) (SK hynix · SanDisk, 2026.08) | HBM과 SSD 사이의 NAND 적층 메모리 — 최대 512 GB, 0.4 ~ 3.0 TB/s |
| 용량 | [HiSparse](https://arxiv.org/abs/2608.07009) (2026.08, SGLang 반영) | 전체 KV는 host DRAM, HBM에는 최근 고른 KV만 — 32K 이상 처리량 2.1 ~ 4.7배 |
| 대역폭 (MoE PIM) | [Duplex](https://arxiv.org/abs/2409.01141) (MICRO 2024) | MoE · attention처럼 1바이트당 계산이 적은 연산을 HBM logic die 연산기로 — 처리량 최대 2.67배 |
| 특화 처리 | [Pimba](https://arxiv.org/abs/2507.10178) · [LongSight](https://dl.acm.org/doi/10.1145/3725843.3756062) | state 갱신 PIM(hybrid) · 메모리 근처 sparse attention |
| 전반 | [DeepSeek, ISCA 2025](https://arxiv.org/abs/2505.09343) | 모델 규모가 메모리 용량 · 연산 효율 · 연결 대역폭 한계를 드러냄 — 저정밀 연산 · scale-up/scale-out 연결 설계를 HW 방향으로 제안 |

<sub>외부 자료의 수치는 각 자료의 저자 · 업체 보고값</sub>
