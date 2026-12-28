# Sparse attention 데이터 흐름 — 디바이스 공통 틀과 디바이스별 병목

<sub>범위: decode 1스텝 · 층 1개 · 종류: DSA · CSA · MSA · QSA · 디바이스: GPU (B200 · 기준) · TPU (Ironwood) · Ascend 910C · Trainium2 · Groq LPU · HBM 밖 메모리 (CPU 메모리 · SSD) · 근거: 공개 스펙 · 구조 문서 · 공개 구현 코드 · 공개 실측 (직접 실측 없음. GPU 밖 수치는 대부분 문서 값과 그로부터의 추정) · 2026-12-28</sub>

| **요약** |
|---|
| ① **알고리즘이 정하는 것은 디바이스와 관계없음.** 단계마다 읽는 양 · 한 번에 읽는 크기(288 B ~ 16 KiB) · KV 1행을 같이 쓰는 q head 수(12 ~ 128개) · top-k 후보 수. dense와 다른 경로는 "top-k 결과가 다음 읽기 주소가 됨" 하나임 |
| ② **디바이스가 정하는 것은 6가지임.** 최소 읽기 단위 · 주소를 만드는 곳 · 동시에 보내는 읽기 요청 수 · top-k 방식 · 행렬 유닛과 형식 변환 위치 · 단계마다 드는 고정 시간. GPU는 6가지 모두 sparse에 유리해서 흩어 읽는 비용이 드러나지 않음 |
| ③ **병목은 디바이스마다 다른 곳에서 생김.** TPU · Trainium · Ascend는 고른 행마다 내는 복사 명령과 top-k, Groq처럼 SRAM만 쓰는 디바이스는 저장 용량, HBM 밖 메모리는 최소 읽기 단위와 왕복 시간. 블록 단위로 고르는 MSA와 저장할 때 압축하는 CSA · HCA가 디바이스 영향을 덜 받음 |

---

## 1. 디바이스와 무관한 데이터 흐름 — 단계마다 읽는 방식 · 계산 종류 · 기다리는 단계가 정해짐

![디바이스와 무관한 데이터 흐름](figures-claude/x01-flow.png)

- **단계 번호:** ⓪ 새 토큰 저장 · ② 색인 점수 · ③ top-k · ④ 고른 KV 읽기 · ⑤ attention. 쿼리 투영(①)과 출력 투영(⑥)은 dense와 같아서 뺌
- **알고리즘이 정하는 것:** 단계마다 무엇을 얼마나 읽는지, 연속으로 읽는지 골라 읽는지, 행렬곱인지 비교 · 선택인지
- **dense와 다른 경로는 하나임:** ③ top-k 결과(위치 k개)가 ④의 읽기 주소가 됨. 주소가 스텝마다 바뀌고, ③이 끝나야 ④를 시작함
- **행렬 크기는 스텝마다 같음:** k가 고정이라 ④ · ⑤의 행렬 크기는 문맥 길이와 관계없음. 바뀌는 것은 주소뿐이라, 컴파일 때 크기를 정해야 하는 디바이스도 그대로 돌릴 수 있음

| 종류 | 고르는 단위 · 수 | 한 번에 연속으로 읽는 크기 | KV 1행을 같이 쓰는 q head | KV 1 B당 계산 (⑤) | 색인 키 | 저장할 때 압축 |
|---|---|---|---|---|---|---|
| DSA | 토큰 2,048개 | 656 B (FP8 행 1개) | 128개 | 425 FLOP | 토큰마다 132 B | 없음 |
| CSA | 4토큰 압축 행 512개 + 최근 128행 | 288 · 528 B (FP4 · FP8 행 1개) | 64개 | 390 FLOP | 4토큰마다 132 B | KV · 색인 키 4토큰 → 1 |
| MSA | KV head마다 128토큰 블록 16개 | 9 ~ 16 KiB (블록 1개의 K 또는 V) | 16개 | 32 FLOP (FP8 행렬곱) | 토큰마다 128 B | 없음 |
| QSA | 4토큰 블록 512개 (2,051행) | 512 B (토큰 1개 · KV head 1개의 K 또는 V) | 12개 | 12 FLOP | 4토큰마다 256 B | 색인 키 4토큰 → 1 |

<sub>CSA는 V4.1 형식 기준 (FP8 528 B 행과 FP4 288 B 행을 섞어 평균 약 336 B)</sub>

- **표의 열마다 영향을 받는 디바이스 특성이 다름:** 읽는 크기는 최소 읽기 단위 · 동시 요청 수(2절 Q1 · Q3)에, KV 1 B당 계산은 행렬 유닛(Q5)에, 색인 키 크기는 ② 시간에, 저장할 때 압축은 저장 용량에 들어감

---

## 2. 공통 하드웨어 틀 — 상자 8개에 질문 6개를 물음

![공통 하드웨어 틀 — GPU B200의 답](figures-claude/x02-frame.png)

- **틀:** 어느 디바이스든 바깥 메모리 → 이동 장치 → 칩 안 버퍼 → 계산 유닛 순서로 데이터가 옴. 여기에 주소 생성 · 선택(top-k) 유닛 · 단계 사이 대기가 붙음. 디바이스마다 상자를 맡는 하드웨어와 속도만 다름
- **GPU는 6가지 질문 모두에서 sparse에 유리함:** 최소 읽기 단위가 32 B로 작고, 계산하는 스레드가 주소를 직접 만들고, 수천 개 스레드가 읽기 요청을 동시에 보냄. 그래서 흩어 읽는 비용이 계산 · 읽기 시간 뒤에 숨음
- **4절은 같은 틀에 디바이스마다 그리고, GPU와 다른 칸만 색으로 표시함**

| 질문 | 정하는 것 | 영향이 큰 단계 · 종류 | GPU (B200) |
|---|---|---|---|
| **Q1** 최소 읽기 단위 · 용량 | 흩어 읽을 때 버리는 바이트 · 칩 1개에 담는 요청 수 | ④ · 행이 작은 종류 (DSA · CSA · QSA) | 32 B · HBM 192 GB |
| **Q2** 주소를 만드는 곳 | 인덱스를 읽고 KV를 읽기까지의 대기 · 행마다 드는 명령 시간 | ④ · 토큰 단위로 고르는 종류 | 계산하는 스레드가 직접 만듦 · 다음 타일 인덱스를 미리 읽음 |
| **Q3** 동시 읽기 요청 수 | 메모리가 쉬지 않고 데이터를 내는지 | ④ · 요청이 적을 때 | 코어(SM)마다 필요한 양의 1.1 ~ 4배를 동시에 보냄 · 요청이 적으면 여러 코어가 나눠 읽음 |
| **Q4** top-k 방식 | ③ 시간 | ③ · 긴 문맥 · 요청이 적을 때 | 코어 1개가 히스토그램 4단계로 고름 · 쿼리마다 약 14 µs + 후보 1만 개당 4.7 µs |
| **Q5** 행렬 유닛 · 변환 위치 | 계산과 읽기 중 무엇이 시간을 정하는지 · 변환 비용 | ⑤ · q head가 많은 종류 (DSA · CSA) | BF16 2,250 · FP8 4,500 TFLOPS · 변환은 같은 코어 안의 일반 연산 유닛 |
| **Q6** 단계마다 고정 시간 | 요청이 적을 때의 시간 | 전체 · 커널 수가 많은 종류 | 커널마다 약 12 ~ 19 µs |

---

## 3. 비교할 디바이스 — 6가지 질문의 답이 GPU와 다른 것으로 고름

| 디바이스 | 유형 | GPU와 다른 답 | 계산 (TFLOPS, 칩 1개) | 메모리 (칩 1개) |
|---|---|---|---|---|
| **GPU B200** | 기준 | — | BF16 2,250 · FP8 4,500 | HBM 192 GB · 8 TB/s |
| **TPU Ironwood** | 컴파일 때 일정을 정하는 가속기 | Q1 HBM에 512 B 타일로 저장 · Q2 scalar 코어가 복사 명령을 냄 · Q4 top-k가 정렬 기반 | BF16 2,307 · FP8 4,614 | HBM 192 GiB · 7.37 TB/s |
| **Ascend 910C** | 행렬 코어와 벡터 코어가 따로 있는 NPU | Q5 두 코어가 메모리로 주고받음 · FP8 없음 · Q2 scalar 유닛이 행마다 복사 · Q6 graph 실행마다 시작 시간 | BF16 약 780 (2차 자료) · FP8 없음 | HBM 128 GB · 약 3.2 TB/s (추정) |
| **Trainium2** | 복사 명령을 소프트웨어가 만드는 NPU | Q2 범용 코어가 모아 읽기 명령을 만듦 · Q1 2 KiB 미만 전송은 비효율 · Q4 top-k 명령의 후보 수 제한 | BF16 667 · FP8 1,299 | HBM 96 GiB · 2.9 TB/s |
| **Groq LPU** | HBM 없이 SRAM만 쓰는 디바이스 | Q1 칩마다 230 MB만 저장 · 일정이 컴파일 때 고정 · 정렬 명령 없음 | FP16 188 · FP8 없음 (1세대) | SRAM 230 MB · 80 TB/s |
| **HBM 밖 메모리** | GPU는 그대로 두고 KV만 CPU 메모리 · SSD에 둠 | Q1 최소 단위 128 B (CPU 메모리) · 4 KiB (SSD) · Q3 왕복 µs ~ 수십 µs | GPU와 같음 | PCIe 5 64 GB/s · NVLink-C2C 450 GB/s · SSD |

- **고른 기준:** 2절 질문 중 GPU와 답이 다른 것이 있는 디바이스를 유형마다 1개씩 고름
- **뺀 것:** AMD MI355X (GPU와 구조가 같음) · 엣지 NPU (공개 자료가 적음. 요청 1개라 고정 시간이 더 커짐) · PIM (연구 단계)
- **Ascend 수치는 덜 확실함:** 계산은 2차 자료, 대역폭은 910B(1.6 TB/s) 다이 2개로 추정한 값임

<details>
<summary>디바이스 용어</summary>

| 용어 | 뜻 |
|---|---|
| DMA · 복사 명령 | 메모리 사이 복사를 맡는 장치 · 그 장치에 주는 명령. 명령 1개가 "어디서 · 어디로 · 얼마나"를 담음 |
| scalar 코어 · scalar 유닛 | 주소 계산 · 반복문처럼 숫자 1개씩 처리하는 작은 코어. TPU · Ascend는 이 코어가 복사 명령을 냄 |
| 시스톨릭 행렬 유닛 | 곱셈기를 격자로 놓고 데이터를 흘려 보내며 행렬곱을 하는 유닛 (TPU MXU 256 × 256 · Trainium Tensor Engine 128 × 128 · Ascend Cube) |
| SparseCore | TPU의 모아 읽기 · 정렬 전용 유닛 (원래 큰 embedding 표 조회용) |
| 칩 안 버퍼 이름 | TPU VMEM · Trainium SBUF · Ascend UB. GPU shared memory에 해당 |
| GpSimd | Trainium의 범용 코어 8개. 일반 C 코드를 돌리고, 모아 읽기 복사 명령도 만듦 |
| AIC · AIV | Ascend의 행렬(Cube) 코어 · 벡터 코어. 910B · 910C는 둘이 다른 코어임 |
| partition (버퍼 줄) | Trainium 칩 안 버퍼의 줄 128개. 복사 효율이 줄마다 이어진 크기로 정해짐 |
| graph | 여러 연산을 미리 묶어 한 번에 실행하는 단위 |
| cycle | 칩 클럭 1번. 명령 시간을 cycle 수로 적은 문서가 많음 |
| 계산이 정함 · 읽기가 정함 | 계산 시간과 읽기 시간 중 긴 쪽이 단계 시간을 정함 (compute-bound · memory-bound) |

</details>

---

## 4. 디바이스별 데이터 흐름

### 4.1 TPU — 고른 행마다 내는 복사 명령과 top-k 때문에 토큰 대신 페이지를 고름

![TPU Ironwood](figures-claude/x03-tpu.png)

- **행마다 복사 명령 1개:** scalar 코어가 인덱스를 미리 읽어 두고, 고른 행마다 복사 명령을 1개씩 냄. 명령 1개에 약 50 ns라 토큰 2,048개면 명령만 약 100 µs이고, 같은 양의 데이터 이동은 약 0.4 µs임 (쿼리 1개 · 층 1개 · 행을 쓸 때 잰 값을 빌린 추정)
- **저장 단위:** HBM에 512 B 타일 단위로 저장해서 656 B 행 1개만 골라 읽기도 어려움
- **top-k:** 정확한 top-k는 정렬로 해서 느림. TPU v5e에서 상위 2%를 고르는 데 점수를 만드는 행렬곱의 27배 시간이 들었음
- **실제 구현:** TPU용 DSA(sglang-jax)는 토큰 대신 페이지를 고름. 페이지 안 최댓값을 페이지 점수로 쓰고, 64토큰 페이지가 가장 빨랐음. vLLM TPU에는 DSA decode 커널이 없음

| **판정 — TPU에서는 토큰 단위 DSA를 페이지 단위로 바꿔 돌림.** 행렬 계산은 GPU와 같은 패턴이고, 문제는 주소 생성과 top-k임. 모아 읽기 · 정렬 전용 유닛(SparseCore)이 있지만 DSA에 쓴 공개 구현은 없음 |
|---|

### 4.2 Ascend 910C — 고른 행마다 scalar 유닛이 복사하고, 행렬 · 벡터 코어가 메모리를 거쳐 주고받음

![Ascend 910C](figures-claude/x04-ascend.png)

- **모아 읽기:** scalar 유닛이 인덱스를 하나씩 읽고 고른 행마다 복사 명령을 1번 냄. 토큰 단위면 쿼리 1개 · 층 1개에 2,048번임. 메모리 접근 단위는 512 B임. Huawei의 sparse attention 커널 문서도 "흩어 읽기로 데이터 이동 시간이 늘어남"이라 적고, 명령 수를 줄이고 이동을 합쳐 최적화함
- **행렬 코어와 벡터 코어가 따로 있음:** 둘은 바깥 메모리로 주고받음. 그래서 QKᵀ → softmax → PV를 한 코어 안에서 이어 하지 못하고, 중간 결과를 메모리에 쓰고 다시 읽음
- **FP8 없음:** KV · 색인 키를 INT8 + scale로 저장함 (DSA 행 크기는 656 B로 같음). indexer는 INT8 · 색인 head 64개 · k ≤ 2,048만 지원하고, top-k까지 한 커널에서 함
- **고정 시간이 큼:** graph 실행마다 시작 시간이 0.6 ~ 0.8 ms임

| **판정 — 계산보다 주소 계산과 데이터 이동이 시간을 정함.** 910C 학습 프로파일에서 sparse attention 커널의 벡터 계산은 약 9.5%였고, 나머지는 KV 이동 · 주소 계산이었음. 다음 세대 950은 FP8 · 128 B 접근 단위 · GPU처럼 스레드가 주소를 만드는 방식(SIMT)을 더해 이 문제를 직접 고침 |
|---|

### 4.3 Trainium2 — 모아 읽기 명령을 범용 코어가 만들고, 작은 전송은 고정 비용이 큼

![Trainium2](figures-claude/x05-trainium.png)

- **모아 읽기:** 주소가 바뀌는 복사는 범용 코어(GpSimd)가 복사 명령을 만들어야 함. 전송 1번에 약 1.3 µs의 고정 비용이 듦 (다른 엔진이 낸 전송 기준)
- **작은 전송은 비효율:** 버퍼 줄마다 2 KiB 이상을 권장함. 256 B 미만이면 시간 대부분이 명령 비용임
- **AWS가 공개한 DSA 커널 (2026-10):** 고른 KV를 모아 읽으며 전치하는 단계가 실제 바이트의 약 16배를 옮김 (8.4 MB → 약 134 MB). 버퍼 줄마다 쓰는 단위가 정해져 있기 때문임. 행렬 배치를 바꾼 것이 가장 큰 개선이었음 (521 → 402 µs)
- **top-k:** top-k 명령(Trainium3부터)은 후보 6.5만 개 미만까지 한 번에 처리함. 후보 6.5만 개 · k 2,048이면 약 220 µs임 (문서의 cycle 식으로 계산). 같은 범용 코어가 모아 읽기 명령도 만들어서 둘이 경쟁함

| **판정 — 흩어 읽는 비용이 계산 뒤에 숨지 않고 그대로 드러남.** Trainium3는 계산 명령이 칩 안 버퍼에서 직접 골라 읽는 기능(tensor indirection)을 더함 |
|---|

### 4.4 Groq LPU — 저장 용량이 먼저 막히고, 읽기가 빨라 계산이 시간을 정함

![Groq LPU](figures-claude/x06-groq.png)

- **저장 용량이 먼저 막힘:** HBM 없이 칩마다 SRAM 230 MB임. DSA 요청 1개(128K)의 KV + 색인 키 6.3 GB를 담으려면 칩 약 27개가 필요함 (가중치 제외)
- **실제 배포:** 모델 1개에 LPU 576 ~ 1,520개를 쓰고, 요청의 92 ~ 97%가 8K 토큰 미만임
- **읽기가 매우 빨라 계산이 시간을 정함:** 1 B를 읽는 동안 2.4 FLOP만 계산할 수 있어서(계산 스펙 ÷ 대역폭) 모든 종류에서 계산이 더 오래 걸림. 모아 읽기는 Gather 명령으로 되지만, 읽는 개수는 컴파일 때 고정임. 정렬 명령은 공개 자료에 없음
- **다음 세대 (NVIDIA Groq 3 LPX · 칩마다 SRAM 500 MB):** Vera Rubin GPU와 묶을 때 attention과 KV cache는 GPU가, FFN은 LPU가 맡음

| **판정 — sparse attention은 읽는 양만 줄이고 저장량은 줄이지 않아서, SRAM만 쓰는 디바이스의 병목(용량)을 풀지 못함.** 저장할 때 압축하는 종류(CSA · HCA)만 도움이 되고, 긴 문맥 attention은 HBM 디바이스에 둠 |
|---|

### 4.5 HBM 밖 메모리 — 최소 읽기 단위와 왕복 시간이 정함

![HBM 밖 메모리](figures-claude/x07-offload.png)

- **대역폭이 HBM의 1 ~ 6%임:** PCIe 5 64 GB/s · NVLink-C2C 450 GB/s로 HBM(8 TB/s)의 0.8% · 5.6%임. KV를 모두 여기서 읽으면 모든 종류에서 읽기가 시간을 정함
- **최소 단위가 큼:** GPU가 CPU 메모리를 읽는 요청은 최대 128 B임 (32 B 요청이면 36%가 헤더, PCIe 3 측정). SSD는 4 KiB 페이지라 256 B 행 1개를 읽으면 94%를 버림. 그래서 MSA2는 16토큰 블록(4 KiB)을 SSD 페이지 1개에 맞춤
- **왕복이 길어짐:** 인덱스 → KV 대기가 µs(PCIe 왕복 1 ~ 1.6 µs) ~ 수십 µs(SSD 4 KiB 읽기 약 32 µs)가 됨. MSA2는 2층 앞을 미리 읽고 HBM을 캐시로 써서(적중률 91.5%), 전부 HBM에 둔 경우의 99.3% 처리량을 냄

| **판정 — KV를 HBM 밖에 두려면 블록 단위 선택 · 미리 읽기 · HBM 캐시가 모두 필요함.** 토큰 단위로 CPU 메모리에서 읽는 기존 시스템은 실행 시간의 92 ~ 97%를 전송에 썼음 (InfiniGen 논문의 비교 대상) |
|---|

---

## 5. 비교 — 병목이 생기는 단계가 디바이스마다 다름

### 5.1 단계 × 디바이스 — GPU에서 숨은 비용이 드러나는 곳

| 단계 | GPU (기준) | TPU | Ascend 910C | Trainium2 | Groq LPU | HBM 밖 메모리 |
|---|---|---|---|---|---|---|
| ② 색인 점수 (연속 읽기) | 문맥에 비례 | 같음 | INT8 · 색인 head 64개만 지원 | 같음 | 색인 키도 SRAM에 저장 | 색인 키는 HBM에 둠 |
| ③ top-k | 쿼리마다 약 76 µs (후보 128K) | **정렬 기반이라 느림** → 페이지 단위로 고름 | indexer 안에서 함 · k ≤ 2,048 | **후보 6.5만 개에 약 220 µs** (계산값) | **정렬 명령 없음** | GPU와 같음 |
| ④ 고른 KV 읽기 | 연속 읽기보다 약 5%p 낮음 | **행마다 명령 약 50 ns** · 512 B 타일 | **행마다 scalar 복사** · 접근 단위 512 B | **2 KiB 미만 비효율** · 실제 바이트의 16배 이동 | 320 B 단위 Gather | **최소 단위 128 B · 4 KiB · 왕복 µs ~ 수십 µs** |
| ⑤ attention | DSA · CSA는 계산이, MSA · QSA는 읽기가 정함 | 같은 패턴 · RoPE 64폭을 128폭으로 채워 계산 | **행렬 · 벡터 코어가 메모리로 주고받음** | 행렬 배치에 따라 1.3배 차이 | 모든 종류에서 계산이 정함 | 모든 종류에서 읽기가 정함 |
| 고정 시간 | 커널마다 약 12 ~ 19 µs | 프로그램 사이를 겹치지 못함 | **graph마다 0.6 ~ 0.8 ms** | 명령마다 약 100 cycle | 컴파일 때 정한 일정 | 전송마다 고정 비용 |

<sub>굵은 글씨 = GPU보다 불리해 병목이 될 수 있는 칸 · GPU top-k는 B200 실측 식 (14 µs + 0.47 ns × 후보 수)</sub>

### 5.2 계산 ÷ 읽기 — HBM 디바이스는 GPU와 같고, SRAM · HBM 밖에서 뒤집힘

![계산 ÷ 읽기 — 디바이스 × 종류](figures-claude/x08-balance.png)

- **HBM 디바이스 4종은 GPU와 패턴이 같음:** 칩마다 계산 스펙 ÷ 대역폭이 230 ~ 313 FLOP/B 안에 있음. 그래서 DSA · CSA는 계산이(계산이 읽기의 1.2 ~ 1.8배), MSA · QSA는 읽기가(읽기가 계산의 7.6 ~ 26배) 시간을 정함
- **HBM 디바이스끼리의 차이는 스펙 비율이 아니라 5.1의 주소 생성 · top-k에서 남**
- **SRAM은 모두 계산이, HBM 밖은 모두 읽기가 정함:** Groq는 QSA도 계산이 읽기의 5배이고, PCIe로 읽으면 DSA도 읽기가 계산의 83배임
- **Ascend 910C의 MSA:** FP8 행렬곱이 없어 BF16 속도로 계산하므로, 읽기가 계산의 7.6배로 다른 HBM 디바이스보다 차이가 작음

### 5.3 저장 용량 — sparse는 저장을 줄이지 않고, 압축만 줄임

| 요청 1개 · 문맥 128K | KV + 색인 키 | B200 (192 GB) | TPU Ironwood (192 GiB) | Ascend 910C (128 GB) | Trainium2 (96 GiB) | Groq LPU (230 MB) |
|---|---|---|---|---|---|---|
| Full MLA · 61층 | 5.2 GB | — | — | — | — | — |
| DSA · 61층 | 6.3 GB (Full MLA의 1.2배) | 칩 1개에 30개 | 32개 | 20개 | 16개 | **요청 1개에 칩 27개** |
| CSA + HCA · 43층 | 0.51 GB (압축하지 않을 때 3.3 GB의 15%) | 378개 | 406개 | 252개 | 203개 | 요청 1개에 칩 2.2개 |

<sub>칩 1개에 담기는 요청 수 = 칩 메모리 ÷ 요청 1개의 KV + 색인 키 (가중치 · 작업 공간 제외) · 형식: DSA 행 656 B + 색인 키 132 B, CSA · HCA 행 584 B + 색인 키 132 B (V4-Flash) · 다음 세대 LPU(500 MB)는 DSA 요청 1개에 칩 13개</sub>

- **DSA는 저장이 오히려 늘어남:** 색인 키 때문에 Full MLA의 1.2배임. 읽는 양을 줄이는 방식이라 HBM 디바이스에서는 이득이 크지만, 용량이 병목인 디바이스에는 도움이 안 됨
- **압축하는 종류만 용량 병목을 풂:** CSA + HCA는 압축하지 않을 때의 15%만 저장함. SRAM만 쓰는 디바이스 · HBM 밖 메모리에서는 이 차이가 칩 수 · 전송량으로 바로 이어짐

### 5.4 종류별 — 블록 단위로 고르거나 압축하는 종류가 디바이스 영향을 덜 받음

| 종류 | 한 번에 읽는 크기 | 디바이스에 따른 차이 |
|---|---|---|
| DSA | 토큰 1개 (656 B) | TPU · Trainium · Ascend에서 행마다 내는 명령 비용이 드러남. TPU 구현은 페이지 단위로 바꿈 |
| CSA | 압축 행 1개 (288 ~ 584 B) | 읽는 크기는 DSA와 같은 문제가 있음. 저장이 85% 줄어 SRAM · HBM 밖에서 유리함 |
| MSA | 블록 1개 (9 ~ 16 KiB) | TPU 타일 · Trainium 권장 크기 · SSD 페이지보다 커서 모든 디바이스에서 연속 읽기에 가까움 |
| QSA | 토큰 1개 · KV head 1개 (512 B) | 토큰 단위와 같은 문제가 있음. 블록 안 4토큰이 이어져 저장되면 최대 2 KiB씩 읽을 수 있음 (저장 배치에 따라 다름) |

---

## 6. 시뮬레이터 입력값 — 디바이스마다 바뀌는 것만 입력값으로 둠

- **식의 틀은 그대로임:** 읽기 시간과 계산 시간 중 긴 쪽 + 고정 시간. 디바이스를 바꿀 때는 아래 입력값만 바꿈
- **새로 들어가는 항은 3개임:** 고른 행마다 드는 명령 시간(TPU · Ascend · Trainium), 행렬 · 벡터 유닛이 메모리로 주고받는 바이트(Ascend), 숨기지 못한 왕복 시간(HBM 밖 메모리). GPU에서는 셋 다 0임

<details>
<summary>식</summary>

```python
attn_latency = max(read_bytes / (bandwidth * read_efficiency(read_unit)),
                   flops / effective_peak,
                   selected_rows * issue_time) + unit_move_bytes / bandwidth + exposed_round_trip + fixed_time
select_latency = idx_latency + topk_latency(device)
```

</details>

| 입력값 | 뜻 | GPU (B200) | 다른 디바이스 |
|---|---|---|---|
| `read_efficiency(read_unit)` | 한 번에 읽는 크기별로 스펙 대비 실제 읽기 속도 | 512 B에서 연속 읽기보다 약 5%p 낮음 | TPU 512 B 타일 단위로 올림 · Trainium 2 KiB 미만에서 급감 · SSD 4 KiB 단위로 올림 |
| `issue_time` | 고른 행 1개의 주소 계산 · 복사 명령 시간 | 0 (읽기 뒤에 숨음) | TPU 약 50 ns · Trainium 전송마다 약 1.3 µs · Ascend 행마다 scalar 복사 |
| `effective_peak` | 실제로 쓰는 행렬곱 속도 | BF16 · FP8 스펙 | FP8이 없으면 BF16 스펙 (Ascend 910C · Groq 1세대) · 행렬 유닛보다 작은 행렬은 남는 칸만큼 낮춤 |
| `unit_move_bytes` | 행렬 ↔ 벡터 유닛이 메모리로 주고받는 바이트 | 0 (같은 코어 안) | Ascend: QKᵀ 결과 · softmax 결과 · PV 입력 |
| `fixed_time` | 커널 · graph 실행마다 드는 시간 | 커널마다 약 12 ~ 19 µs | Ascend graph마다 0.6 ~ 0.8 ms · Trainium 명령마다 약 100 cycle |
| `topk_latency(device)` | 쿼리마다 top-k 시간 | 14 µs + 0.47 ns × 후보 수 | Trainium (4 × 후보 수 + k) cycle · TPU 정렬 기반 (공개 식 없음) |
| `exposed_round_trip` | 미리 읽기로 숨기지 못한 인덱스 → KV 왕복 시간 | 0 (HBM 왕복 수백 ns를 미리 읽어 숨김) | PCIe 왕복 1 ~ 1.6 µs · SSD 읽기 약 32 µs · 미리 읽는 층 수만큼 줄어듦 |
| 저장 위치 · 용량 | KV가 들어가는 메모리와 그 크기 | HBM 192 GB | Groq SRAM 230 MB · HBM 밖 (대역폭 · 최소 단위 · HBM 캐시 적중률) |

| **판정 — 시뮬레이터는 같은 식에 디바이스마다 입력값 8개만 바꾸면 됨.** GPU는 `issue_time` · `unit_move_bytes` · `exposed_round_trip`이 0이라 지금 식과 같음. 다른 디바이스는 이 3개와 `topk_latency` · `read_efficiency`에서 결과가 갈림 |
|---|

---

## 출처

| 출처 | 쓴 내용 |
|---|---|
| GPU: [FlashMLA sparse 설계 문서][fm-sparse] · [GVR 논문][gvr] · [AMD aiter PR #6670][aiter] · [Walker 2024][walker] | 기준값: 변환 · 410 TFLOPS · top-k 식 · 고정 시간 · 흩어 읽기 효율 |
| TPU: [Ironwood 문서][tpu7x] · [Pallas TPU 하드웨어][pallas-hw] · [TPU 시스템 구조][tpu-arch] · [SparseCore][sc] · [Ragged Paged Attention 논문][rpa] · [Muse Spark on TPU v7][muse] · [근사 top-k 논문][atopk] · [sglang-jax attention backend][sgjax] | 스펙 · MXU · 타일 512 B · DMA 명령 약 50 ns · DMA 흐름 1.13 / 3.34 TB/s · top-k 27배 · 페이지 단위 DSA |
| Ascend: [CANN 분리 구조][cann-arch] · [CANN 데이터 이동][cann-move] · [CloudMatrix384 논문][cm384] · [vllm-ascend SFA 커널][sfa] · [SFA cube 커널 코드][sfa-cube] · [Quant Lightning Indexer][qli] · [SLAI T-Rex 논문][trex] · [Huawei 950 발표][a950] | AIC · AIV 분리 · 512 B 접근 단위 · 행마다 DataCopy · INT8 KV · indexer 제한 · graph 0.6 ~ 0.8 ms · 학습 프로파일 · 950 개선점 |
| Trainium: [Trainium2 구조][trn2] · [DMA 대역폭 가이드][trn-dma] · [DMA 명령 생성][trn-dge] · [topk 명령][trn-topk] · [MLA decode 커널 문서][trn-mla] · [DSA decode 커널 코드][trn-dsa] · [tensor indirection][trn-ind] | 스펙 · 2 KiB 권장 · 1.3 µs · GpSimd 명령 생성 · 16배 · 521 → 402 µs · top-k cycle 식 |
| Groq: [Hot Chips 34 발표][hc34] · [ISC 2020 발표][groq20] · [SHIP (MLSys 2026)][ship] · [NVIDIA Groq 3 LPX][lpx] · [LPX 블로그][lpx-blog] | SRAM 용량 · 대역폭 · Gather 명령 · 320 B 단위 · 배포 칩 수 · 요청 길이 · attention은 GPU |
| HBM 밖: [EMOGI][emogi] · [Grace Hopper 측정][gh] · [MFlashKV][mfkv] · [MSA2][msa2] · [InfiniGen][infinigen] | 128 B 요청 · 왕복 시간 · SSD 32 µs · 4 KiB 블록 · 적중률 · 99.3% · 전송 비중 |

[fm-sparse]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md
[gvr]: https://arxiv.org/abs/2604.22312
[aiter]: https://github.com/ROCm/aiter/pull/6670
[walker]: https://arxiv.org/abs/2405.11425
[tpu7x]: https://docs.cloud.google.com/tpu/docs/tpu7x
[pallas-hw]: https://docs.jax.dev/en/latest/pallas/tpu/hardware.html
[tpu-arch]: https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm
[sc]: https://docs.jax.dev/en/latest/pallas/tpu/sparsecore.html
[rpa]: https://arxiv.org/html/2604.15464
[muse]: https://pytorch.org/blog/optimizing-muse-spark-open-on-tpu-v7-with-sglang-torchtpu/
[atopk]: https://arxiv.org/html/2506.04165v2
[sgjax]: https://github.com/sgl-project/sglang-jax/blob/main/docs/features/attention_backend.md
[cann-arch]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/82RC1/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html
[cann-move]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/82RC1/opdevg/Ascendcopdevg/atlas_ascendc_10_0010.html
[cm384]: https://arxiv.org/html/2506.12708v3
[sfa]: https://github.com/vllm-project/vllm-ascend/blob/main/csrc/attention/sparse_flash_attention_vllm/README.md
[sfa-cube]: https://github.com/vllm-project/vllm-ascend/blob/main/csrc/attention/sparse_flash_attention_vllm/op_kernel/arch22/sparse_flash_attention_vllm_service_cube_mla.h
[qli]: https://github.com/vllm-project/vllm-ascend/blob/main/csrc/attention/quant_lightning_indexer_v2/README.md
[trex]: https://arxiv.org/html/2607.20145v1
[a950]: https://www.huawei.com/en/news/2025/9/hc-xu-keynote-speech
[trn2]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/arch/neuron-hardware/trainium2.html
[trn-dma]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/deep-dives/nki-dma-bandwidth-guide.html
[trn-dge]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/deep-dives/nki-dge.html
[trn-topk]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.topk.html
[trn-mla]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/library/api/mla-decode-attention.html
[trn-dsa]: https://github.com/aws-neuron/nki-library/blob/2.34/src/nkilib_src/nkilib/experimental/deepseek_v32/mla_decode_attention/mla_decode_attention.py
[trn-ind]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/deep-dives/nki-tensor-indirection.html
[hc34]: https://hc34.hotchips.org/assets/program/conference/day2/Machine%20Learning/HotChips34%20-%20Groq%20-%20Abts%20-%20final.pdf
[groq20]: https://mlhardware.github.io/2020/groq.pdf
[ship]: https://proceedings.mlsys.org/paper_files/paper/2026/file/9c20f16b05f5e5e70fa07e2a4364b80e-Paper-Conference.pdf
[lpx]: https://www.nvidia.com/en-au/data-center/lpx/
[lpx-blog]: https://developer.nvidia.com/blog/how-nvidia-groq-3-lpx-unlocks-ultrafast-interactivity-at-long-context-on-nvidia-vera-rubin
[emogi]: https://ar5iv.labs.arxiv.org/html/2006.06890
[gh]: https://arxiv.org/html/2408.11556v1
[mfkv]: https://arxiv.org/html/2612.09588
[msa2]: https://arxiv.org/abs/2612.07395
[infinigen]: https://arxiv.org/html/2406.19707
