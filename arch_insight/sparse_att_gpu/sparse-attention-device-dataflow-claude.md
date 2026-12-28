# Sparse attention 디바이스별 동작 입문 — 같은 일을 디바이스마다 다르게 처리함

<sub>앞 문서: [하드웨어 동작 입문](sparse-attention-tensor-dataflow-claude.md) (단계 ① ~ ⑥ · 디바이스 공통 하드웨어 틀) · 기준: DSA decode 1스텝 · 층 1개 · 요청 1개 · 문맥 128K · 디바이스: GPU B200 (기준) · TPU Ironwood · Ascend 910C · Trainium2 · Groq LPU · HBM 밖 메모리 · 근거: 공개 스펙 · 구조 문서 · 공개 코드 · 공개 실측 (직접 실측 없음. GPU 밖 수치는 대부분 문서 값과 그로부터의 추정) · 2026-12-28</sub>

| **요약** |
|---|
| ① **해야 하는 일과 흐름은 디바이스와 관계없이 같음.** ② 색인 점수 · ⑤ attention은 행렬곱이라 어느 디바이스든 비슷하게 처리함. 차이는 ③ top-k · ④ 모아 오기 · 저장 용량에서 남 |
| ② **가장 큰 차이는 ④에서 주소를 만들고 복사 명령을 내는 곳임.** GPU는 SM마다 스레드가 주소를 나눠 만들고 SM 여러 곳이 동시에 명령을 냄. 최소 읽기 단위도 32 B로 작아서, 흩어 읽어도 손해가 거의 없음. TPU · Ascend · Trainium은 코어마다 1곳(스칼라 유닛 · GpSimd)이 행마다 명령을 차례로 냄. 그래서 명령 시간이 데이터 이동보다 길어지고, 읽기 단위(512 B ~ 2 KiB)만큼 더 읽음 |
| ③ **③ top-k와 저장 용량도 디바이스마다 갈림.** top-k는 행렬 유닛을 못 쓰고 코어 1개가 차례로 해서, 고르는 방법(세기 · 정렬 · 전용 명령)에 따라 시간이 크게 다름. sparse는 읽는 양만 줄이고 저장량은 그대로라, 메모리가 작은 Groq LPU와 KV를 HBM 밖에 두는 경우는 용량 · 전송이 먼저 병목이 됨 |

**읽는 순서:** 1 해야 하는 일 → 2 하드웨어 → 3 ③ top-k → 4 ④ 모아 오기 → 5 ⑤ attention → 6 저장 → 7 정리 (디바이스마다 ③ → ⑤ 이어 보기) → 8 시뮬레이터 입력값 · 3 ~ 5장은 같은 순서로 봄: 공통 흐름 → 손해를 만드는 요소 → 디바이스별 비교 → 디바이스별 자세히 (메모리 ↔ 칩 그림)

<details>
<summary>이 문서에서 쓰는 말</summary>

| 말 | 뜻 |
|---|---|
| 코어 · 버퍼 | 칩 안에 여러 개 있는 같은 구성의 계산 묶음 · 코어 안의 작은 메모리(SRAM). 디바이스마다 이름이 다름 (아래 표) |
| 복사 장치 (DMA) · 복사 명령 | 메모리와 버퍼 사이 복사를 맡는 장치 · 그 장치에 주는 명령. 명령 1개가 "어디서 · 어디로 · 얼마나"를 담음 |
| 명령을 내는 곳 | 주소를 계산하고 복사 명령을 내는 실행 단위. GPU는 스레드, TPU · Ascend는 스칼라 코어(유닛), Trainium은 GpSimd임 |
| 스레드 · warp · SM | GPU에서 같은 프로그램을 동시에 돌리는 실행 단위 · 스레드 32개 묶음 · GPU의 코어 (B200에 148개) |
| TMA | GPU SM 안의 복사 장치. B200의 TMA는 주소가 다른 4행을 명령 1개로 모아 옴 |
| 스칼라 코어 | 주소 계산 · 반복 제어처럼 숫자를 1개씩 처리하는 작은 코어. TPU · Ascend는 이 코어가 복사 명령을 냄 |
| GpSimd | Trainium 코어마다 있는 범용 코어 8개 묶음. 일반 C 코드를 돌리고, 흩어 읽기 복사 명령과 top-k를 맡음 |
| 정렬 · 병합 | 값을 크기 순서로 줄 세우기 · 줄 세운 묶음 여러 개를 하나로 합치기 |
| 최소 읽기 단위 | 메모리가 한 번에 내주는 가장 작은 크기 (GPU 32 B · TPU 512 B · SSD 4 KiB) |
| graph | 여러 연산을 미리 묶어 한 번에 실행하는 단위 |
| cycle | 칩 클럭 1번. 명령 시간을 cycle 수로 적은 문서가 많음 |

| 공통 이름 | GPU | TPU | Ascend | Trainium |
|---|---|---|---|---|
| 코어 | SM | TensorCore | AI Core (행렬 코어와 벡터 코어가 따로 있음) | NeuronCore |
| 버퍼 | shared memory | VMEM | UB (벡터) · L1 (행렬) | SBUF |
| 행렬 유닛 | Tensor Core | MXU | Cube | Tensor 엔진 |

</details>

---

## 1. 해야 하는 일은 디바이스와 관계없이 같음

![디바이스가 바뀌어도 해야 하는 일은 같음](figures-claude/x01-need.png)

- **② · ⑤는 행렬곱이 중심임:** 행렬 유닛이 있는 디바이스면 비슷하게 처리함. ②는 색인 키를 이어서 읽고, ⑤는 칩 안에서 계산함
- **③ · ④는 행렬곱이 아님:** ③은 비교 · 세기, ④는 주소 계산 + 흩어 읽기임. 이 일을 맡는 하드웨어가 디바이스마다 달라서 차이가 큼
- **저장량은 sparse여도 그대로임:** 요청 1개(61층 · 128K)마다 KV + 색인 키 6.3 GB를 메모리에 둬야 함

---

## 2. 하드웨어 — 틀은 같고, 명령을 내는 곳 · 유닛 위치 · 메모리가 다름

### 2.1 공통 흐름 — 메모리에서 버퍼로 복사하고, 코어 안의 유닛이 계산함

![메모리와 칩 — 공통 틀](figures-claude/t02-hw.png)

- **어느 디바이스나 같은 틀임:** 데이터는 칩 밖 메모리에 있고, 복사 장치가 코어 안 버퍼로 옮기면 행렬 · 벡터 · 스칼라 유닛이 계산함. 칩 안에는 같은 구성의 코어가 여러 개 있음
- **sparse가 더한 일은 세 유닛에 나뉨:** ② 행렬곱은 행렬 유닛, ③ 비교 · 세기는 벡터 · 스칼라 유닛, ④ 주소 계산 · 복사 명령은 스칼라 유닛과 복사 장치가 맡음
- **디바이스마다 다른 것:** 코어 이름과 개수, 유닛 크기, 복사 명령을 내는 곳, 행렬 · 벡터 유닛을 한 코어에 두는지, 메모리 크기와 속도임 (아래 2.2)

### 2.2 손해는 6가지 요소에서 생김

| 요소 | 손해가 없는 경우 | 손해가 생기는 경우 | 걸리는 단계 |
|---|---|---|---|
| 복사 명령을 내는 곳 | 코어마다 실행 단위 여러 개가 주소를 나눠 만들고, 코어 여러 개가 동시에 명령을 냄 | 코어마다 스칼라 유닛 1개가 행마다 차례로 명령을 냄 | ④ |
| 최소 읽기 단위 | 행(656 B)보다 훨씬 작음 (32 B → 2% 더 읽음) | 행만큼 크거나 더 큼 (512 B → 1.6 ~ 2.3배를 읽음) | ④ |
| 비교 · 세기를 맡는 유닛 | 넓은 벡터 유닛이 값 여러 개를 동시에 처리함 | 정렬로 고르거나, 범용 코어가 맡음 | ③ |
| 행렬 · 벡터 유닛의 위치 | 같은 코어 안에 있어서, 결과를 칩 안에서 바로 넘김 | 다른 코어에 있어서, 중간 결과가 메모리를 거침 | ② · ⑤ |
| 숫자 형식 | 모델이 쓰는 FP8을 그대로 계산함 | FP8이 없어서 다른 형식으로 바꿈 (Ascend 910C는 INT8 + scale · Groq 1세대는 FP16) | ① · ② · ⑥ |
| 메모리 용량 · 연결 | 칩마다 HBM 96 ~ 192 GB · 3 ~ 8 TB/s | 칩 안 SRAM만 씀 (230 MB) · 느린 연결 (PCIe · SSD) | 저장 · ④ |

<sub>1.6 ~ 2.3배: 656 B 행을 512 B 단위로 읽으면 2 ~ 3개(1,024 ~ 1,536 B)를 읽음 · 3 ~ 6장은 단계마다 이 요소를 더 나눠 봄</sub>

### 2.3 디바이스별 특징 — 코어 구성 · 명령을 내는 곳 · 메모리가 다름

![디바이스 6가지의 하드웨어](figures-claude/x05-hw.png)

| 디바이스 | 칩 안 구성 (칩 1개) | 계산 (TFLOPS) | 메모리 | 명령을 내는 곳 · 최소 읽기 단위 |
|---|---|---|---|---|
| **GPU B200** (기준) | SM 148개 | BF16 2,250 · FP8 4,500 | HBM 192 GB · 8 TB/s | SM마다 스레드 · 32 B |
| **TPU Ironwood** | TensorCore 2개 · SparseCore 4개 | BF16 2,307 · FP8 4,614 | HBM 192 GiB · 7.37 TB/s | TensorCore마다 스칼라 코어 · 512 B 타일 |
| **Ascend 910C** | 다이 2개 · 행렬 코어와 벡터 코어가 따로 있음 | BF16 약 780 (2차 자료) · FP8 없음 | HBM 128 GB · 약 3.2 TB/s (추정) | 코어마다 스칼라 유닛 · 512 B |
| **Trainium2** | NeuronCore 8개 | BF16 667 · FP8 1,299 | HBM 96 GiB · 2.9 TB/s | NeuronCore마다 GpSimd · 2 KiB 이상 권장 |
| **Groq LPU** (1세대) | SRAM + 행렬 · 벡터 · Gather 유닛 | FP16 188 · FP8 없음 | SRAM 230 MB · 80 TB/s | 컴파일러가 정한 Gather 명령 · 320 B |
| **HBM 밖 메모리** | GPU는 B200과 같음 | B200과 같음 | PCIe 5 64 GB/s · NVLink-C2C 450 GB/s | GPU 스레드 · 128 B (CPU 메모리) · 4 KiB (SSD) |

<sub>고른 기준: GPU와 구조가 다른 디바이스를 유형마다 1개씩 고름. AMD GPU는 B200과 구조가 같아서 뺌 · Ascend 수치는 덜 확실함 (계산은 2차 자료, 대역폭은 910B(1.6 TB/s) 다이 2개로 추정) · 단계마다 디바이스가 도는 모습은 3 ~ 5장, ③ → ④ → ⑤를 이어 본 그림은 7.2에 있음</sub>

#### GPU B200 — 작은 코어(SM) 148개가 각자 주소를 만들고 복사 명령을 냄 (기준)

- **SM 1개 = 작은 코어:** 행렬 유닛(Tensor Core) · CUDA core(벡터 · 스칼라 일) · 버퍼(shared memory) · 복사 장치(TMA)를 SM마다 가짐. B200에 148개 있음
- **스레드가 많음:** SM마다 스레드 묶음(warp = 스레드 32개) 여러 개가 같은 프로그램을 동시에 돌림. 주소 계산도 스레드 여러 개가 나눠 맡고, SM마다 따로 복사 명령을 냄 (4장)
- **최소 읽기 단위가 32 B로 작음:** 656 B 행을 흩어 읽어도 더 읽는 양이 약 2%임
- **행렬 · 벡터 일을 같은 SM에서 함:** 행렬곱 결과를 칩 안에서 바로 다음 계산에 넘김 (5장)

<details>
<summary>GPU에서 ② 색인 점수를 나누는 방법 (B200 · DeepGEMM)</summary>

- **곱하는 단위는 384행임:** 페이지 6개(384행)를 모아 한 번에 곱함. SM 안에서 스레드 묶음(warpgroup) 3개가 128행씩 나눠 동시에 계산함 (H100용 커널은 64행씩 4개)
- **SM 148개가 구간을 나눠 동시에 돎:** 색인 키를 SM 수만큼 나눠, SM마다 이어진 구간(문맥 128K면 평균 약 900행)을 앞에서부터 처리함. SM 안에서는 다음 묶음을 읽는 동안 지금 묶음을 곱함
- **묶음끼리 합칠 일이 없음:** 토큰마다 점수가 그 묶음 안에서 끝나서, 계산이 끝난 묶음은 점수를 제자리에 바로 씀

</details>

#### TPU Ironwood — 큰 코어(TensorCore) 2개에서, 코어마다 스칼라 코어 1개가 복사 명령을 냄

- **TensorCore 1개 = 행렬 유닛(MXU) + 벡터 유닛 + 스칼라 코어 + 버퍼(VMEM):** 칩에 TensorCore 2개가 있음. 큰 행렬을 이어서 처리하는 데 맞춘 구조임
- **복사 명령은 스칼라 코어 1개가 차례로 냄:** 흩어진 행을 읽으려면 행마다 명령을 1개씩 내야 함 (4장)
- **HBM에 512 B 타일 단위로 저장함:** 656 B 행 1개만 골라 읽기도 어려움
- **행렬 · 벡터 일을 같은 코어에서 함:** MXU 결과를 칩 안에서 바로 벡터 유닛에 넘김 (5장)
- **SparseCore 4개가 따로 있음:** 모아 읽기 · 정렬 전용 유닛임 (원래 큰 embedding 표 조회용). DSA에 쓴 공개 구현은 없음

#### Ascend 910C — 행렬 코어와 벡터 코어가 따로 있고, 메모리로 주고받음

- **행렬 코어(Cube)와 벡터 코어(Vector)가 따로 있음:** 행렬 코어가 만든 결과를 벡터 코어가 쓰려면, 메모리에 썼다가 다시 읽어야 함 (5장)
- **복사는 코어마다 스칼라 유닛이 냄:** 흩어진 행을 읽으려면 행마다 복사 명령을 1번씩 냄. 메모리 접근 단위는 512 B임 (4장)
- **FP8이 없음:** KV · 색인 키를 INT8 + scale로 저장함 (행 크기 656 B는 같음)
- **실행 단위(graph)마다 시작 시간이 큼:** graph 실행마다 0.6 ~ 0.8 ms가 듦
- **다음 세대 950은 구조를 바꿈:** FP8 · 128 B 접근 단위 · GPU처럼 스레드가 주소를 만드는 방식(SIMT)을 더함

#### Trainium2 — 범용 코어(GpSimd)가 top-k와 흩어 읽기 명령을 함께 맡음

- **NeuronCore 1개 = 엔진 4개:** 행렬(Tensor, 128 × 128) · 벡터(Vector) · 스칼라(Scalar) · 범용(GpSimd)으로 이뤄짐. 칩에 NeuronCore 8개가 있음
- **흩어 읽기 명령은 GpSimd만 만듦:** GpSimd는 일반 C 코드를 돌리는 코어 8개(1.2 GHz)임. 주소가 실행 중에 정해지는 복사는 GpSimd가 명령을 만들고, 복사 장치가 옮김
- **복사 1번마다 고정 비용이 큼:** 전송 1번마다 준비 · 동기화에 약 1.3 µs가 듦. 그래서 버퍼 줄마다 2 KiB 이상을 한 번에 옮기길 권장함 (4장)
- **top-k 명령도 GpSimd에서 돎:** ④ 명령 만들기와 같은 코어를 나눠 씀 (3장)
- **행렬 · 벡터 일을 같은 NeuronCore에서 함:** 행렬 엔진 결과를 칩 안에서 바로 벡터 엔진에 넘김 (5장)

#### Groq LPU — HBM 없이 칩 안 SRAM만 씀

- **SRAM 230 MB · 80 TB/s:** B200 HBM보다 10배 빠르지만, 용량은 약 800분의 1임
- **일정을 컴파일 때 모두 정함:** 언제 무엇을 읽고 계산할지 미리 정해 둠. 고른 행 수(2,048)가 스텝마다 같아서 DSA도 이 방식으로 돌 수 있음. 바뀌는 것은 주소뿐임
- **Gather 명령은 있고, 정렬 명령은 없음 (공개 자료 기준):** Gather는 320 B 단위로 골라 읽음
- **FP8이 없음 (1세대):** FP16 188 TFLOPS로 계산함

#### HBM 밖 메모리 — GPU는 그대로 두고, KV만 CPU 메모리 · SSD에 둠

- **용량은 크지만 연결이 느림:** PCIe 5 64 GB/s · NVLink-C2C 450 GB/s로 HBM(8 TB/s)의 0.8% · 5.6%임
- **최소 읽기 단위가 큼:** GPU가 CPU 메모리를 읽는 요청은 최대 128 B이고, SSD는 4 KiB 페이지 단위임
- **왕복 시간이 김:** 읽기 1번에 PCIe 1 ~ 1.6 µs, SSD 약 32 µs가 걸림

---

## 3. ③ top-k — 고르는 방법과 그 일을 맡는 유닛이 디바이스마다 다름

### 3.1 공통 흐름 — 점수를 읽어 큰 2,048개를 고르고, 위치를 씀

![③ top-k — 공통 흐름과 손해가 생기는 곳](figures-claude/x08-topk-flow.png)

- **흐름:** 점수 0.5 MB를 읽고 → 큰 2,048개를 고르고 → 위치 8 KB를 쓰면 → ④가 시작함
- **고르는 일은 비교 · 세기임:** 행렬곱이 아니라서 벡터 · 스칼라 유닛이 함. 점수 전체를 봐야 해서, 쿼리 1개를 코어 1개가 맡는 경우가 많음
- **고르는 방법은 3가지임:** 어느 방법을 쓰는지가 디바이스마다 다름 (아래 표). 세기 예시는 3.3 GPU

| 방법 | 하는 일 | 특징 | 쓰는 디바이스 |
|---|---|---|---|
| 세기 | 점수를 앞자리로 칸에 나눠 개수를 셈 → 경계 칸만 다음 자리로 다시 셈 | 점수마다 칸 번호 계산과 +1만 함. 훑는 횟수 = 자릿수만큼 | GPU |
| 정렬 | 점수 전체를 크기 순서로 줄 세운 뒤 앞의 2,048개를 가져감 | 점수끼리 비교가 많음. 후보가 늘면 일이 그보다 더 빨리 늘어남 | TPU · Ascend |
| 전용 명령 | 하드웨어 명령 1개가 큰 k개를 고름 | 한 번에 넣을 수 있는 후보 수에 제한이 있음 | Trainium |

### 3.2 손해는 4곳에서 생김

| 요소 | 손해가 적은 경우 | 손해가 큰 경우 |
|---|---|---|
| A 맡는 유닛 | 넓은 벡터 유닛이 점수 여러 개를 동시에 처리함 | 범용 코어가 맡음 · ④와 같은 코어를 나눠 씀 |
| B 고르는 방법 | 세기: 점수마다 칸 번호 계산과 +1만 하고, 몇 번만 훑음 | 정렬: 점수끼리 비교가 많고, 후보가 늘면 일이 더 빨리 늘어남 |
| C 나눠 맡기 | 요청이 많아서, 코어마다 쿼리를 맡아 모두 일함 | 요청이 적으면 코어 1개만 일하고 나머지는 쉼 |
| D 기다림 | 후보가 적어 금방 끝남 (짧은 문맥 · 페이지 단위로 고름) | top-k가 길면 그만큼 ④ · ⑤가 늦게 시작함 |

### 3.3 디바이스별 특징

![③ top-k — 디바이스별](figures-claude/x07-topk.png)

| 디바이스 | 고르는 방법 (B) | 맡는 곳 (A) | 걸리는 시간 · 제한 |
|---|---|---|---|
| GPU B200 | 개수 세기 (칸 2,048개 · 최대 4번 반복) | SM 1개 (쿼리마다) | 쿼리 1개 · 후보 128K에 약 76 µs |
| TPU | 정렬 → 실제 구현은 페이지 단위로 고름 | TensorCore 벡터 유닛 | 상위 2%를 고르는 데 점수 행렬곱의 27배 (TPU v5e) |
| Ascend 910C | 나눠 정렬 → 병합 (색인 점수 커널 안에서) | 벡터 코어 | k ≤ 2,048 · INT8 · 색인 head 64개만 |
| Trainium2 | top-k 명령 | GpSimd | 후보 65,536개 미만 · 6.5만 개에 약 220 µs (문서 식으로 계산) |
| Groq LPU | 정렬 명령 없음 (공개 자료 기준) | — | — |
| HBM 밖 메모리 | GPU와 같음 (점수는 HBM에 둠) | — | — |

#### GPU B200 — SM 1개가 스레드 512개로 칸 세기를 최대 4번 반복함

**예시 — 점수 16개에서 큰 4개 고르기 (세기 방식)**

![③ top-k 세기 예시](figures-claude/t06b-topk-example.png)

- **세기:** 점수마다 칸 번호(앞자리)를 구해 그 칸의 개수에 1을 더함. 점수를 한 번 훑으면 칸마다 개수가 나옴. 예시는 백의 자리로 칸 10개를 만듦
- **비교:** 큰 칸부터 개수를 더해 가다가, 고를 개수(예시 4개)에 닿는 칸을 찾음. 예시는 9 → 8 → 7 순으로 1 → 2 → 5가 되어 7xx가 경계 칸임
- **경계보다 큰 칸은 바로 확정하고, 작은 칸은 버림:** 경계 칸(7xx 3개)만 다음 자리(십의 자리)로 다시 셈. 남은 2개를 채우면 끝남
- **GPU는 칸 2,048개(2진수 11자리)로 같은 일을 함:** 1번 훑을 때마다 스레드 512개가 점수를 나눠 세고, 다 셀 때까지 기다린 뒤 경계 칸을 찾음 (아래 그림의 2 ~ 4)

**GPU에서 — SM 1개가 스레드 512개로 칸을 세고, 경계 칸만 다시 셈**

![GPU B200 — ③ top-k](figures-claude/x10-topk-gpu.png)

- **맡는 곳 (A · C):** 쿼리 1개를 SM 1개가 맡음. 스레드 512개가 점수 131,072개를 256개씩 나눠 맡고, 칸 2,048개의 개수는 SM 버퍼에 둠
- **자리를 나누는 방법 (B):** 칸 2,048개 = 2진수 11자리임. 1번째는 점수를 16비트로 줄인 값의 앞 11자리를, 다음부터는 32비트 점수를 11 · 11 · 10자리씩 봄. 경계 칸에 남은 점수가 2,048개 이하가 되면 그 안에서 정렬하고 일찍 끝냄
- **시간 (D):** 쿼리마다 약 14 µs + 0.47 ns × 후보 수임. 후보 128K면 약 76 µs로, 같은 문맥의 색인 키 읽기(약 2.5 µs)의 30배임. 점수를 여러 번 다시 읽어도 읽기 속도의 약 8%만 써서, 데이터 양이 아니라 반복 횟수와 기다림이 시간을 정함
- **쿼리가 SM 수보다 적으면, 쿼리가 늘어도 시간이 거의 같음:** 쿼리마다 다른 SM이 동시에 돌기 때문임

#### TPU — 정확한 top-k는 정렬로 해서 느리고, 실제 구현은 페이지 단위로 고름

![TPU — ③ top-k](figures-claude/x11-topk-tpu.png)

- **정렬로 고름 (B):** 점수 전체를 크기 순서로 줄 세운 뒤 앞의 k개를 가져감. TPU v5e에서 상위 2%를 고르는 데 점수를 만드는 행렬곱의 27배 시간이 들었음
- **대응 — 고르는 단위를 페이지로 바꿈 (D):** TPU용 DSA 구현(sglang-jax)은 64토큰 페이지마다 최댓값 1개를 페이지 점수로 씀. 후보가 64분의 1(128K → 2,048개)로 줄고, ④도 페이지 단위로 읽게 됨. 여러 페이지 크기 중 64토큰이 가장 빨랐음
- **SparseCore는 쓰지 않음:** 정렬 · 모아 읽기 전용 유닛이지만, DSA top-k에 쓴 공개 구현은 없음

#### Ascend 910C — 색인 점수 커널 안에서 정렬 · 병합으로 고름

![Ascend 910C — ③ top-k](figures-claude/x12-topk-ascend.png)

- **한 커널에서 점수부터 top-k까지 함:** 행렬 코어가 INT8 색인 q × 색인 키를 곱하고(결과 INT32), 벡터 코어가 ReLU · 가중치 · head 합을 한 뒤, 정렬(Sort)과 병합(MrgSort)으로 큰 k개를 고름
- **여러 코어가 나눠 고른 뒤 합침 (C):** 후보가 많으면 코어마다 구간을 나눠 정렬하고, 결과를 병합함
- **제한 (910C = Atlas A3):** k ≤ 2,048 · 입력은 INT8만 · 색인 head는 64개만 지원함. 다음 세대 950은 k ≤ 8,192와 FP8을 지원함

#### Trainium2 — top-k 명령이 GpSimd에서 돌고, 한 번에 후보 6.5만 개 미만까지 처리함

![Trainium2 — ③ top-k](figures-claude/x13-topk-trainium.png)

- **명령 1개로 고름 (B):** 비용은 (4 × 후보 수 + k) cycle임. 후보 65,536개 · k 2,048이면 약 26만 cycle로, GpSimd 1.2 GHz에서 약 220 µs임
- **한 번에 후보 65,536개 미만:** 128K는 여러 번 나눠 고른 뒤 합쳐야 함
- **16줄 묶음마다 GpSimd 코어 1개가 따로 돎:** 묶음 8개가 코어 8개에서 동시에 돌아서, 묶음을 더 써도 시간이 늘지 않음 (문서 설명). 입력은 칩 안 버퍼의 BF16이어야 함
- **④와 같은 코어를 씀 (A):** GpSimd가 ④의 복사 명령도 만들어서, top-k와 모아 읽기가 같은 코어를 나눠 씀

#### Groq LPU — 정렬 명령이 없음

- **공개 자료에 정렬 명령이 없음:** 비교 · 선택을 다른 명령으로 풀어 써야 함 (추정)
- **다음 세대(NVIDIA Groq 3 LPX)는 attention을 GPU에 둠:** Vera Rubin GPU와 묶을 때 attention과 KV cache는 GPU가, FFN은 LPU가 맡음

---

## 4. ④ 모아 오기 — 주소를 만들고 복사 명령을 내는 곳이 디바이스마다 다름

### 4.1 공통 흐름 — 위치 → 행 번호 → 주소 → 복사 명령 → 형식 변환

![④ 모아 오기 — 공통 흐름과 손해가 생기는 곳](figures-claude/x06-gather-flow.png)

- **흐름은 어느 디바이스나 같음:** ④-1 페이지 표를 찾아 위치를 행 번호로 바꾸고 → ④-2 주소를 계산하고 → ④-3 주소마다 복사 명령을 내서 → ④-4 형식을 바꿔 ⑤에 넘김. ④-1 ~ ④-3은 스칼라 일, ④-4는 벡터 일임 (아래 표)
- **sparse라서 생기는 일:** dense는 이어진 큰 구간을 명령 몇 개로 읽음. sparse는 행마다 주소가 달라서, 주소 2,048개를 만들고 명령도 그만큼 내야 함. 데이터는 1.34 MB로 작아서, 주소 · 명령 일이 시간을 정하기 쉬움
- **손해가 없으려면:** 주소 계산과 명령을 여러 곳에서 나눠 동시에 내고(A), 명령 1개가 여러 행을 옮기고(B), 최소 읽기 단위가 행보다 작고(C), 이 일이 ⑤ 계산과 겹쳐야 함(D). GPU가 이 조건을 모두 채움
- **손해가 생기는 경우:** 코어마다 스칼라 유닛 1개가 행마다 명령을 차례로 내면, 명령 시간 합계가 데이터 이동보다 길어짐. TPU는 명령 내기 약 100 µs에 데이터 이동 약 0.4 µs임 (그림 아래, 추정)

| ④ 안의 일 | 하는 일 | 일하는 유닛 |
|---|---|---|
| ④-1 위치 → 행 번호 | 페이지 표를 찾아 위치를 KV cache의 행 번호로 바꿈. 예 (64토큰 페이지): 위치 165 → 표[165 ÷ 64 = 2] = 페이지 907 → 907 × 64 + 나머지 37 = 행 58,085 | 스칼라 |
| ④-2 행 번호 → 주소 | 주소 = KV cache 시작 + 페이지 번호 × 페이지 크기 + 페이지 안 순서 × 656 B (곱셈 · 덧셈) | 스칼라 |
| ④-3 복사 명령 | 주소마다 복사 명령을 내면 복사 장치가 행을 버퍼로 옮김. 명령 수 = 2,048 ÷ 명령 1개가 옮기는 행 수 | 스칼라 → 복사 장치 |
| ④-4 형식 변환 | FP8 값 × scale → BF16. 타일을 채워 ⑤에 넘김 | 벡터 |

<sub>페이지 크기는 서빙 시스템마다 다름 (vLLM · FlashMLA는 64토큰)</sub>

### 4.2 손해는 4곳에서 생김

| 요소 | 손해가 없는 경우 | 손해가 생기는 경우 |
|---|---|---|
| A 명령을 내는 곳의 수 | 코어마다 실행 단위 여러 개(GPU 스레드)가 주소를 나눠 만들고, 코어 여러 개가 동시에 명령을 냄 | 코어마다 스칼라 유닛 1개가 행마다 차례로 명령을 냄 |
| B 명령 1개가 옮기는 양 · 시간 | 명령 1개가 여러 행을 모아 옴 · 데이터를 기다리지 않고 다음 명령을 냄 | 명령 1개 = 1행 · 명령마다 고정 시간이 큼 |
| C 메모리 쪽 — 최소 읽기 단위 · 연결 속도 | 단위가 행보다 훨씬 작음 (32 B → 2% 더 읽음) · HBM에서 읽음 | 단위가 행만큼 크거나 더 큼 (512 B → 1.6 ~ 2.3배) · PCIe · SSD처럼 연결이 느림 |
| D 계산과 겹치기 | 버퍼 2개로 다음 타일을 읽는 동안 지금 타일을 계산함 | 명령 · 읽기가 ⑤ 계산보다 오래 걸리면, 그 차이만큼 드러남 |

<sub>명령 시간 합계 = 명령 수 × 명령 1개 시간 ÷ 명령을 내는 곳의 수 (A · B). 이 값과 데이터 이동 시간(1.34 MB × 더 읽는 비율 ÷ 메모리 속도, C) 중 긴 쪽이 ⑤ 계산보다 길면 드러남 (D)</sub>

### 4.3 디바이스별 특징

![④ 모아 오기 — 디바이스별](figures-claude/x02-gather.png)

| ④ 안의 일 | GPU B200 | TPU | Ascend 910C | Trainium2 |
|---|---|---|---|---|
| ④-1 · ④-2 주소를 만드는 곳 | 스레드 (SM마다 warp 1개 = 스레드 32개) | 스칼라 코어 | 스칼라 유닛 | GpSimd |
| A 명령을 내는 곳의 수 | SM마다 (요청 1개면 타일을 맡은 SM 32개) | TensorCore마다 1개 | 코어마다 1개 | NeuronCore마다 GpSimd 1개 |
| B 명령 1개가 옮기는 양 · 시간 | 4행 · 기다리지 않고 연달아 냄 | 1행 · 약 50 ns | 1행 | 전송마다 약 1.3 µs 고정 비용 |
| C 최소 읽기 단위 | 32 B | 512 B 타일 | 512 B | 2 KiB 이상 권장 |
| 결과 | ⑤와 겹쳐 거의 안 드러남 | 명령 약 100 µs (추정) | 흩어 읽기로 이동 시간이 늘어남 | 실제 양의 16배를 옮김 |

#### GPU B200 — SM마다 스레드가 주소를 나눠 만들고 4행씩 모아 읽어서, 계산 뒤에 숨음

![GPU B200 — ④ 모아 오기](figures-claude/x14-gather-gpu.png)

- **④-1 위치 → 행 번호:** attention 전에 도는 작은 커널(vLLM)이 2,048개를 스레드 여러 개로 동시에 바꿈. 읽고 쓰는 양이 수 KB라 짧게 끝남
- **④-2 주소 · scale:** attention 커널(FlashMLA) 안에서 warp 1개(스레드 32개)가 1개당 2행씩, 타일 64행의 주소와 scale을 만듦. 다음 타일의 행 번호 64개를 미리 읽어 둬서 기다림이 거의 없음
- **④-3 모아 읽기 (A · B):** 스레드 1개가 "4행 모아 읽기" 명령을 내면, SM 안 복사 장치(TMA)가 주소가 다른 4행을 가져와 버퍼에 나란히 둠. 타일 1개를 값(512 B)은 명령 16개, RoPE(128 B)는 명령 32개로 채움. 명령을 낸 스레드는 데이터를 기다리지 않고 다음 명령을 냄
- **최소 읽기 단위 32 B (C):** 656 B 행은 32 B 21개(672 B)에 들어가서, 더 읽는 양이 약 2%임. 512 B씩 흩어 읽을 때 효율도 연속 읽기보다 약 5%p 낮은 정도임
- **④-4 변환 · 겹치기 (D):** 스레드 128개가 FP8을 BF16으로 바꿈. 원본 · 타일 버퍼가 2개씩 있어서, 다음 타일을 읽고 바꾸는 동안 지금 타일을 계산함

<details>
<summary>H800(Hopper)은 읽는 방법이 다름</summary>

- **4행 모아 읽기 명령이 없음:** H800의 복사 장치는 주소가 이어진 데이터만 옮겨서, 스레드가 직접 16 B씩 읽음. 스레드 4개가 행 1개의 64 B를, warp 1개가 명령 1번에 8행 × 64 B를 읽음. 행 1개에 명령 11번(값 8 + scale 1 + RoPE 2)임
- **변환을 읽은 스레드가 바로 함:** 데이터가 스레드 레지스터로 와서, 그 자리에서 BF16으로 바꿔 버퍼에 씀
- **SM 2개가 64행을 32행씩 나눠 읽음:** 바꾼 값을 자기 버퍼와 짝 SM의 버퍼에 함께 써서, 두 SM이 64행을 모두 가짐
- **그래도 손해가 작음:** 명령을 내는 곳이 스레드라 많고, 최소 읽기 단위가 32 B이기 때문임

</details>

#### TPU — 스칼라 코어가 행마다 복사 명령을 내서, 명령 시간이 데이터 이동 시간보다 김

![TPU — ④ 모아 오기](figures-claude/x15-gather-tpu.png)

- **행마다 명령 1개 (A · B):** 스칼라 코어가 행 번호를 미리 읽어 두고, 고른 행마다 복사 명령을 1개씩 냄
- **명령 시간이 이동 시간의 약 250배임:** 명령 1개에 약 50 ns라 2,048행이면 약 100 µs임. 같은 양(1.34 MB)의 데이터 이동은 약 0.4 µs임 (쿼리 1개 · 층 1개 · 행 단위로 잰 값을 빌린 추정)
- **512 B 타일 (C):** HBM에 512 B 타일로 저장해서, 656 B 행 1개만 골라 읽기도 어려움
- **대응 — 페이지 단위로 고름:** sglang-jax는 64토큰 페이지를 골라, 명령 1개로 페이지 1개(64행)를 가져옴. 같은 2,048토큰이면 명령이 2,048개에서 32개로 줄어듦

#### Ascend 910C — 스칼라 유닛이 행마다 복사해서, 흩어 읽기로 이동 시간이 늘어남

![Ascend 910C — ④ 모아 오기](figures-claude/x16-gather-ascend.png)

- **행마다 복사 1번 (A · B):** 스칼라 유닛이 행 번호를 1개씩 읽어 주소를 계산하고, 고른 행마다 복사 명령을 냄. 토큰 단위면 쿼리 1개 · 층 1개에 2,048번임
- **접근 단위가 512 B임 (C):** 656 B 행 1개를 읽어도 512 B 단위로 옮김
- **Huawei 커널 문서도 같은 문제를 적음:** 흩어 읽기로 데이터 이동 시간이 늘어난다고 적고, 명령 수를 줄이고 이동을 합쳐 최적화함
- **950에서 구조로 고침:** 128 B 접근 단위와 스레드 방식 주소 계산(SIMT)을 더함

#### Trainium2 — GpSimd가 명령을 만들고, 작은 전송마다 고정 비용이 큼

![Trainium2 — ④ 모아 오기](figures-claude/x17-gather-trainium.png)

- **GpSimd가 복사 명령을 만듦 (A):** 주소가 실행 중에 정해지는 복사는 GpSimd가 명령을 만들고, 복사 장치(DMA)가 옮김. AWS 문서도 GpSimd가 바쁜 커널에서는 이것이 병목이 될 수 있다고 적음
- **전송마다 고정 비용 (B):** 전송 1번마다 준비 · 동기화에 약 1.3 µs가 듦 (엔진 사이 전송 기준). 버퍼 줄마다 2 KiB 이상을 권장하고(4 KiB면 최대 속도), 256 B 미만이면 시간 대부분이 이 고정 비용임
- **AWS DSA 커널은 실제 바이트의 16배를 옮김 (C):** 고른 KV를 모아 읽으며 행렬 배치를 바꾸는 단계에서 8.4 MB 대신 약 134 MB를 옮김. 버퍼 줄마다 쓰는 단위가 정해져 있기 때문임. 행렬 배치를 바꾼 것이 가장 큰 개선이었음 (521 → 402 µs)
- **Trainium3에서 고침:** 계산 명령이 칩 안 버퍼에서 직접 골라 읽는 기능(tensor indirection)을 더함

#### Groq LPU — Gather 명령으로 골라 읽고, 읽는 개수는 컴파일 때 고정됨

- **SRAM에서 바로 골라 읽음:** Gather 명령이 320 B 단위로 읽음. 칩 안 메모리라 왕복 시간이 짧음
- **읽는 개수가 고정이어도 DSA는 돌 수 있음:** 고른 행 수(2,048)가 스텝마다 같고, 바뀌는 것은 주소뿐임
- **더 큰 문제는 용량임:** KV가 SRAM에 다 들어가지 않음 (6장)

#### HBM 밖 메모리 — 연결이 느리고 최소 단위가 커서, 블록 단위 선택과 미리 읽기가 필요함

- **대역폭이 HBM의 1 ~ 6%임 (C):** PCIe 5 64 GB/s · NVLink-C2C 450 GB/s는 HBM(8 TB/s)의 0.8% · 5.6%임. KV를 모두 여기서 읽으면 모든 종류에서 읽기가 시간을 정함
- **최소 단위가 큼 (C):** GPU가 CPU 메모리를 읽는 요청은 최대 128 B임 (32 B 요청이면 36%가 헤더, PCIe 3 측정). SSD는 4 KiB 페이지라 656 B 행 1개에도 4 KiB를 읽음
- **왕복이 김 (D):** 행 번호를 알고 KV를 받기까지 PCIe 1 ~ 1.6 µs, SSD 약 32 µs를 기다림
- **대응 (MSA2):** 16토큰 블록(4 KiB)을 SSD 페이지 1개에 맞추고, 2층 앞을 미리 읽고, HBM을 캐시로 씀(적중률 91.5%). 그래서 전부 HBM에 둔 경우의 99.3% 처리량을 냄. 토큰 단위로 CPU 메모리에서 읽는 기존 시스템은 실행 시간의 92 ~ 97%를 전송에 썼음

---

## 5. ⑤ attention — 대부분 칩 안에서 끝나고, Ascend는 메모리를 거침

### 5.1 공통 흐름 — 타일마다 QKᵀ → softmax → PV를 반복하고, 출력을 1번 씀

![⑤ attention — 공통 흐름과 손해가 생기는 곳](figures-claude/x09-attn-flow.png)

- **흐름:** ④가 칩으로 가져온 타일마다 행렬 유닛(QKᵀ) → 벡터 유닛(softmax) → 행렬 유닛(PV)을 반복함. 타일 32개를 마치면 출력 128 KB를 1번 씀
- **계산이 시간을 정함:** 읽은 KV 1 B마다 계산이 425번 필요함. HBM 디바이스 4종은 1 B를 읽는 동안 16비트 계산을 230 ~ 313번 할 수 있어서, 모두 계산이 더 오래 걸림
- **⑤는 16비트로 계산하는 구현이 많음:** FlashMLA처럼 KV를 BF16으로 바꿔 계산함. 그래서 FP8 행렬곱이 있는지는 ⑤보다 ① · ② · ⑥에서 차이를 냄

### 5.2 손해는 2곳에서 생김

| 요소 | 손해가 없는 경우 | 손해가 생기는 경우 |
|---|---|---|
| A 행렬 ↔ 벡터 유닛의 위치 | 같은 코어 안에 있어서, 점수 · 확률을 칩 안에서 바로 넘김 | 다른 코어에 있어서, 점수 · 확률을 메모리에 썼다가 다시 읽음 |
| B 나눠 맡기 · 합치기 | 요청이 코어보다 많아서, 코어마다 요청 1개를 통째로 맡음 | 요청이 적어 타일을 여러 코어에 나누면, 부분 출력을 합치는 단계와 기다림이 더해짐 |

### 5.3 디바이스별 특징

![⑤ attention — 디바이스별](figures-claude/x03-attn.png)

- **계산과 읽기 중 시간을 정하는 쪽은 HBM 디바이스끼리 같음:** 4종 모두 계산 스펙 ÷ 대역폭이 비슷해서(1 B당 230 ~ 313번), DSA · CSA는 계산이, MSA · QSA는 읽기가 시간을 정함. SRAM만 쓰는 Groq는 모든 종류에서 계산이, HBM 밖은 모든 종류에서 읽기가 정함

| 디바이스 | ⑤에서 다른 점 |
|---|---|
| GPU B200 | 기준. 행렬 · 벡터 유닛이 같은 SM 안에 있음 (A). 요청 1개면 SM 32개가 나눠 계산하고 합침 (B) |
| TPU | GPU와 같은 흐름. TensorCore 안에서 이어짐 |
| Ascend 910C | 점수 · 확률이 메모리를 거침 (A) |
| Trainium2 | GPU와 같은 흐름. NeuronCore 안에서 이어짐 |
| Groq LPU | 모든 종류에서 계산이 시간을 정함 |
| HBM 밖 메모리 | 계산은 GPU와 같고, 읽기가 시간을 정함 |

#### GPU B200 — 행렬 · 벡터 일이 같은 SM 안에서 이어지고, 요청이 적으면 나눠 계산한 뒤 합침

![GPU B200 — ⑤ attention](figures-claude/x18-attn-gpu.png)

- **QKᵀ → softmax → PV가 SM 안에서 이어짐 (A):** 행렬 유닛(Tensor Core)과 벡터 일(CUDA core)이 같은 SM에 있어서, 점수 · 확률을 칩 안에서 바로 넘김
- **요청 1개면 SM 32개가 타일을 1개씩 맡음 (B):** SM마다 부분 출력(FP32)을 메모리에 쓰고, 모두 끝나면 합치기 커널이 다시 읽어 출력 1개로 합침. 나머지 SM 116개는 쉼
- **요청이 SM 수보다 많으면 합칠 일이 없음:** SM 1개가 요청 1개의 타일 32개를 차례로 계산하고 출력을 1번 씀

<details>
<summary>FlashMLA가 ⑤를 나누는 방법</summary>

- **요청 수에 따라 나누는 방식이 바뀜:** FlashMLA는 타일 수에 요청마다 드는 고정 일(타일 5개분)을 더해 SM마다 같은 양을 줌. 그래서 요청이 SM 수보다 적으면 요청 1개를 여러 SM이 나눠 맡고, 합치기가 붙음
- **head 128개를 64개씩 나눠 계산함:** 출력 누적값(FP32)이 head 128개면 256 KB라, SM 1개 안의 가장 빠른 저장 공간(256 KB)을 다 씀. H800은 SM 2개가 head 64개씩 동시에 맡고, B200용 FlashMLA는 head 64개씩 커널을 2번 실행함

</details>

#### Ascend 910C — 점수와 확률이 메모리를 거쳐 행렬 코어와 벡터 코어를 오감

![Ascend 910C — ⑤ attention](figures-claude/x19-attn-ascend.png)

- **타일마다 점수 · 확률을 메모리에 썼다가 다시 읽음 (A):** 행렬 코어가 쓴 점수를 벡터 코어가 읽어 softmax를 하고, 확률을 다시 써서 행렬 코어가 읽음. 이 이동 시간이 계산에 더해짐
- **이동 · 주소 계산이 시간의 대부분임:** 학습 프로파일에서 sparse attention 커널 시간 중 벡터 계산은 약 9.5%였고, 나머지는 데이터 이동 · 주소 계산이었음
- **950에서 고침:** FP8 · 128 B 접근 단위 · 스레드 방식 주소 계산(SIMT)을 더함

#### TPU · Trainium2 — 코어 안에서 이어져서 GPU와 같은 흐름임

- **TPU:** TensorCore 안에서 MXU → 벡터 유닛 → MXU로 이어짐
- **Trainium2:** NeuronCore 안에서 행렬 엔진 → 벡터 엔진 → 행렬 엔진으로 이어짐. AWS DSA 커널은 행렬 배치를 바꿔 521 → 402 µs로 줄였음 (1.3배)

#### Groq LPU · HBM 밖 메모리 — 시간을 정하는 쪽이 HBM 디바이스와 다름

- **Groq LPU:** SRAM이 빨라서 1 B 읽는 동안 계산을 2.4번만 할 수 있음. 그래서 모든 종류에서 계산이 시간을 정함
- **HBM 밖 메모리:** 계산은 GPU와 같고, 읽기가 시간을 정함

---

## 6. 저장 — sparse는 저장량을 줄이지 않음

### 6.1 공통 — 요청 1개(61층 · 128K)마다 6.3 GB를 메모리에 둬야 함

- **sparse는 읽는 양만 줄임:** ④는 고른 2,048행만 읽지만, 다음 스텝에 어느 행을 고를지 몰라서 KV 전체를 계속 둬야 함
- **DSA는 오히려 늘어남:** KV 행(656 B)에 색인 키 행(132 B)이 더해져, Full MLA의 1.2배임

### 6.2 손해는 3가지 요소에서 생김

| 요소 | 손해가 없는 경우 | 손해가 생기는 경우 |
|---|---|---|
| 메모리 용량 | 칩마다 HBM 96 ~ 192 GB라 요청을 수십 개 담음 | 칩 안 SRAM(230 MB)만 쓰면, 요청 1개에도 칩 여러 개가 필요함 |
| KV를 두는 곳 | HBM에 두고 바로 읽음 | HBM 밖(CPU 메모리 · SSD)에 두면 용량은 크지만 연결이 느림 (4장 C) |
| 저장 형식 | 저장할 때 압축하는 종류 (CSA + HCA) | 압축하지 않는 종류 (DSA는 색인 키까지 더함) |

### 6.3 디바이스별 특징

| 요청 1개 · 문맥 128K | 저장량 (KV + 색인 키) | 칩 1개에 담는 요청 수 (B200 · TPU · Ascend · Trainium2) | Groq LPU |
|---|---|---|---|
| DSA · 61층 | 6.3 GB (Full MLA의 1.2배) | 30 · 32 · 20 · 16개 | 요청 1개에 칩 약 27개 |
| CSA + HCA · 43층 | 0.51 GB (압축 전의 15%) | 378 · 406 · 252 · 203개 | 요청 1개에 칩 약 2.2개 |

<sub>칩 1개에 담는 요청 수 = 칩 메모리 ÷ 요청 1개의 저장량 (가중치 · 작업 공간 제외) · DSA 행 656 B + 색인 키 132 B · CSA · HCA 행 584 B + 색인 키 132 B (V4-Flash) · 다음 세대 LPU(500 MB)는 DSA 요청 1개에 칩 13개</sub>

- **HBM 디바이스는 담는 요청 수만 다름:** 메모리 크기에 비례해서, Trainium2(96 GiB)가 B200의 약 절반을 담음
- **Groq LPU는 용량이 먼저 병목이 됨:** 칩마다 SRAM 230 MB라 128K 요청 1개에 칩 약 27개가 필요함. 실제 배포에서는 요청의 92 ~ 97%가 8K 토큰 미만이고, 다음 세대(NVIDIA Groq 3 LPX)는 attention과 KV를 GPU에 두고 FFN만 LPU가 맡음
- **HBM 밖 메모리는 용량 대신 전송이 문제임:** CPU 메모리 · SSD는 용량이 커서 요청을 많이 담지만, 4장처럼 읽는 속도가 느림
- **저장할 때 압축하는 종류만 용량 문제를 줄임:** CSA + HCA는 압축 전의 15%만 저장함

---

## 7. 정리 — 병목이 되는 단계가 디바이스마다 다름

### 7.1 디바이스 × 단계 — 다른 HBM 디바이스는 ③ · ④에서, Groq · HBM 밖은 저장 · 전송에서 먼저 막힘

![정리 — 디바이스 × 단계](figures-claude/x04-summary.png)

- **GPU는 ③ · ④ · ⑤를 맡는 하드웨어가 sparse에 맞음:** ④는 명령을 내는 곳이 많고(SM마다 스레드) 최소 읽기 단위가 작음(32 B). ⑤는 행렬 · 벡터 유닛이 같은 SM 안에 있음. 남는 비용은 ③ top-k(요청 1개면 SM 1개)임
- **다른 HBM 디바이스는 ④ 명령 내기 · ③ top-k가 먼저 병목이 됨:** 코어마다 명령을 내는 곳이 1개이고, 읽기 단위가 큼. Ascend는 ⑤도 메모리를 거침
- **다음 세대는 ④를 GPU처럼 바꾸는 쪽으로 감:** Ascend 950은 스레드 방식 주소 계산(SIMT)과 128 B 접근 단위를, Trainium3는 칩 안 버퍼에서 직접 골라 읽는 기능을 더함. TPU에는 모아 읽기 전용 SparseCore가 있음
- **구현은 한 번에 읽는 크기를 키워 맞춤:** TPU용 sglang-jax는 64토큰 페이지 단위로 골라 명령 수를 64분의 1로 줄임. 블록을 고르는 종류(MSA)도 같은 효과를 냄
- **Groq LPU · HBM 밖 메모리는 저장 용량 · 전송이 먼저 병목이 됨**

| **핵심 — 같은 일을 하지만, ④ 주소 계산 · 복사 명령을 누가 몇 곳에서 내는지가 디바이스 차이의 중심임.** GPU는 스레드 단위로 나눠 여러 곳에서 동시에 내서 흩어 읽는 비용이 숨음. 코어마다 1곳이 행마다 명령을 내는 디바이스는 명령 시간이 데이터 이동보다 길어짐. 블록 단위로 고르는 종류(MSA)와 저장할 때 압축하는 종류(CSA · HCA)가 디바이스 영향을 덜 받음 |
|---|

### 7.2 디바이스마다 ③ → ④ → ⑤ 이어 보기

<sub>3 ~ 5장의 디바이스별 그림을 한 장에 이어 그림 · 위 = 메모리, 아래 = 칩 (코어 1개), 왼쪽부터 ③ → ④ → ⑤ · 결과 칸 색 = 초록 손해 없음 · 노랑 느림 · 빨강 GPU보다 손해</sub>

#### GPU B200

![GPU B200 — ③ ~ ⑤ 흐름](figures-claude/d01-gpu-flow.png)

#### TPU Ironwood

![TPU Ironwood — ③ ~ ⑤ 흐름](figures-claude/d02-tpu-flow.png)

#### Ascend 910C

![Ascend 910C — ③ ~ ⑤ 흐름](figures-claude/d03-ascend-flow.png)

#### Trainium2

![Trainium2 — ③ ~ ⑤ 흐름](figures-claude/d04-trainium-flow.png)

---

## 8. 시뮬레이터 입력값 — 같은 식에 디바이스마다 값만 바꿈

- **식의 틀은 그대로임:** 단계 시간 = 읽기 시간과 계산 시간 중 긴 쪽 + 고정 시간
- **GPU에서 0이던 항 3개가 다른 디바이스에서 생김:** 행마다 드는 명령 시간(TPU · Ascend · Trainium), 행렬 ↔ 벡터 코어가 메모리로 주고받는 양(Ascend), 미리 읽기로 숨기지 못한 왕복 시간(HBM 밖)

| 입력값 | 뜻 | GPU (B200) | 다른 디바이스 |
|---|---|---|---|
| `issue_time` | 고른 행 1개의 주소 계산 · 복사 명령 시간 | 0 (읽기와 겹쳐 드러나지 않음) | TPU 약 50 ns · Trainium 전송마다 약 1.3 µs · Ascend 행마다 스칼라 복사 |
| `unit_move_bytes` | 행렬 ↔ 벡터 코어가 메모리로 주고받는 양 | 0 (같은 코어 안) | Ascend: 점수 · 확률 |
| `exposed_round_trip` | 미리 읽기로 숨기지 못한 왕복 시간 | 0 | PCIe 1 ~ 1.6 µs · SSD 약 32 µs (미리 읽는 층 수만큼 줄어듦) |
| `topk_latency(device)` | 쿼리마다 top-k 시간 | 14 µs + 0.47 ns × 후보 수 | Trainium (4 × 후보 수 + k) cycle ÷ 1.2 GHz · TPU 정렬 기반 (공개 식 없음) |
| `read_efficiency(read_unit)` | 한 번에 읽는 크기별 실제 읽기 속도 비율 | 512 B에서 연속 읽기보다 약 5%p 낮음 | TPU 512 B 단위로 올림 · Trainium 2 KiB 미만에서 급감 · SSD 4 KiB 단위로 올림 |
| `effective_peak` | 실제로 쓰는 행렬곱 속도 | BF16 · FP8 스펙 | FP8이 없으면 바꾼 형식의 스펙 (Ascend 910C INT8 · Groq 1세대 FP16) |
| `fixed_time` | 커널 · graph 실행마다 드는 시간 | 커널마다 약 12 ~ 19 µs | Ascend graph마다 0.6 ~ 0.8 ms · Trainium 명령마다 약 100 cycle |
| 저장 위치 · 용량 | KV가 들어가는 메모리와 그 크기 | HBM 192 GB | Groq SRAM 230 MB · HBM 밖 (대역폭 · 최소 단위 · HBM 캐시 적중률) |

<details>
<summary>식</summary>

```python
attn_latency = max(read_bytes / (bandwidth * read_efficiency(read_unit)),
                   flops / effective_peak,
                   selected_rows * issue_time) + unit_move_bytes / bandwidth + exposed_round_trip + fixed_time
select_latency = idx_latency + topk_latency(device)
```

</details>

---

## 출처

| 출처 | 쓴 내용 |
|---|---|
| GPU: [FlashMLA sparse 설계 문서][fm-sparse] · [FlashMLA B200 decode 커널][fm-b200] · [FlashMLA 나눠 맡기][fm-dispatch] · [DeepGEMM 색인 점수 커널][dg-mqa] · [vLLM top-k 커널][vl-topk] · [vLLM 위치 변환][vl-idx] · [TensorRT-LLM DSA 블로그][b15] · [TensorRT-LLM top-k 블로그][b29] · [GVR 논문][gvr] · [CUDA Best Practices Guide][cuda-bp] · [AMD aiter PR #6670][aiter] · [Walker 2024][walker] | 기준값: ② 384행 나누기 · ③ 칸 세기 (스레드 512개 · 최대 4번) · top-k 식 · ④-1 ~ ④-4 (warp 1개 · 4행 모아 읽기 · 버퍼 2개) · H800 방식 · ⑤ 나눠 맡기 · head 64개씩 · 32 B 단위 · 고정 시간 · 흩어 읽기 효율 |
| TPU: [Ironwood 문서][tpu7x] · [Pallas TPU 하드웨어][pallas-hw] · [TPU 시스템 구조][tpu-arch] · [SparseCore][sc] · [Ragged Paged Attention 논문][rpa] · [Muse Spark on TPU v7][muse] · [근사 top-k 논문][atopk] · [sglang-jax attention backend][sgjax] | 스펙 · TensorCore 2개 · SparseCore 4개 · 512 B 타일 · 복사 명령 약 50 ns · 복사 대역폭 · top-k 27배 · 페이지 단위 DSA |
| Ascend: [CANN 분리 구조][cann-arch] · [CANN 데이터 이동][cann-move] · [CloudMatrix384 논문][cm384] · [vllm-ascend SFA 커널][sfa] · [SFA cube 커널 코드][sfa-cube] · [Quant Lightning Indexer][qli] · [SLAI T-Rex 논문][trex] · [Huawei 950 발표][a950] | 행렬 · 벡터 코어 분리 · 512 B 접근 단위 · 행마다 복사 · INT8 KV · indexer 계산 순서 · 정렬 · 병합 · k 제한 · graph 0.6 ~ 0.8 ms · 학습 프로파일 · 950 개선점 |
| Trainium: [Trainium2 구조][trn2] · [NKI Trainium2 구조 가이드][trn-arch] · [DMA 대역폭 가이드][trn-dma] · [DMA 명령 생성][trn-dge] · [topk 명령][trn-topk] · [MLA decode 커널 문서][trn-mla] · [DSA decode 커널 코드][trn-dsa] · [tensor indirection][trn-ind] | 스펙 · 엔진 4개 · 행렬 128 × 128 · GpSimd 코어 8개 · 1.2 GHz · 전송마다 약 1.3 µs · 2 KiB 권장 · 흩어 읽기 명령은 GpSimd만 만듦 · 16배 · top-k cycle 식 · 칩 안 직접 골라 읽기 |
| Groq: [Hot Chips 34 발표][hc34] · [ISC 2020 발표][groq20] · [SHIP (MLSys 2026)][ship] · [NVIDIA Groq 3 LPX][lpx] · [LPX 블로그][lpx-blog] | SRAM 용량 · 대역폭 · Gather 명령 · 320 B 단위 · 요청 길이 · attention은 GPU |
| HBM 밖: [EMOGI][emogi] · [Grace Hopper 측정][gh] · [MFlashKV][mfkv] · [MSA2][msa2] · [InfiniGen][infinigen] | 128 B 요청 · 왕복 시간 · SSD 32 µs · 4 KiB 블록 · 99.3% · 전송 비중 |

[fm-sparse]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md
[fm-b200]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm100/decode/sparse/head64/kernel.cuh#L567-L720
[fm-dispatch]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/api/sparse_decode.cpp#L125-L172
[dg-mqa]: https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/impls/sm100_mqa_logits.hpp#L15-L17
[vl-topk]: https://github.com/vllm-project/vllm/blob/df833f56604230b808bd8059426af1d1c206e9d6/csrc/attention/dsa/topk/top_k_per_row.cu#L16-L33
[vl-idx]: https://github.com/vllm-project/vllm/blob/df833f56604230b808bd8059426af1d1c206e9d6/vllm/v1/attention/backends/mla/sparse_utils.py#L553-L576
[b15]: https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog15_Optimizing_DeepSeek_V32_on_NVIDIA_Blackwell_GPUs.html
[b29]: https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog29_GVR_V2_Self_Sampling_Exact_TopK_for_Sparse_Attention.html
[gvr]: https://arxiv.org/abs/2604.22312
[cuda-bp]: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory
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
[trn-arch]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html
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
