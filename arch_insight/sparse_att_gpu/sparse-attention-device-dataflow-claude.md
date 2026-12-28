# Sparse attention 디바이스별 동작 입문 — 같은 일을 디바이스마다 다르게 처리함

<sub>앞 문서: [하드웨어 동작 입문](sparse-attention-tensor-dataflow-claude.md) (단계 ① ~ ⑥ · 디바이스 공통 틀) · 기준: DSA decode 1스텝 · 층 1개 · 요청 1개 · 문맥 128K · 디바이스: GPU B200 (기준) · TPU Ironwood · Ascend 910C · Trainium2 · Groq LPU · HBM 밖 메모리 · 근거: 공개 스펙 · 구조 문서 · 공개 코드 · 공개 실측 (직접 실측 없음. GPU 밖 수치는 대부분 문서 값과 그로부터의 추정) · 2026-12-28</sub>

| **요약** |
|---|
| **해야 하는 일은 디바이스와 관계없이 같음.** ② · ⑤ 행렬곱은 어디서나 비슷하고, 차이는 ③ top-k · ④ 모아 오기 · 저장 용량에서 남 |
| **가장 큰 차이는 ④에서 주소를 만들고 복사 명령을 내는 곳임.** GPU는 SM 여러 곳이 나눠 내고, 명령 1개로 4행을 모으고, 32 B 단위로 읽고, ⑤ 계산과 겹쳐서 손해가 거의 없음. TPU · Ascend · Trainium은 코어마다 1곳이 행마다 명령을 차례로 내서, 명령 시간이 데이터 이동보다 길어짐 |
| **③ top-k는 고르는 방법과 맡는 유닛에 따라 시간이 크게 다름.** GPU는 스레드 512개가 점수를 나눠 세서 약 76 µs가 걸림. TPU와 Ascend는 정렬을 쓰고, Trainium은 ④와 같이 쓰는 GpSimd에서 전용 명령을 돌림 |
| **sparse여도 저장량은 그대로임.** 메모리가 작은 Groq LPU는 용량이, KV를 HBM 밖에 두면 전송이 먼저 병목이 됨 |

**읽는 순서:** 1 해야 하는 일 → 2 디바이스 6가지 → 3 ③ top-k → 4 ④ 모아 오기 → 5 ⑤ attention → 6 저장 → 7 정리 → 8 시뮬레이터 입력값 · 3 ~ 5장은 모두 "공통 흐름 · 손해 요소 → 요소별 디바이스 비교" 순서임

<details>
<summary>이 문서에서 쓰는 말</summary>

| 말 | 뜻 |
|---|---|
| 코어 · 버퍼 | 칩 안에 여러 개 있는 같은 구성의 계산 묶음 · 코어 안의 작은 메모리(SRAM). 디바이스마다 이름이 다름 (아래 표) |
| 복사 장치 (DMA) · 복사 명령 | 메모리와 버퍼 사이 복사를 맡는 장치 · 그 장치에 주는 명령 ("어디서 · 어디로 · 얼마나") |
| 명령을 내는 곳 | 주소를 계산하고 복사 명령을 내는 실행 단위. GPU는 스레드, TPU · Ascend는 스칼라 코어(유닛), Trainium은 GpSimd임 |
| 스레드 · warp · SM | GPU에서 같은 프로그램을 동시에 돌리는 실행 단위 · 스레드 32개 묶음 · GPU의 코어 (B200에 148개) |
| TMA | GPU SM 안의 복사 장치. B200의 TMA는 주소가 다른 4행을 명령 1개로 모아 옴 |
| 스칼라 코어 | 주소 계산 · 반복 제어처럼 숫자를 1개씩 처리하는 작은 코어 |
| GpSimd | Trainium 코어마다 있는 범용 코어 8개 묶음. 일반 C 코드를 돌림 |
| 최소 읽기 단위 | 메모리가 한 번에 내주는 가장 작은 크기 |
| 정렬 · 병합 | 값을 크기 순서로 줄 세우기 · 줄 세운 묶음 여러 개를 하나로 합치기 |
| graph · cycle | 여러 연산을 미리 묶어 한 번에 실행하는 단위 · 칩 클럭 1번 |

| 공통 이름 | GPU | TPU | Ascend | Trainium |
|---|---|---|---|---|
| 코어 | SM | TensorCore | AI Core (행렬 코어와 벡터 코어가 따로 있음) | NeuronCore |
| 버퍼 | shared memory | VMEM | UB (벡터) · L1 (행렬) | SBUF |
| 행렬 유닛 | Tensor Core | MXU | Cube | Tensor 엔진 |

</details>

---

## 1. 해야 하는 일은 디바이스와 관계없이 같음

![디바이스가 바뀌어도 해야 하는 일은 같음](figures-claude/x01-need.png)

- **② · ⑤는 행렬곱이 중심임:** 행렬 유닛이 있으면 어느 디바이스든 비슷하게 처리함
- **③ · ④는 행렬곱이 아님:** ③은 비교 · 세기, ④는 주소 계산 + 흩어 읽기임. 이 일을 맡는 하드웨어가 디바이스마다 달라서 차이가 큼
- **저장량은 sparse여도 그대로임:** 요청 1개(61층 · 128K)마다 KV + 색인 키 6.3 GB를 메모리에 둬야 함

<details>
<summary>GPU에서 ② 색인 점수를 나누는 방법 (B200 · DeepGEMM)</summary>

- **곱하는 단위는 384행임:** 페이지 6개(384행)를 모아 한 번에 곱함. SM 안에서 스레드 묶음(warpgroup) 3개가 128행씩 나눠 계산함 (H100용 커널은 64행씩 4개)
- **SM 148개가 구간을 나눠 동시에 돎:** SM마다 이어진 구간(128K면 평균 약 900행)을 맡고, 다음 묶음을 읽는 동안 지금 묶음을 곱함
- **묶음끼리 합칠 일이 없음:** 토큰마다 점수가 묶음 안에서 끝나서 바로 씀

</details>

---

## 2. 디바이스 6가지 — 칩 안 구성 · 명령을 내는 곳 · 메모리가 다름

![디바이스 6가지의 하드웨어](figures-claude/x05-hw.png)

- **틀은 어느 디바이스나 같음:** 메모리 → 복사 장치 → 코어 안 버퍼 → 행렬 · 벡터 · 스칼라 유닛 (앞 문서 0.2). 아래 표는 디바이스마다 다른 것만 적음

| 디바이스 | 칩 안 구성 | 계산 (TFLOPS) | 메모리 | 이 문서에서 볼 점 |
|---|---|---|---|---|
| **GPU B200** (기준) | SM 148개 (SM마다 행렬 · 벡터 · 스칼라 · 복사 장치) | BF16 2,250 · FP8 4,500 | HBM 192 GB · 8 TB/s | SM마다 스레드가 주소를 만들고 명령을 냄 |
| **TPU Ironwood** | TensorCore 2개 · SparseCore 4개 | BF16 2,307 · FP8 4,614 | HBM 192 GiB · 7.37 TB/s | TensorCore마다 스칼라 코어 1개가 명령을 냄. SparseCore(정렬 · 모아 읽기 전용)는 DSA 공개 구현에서 안 씀 |
| **Ascend 910C** | 다이 2개 · 행렬 코어와 벡터 코어가 따로 있음 | BF16 약 780 · FP8 없음 (INT8) | HBM 128 GB · 약 3.2 TB/s | 코어마다 스칼라 유닛이 명령을 냄. graph 실행마다 0.6 ~ 0.8 ms |
| **Trainium2** | NeuronCore 8개 (엔진: 행렬 128 × 128 · 벡터 · 스칼라 · GpSimd) | BF16 667 · FP8 1,299 | HBM 96 GiB · 2.9 TB/s | GpSimd가 흩어 읽기 명령과 top-k를 함께 맡음 |
| **Groq LPU** (1세대) | SRAM + 행렬 · 벡터 · Gather 유닛 | FP16 188 · FP8 없음 | SRAM 230 MB · 80 TB/s | 일정을 컴파일 때 모두 정함 |
| **HBM 밖 메모리** | GPU (B200과 같음) | B200과 같음 | CPU 메모리 · SSD | 연결이 HBM의 1 ~ 6% (PCIe 5 64 GB/s · NVLink-C2C 450 GB/s) |

<sub>GPU와 구조가 다른 디바이스를 유형마다 1개씩 고름 (AMD GPU는 B200과 구조가 같아서 뺌) · Ascend 수치는 덜 확실함 (계산은 2차 자료, 대역폭은 910B(1.6 TB/s) 다이 2개로 추정)</sub>

---

## 3. ③ top-k — 고르는 방법과 맡는 유닛에 따라 시간이 크게 다름

### 3.1 공통 흐름과 손해가 생기는 곳

![③ top-k — 공통 흐름과 손해가 생기는 곳](figures-claude/x08-topk-flow.png)

- 점수 0.5 MB를 읽어서 큰 2,048개를 고르고, 고른 위치 8 KB를 씀
- ④는 이 위치가 나와야 시작함. 그래서 top-k에 걸린 시간은 전체 시간에 그대로 더해짐
- 비교하고 세는 일이라 행렬 유닛은 못 쓰고, 벡터 유닛과 스칼라 유닛이 맡음

| 요소 | 손해가 적은 경우 | 손해가 큰 경우 |
|---|---|---|
| A 고르는 방법 | 세기나 전용 명령을 씀. 일이 후보 수에 비례함 | 정렬을 씀. 후보가 늘수록 비교가 훨씬 빨리 늘어남 |
| B 맡는 유닛 | 넓은 유닛이 top-k만 맡음 | 점수가 메모리를 한 번 더 거치거나, ④와 같은 유닛을 나눠 씀 |
| C 한 번에 다루는 후보 수 | 후보 131,072개를 한 번에 다룸 | 한도가 작아서 나눠 고른 뒤 한 번 더 고름 |

### 3.2 A. 정렬은 후보가 늘수록 일이 빨리 늘어남

![③ A 고르는 방법](figures-claude/x24-topk-a.png)

- GPU는 점수를 앞자리 기준으로 칸에 나눠 개수를 셈. 큰 칸부터 개수를 더해 2,048개에 닿는 칸(경계 칸)을 찾고, 그 칸만 다음 자리로 다시 셈. 많아야 4번 훑으면 끝남
- TPU와 Ascend는 점수를 둘씩 비교해 줄 세운 뒤, 앞에서 2,048개를 가져감. TPU v5e에서 상위 2%를 이렇게 고르면 점수 계산(행렬곱)보다 27배 오래 걸림
- Trainium2는 top-k 전용 명령을 씀. 점수 1개에 4 cycle씩 걸려서, 일이 후보 수에 비례함
- Groq LPU는 공개 자료에 정렬 명령이 없음. 다른 명령을 엮어서 골라야 함 (추정)

<details>
<summary>세기 예시 — 점수 16개에서 큰 4개 고르기</summary>

![③ top-k 세기 예시](figures-claude/t06b-topk-example.png)

- 점수마다 앞자리 칸의 개수에 1을 더함. 1번 훑으면 칸마다 개수가 나옴
- 큰 칸부터 개수를 더해서 4개에 닿는 칸(7xx)을 찾음. 그보다 큰 칸은 고르고, 작은 칸은 버림
- 경계 칸만 다음 자리로 다시 세서 남은 2개를 채움. GPU는 칸 2,048개(2진수 11자리)로 같은 일을 함

</details>

### 3.3 B. 넓은 유닛이 top-k만 맡으면 빨리 끝남

![③ B 맡는 유닛](figures-claude/x25-topk-b.png)

- GPU는 SM 1개 안의 스레드 512개가 점수를 256개씩 나눠 셈. 쿼리 1개에 약 76 µs가 걸리고, 이는 색인 키를 읽는 시간(약 2.5 µs)의 30배임. 메모리 읽기 속도는 8% 정도만 쓰고, 반복 횟수와 스레드끼리 기다리는 시간이 전체 시간을 정함
- TPU는 TensorCore의 벡터 유닛이 정렬함. 정렬 전용 유닛(SparseCore)도 있지만, DSA 공개 구현은 이 유닛을 쓰지 않음
- Ascend는 ②와 ③을 한 커널에서 함. 행렬 코어가 만든 head별 점수를 메모리에 썼다가, 벡터 코어가 다시 읽어서 합치고 정렬함
- Trainium2는 GpSimd(코어 8개, 1.2 GHz)가 top-k 명령을 돌림. ④의 흩어 읽기 명령도 GpSimd가 만들기 때문에, 한쪽이 길어지면 다른 쪽이 기다림

### 3.4 C. 한 번에 다루는 후보가 적으면 나눠 고르고 한 번 더 고름

![③ C 한 번에 다루는 후보 수](figures-claude/x26-topk-c.png)

- GPU는 SM 1개가 후보 131,072개를 한 번에 셈. 칸별 개수만 SM 버퍼에 두면 돼서 합칠 일이 없음
- Ascend는 구간을 나눠 정렬한 뒤 합침. 910C는 k가 2,048까지이고, 입력은 INT8, 색인 head는 64개만 지원함 (950은 k 8,192까지, FP8도 지원)
- Trainium2는 명령 1개에 6.5만 개 미만만 넣을 수 있음. 대신 16줄 묶음 8개를 GpSimd 코어 8개가 동시에 처리함. 그래서 131,072개를 8묶음으로 나눠 고르고(약 56 µs), 남은 16,384개에서 한 번 더 고름(약 56 µs). 합쳐 약 110 µs임 (AWS 문서의 식으로 계산)
- TPU용 sglang-jax는 토큰 대신 64토큰 페이지를 고름. 페이지마다 가장 큰 점수 1개만 쓰면 후보가 2,048개로(64분의 1) 줄고, ④도 페이지 32개만 읽으면 됨

### 3.5 정리 — GPU는 3가지를 다 채우고, 다른 디바이스는 1 ~ 2가지에서 막힘

| 디바이스 | A 고르는 방법 | B 맡는 유닛 | C 한 번에 다루는 후보 | 시간 · 제한 |
|---|---|---|---|---|
| GPU B200 | 세기 (많아야 4번) | SM 1개, 스레드 512개 | 131,072개를 한 번에 | 약 76 µs (색인 키 읽기의 30배) |
| TPU | 정렬 | 벡터 유닛 (SparseCore는 안 씀) | 실제 구현은 페이지 점수 2,048개 | 정렬은 점수 계산의 27배 (v5e) |
| Ascend 910C | 구간 정렬 후 합침 | 벡터 코어 (점수가 메모리를 거침) | k 2,048까지, INT8, 색인 head 64개 | 공개된 시간 없음 |
| Trainium2 | top-k 명령 (점수 1개에 4 cycle) | GpSimd (④와 나눠 씀) | 명령 1개에 6.5만 개 미만이라 두 번 고름 | 약 110 µs (계산값) |
| Groq LPU | 정렬 명령 없음 | — | — | 공개 자료 없음 |
| HBM 밖 메모리 | GPU와 같음 (점수는 HBM에 둠) | GPU와 같음 | GPU와 같음 | GPU와 같음 |

---

## 4. ④ 모아 오기 — 주소를 만들고 복사 명령을 내는 곳이 디바이스마다 다름

### 4.1 공통 흐름과 손해가 생기는 곳

![④ 모아 오기 — 공통 흐름과 손해가 생기는 곳](figures-claude/x06-gather-flow.png)

- **흐름:** 위치 → 행 번호(④-1) → 주소(④-2) → 주소마다 복사 명령(④-3) → 형식을 바꿔 ⑤에 넘김(④-4). ④-1 ~ ④-3은 스칼라 일, ④-4는 벡터 일임
- **sparse라서 생기는 일:** dense는 이어진 구간을 명령 몇 개로 읽음. sparse는 주소 2,048개를 만들고 명령도 그만큼 내야 함. 데이터는 1.34 MB로 작아서, 주소 · 명령 일이 시간을 정하기 쉬움

<details>
<summary>④-1 ~ ④-4에서 하는 계산 (예시)</summary>

| ④ 안의 일 | 하는 일 | 유닛 |
|---|---|---|
| ④-1 위치 → 행 번호 | 페이지 표를 찾음. 예 (64토큰 페이지): 위치 165 → 표[165 ÷ 64 = 2] = 페이지 907 → 907 × 64 + 나머지 37 = 행 58,085 | 스칼라 |
| ④-2 행 번호 → 주소 | KV cache 시작 + 페이지 번호 × 페이지 크기 + 페이지 안 순서 × 656 B | 스칼라 |
| ④-3 복사 명령 | 명령 수 = 2,048 ÷ 명령 1개가 옮기는 행 수 | 스칼라 → 복사 장치 |
| ④-4 형식 변환 | FP8 값 × scale → BF16. 타일을 채워 ⑤에 넘김 | 벡터 |

<sub>페이지 크기는 서빙 시스템마다 다름 (vLLM · FlashMLA는 64토큰)</sub>

</details>

**손해가 없으려면 4가지를 채워야 함 — GPU만 모두 채움**

| 요소 | 손해가 없는 경우 | 손해가 생기는 경우 |
|---|---|---|
| A 주소 · 명령을 내는 곳 | 여러 곳이 나눠 만들고 동시에 냄 | 코어마다 1곳이 행마다 차례로 냄 |
| B 명령 1개가 옮기는 행 수 | 여러 행을 모아 옴 · 데이터를 기다리지 않고 다음 명령을 냄 | 1행씩 옮김 · 명령마다 고정 시간이 큼 |
| C 최소 읽기 단위 | 행(656 B)보다 훨씬 작음 | 행만큼 크거나 더 큼 |
| D ⑤ 계산과 겹치기 | 다음 타일을 읽는 동안 지금 타일을 계산함 | ④가 ⑤보다 길면 그 차이가 드러남 |

<sub>명령 시간 = 명령 수 × 명령 1개 시간 ÷ 명령을 내는 곳의 수 (A · B) · 데이터 이동 시간 = 1.34 MB × 더 읽는 비율 ÷ 메모리 속도 (C) · 둘 중 긴 쪽이 ⑤ 계산보다 길면 그 차이가 드러남 (D)</sub>

### 4.2 A 주소 · 명령을 여러 곳에서 나눠 내면 금방 끝남

![④ A 명령을 내는 곳](figures-claude/x20-gather-a.png)

- **GPU B200:** 요청 1개면 SM 32개가 타일(64행)을 1개씩 맡음. SM마다 warp 1개(스레드 32개)가 1개당 2행씩 주소를 만들고, 명령도 SM마다 따로 냄
- **TPU Ironwood:** 스칼라 코어 1개가 행마다 명령을 차례로 냄. 명령 1개 약 50 ns × 2,048 = 약 100 µs로, 같은 양의 데이터 이동(약 0.4 µs)의 약 250배임 (추정)
- **Ascend 910C:** 코어마다 스칼라 유닛 1개가 행 번호를 1개씩 읽어 주소를 만들고 복사 명령을 냄. Huawei 커널 문서도 흩어 읽기로 이동 시간이 늘어난다고 적음
- **Trainium2:** 주소가 실행 중에 정해지는 복사는 GpSimd가 명령을 만듦. ③ top-k와 같은 코어라서, AWS 문서도 GpSimd가 바쁘면 병목이 될 수 있다고 적음

### 4.3 B 명령 1개가 여러 행을 옮기면 명령 수가 줄어듦

![④ B 명령 1개가 옮기는 행 수](figures-claude/x21-gather-b.png)

- **GPU B200:** "4행 모아 읽기" 명령 1개로 SM 안 복사 장치(TMA)가 주소가 다른 4행을 가져옴. 타일(64행)마다 명령 48개(값 16 + RoPE 32)이고, 명령을 낸 스레드는 데이터를 기다리지 않음
- **TPU · Ascend:** 명령 1개가 1행을 옮김. 2,048행이면 명령 2,048개임
- **Trainium2:** 전송 1번마다 준비 · 동기화에 약 1.3 µs가 들어서, 한 번에 많이 옮겨야 함 (4.4)
- **대응 — 페이지 단위로 고름:** TPU용 sglang-jax는 64토큰 페이지를 골라 명령 1개로 64행을 옮김. 같은 2,048토큰이면 명령 32개임

<details>
<summary>H800(Hopper)은 4행 모아 읽기 명령이 없음</summary>

- **스레드가 직접 16 B씩 읽음:** warp 1개가 명령 1번에 8행 × 64 B를 읽고, 행 1개에 명령 11번(값 8 + scale 1 + RoPE 2)이 듦
- **SM 2개가 64행을 32행씩 나눠 읽음:** 바꾼 값을 자기 버퍼와 짝 SM의 버퍼에 함께 씀
- **그래도 손해가 작음:** 명령을 내는 곳이 스레드라 많고(A), 최소 읽기 단위가 32 B임(C)

</details>

### 4.4 C 최소 읽기 단위가 행보다 작으면 필요한 만큼만 읽음

![④ C 최소 읽기 단위](figures-claude/x22-gather-c.png)

- **GPU B200:** 656 B 행이 32 B 21개(672 B)에 들어가서 2%만 더 읽음. 512 B씩 흩어 읽어도 효율이 연속 읽기보다 약 5%p 낮은 정도임
- **TPU · Ascend:** 512 B 단위라서 행 1개가 2 ~ 3단위에 걸침. Ascend 950은 단위를 128 B로 줄임
- **Trainium2:** 버퍼 줄마다 2 KiB 이상을 권장함 (4 KiB면 최대 속도, 256 B 미만이면 시간 대부분이 고정 비용). AWS DSA 커널은 고른 KV를 모아 행렬 배치를 바꾸는 단계에서 실제 양의 16배(8.4 MB → 약 134 MB)를 옮김. 배치를 바꾼 것이 가장 큰 개선이었음 (521 → 402 µs)
- **HBM 밖 메모리:** SSD는 4 KiB 페이지라서 행 1개에도 4 KiB를 읽음. CPU 메모리는 요청이 최대 128 B이고, 32 B 요청이면 36%가 헤더임
- **Groq LPU:** Gather 명령이 SRAM에서 320 B 단위로 읽음
- **대응 — 블록 단위로 고름:** MSA2는 16토큰 블록(4 KiB)을 SSD 페이지 1개에 맞춤

### 4.5 D ⑤ 계산과 겹치면 ④ 시간이 드러나지 않음

![④ D 계산과 겹치기](figures-claude/x23-gather-d.png)

- **GPU B200:** 원본 · 타일 버퍼가 2개씩 있어서, 다음 타일을 읽고 바꾸는 동안 지금 타일을 계산함
- **TPU:** 겹쳐도 ④ 명령 내기(약 100 µs)가 ⑤ 계산(요청 1개 약 0.25 µs, 최대 속도 기준)보다 훨씬 길어서 그 차이가 그대로 드러남
- **HBM 밖 메모리:** 읽기 1번 왕복이 PCIe 1 ~ 1.6 µs · SSD 약 32 µs임. MSA2는 2층 앞을 미리 읽고 HBM을 캐시로 써서(적중률 91.5%), 전부 HBM에 둔 경우의 99.3% 처리량을 냄. 토큰 단위로 CPU 메모리에서 읽는 기존 시스템은 실행 시간의 92 ~ 97%를 전송에 썼음
- **Groq LPU:** 언제 무엇을 읽고 계산할지 컴파일 때 정함. 고른 행 수(2,048)가 스텝마다 같고 주소만 바뀌어서, DSA도 이 방식으로 돌 수 있음

### 4.6 정리 — GPU는 4가지를 모두 채우고, 다른 디바이스는 A · B에서 먼저 막힘

| 디바이스 | A 명령을 내는 곳 | B 명령 1개 | C 최소 읽기 단위 | D 겹치기 | 결과 |
|---|---|---|---|---|---|
| GPU B200 | SM 32곳이 동시에 | 4행 · 기다리지 않음 | 32 B (2% 더) | 버퍼 2개로 겹침 | 손해 거의 없음 |
| TPU Ironwood | 스칼라 코어 1개 | 1행 · 약 50 ns | 512 B 타일 (1.6 ~ 2.3배) | ④가 ⑤보다 훨씬 김 | 명령 약 100 µs (추정) |
| Ascend 910C | 코어마다 스칼라 유닛 1개 | 1행 | 512 B (1.6 ~ 2.3배) | 공개 자료 없음 | 흩어 읽기로 이동 시간이 늘어남 |
| Trainium2 | GpSimd (③과 나눠 씀) | 전송마다 고정 약 1.3 µs | 2 KiB 이상 권장 | 공개 자료 없음 | 실제 양의 16배를 옮김 |
| Groq LPU | 컴파일러가 정한 Gather 명령 | 읽는 개수 고정 | 320 B | 일정을 컴파일 때 정함 | 용량이 먼저 문제 (6장) |
| HBM 밖 메모리 | GPU와 같음 | GPU와 같음 | SSD 4 KiB | 2층 앞을 미리 읽음 (MSA2) | 연결이 HBM의 1 ~ 6% |

- **다음 세대는 GPU 방식으로 감:** Ascend 950은 스레드가 주소를 만드는 방식(SIMT)과 128 B 단위를, Trainium3는 칩 안 버퍼에서 직접 골라 읽는 기능을 더함
- **구현은 한 번에 읽는 크기를 키워서 맞춤:** 페이지 단위로 고르면(TPU sglang-jax) 명령이 64분의 1로 줄고, 블록을 고르는 종류(MSA)도 같은 효과를 냄

---

## 5. ⑤ attention — 대부분 칩 안에서 끝나고, Ascend는 메모리를 거침

### 5.1 공통 흐름과 손해가 생기는 곳

![⑤ attention — 공통 흐름과 손해가 생기는 곳](figures-claude/x09-attn-flow.png)

- **흐름:** 타일마다 QKᵀ(행렬) → softmax(벡터) → PV(행렬)를 반복하고, 출력 128 KB를 1번 씀
- **계산이 시간을 정함:** KV 1 B마다 계산이 425번 필요한데, HBM 디바이스 4종은 1 B를 읽는 동안 230 ~ 313번 계산함. Groq LPU(1 B당 2.4번)도 계산이 정하고, HBM 밖은 읽기가 정함
- **16비트로 계산하는 구현이 많음:** FlashMLA는 KV를 BF16으로 바꿔 계산함. 그래서 FP8 행렬곱이 있는지는 ⑤보다 ① · ② · ⑥에서 차이를 냄

| 요소 | 손해가 없는 경우 | 손해가 생기는 경우 |
|---|---|---|
| A 행렬 ↔ 벡터 유닛의 위치 | 같은 코어 안에 있어서, 점수 · 확률을 칩 안에서 바로 넘김 | 다른 코어에 있어서, 점수 · 확률을 메모리에 썼다가 다시 읽음 |
| B 나눠 맡기 · 합치기 | 요청이 코어보다 많아서, 코어마다 요청 1개를 맡음 | 요청이 적어 여러 코어에 나누면, 합치는 단계가 더해짐 |

### 5.2 A 행렬 · 벡터 유닛이 같은 코어에 있으면 칩 안에서 바로 넘어감

![⑤ A 행렬 ↔ 벡터 유닛의 위치](figures-claude/x03-attn.png)

- **GPU · TPU · Trainium2:** 행렬 · 벡터 유닛이 같은 코어(SM · TensorCore · NeuronCore) 안에 있음
- **Ascend 910C:** 타일마다 점수와 확률이 메모리를 오감. 학습 프로파일에서 sparse attention 커널 시간 중 벡터 계산은 약 9.5%였고, 나머지는 데이터 이동 · 주소 계산이었음

### 5.3 B 요청이 적으면 여러 코어가 나눠 계산하고 합침

![⑤ B 나눠 맡기 · 합치기](figures-claude/x18-attn-gpu.png)

- **GPU B200 · 요청 1개:** SM 32개가 타일을 1개씩 맡아 부분 출력을 쓰고, 합치기 커널이 1개로 합침. 나머지 SM 116개는 쉼
- **요청이 SM 수보다 많으면 합칠 일이 없음:** SM 1개가 요청 1개의 타일 32개를 차례로 계산함
- **코어가 여러 개인 다른 디바이스도 같음:** 요청 1개를 여러 코어에 나누면 합치기가 붙음

<details>
<summary>FlashMLA가 ⑤를 나누는 방법</summary>

- **SM마다 같은 양을 줌:** 타일 수에 요청마다 드는 고정 일(타일 5개분)을 더해 나눔. 그래서 요청이 SM 수보다 적으면 요청 1개를 여러 SM이 나눠 맡음
- **head 128개를 64개씩 나눔:** 출력 누적값(FP32)이 head 128개면 256 KB라서, SM 1개 안의 가장 빠른 저장 공간(256 KB)을 다 씀. H800은 SM 2개가 64개씩 동시에 맡고, B200용 FlashMLA는 64개씩 커널을 2번 실행함

</details>

---

## 6. 저장 — sparse는 저장량을 줄이지 않음

- **읽는 양만 줄어듦:** 다음 스텝에 어느 행을 고를지 몰라서 KV 전체를 계속 둬야 함. DSA는 색인 키가 더해져 Full MLA의 1.2배임

| 요청 1개 · 문맥 128K | 저장량 (KV + 색인 키) | 칩 1개에 담는 요청 수 (B200 · TPU · Ascend · Trainium2) | Groq LPU |
|---|---|---|---|
| DSA · 61층 | 6.3 GB | 30 · 32 · 20 · 16개 | 요청 1개에 칩 약 27개 |
| CSA + HCA · 43층 | 0.51 GB (압축 전의 15%) | 378 · 406 · 252 · 203개 | 요청 1개에 칩 약 2.2개 |

<sub>칩 1개에 담는 요청 수 = 칩 메모리 ÷ 요청 1개의 저장량 (가중치 · 작업 공간 제외) · DSA 행 656 B + 색인 키 132 B · CSA · HCA 행 584 B + 색인 키 132 B (V4-Flash) · 다음 세대 LPU(500 MB)는 DSA 요청 1개에 칩 13개</sub>

- **HBM 디바이스는 담는 요청 수만 다름:** 메모리 크기에 비례함
- **Groq LPU는 용량이 먼저 병목이 됨:** 실제 배포에서는 요청의 92 ~ 97%가 8K 토큰 미만임. 다음 세대(NVIDIA Groq 3 LPX)는 attention과 KV를 GPU에 두고 FFN만 LPU가 맡음
- **HBM 밖 메모리는 용량 대신 전송이 문제임:** 용량은 크지만 읽기가 느림 (4.4 · 4.5)
- **저장할 때 압축하는 종류만 용량을 줄임:** CSA + HCA는 압축 전의 15%만 저장함

---

## 7. 정리 — 병목이 되는 단계가 디바이스마다 다름

![정리 — 디바이스 × 단계](figures-claude/x04-summary.png)

| **핵심 — 같은 일을 하지만, ④ 주소 계산 · 복사 명령을 누가 몇 곳에서 내는지가 디바이스 차이의 중심임.** GPU는 스레드 단위로 나눠 여러 곳에서 동시에 내서, 흩어 읽는 비용이 숨음. 코어마다 1곳이 행마다 명령을 내는 디바이스는 명령 시간이 데이터 이동보다 길어짐. 블록 단위로 고르는 종류(MSA)와 저장할 때 압축하는 종류(CSA · HCA)가 디바이스 영향을 덜 받음 |
|---|

---

## 8. 시뮬레이터 입력값 — 같은 식에 디바이스마다 값만 바꿈

- **식의 틀은 그대로임:** 단계 시간 = 읽기 시간과 계산 시간 중 긴 쪽 + 고정 시간
- **GPU에서 0이던 항 3개가 다른 디바이스에서 생김:** 행마다 드는 명령 시간(TPU · Ascend · Trainium), 행렬 ↔ 벡터 코어가 메모리로 주고받는 양(Ascend), 미리 읽기로 숨기지 못한 왕복 시간(HBM 밖)

| 입력값 | 뜻 | GPU (B200) | 다른 디바이스 |
|---|---|---|---|
| `issue_time` | 고른 행 1개의 주소 계산 · 복사 명령 시간 | 0 (읽기와 겹쳐 드러나지 않음) | TPU 약 50 ns · Trainium 전송마다 약 1.3 µs · Ascend 행마다 스칼라 복사 |
| `unit_move_bytes` | 행렬 ↔ 벡터 코어가 메모리로 주고받는 양 | 0 (같은 코어 안) | Ascend: 점수 · 확률 |
| `exposed_round_trip` | 미리 읽기로 숨기지 못한 왕복 시간 | 0 | PCIe 1 ~ 1.6 µs · SSD 약 32 µs (미리 읽는 층 수만큼 줄어듦) |
| `topk_latency(device)` | 쿼리마다 top-k 시간 | 14 µs + 0.47 ns × 후보 수 | Trainium: 단계마다 (4 × 묶음 후보 수 + k) cycle ÷ 1.2 GHz, 128K는 2단계 · TPU 정렬 기반 (공개 식 없음) |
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
| Trainium: [Trainium2 구조][trn2] · [NKI Trainium2 구조 가이드][trn-arch] · [DMA 대역폭 가이드][trn-dma] · [DMA 명령 생성][trn-dge] · [topk 명령][trn-topk] · [MLA decode 커널 문서][trn-mla] · [DSA decode 커널 코드][trn-dsa] · [tensor indirection][trn-ind] | 스펙 · 엔진 4개 · 행렬 128 × 128 · GpSimd 코어 8개 · 1.2 GHz · 전송마다 약 1.3 µs · 2 KiB 권장 · 흩어 읽기 명령은 GpSimd만 만듦 · 16배 · top-k cycle 식 · 묶음 8개 동시 실행 · 칩 안 직접 골라 읽기 |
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
