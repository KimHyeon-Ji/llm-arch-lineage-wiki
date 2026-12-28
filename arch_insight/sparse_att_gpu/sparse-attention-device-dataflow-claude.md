# Sparse attention 디바이스별 동작 입문 — 같은 일을 디바이스마다 다르게 처리함

<sub>앞 문서: [하드웨어 동작 입문](sparse-attention-tensor-dataflow-claude.md) (단계 ① ~ ⑥ · 메모리와 칩 · 유닛 3가지) · 기준: DSA decode 1스텝 · 층 1개 · 요청 1개 · 문맥 128K · 디바이스: GPU B200 (기준) · TPU Ironwood · Ascend 910C · Trainium2 · Groq LPU · HBM 밖 메모리 · 근거: 공개 스펙 · 구조 문서 · 공개 코드 · 공개 실측 (직접 실측 없음. GPU 밖 수치는 대부분 문서 값과 그로부터의 추정) · 2026-12-28</sub>

| **요약** |
|---|
| ① **해야 하는 일은 디바이스와 관계없이 같음.** ② 색인 점수 · ⑤ attention은 행렬곱이라 어느 디바이스든 비슷하게 처리함. 차이는 ③ top-k · ④ 모아 오기 · 저장 용량에서 남 |
| ② **차이는 그 일을 맡는 하드웨어에서 생김.** GPU는 SM 148개가 각자 주소를 만들고 모아 읽음. TPU · Ascend는 스칼라 코어가, Trainium은 범용 코어(GpSimd)가 행마다 복사 명령을 내서, 명령 시간이 데이터 이동보다 길어짐. top-k도 GPU는 개수 세기, TPU · Ascend는 정렬, Trainium은 전용 명령으로 함 |
| ③ **sparse는 읽는 양만 줄이고 저장량은 줄이지 않음.** 메모리가 작은 Groq LPU와, KV를 HBM 밖에 두는 경우는 저장 용량 · 전송이 먼저 병목이 됨 |

**읽는 순서:** 1 해야 하는 일 → 2 디바이스별 하드웨어 → 3 ③ top-k → 4 ④ 모아 오기 → 5 ⑤ attention → 6 저장 → 7 정리 → 8 시뮬레이터 입력값 · 2 ~ 4장은 큰 그림 1장 → 디바이스별 자세히 순서임

<details>
<summary>이 문서에서 쓰는 말</summary>

| 말 | 뜻 |
|---|---|
| 복사 장치 (DMA) · 복사 명령 | 메모리 사이 복사를 맡는 장치 · 그 장치에 주는 명령. 명령 1개가 "어디서 · 어디로 · 얼마나"를 담음 |
| 스칼라 코어 | 주소 계산 · 반복 제어처럼 숫자를 1개씩 처리하는 작은 코어. TPU · Ascend는 이 코어가 복사 명령을 냄 |
| GpSimd | Trainium 코어마다 있는 범용 코어 8개 묶음. 일반 C 코드를 돌리고, 흩어 읽기 복사 명령과 top-k를 맡음 |
| 스레드 · SM | GPU에서 같은 프로그램을 동시에 돌리는 실행 단위 · GPU 칩 안의 계산 묶음 (B200에 148개) |
| 행렬 코어 · 벡터 코어 | Ascend는 행렬 유닛(Cube)과 벡터 유닛(Vector)이 서로 다른 코어에 있음 |
| SRAM · 칩 안 버퍼 | 칩 안 메모리. HBM보다 훨씬 빠르지만 작음. 이름은 GPU shared memory · TPU VMEM · Trainium SBUF · Ascend UB |
| 정렬 · 병합 | 값을 크기 순서로 줄 세우기 · 줄 세운 묶음 여러 개를 하나로 합치기 |
| graph | 여러 연산을 미리 묶어 한 번에 실행하는 단위 |
| cycle | 칩 클럭 1번. 명령 시간을 cycle 수로 적은 문서가 많음 |
| 최소 읽기 단위 | 메모리가 한 번에 내주는 가장 작은 크기 (GPU 32 B · TPU 512 B · SSD 4 KiB) |

</details>

---

## 1. 해야 하는 일은 디바이스와 관계없이 같음

![디바이스가 바뀌어도 해야 하는 일은 같음](figures-claude/x01-need.png)

- **② · ⑤는 행렬곱이 중심임:** 행렬 유닛이 있는 디바이스면 비슷하게 처리함. ②는 색인 키를 이어서 읽고, ⑤는 칩 안에서 계산함
- **③ · ④는 행렬곱이 아님:** ③은 비교 · 세기, ④는 주소 계산 + 흩어 읽기임. 이 일을 맡는 하드웨어가 디바이스마다 달라서 차이가 큼
- **저장량은 sparse여도 그대로임:** 요청 1개(61층 · 128K)마다 KV + 색인 키 6.3 GB를 메모리에 둬야 함

---

## 2. 디바이스별 하드웨어 — 칩 안 구성과 복사 명령을 내는 곳이 다름

![디바이스 6가지의 하드웨어](figures-claude/x05-hw.png)

- **기본 구조는 모두 같음:** 메모리에서 데이터를 칩으로 가져와, 행렬 · 벡터 · 스칼라 유닛으로 계산함. 다른 점은 아래 3가지임
- **① 복사 명령을 내는 곳:** GPU는 SM마다 스레드가 주소를 만들고, 같은 SM의 복사 장치가 가져옴. TPU · Ascend는 스칼라 코어가, Trainium은 GpSimd가 명령을 냄
- **② 행렬 유닛과 벡터 유닛의 위치:** Ascend만 두 유닛이 서로 다른 코어에 있어서, 중간 결과가 메모리를 거쳐 감
- **③ 메모리 크기와 속도:** HBM 디바이스 4종은 칩마다 96 ~ 192 GB임. Groq LPU는 HBM 없이 칩 안 SRAM 230 MB만 쓰고, HBM 밖 메모리는 용량은 크지만 연결이 느림

| 디바이스 | 칩 안 구성 (칩 1개) | 계산 (TFLOPS) | 메모리 |
|---|---|---|---|
| **GPU B200** (기준) | SM 148개 | BF16 2,250 · FP8 4,500 | HBM 192 GB · 8 TB/s |
| **TPU Ironwood** | TensorCore 2개 · SparseCore 4개 | BF16 2,307 · FP8 4,614 | HBM 192 GiB · 7.37 TB/s |
| **Ascend 910C** | 다이 2개 · 행렬 코어와 벡터 코어가 따로 있음 | BF16 약 780 (2차 자료) · FP8 없음 | HBM 128 GB · 약 3.2 TB/s (추정) |
| **Trainium2** | NeuronCore 8개 | BF16 667 · FP8 1,299 | HBM 96 GiB · 2.9 TB/s |
| **Groq LPU** (1세대) | SRAM + 행렬 · 벡터 · Gather 유닛 | FP16 188 · FP8 없음 | SRAM 230 MB · 80 TB/s |
| **HBM 밖 메모리** | GPU는 B200과 같음 | B200과 같음 | PCIe 5 64 GB/s · NVLink-C2C 450 GB/s |

<sub>고른 기준: GPU와 구조가 다른 디바이스를 유형마다 1개씩 고름. AMD GPU는 B200과 구조가 같아서 뺌 · Ascend 수치는 덜 확실함 (계산은 2차 자료, 대역폭은 910B(1.6 TB/s) 다이 2개로 추정)</sub>

### GPU B200 — SM 148개가 각자 주소를 만들고 읽음 (기준)

- **SM 1개 = 작은 계산 묶음:** 행렬 유닛(Tensor Core) · CUDA core(벡터 · 스칼라 일) · 버퍼 · 복사 장치(TMA)를 SM마다 가짐
- **주소를 만드는 곳이 SM마다 있음:** 스레드가 주소를 계산하면 같은 SM의 복사 장치가 바로 가져옴. 148곳이 동시에 흩어 읽음
- **최소 읽기 단위가 32 B로 작음:** 656 B 행을 흩어 읽어도 버리는 양이 약 2%임

### TPU Ironwood — TensorCore마다 스칼라 코어가 반복과 복사 명령을 맡음

- **TensorCore 1개 = 행렬 유닛(MXU) + 벡터 유닛 + 스칼라 코어:** 칩에 TensorCore 2개가 있음. 큰 행렬을 이어서 처리하는 데 맞춘 구조임
- **복사 명령은 스칼라 코어가 냄:** 명령 1개가 행 1개를 옮겨서, 흩어진 행이 많으면 명령 수가 그대로 시간이 됨
- **HBM에 512 B 타일 단위로 저장함:** 656 B 행 1개만 골라 읽기도 어려움
- **SparseCore 4개가 따로 있음:** 모아 읽기 · 정렬 전용 유닛임 (원래 큰 embedding 표 조회용). DSA에 쓴 공개 구현은 없음

### Ascend 910C — 행렬 코어와 벡터 코어가 서로 다른 코어임

- **두 코어가 메모리로 주고받음:** 행렬 코어(Cube)가 만든 점수를 벡터 코어(Vector)가 쓰려면, 점수를 메모리에 썼다가 다시 읽어야 함
- **코어마다 스칼라 유닛이 복사를 맡음:** 고른 행마다 복사 명령을 1번씩 냄. 메모리 접근 단위는 512 B임
- **FP8이 없음:** KV · 색인 키를 INT8 + scale로 저장함 (행 크기 656 B는 같음)
- **실행 단위(graph)마다 시작 시간이 큼:** graph 실행마다 0.6 ~ 0.8 ms가 듦
- **다음 세대 950은 구조를 바꿈:** FP8 · 128 B 접근 단위 · GPU처럼 스레드가 주소를 만드는 방식(SIMT)을 더함

### Trainium2 — 흩어 읽기 명령은 범용 코어(GpSimd)가 만듦

- **NeuronCore 1개 = 엔진 4개:** 행렬(Tensor, 128 × 128) · 벡터(Vector) · 스칼라(Scalar) · 범용(GpSimd)으로 이뤄짐. 칩에 NeuronCore 8개가 있음
- **GpSimd = 일반 C 코드를 돌리는 코어 8개 (1.2 GHz):** 주소가 실행 중에 정해지는 복사(흩어 읽기)는 GpSimd만 명령을 만들 수 있음
- **복사 1번마다 고정 비용이 큼:** 전송 1번마다 준비 · 동기화에 약 1.3 µs가 듦. 그래서 버퍼 줄마다 2 KiB 이상을 한 번에 옮기길 권장함
- **GpSimd가 top-k도 맡음:** ③ top-k 명령도 GpSimd에서 돌아서, ④ 명령 만들기와 같은 코어를 나눠 씀

### Groq LPU — HBM 없이 칩 안 SRAM만 씀

- **SRAM 230 MB · 80 TB/s:** B200 HBM보다 10배 빠르지만, 용량은 약 800분의 1임
- **일정을 컴파일 때 모두 정함:** 언제 무엇을 읽고 계산할지 미리 정해 둠. 고른 행 수(2,048)가 스텝마다 같아서 DSA도 이 방식으로 돌 수 있음. 바뀌는 것은 주소뿐임
- **Gather 명령은 있고, 정렬 명령은 없음 (공개 자료 기준):** Gather는 320 B 단위로 골라 읽음
- **FP8이 없음 (1세대):** FP16 188 TFLOPS로 계산함

### HBM 밖 메모리 — GPU는 그대로 두고, KV만 CPU 메모리 · SSD에 둠

- **용량은 크지만 연결이 느림:** PCIe 5 64 GB/s · NVLink-C2C 450 GB/s로 HBM(8 TB/s)의 0.8% · 5.6%임
- **최소 읽기 단위가 큼:** GPU가 CPU 메모리를 읽는 요청은 최대 128 B이고, SSD는 4 KiB 페이지 단위임
- **왕복 시간이 김:** 읽기 1번에 PCIe 1 ~ 1.6 µs, SSD 약 32 µs가 걸림

---

## 3. ③ top-k — 고르는 방법과 그 일을 맡는 유닛이 디바이스마다 다름

![③ top-k — 디바이스별](figures-claude/x07-topk.png)

- **방법은 3가지임:** 개수 세기(GPU) · 정렬(TPU · Ascend) · 전용 명령(Trainium). 개수 세기는 점수마다 칸 번호를 구해 개수에 1만 더해서, 점수끼리 줄을 세우는 정렬보다 일이 적음
- **행렬 유닛을 쓰지 않음:** 비교 · 세기는 벡터 · 스칼라 일이라, ② 색인 점수(행렬곱)보다 훨씬 오래 걸리기 쉬움. GPU는 색인 키 읽기의 30배, TPU는 점수 행렬곱의 27배였음
- **top-k가 끝나야 ④가 시작함:** ④의 주소가 top-k 결과라서, top-k가 느린 만큼 attention이 늦게 시작함
- **문맥이 길수록 오래 걸림:** 후보 수(= 문맥 길이)에 비례해 늘어남. 요청이 적으면 이 시간이 그대로 드러남

| 디바이스 | 고르는 방법 | 맡는 곳 | 걸리는 시간 · 제한 |
|---|---|---|---|
| GPU B200 | 개수 세기 (칸 2,048개 · 최대 4번 반복) | SM 1개 (쿼리마다) | 쿼리 1개 · 후보 128K에 약 76 µs |
| TPU | 정렬 → 실제 구현은 페이지 단위로 고름 | TensorCore | 상위 2%를 고르는 데 점수 행렬곱의 27배 (TPU v5e) |
| Ascend 910C | 나눠 정렬 → 병합 (색인 점수 커널 안에서) | 벡터 코어 | k ≤ 2,048 · INT8 · 색인 head 64개만 |
| Trainium2 | top-k 명령 | GpSimd | 후보 65,536개 미만 · 6.5만 개에 약 220 µs (문서 식으로 계산) |
| Groq LPU | 정렬 명령 없음 (공개 자료 기준) | — | — |
| HBM 밖 메모리 | GPU와 같음 (점수는 HBM에 둠) | — | — |

### GPU B200 — SM 1개가 칸 세기를 최대 4번 반복함

- **방법:** 점수를 앞자리로 칸 2,048개에 나눠 개수를 세고, 경계 칸만 다음 자리로 다시 셈 (자세한 예시: [하드웨어 동작 입문](sparse-attention-tensor-dataflow-claude.md) 2.3)
- **맡는 곳:** 쿼리 1개를 SM 1개가 스레드 512개로 맡음. 칸별 개수는 SM 버퍼에 둠
- **시간:** 쿼리마다 약 14 µs + 0.47 ns × 후보 수임. 후보 128K면 약 76 µs로, 같은 문맥의 색인 키 읽기(약 2.5 µs)의 30배임
- **쿼리가 SM 수보다 적으면 쿼리가 늘어도 시간이 거의 같음:** 쿼리마다 다른 SM이 동시에 돌기 때문임

### TPU — 정확한 top-k는 정렬로 해서 느리고, 실제 구현은 페이지 단위로 고름

- **정렬로 고름:** 점수 전체를 크기 순서로 줄 세운 뒤 앞의 k개를 가져감. TPU v5e에서 상위 2%를 고르는 데 점수를 만드는 행렬곱의 27배 시간이 들었음
- **대응 — 고르는 단위를 페이지로 바꿈:** TPU용 DSA 구현(sglang-jax)은 64토큰 페이지마다 최댓값 1개를 페이지 점수로 씀. 후보가 64분의 1(128K → 2,048개)로 줄고, ④도 페이지 단위로 읽게 됨. 여러 페이지 크기 중 64토큰이 가장 빨랐음
- **SparseCore는 쓰지 않음:** 정렬 · 모아 읽기 전용 유닛이지만, DSA top-k에 쓴 공개 구현은 없음

### Ascend 910C — 색인 점수 커널 안에서 정렬 · 병합으로 고름

- **한 커널에서 점수부터 top-k까지 함:** 행렬 코어가 INT8 색인 q × 색인 키를 곱하고(결과 INT32), 벡터 코어가 ReLU · 가중치 · head 합을 한 뒤, 정렬(Sort)과 병합(MrgSort)으로 큰 k개를 고름
- **여러 코어가 나눠 고른 뒤 합침:** 후보가 많으면 코어마다 구간을 나눠 정렬하고, 결과를 병합함
- **제한 (910C = Atlas A3):** k ≤ 2,048 · 입력은 INT8만 · 색인 head는 64개만 지원함. 다음 세대 950은 k ≤ 8,192와 FP8을 지원함

### Trainium2 — top-k 명령이 GpSimd에서 돌고, 한 번에 후보 6.5만 개 미만까지 처리함

- **명령 1개로 고름:** 비용은 (4 × 후보 수 + k) cycle임. 후보 65,536개 · k 2,048이면 약 26만 cycle로, GpSimd 1.2 GHz에서 약 220 µs임
- **한 번에 후보 65,536개 미만:** 128K는 여러 번 나눠 고른 뒤 합쳐야 함
- **16줄 묶음마다 GpSimd 코어 1개가 따로 돎:** 묶음 8개가 코어 8개에서 동시에 돌아서, 묶음을 더 써도 시간이 늘지 않음 (문서 설명). 입력은 칩 안 버퍼의 BF16이어야 함
- **④와 같은 코어를 씀:** GpSimd가 ④의 복사 명령도 만들어서, top-k와 모아 읽기가 같은 코어를 나눠 씀

### Groq LPU — 정렬 명령이 없음

- **공개 자료에 정렬 명령이 없음:** 비교 · 선택을 다른 명령으로 풀어 써야 함 (추정)
- **다음 세대(NVIDIA Groq 3 LPX)는 attention을 GPU에 둠:** Vera Rubin GPU와 묶을 때 attention과 KV cache는 GPU가, FFN은 LPU가 맡음

---

## 4. ④ 모아 오기 — 주소를 만들고 복사 명령을 내는 곳이 디바이스마다 다름

![④ 모아 오기 — 디바이스별](figures-claude/x02-gather.png)

- **GPU — SM마다 주소를 만들고 4행씩 모아 읽음:** SM 148개가 동시에 읽고, 다음 타일을 읽는 동안 지금 타일을 계산해서 비용이 거의 드러나지 않음
- **TPU · Ascend · Trainium — 행마다 복사 명령을 냄:** 고른 행이 2,048개면 명령도 2,048개임. TPU는 명령 1개에 약 50 ns라 명령 내기에만 약 100 µs가 듦. 같은 양의 데이터 이동은 약 0.4 µs임 (추정)
- **HBM 밖 메모리 — 연결이 느리고 최소 읽기 단위가 큼:** PCIe · NVLink-C2C 대역폭은 HBM의 1 ~ 6%임. SSD는 4 KiB 단위로 읽어서 656 B 행 1개에도 4 KiB를 읽음
- **대응 — 한 번에 읽는 크기를 키우고 미리 읽음:** 페이지 · 블록 단위로 고르면 명령 수와 왕복 수가 함께 줄어듦

| ④ 안의 일 | GPU B200 | TPU | Ascend 910C | Trainium2 |
|---|---|---|---|---|
| 행 번호 → 주소 (④-1 · ④-2) | 스레드 (SM마다 warp 1개) | 스칼라 코어 | 스칼라 유닛 | GpSimd |
| 복사 명령 (④-3) | 스레드 1개 · 명령 1개 = 4행 | 스칼라 코어 · 명령 1개 = 1행 | 스칼라 유닛 · 명령 1개 = 1행 | GpSimd가 명령을 만들고 복사 장치가 옮김 |
| 명령을 내는 곳의 수 | SM 148개 | TensorCore마다 1개 | 코어마다 1개 | NeuronCore마다 GpSimd 1개 |
| 최소 읽기 단위 | 32 B | 512 B | 512 B | 2 KiB 이상 권장 |
| 시간 | ⑤와 겹쳐 거의 안 드러남 | 명령 약 100 µs (추정) | 흩어 읽기로 이동 시간이 늘어남 | 전송마다 약 1.3 µs · 실제의 16배를 옮김 |

<sub>④-1 ~ ④-3 = [하드웨어 동작 입문](sparse-attention-tensor-dataflow-claude.md) 2.4 "④ 자세히"의 순서와 같음</sub>

### GPU B200 — 148곳에서 동시에 모아 읽어서, 흩어 읽는 비용이 계산 뒤에 숨음

- **SM마다 주소를 만들고, 복사 장치가 4행씩 가져옴:** warp 1개(스레드 32개)가 타일 64행의 주소를 만들고, 스레드 1개가 "4행 모아 읽기" 명령을 냄 (자세한 순서: [하드웨어 동작 입문](sparse-attention-tensor-dataflow-claude.md) 2.4)
- **명령을 기다리지 않고 연달아 냄:** 여러 행을 동시에 요청해서, 메모리가 쉬지 않고 데이터를 내줌
- **버리는 양이 작음:** 최소 읽기 단위 32 B라 656 B 행에서 약 2%만 버림. 512 B씩 흩어 읽을 때 효율도 연속 읽기보다 약 5%p 낮은 정도임
- **⑤와 겹침:** 다음 타일을 읽고 바꾸는 동안 지금 타일을 계산함

### TPU — 스칼라 코어가 행마다 복사 명령을 내서, 명령 시간이 데이터 이동 시간보다 김

- **행마다 명령 1개:** 스칼라 코어가 행 번호를 미리 읽어 두고, 고른 행마다 복사 명령을 1개씩 냄
- **명령 시간이 이동 시간의 약 250배임:** 명령 1개에 약 50 ns라 2,048행이면 약 100 µs임. 같은 양(1.34 MB)의 데이터 이동은 약 0.4 µs임 (쿼리 1개 · 층 1개 · 행 단위로 잰 값을 빌린 추정)
- **512 B 타일:** HBM에 512 B 타일로 저장해서, 656 B 행 1개만 골라 읽기도 어려움
- **대응 — 페이지 단위로 고름:** sglang-jax는 64토큰 페이지를 골라, 명령 1개로 페이지 1개(64행)를 가져옴. 같은 2,048토큰이면 명령이 2,048개에서 32개로 줄어듦

### Ascend 910C — 스칼라 유닛이 행마다 복사해서, 흩어 읽기로 이동 시간이 늘어남

- **행마다 복사 1번:** 스칼라 유닛이 행 번호를 1개씩 읽어 주소를 계산하고, 고른 행마다 복사 명령을 냄. 토큰 단위면 쿼리 1개 · 층 1개에 2,048번임
- **접근 단위가 512 B임:** 656 B 행 1개를 읽어도 512 B 단위로 옮김
- **Huawei 커널 문서도 같은 문제를 적음:** 흩어 읽기로 데이터 이동 시간이 늘어난다고 적고, 명령 수를 줄이고 이동을 합쳐 최적화함
- **950에서 구조로 고침:** 128 B 접근 단위와 스레드 방식 주소 계산(SIMT)을 더함

### Trainium2 — GpSimd가 명령을 만들고, 작은 전송마다 고정 비용이 큼

- **GpSimd가 복사 명령을 만듦:** 주소가 실행 중에 정해지는 복사는 GpSimd가 명령을 만들고, 복사 장치(DMA)가 옮김. AWS 문서도 GpSimd가 바쁜 커널에서는 이것이 병목이 될 수 있다고 적음
- **전송마다 고정 비용:** 전송 1번마다 준비 · 동기화에 약 1.3 µs가 듦 (엔진 사이 전송 기준). 버퍼 줄마다 2 KiB 이상을 권장하고(4 KiB면 최대 속도), 256 B 미만이면 시간 대부분이 이 고정 비용임
- **AWS DSA 커널은 실제 바이트의 16배를 옮김:** 고른 KV를 모아 읽으며 행렬 배치를 바꾸는 단계에서 8.4 MB 대신 약 134 MB를 옮김. 버퍼 줄마다 쓰는 단위가 정해져 있기 때문임. 행렬 배치를 바꾼 것이 가장 큰 개선이었음 (521 → 402 µs)
- **Trainium3에서 고침:** 계산 명령이 칩 안 버퍼에서 직접 골라 읽는 기능(tensor indirection)을 더함

### Groq LPU — Gather 명령으로 골라 읽고, 읽는 개수는 컴파일 때 고정됨

- **SRAM에서 바로 골라 읽음:** Gather 명령이 320 B 단위로 읽음. 칩 안 메모리라 왕복 시간이 짧음
- **읽는 개수가 고정이어도 DSA는 돌 수 있음:** 고른 행 수(2,048)가 스텝마다 같고, 바뀌는 것은 주소뿐임
- **더 큰 문제는 용량임:** KV가 SRAM에 다 들어가지 않음 (6장)

### HBM 밖 메모리 — 연결이 느리고 최소 단위가 커서, 블록 단위 선택과 미리 읽기가 필요함

- **대역폭이 HBM의 1 ~ 6%임:** PCIe 5 64 GB/s · NVLink-C2C 450 GB/s는 HBM(8 TB/s)의 0.8% · 5.6%임. KV를 모두 여기서 읽으면 모든 종류에서 읽기가 시간을 정함
- **최소 단위가 큼:** GPU가 CPU 메모리를 읽는 요청은 최대 128 B임 (32 B 요청이면 36%가 헤더, PCIe 3 측정). SSD는 4 KiB 페이지라 656 B 행 1개에도 4 KiB를 읽음
- **왕복이 김:** 행 번호를 알고 KV를 받기까지 PCIe 1 ~ 1.6 µs, SSD 약 32 µs를 기다림
- **대응 (MSA2):** 16토큰 블록(4 KiB)을 SSD 페이지 1개에 맞추고, 2층 앞을 미리 읽고, HBM을 캐시로 씀(적중률 91.5%). 그래서 전부 HBM에 둔 경우의 99.3% 처리량을 냄. 토큰 단위로 CPU 메모리에서 읽는 기존 시스템은 실행 시간의 92 ~ 97%를 전송에 썼음

---

## 5. ⑤ attention — 대부분 칩 안에서 끝나고, Ascend는 메모리를 거침

![⑤ attention — 디바이스별](figures-claude/x03-attn.png)

- **GPU · TPU · Trainium — 한 코어 안에서 이어짐:** 행렬 유닛과 벡터 유닛이 같은 코어에 있어서, 점수 → softmax → PV가 칩 안에서 바로 넘어감
- **Ascend 910C — 행렬 코어와 벡터 코어가 다름:** 점수와 확률을 메모리에 썼다가 다른 코어가 다시 읽음
- **FP8 행렬곱이 없는 디바이스는 16비트 속도로 계산함:** Ascend 910C · Groq 1세대가 해당함
- **계산과 읽기 중 시간을 정하는 쪽은 HBM 디바이스끼리 같음:** 4종 모두 계산 스펙 ÷ 대역폭이 비슷해서(1 B당 230 ~ 313번), DSA · CSA는 계산이, MSA · QSA는 읽기가 시간을 정함. SRAM만 쓰는 Groq는 모든 종류에서 계산이, HBM 밖은 모든 종류에서 읽기가 정함

| 디바이스 | ⑤에서 다른 점 |
|---|---|
| GPU B200 | 기준. 요청 1개면 타일 32개를 SM 32개가 나눠 계산한 뒤 합침 ([하드웨어 동작 입문](sparse-attention-tensor-dataflow-claude.md) 2.5) |
| TPU | GPU와 같은 흐름. TensorCore 안에서 행렬 유닛 → 벡터 유닛 → 행렬 유닛으로 이어짐 |
| Ascend 910C | 점수 · 확률이 메모리를 거침. 학습 프로파일에서 sparse attention 커널 시간 중 벡터 계산은 약 9.5%였고, 나머지는 데이터 이동 · 주소 계산이었음. 950은 FP8 · 128 B 접근 단위 · 스레드 방식 주소 계산을 더해 이 문제를 고침 |
| Trainium2 | NeuronCore 안에서 이어짐. AWS DSA 커널은 행렬 배치를 바꿔 521 → 402 µs로 줄였음 (1.3배) |
| Groq LPU | SRAM이 빨라서 1 B 읽는 동안 계산을 2.4번만 할 수 있음. 그래서 모든 종류에서 계산이 시간을 정함 |
| HBM 밖 메모리 | 계산은 GPU와 같고, 읽기가 시간을 정함 |

---

## 6. 저장 — sparse는 저장량을 줄이지 않음

| 요청 1개 · 문맥 128K | 저장량 (KV + 색인 키) | 칩 1개에 담는 요청 수 (B200 · TPU · Ascend · Trainium2) | Groq LPU |
|---|---|---|---|
| DSA · 61층 | 6.3 GB (Full MLA의 1.2배) | 30 · 32 · 20 · 16개 | 요청 1개에 칩 27개 |
| CSA + HCA · 43층 | 0.51 GB (압축 전의 15%) | 378 · 406 · 252 · 203개 | 요청 1개에 칩 2.2개 |

<sub>칩 1개에 담는 요청 수 = 칩 메모리 ÷ 요청 1개의 저장량 (가중치 · 작업 공간 제외) · DSA 행 656 B + 색인 키 132 B · CSA · HCA 행 584 B + 색인 키 132 B (V4-Flash) · 다음 세대 LPU(500 MB)는 DSA 요청 1개에 칩 13개</sub>

- **DSA는 저장량이 오히려 늘어남:** 색인 키 때문에 Full MLA의 1.2배임. 읽는 양을 줄이는 방식이라 HBM 디바이스에서는 이득이 크지만, 용량이 작은 디바이스에는 도움이 안 됨
- **Groq LPU는 용량이 먼저 병목이 됨:** 칩마다 SRAM 230 MB라 128K 요청 1개에 칩 27개가 필요함. 실제 배포에서는 요청의 92 ~ 97%가 8K 토큰 미만이고, 다음 세대(NVIDIA Groq 3 LPX)는 attention과 KV를 GPU에 두고 FFN만 LPU가 맡음
- **HBM 밖 메모리는 용량 대신 전송이 문제임:** CPU 메모리 · SSD는 용량이 커서 요청을 많이 담지만, 4장처럼 읽는 속도가 느림
- **저장할 때 압축하는 종류만 용량 문제를 줄임:** CSA + HCA는 압축 전의 15%만 저장함

---

## 7. 정리 — 병목이 되는 단계가 디바이스마다 다름

![정리 — 디바이스 × 단계](figures-claude/x04-summary.png)

| **핵심 — GPU는 ③ · ④ · ⑤를 맡는 하드웨어가 모두 sparse에 유리해서, 흩어 읽는 비용이 거의 드러나지 않음.** 다른 디바이스는 ④ 행마다 내는 복사 명령 · ③ top-k · 저장 용량 중 하나가 먼저 병목이 됨. 블록 단위로 고르는 종류(MSA)와 저장할 때 압축하는 종류(CSA · HCA)가 디바이스 영향을 덜 받음 |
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
| `topk_latency(device)` | 쿼리마다 top-k 시간 | 14 µs + 0.47 ns × 후보 수 | Trainium (4 × 후보 수 + k) cycle ÷ 1.2 GHz · TPU 정렬 기반 (공개 식 없음) |
| `read_efficiency(read_unit)` | 한 번에 읽는 크기별 실제 읽기 속도 비율 | 512 B에서 연속 읽기보다 약 5%p 낮음 | TPU 512 B 단위로 올림 · Trainium 2 KiB 미만에서 급감 · SSD 4 KiB 단위로 올림 |
| `effective_peak` | 실제로 쓰는 행렬곱 속도 | BF16 · FP8 스펙 | FP8이 없으면 16비트 스펙 (Ascend 910C · Groq 1세대) |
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
| GPU: [FlashMLA sparse 설계 문서][fm-sparse] · [GVR 논문][gvr] · [AMD aiter PR #6670][aiter] · [Walker 2024][walker] | 기준값: 변환 · top-k 식 · 고정 시간 · 흩어 읽기 효율 |
| TPU: [Ironwood 문서][tpu7x] · [Pallas TPU 하드웨어][pallas-hw] · [TPU 시스템 구조][tpu-arch] · [SparseCore][sc] · [Ragged Paged Attention 논문][rpa] · [Muse Spark on TPU v7][muse] · [근사 top-k 논문][atopk] · [sglang-jax attention backend][sgjax] | 스펙 · TensorCore 2개 · SparseCore 4개 · 512 B 타일 · 복사 명령 약 50 ns · 복사 대역폭 · top-k 27배 · 페이지 단위 DSA |
| Ascend: [CANN 분리 구조][cann-arch] · [CANN 데이터 이동][cann-move] · [CloudMatrix384 논문][cm384] · [vllm-ascend SFA 커널][sfa] · [SFA cube 커널 코드][sfa-cube] · [Quant Lightning Indexer][qli] · [SLAI T-Rex 논문][trex] · [Huawei 950 발표][a950] | 행렬 · 벡터 코어 분리 · 512 B 접근 단위 · 행마다 복사 · INT8 KV · indexer 계산 순서 · 정렬 · 병합 · k 제한 · graph 0.6 ~ 0.8 ms · 학습 프로파일 · 950 개선점 |
| Trainium: [Trainium2 구조][trn2] · [NKI Trainium2 구조 가이드][trn-arch] · [DMA 대역폭 가이드][trn-dma] · [DMA 명령 생성][trn-dge] · [topk 명령][trn-topk] · [MLA decode 커널 문서][trn-mla] · [DSA decode 커널 코드][trn-dsa] · [tensor indirection][trn-ind] | 스펙 · 엔진 4개 · 행렬 128 × 128 · GpSimd 코어 8개 · 1.2 GHz · 전송마다 약 1.3 µs · 2 KiB 권장 · 흩어 읽기 명령은 GpSimd만 만듦 · 16배 · top-k cycle 식 · 칩 안 직접 골라 읽기 |
| Groq: [Hot Chips 34 발표][hc34] · [ISC 2020 발표][groq20] · [SHIP (MLSys 2026)][ship] · [NVIDIA Groq 3 LPX][lpx] · [LPX 블로그][lpx-blog] | SRAM 용량 · 대역폭 · Gather 명령 · 320 B 단위 · 요청 길이 · attention은 GPU |
| HBM 밖: [EMOGI][emogi] · [Grace Hopper 측정][gh] · [MFlashKV][mfkv] · [MSA2][msa2] · [InfiniGen][infinigen] | 128 B 요청 · 왕복 시간 · SSD 32 µs · 4 KiB 블록 · 99.3% · 전송 비중 |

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
