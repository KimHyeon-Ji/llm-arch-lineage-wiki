# Sparse attention 연산별 정리 — 하는 일 · 시간을 정하는 요소 · 디바이스별 차이

<sub>기준: DSA (DeepSeek-V3.2) · decode 1스텝 · 층 1개 · 쿼리 1개 · 문맥 128K · 디바이스: GPU B200 (기준) · TPU Ironwood · Ascend 910C · Trainium2 · Groq LPU · HBM 밖 메모리 · 근거: 공개 스펙 · 공개 코드 · 공개 실측 (직접 실측 없음) · 바탕 문서: [하드웨어 동작 입문](../sparse-attention-tensor-dataflow-claude.md) · [디바이스별 동작 입문](../sparse-attention-device-dataflow-claude.md) · 2026-12-29</sub>

> **요약**
>
> - **decode 1스텝은 연산 6개를 차례로 거치고, sparse는 색인 점수와 top-k 선택을 더함**
>   - KV는 고른 행만 흩어 읽음
> - **행렬곱 연산(투영 · 색인 점수 · attention 계산)은 어느 디바이스에서나 비슷하게 돎**
>   - 메모리 속도와 계산 속도만큼만 시간이 다름
> - **디바이스 차이는 행렬곱이 아닌 top-k 선택과 고른 KV 읽기에서 큼**
>   - 맡는 유닛이 디바이스마다 달라서, 기본 동작에서는 GPU만 효율적임
>   - TPU · Ascend · Trainium2의 공개 구현은 근사 선택 · 페이지째 읽기 · 전용 유닛으로 차이를 줄임

## 문서 목록 — 연산 1개에 문서 1개

| 문서 | 하는 일 | 시간을 정하는 것 | 디바이스 차이 |
|---|---|---|---|
| [1. 투영 · 출력 투영](01-projection.md) | 가중치를 읽어 쿼리와 새 KV 행을 만들고, 출력을 모델 차원으로 바꿈 | 가중치 읽기 | 작음 |
| [2. 색인 점수](02-index-score.md) | 색인 키 전체를 읽어 토큰마다 점수 1개를 만듦 | 색인 키 읽기 | 작음 |
| [3. top-k 선택](03-topk.md) | 점수에서 큰 2,048개의 위치를 고름 | 비교 반복 · 기다림 | 큼 |
| [4. 고른 KV 읽기](04-kv-gather.md) | 고른 KV 행만 흩어 읽어 칩으로 모아 옴 | 명령 내기 · 더 읽는 양 | 가장 큼 |
| [5. attention 계산](05-attention.md) | 모아 온 행으로 QKᵀ → softmax → PV를 계산함 | 계산 | 작음 (Ascend 910C만 큼) |

- **문서마다 순서가 같음**
  - 하는 일 → 처리 시간에 영향을 주는 요소 → 디바이스별 차이 → 비효율을 줄이는 방법
  - 요소 A ~ D는 연산 그림의 빨간 글자와 같음. 디바이스별 차이는 그림을 먼저 둠
  - 고른 KV 읽기 문서에만 부록이 있음 (Blackwell GPU의 gather4)
- **디바이스 비교는 기본 동작 기준임**
  - 기본 동작은 하드웨어 기능을 그대로 쓴 구현임 (예: 고른 행마다 복사 명령을 냄). 공개 구현이 줄인 방법은 4장에 모음

---

## 1. 흐름 — 연산 6개를 차례로 거치고, sparse는 그중 3개를 바꿈

![DSA decode 1스텝](../figures-claude/t03-map.png)

<sub>그림의 번호 = 실행 순서 · 이 폴더의 문서는 번호 대신 연산 이름을 씀</sub>

- **투영 · attention 계산 · 출력 투영은 dense와 같은 계산임**
  - attention 계산은 KV 전체 대신 고른 행만 씀
- **sparse는 색인 점수와 top-k 선택(초록)으로 읽을 행을 정하고, 고른 KV 읽기(노랑)로 그 행만 읽음**
  - 세 연산은 앞 연산이 끝나야 시작함 (빨간 화살표)

## 2. 공통 틀 — 데이터는 메모리에 있고, 계산은 칩이 함

![메모리와 칩](../figures-claude/t02-hw.png)

- **계산하려면 메모리의 데이터를 칩 안 버퍼로 먼저 복사해 와야 함**
  - KV cache · 색인 키 · 가중치는 모두 칩 밖 메모리에 있음. 행은 토큰 1개의 KV(또는 색인 키) 한 줄임
- **코어 안에서 유닛 3가지가 일을 나눔**
  - 행렬 유닛은 행렬곱, 벡터 유닛은 값마다 하는 계산(exp · 비교 · 형식 변환), 스칼라 유닛은 주소 계산과 복사 명령을 맡음
- **연산 시간은 읽기 · 계산 · 명령 내기 중 가장 긴 일이 정함**
  - 나눠 맡는 곳이 많을수록, 명령 1개가 옮기는 양이 많을수록, 읽기와 계산을 겹칠수록 빨리 끝남. 문서마다 나오는 요소가 이것임

## 3. 디바이스 6가지 — 칩 안 구성과 복사 명령을 내는 곳이 다름

![디바이스 6가지의 하드웨어](../figures-claude/x05-hw.png)

- **틀은 같고, 일을 맡는 하드웨어가 다름 (그림의 빨간 테두리)**
  - 행렬곱은 행렬 유닛이 있으면 비슷하게 처리함. 비교(top-k 선택)와 명령 내기(고른 KV 읽기)는 맡는 유닛이 디바이스마다 다름

| 디바이스 | 칩 안 구성 | 명령을 내는 곳 | 계산 (TFLOPS) | 메모리 |
|---|---|---|---|---|
| **GPU B200** (기준) | SM 148개 (SM마다 행렬 · 벡터 · 스칼라 · 복사 장치) | SM마다 스레드 | BF16 2,250 · FP8 4,500 | HBM 192 GB · 8 TB/s |
| **TPU Ironwood** | TensorCore 2개 · SparseCore 4개 | TensorCore마다 스칼라 코어 1개 | BF16 2,307 · FP8 4,614 | HBM 192 GiB · 7.37 TB/s |
| **Ascend 910C** | 다이 2개 · 행렬 코어와 벡터 코어가 따로 있음 | 코어마다 스칼라 유닛 | BF16 약 780 · FP8 없음 (INT8) | HBM 128 GB · 약 3.2 TB/s |
| **Trainium2** | NeuronCore 8개 (행렬 · 벡터 · 스칼라 · GpSimd 엔진) | GpSimd | BF16 667 · FP8 1,299 | HBM 96 GiB · 2.9 TB/s |
| **Groq LPU** (1세대) | SRAM + 행렬 · 벡터 · Gather 유닛 | 컴파일러가 정한 Gather 명령 | FP16 188 · FP8 없음 | SRAM 230 MB · 80 TB/s |
| **HBM 밖 메모리** | GPU (B200과 같음). KV만 HBM 밖에 둠 | GPU와 같음 | B200과 같음 | CPU 메모리 · SSD (연결이 HBM의 1 ~ 6%) |

<sub>명령을 내는 곳 = 주소를 계산하고 복사 명령을 내는 실행 단위 · TPU의 SparseCore(정렬 · 모아 읽기 전용)는 기본 동작에서 안 쓰지만, 일부 공개 구현이 top-k 선택과 고른 KV 읽기에 씀 · Ascend는 graph 실행을 시작할 때마다 0.6 ~ 0.8 ms가 듦 · Groq LPU는 일정을 컴파일 때 모두 정함 · HBM 밖 연결: PCIe 5 64 GB/s · NVLink-C2C 450 GB/s · Ascend 수치는 덜 확실함 (계산은 2차 자료, 대역폭은 910B 다이 2개로 추정)</sub>

## 4. 한눈에 보기 — 병목이 되는 연산이 디바이스마다 다름

![한눈에 보기 — 디바이스 × 연산](../figures-claude/x04-summary.png)

- **GPU는 네 줄 모두 문제가 없음**
- **TPU · Trainium2는 top-k 선택과 고른 KV 읽기에서, Ascend는 고른 KV 읽기와 attention 계산에서 병목이 생길 수 있음**
- **Groq LPU는 저장 용량이, HBM 밖 메모리는 연결 속도가 먼저 막힘**

## 5. 연산 밖의 차이 — sparse는 저장량을 줄이지 않음

- **sparse는 읽는 양만 줄이고, 저장량은 그대로임**
  - 다음 스텝에 어느 행을 고를지 몰라서 KV 전체를 둬야 함. DSA는 색인 키까지 더해 Full MLA의 1.2배를 저장함
- **저장할 때 압축하는 종류(CSA + HCA)만 저장량이 줄어듦**

| 쿼리 1개 · 문맥 128K | 저장량 (KV + 색인 키) | 칩 1개에 담는 쿼리 수 (B200 · TPU · Ascend · Trainium2) | Groq LPU |
|---|---|---|---|
| DSA · 61층 | 6.3 GB | 30 · 32 · 20 · 16개 | 쿼리 1개에 칩 약 27개 |
| CSA + HCA · 43층 | 0.51 GB (압축 전의 15%) | 378 · 406 · 252 · 203개 | 쿼리 1개에 칩 약 2.2개 |

<sub>칩 1개에 담는 쿼리 수 = 칩 메모리 ÷ 쿼리 1개의 저장량 (가중치 · 작업 공간 제외) · DSA 행 656 B + 색인 키 132 B · CSA · HCA 행 584 B + 색인 키 132 B (V4-Flash)</sub>

- **Groq LPU는 용량이 먼저 병목이 됨**
  - 다음 세대(NVIDIA Groq 3 LPX)는 attention과 KV를 GPU에 두고, FFN만 LPU가 맡음
- **HBM 밖 메모리는 용량 대신 전송이 문제임** → [4. 고른 KV 읽기](04-kv-gather.md)

<details>
<summary>이 폴더에서 쓰는 말</summary>

| 말 | 뜻 |
|---|---|
| 쿼리 | 사용자 요청 1개가 decode 1스텝에서 만드는 토큰 1개. 요청과 같은 뜻으로 씀 (메모리에 보내는 요청은 "읽기 요청"이라고 씀) |
| 행 | 토큰 1개의 KV(또는 색인 키) 한 줄. "고른 2,048행"은 고른 토큰 2,048개의 KV임 |
| 메모리 · 칩 · 코어 | 칩 밖의 큰 메모리 (대부분 HBM) · 계산하는 곳 · 칩 안에 여러 개 있는 같은 구성의 계산 묶음 |
| 버퍼 | 칩 안의 작은 메모리. 가져온 데이터를 계산 전에 둠 |
| 행렬 · 벡터 · 스칼라 유닛 | 행렬곱 전용 · 값마다 하는 계산 (exp · 최댓값 · 비교 · 형식 변환) · 숫자를 1개씩 처리하는 일 (주소 계산 · 반복 제어 · 명령 내기) |
| 복사 장치 · 복사 명령 | 메모리와 버퍼 사이 복사를 맡는 장치 · 그 장치에 주는 "어디서 · 어디로 · 얼마나" 명령 |
| 명령을 내는 곳 | 주소를 계산하고 복사 명령을 내는 실행 단위 (GPU 스레드 · TPU 스칼라 코어 · Ascend 스칼라 유닛 · Trainium GpSimd) |
| 타일 | 칩으로 한 번에 가져와 계산하는 행 묶음. 타일마다 같은 계산을 반복함 |
| 이어서 읽기 · 흩어 읽기 | 붙은 주소를 차례로 읽기 · 떨어진 주소를 골라 읽기 |
| 최소 읽기 단위 | 메모리가 한 번에 내주는 가장 작은 크기 |
| 페이지 · 페이지 표 | KV cache를 여러 토큰씩 나눠 저장한 칸 · 각 페이지가 메모리 어디에 있는지 적은 표 |
| FP8 · BF16 · INT8 | 숫자 1개를 1 B · 2 B · 1 B로 저장하는 형식 |
| 기본 동작 | 하드웨어 기능을 그대로 쓴 구현. 공개 구현이 소프트웨어로 줄인 방법과 구분함 |

| 공통 이름 | GPU | TPU | Ascend | Trainium |
|---|---|---|---|---|
| 코어 | SM | TensorCore | AI Core (행렬 코어와 벡터 코어가 따로 있음) | NeuronCore |
| 버퍼 | shared memory | VMEM | UB (벡터) · L1 (행렬) | SBUF |
| 행렬 유닛 | Tensor Core | MXU | Cube | Tensor 엔진 |
| 복사 장치 | TMA | DMA | MTE | DMA |

</details>

## 출처

| 출처 | 쓴 내용 |
|---|---|
| 모델: DeepSeek-V3.2 config · [공식 inference 코드][v32] · [DeepSeek-V4][v4] | 연산 흐름 · DSA 행 크기 · CSA + HCA 저장량 |
| TPU: [Ironwood 문서][tpu7x] · [TPU 시스템 구조][tpu-arch] · [SparseCore][sc] | 스펙 · TensorCore 2개 · SparseCore 4개 |
| Ascend: [CloudMatrix384 논문][cm384] · [CANN 분리 구조][cann-arch] | 910C 스펙 · 행렬 코어와 벡터 코어 분리 · graph 시작 시간 |
| Trainium: [Trainium2 구조][trn2] · [NKI Trainium2 구조 가이드][trn-arch] | 스펙 · 엔진 4개 · GpSimd |
| Groq: [Hot Chips 34 발표][hc34] · [ISC 2020 발표][groq20] · [NVIDIA Groq 3 LPX][lpx] · [LPX 블로그][lpx-blog] | SRAM 용량 · 대역폭 · Gather 유닛 · 다음 세대 구성 |
| HBM 밖: [EMOGI][emogi] · [Grace Hopper 측정][gh] | 연결 속도 |
| 연산별 출처 | 각 문서 끝 출처 표 · 전체 목록은 [디바이스별 동작 입문](../sparse-attention-device-dataflow-claude.md) 출처 표 |

[v32]: https://github.com/deepseek-ai/DeepSeek-V3.2-Exp
[v4]: https://arxiv.org/abs/2606.19348
[tpu7x]: https://docs.cloud.google.com/tpu/docs/tpu7x
[tpu-arch]: https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm
[sc]: https://docs.jax.dev/en/latest/pallas/tpu/sparsecore.html
[cm384]: https://arxiv.org/html/2506.12708v3
[cann-arch]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/82RC1/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html
[trn2]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/arch/neuron-hardware/trainium2.html
[trn-arch]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html
[hc34]: https://hc34.hotchips.org/assets/program/conference/day2/Machine%20Learning/HotChips34%20-%20Groq%20-%20Abts%20-%20final.pdf
[groq20]: https://mlhardware.github.io/2020/groq.pdf
[lpx]: https://www.nvidia.com/en-au/data-center/lpx/
[lpx-blog]: https://developer.nvidia.com/blog/how-nvidia-groq-3-lpx-unlocks-ultrafast-interactivity-at-long-context-on-nvidia-vera-rubin
[emogi]: https://ar5iv.labs.arxiv.org/html/2006.06890
[gh]: https://arxiv.org/html/2408.11556v1
