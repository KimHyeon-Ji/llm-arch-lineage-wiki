# Sparse attention이 GPU에서 실제로 도는 방식 — 공부 계획

<sub>작성 2026-12-14 · 기준: Hopper(H100 · H200 · H800) + FlashMLA sparse decode 커널(DeepSeek-V3.2) · 링크 확인 2026-12-14</sub>

## 목표와 진행 순서

두 질문에 답하는 것이 목표임.

1. **동작:** sparse attention이 고른 KV를 읽을 때 GPU 안에서 무슨 일이 일어나는가.
2. **비효율:** 그 손해는 얼마이고 어디서 생기는가.

| 단계 | 읽을 것 · 할 것 | 분량 | 마치면 알게 되는 것 |
|---|---|---|---|
| **1. 기초** | GPU 용어 5개, FlashAttention-3 §3.1 | 짧은 항목 5개 + 2쪽 | 커널 코드를 읽는 데 필요한 말(warp · TMA · producer-consumer) |
| **2. 설계 문서 · 코드** | FlashMLA sparse 문서와 코드, dense 문서 한 절, FlashInfer 두 절 | 문서 3개(짧음) + 코드 약 200줄 | 흩어진 KV를 실제로 어떻게 읽고, 손해가 어디서 생기는지 |
| **3. 프로파일링** | 실험 3개, Nsight Compute 지표 4개 | GPU 몇 시간 | 손해 크기를 실측 숫자로 말할 수 있음 |

- **줄인 기준:** Hopper GPU 하나와 FlashMLA sparse 커널 하나에 집중함. 이미 아는 MLA · DSA · PagedAttention은 뺌.
- **뺀 자료:** 나머지는 맨 아래 [나중에 볼 것](#나중에-볼-것)에 모아 둠. 필요해질 때만 봄.

---

## 1단계. 기초: 커널 코드를 읽기 위한 최소한

| 읽을 것 | 범위 |
|---|---|
| [Modal GPU Glossary](https://modal.com/gpu-glossary) | Streaming Multiprocessor · Warp · Tensor Core · Tensor Memory Accelerator · Memory Coalescing (항목 5개) |
| [FlashAttention-3](https://arxiv.org/abs/2407.08608) | §3.1 Producer-Consumer asynchrony through warp-specialization and pingpong scheduling (약 2쪽) |

**알게 되는 것**
- **섹터 단위 요청:** warp(스레드 32개)가 load 명령 하나를 내면 하드웨어가 주소를 모아 32 B 단위(섹터)로 요청함. 주소가 흩어지면 요청 수가 늘어남.
- **TMA의 제약:** TMA는 규칙적인 타일만 명령 하나로 복사함. 그래서 dense KV는 TMA로 읽고, 흩어진 KV는 스레드가 직접 읽음.
- **producer-consumer 구조:** load 담당 warp와 계산 담당 warp를 나누고, 버퍼를 돌려 가며 읽기와 계산을 겹침. FlashMLA 커널이 이 구조임.

**마치면 답할 수 있는 질문**
- warp 하나가 서로 다른 토큰 8개에서 64 B씩 읽으면 섹터 요청은 최소 몇 개인가?
- dense 커널은 TMA를 쓰는데, sparse 커널은 왜 쓰지 못하는가?

---

## 2단계. 설계 문서와 커널 코드

- **출처:** FlashMLA 저장소의 Hopper 시기 커밋 [`ba89a34`](https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7).
- **이 커밋을 쓰는 이유:** 현재 main은 Hopper와 V3.2 지원을 뺐음.
- **줄 번호:** 아래 줄 번호는 모두 이 커밋 기준임.

### 2-1. 핵심: sparse MLA decode (Hopper FP8)

| 읽을 것 | 범위 |
|---|---|
| [A Deep Dive Into The Flash MLA FP8 Decoding Kernel on Hopper](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md) | 전체(짧음) |
| [sparse/splitkv_mla.cuh](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh) | load 담당 부분만, 아래 줄 표 |

커널 흐름은 다음과 같음. head가 128개이면 CTA 2개가 한 쌍으로 일함.

```
top-2,048 인덱스
  → load 담당 warpgroup이 인덱스를 읽음 (다음 64토큰 블록 인덱스는 미리 읽어 둠)
  → 주소 = KV 시작 + (인덱스 ÷ 64) × page 간격 + (인덱스 mod 64) × 656 B
  → 토큰 한 행(656 B)을 lane 4개가 16 B씩 나눠 128-bit load로 읽음
  → FP8 → BF16 변환 → 자기 shared memory와 짝 CTA의 shared memory에 씀
  → 계산 담당 warpgroup 2개가 tensor core로 QKᵀ → softmax → PV
KV 버퍼 2개를 번갈아 써서 다음 블록 읽기와 현재 블록 계산을 겹침
```

| 줄 | 내용 |
|---|---|
| [L454–L463](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L454-L463) | load 담당 warpgroup 시작. warp 4개가 8토큰씩 32토큰을 맡음 |
| [L515–L521](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L515-L521) | 현재 인덱스를 꺼내고 다음 블록 인덱스를 미리 읽음 |
| [L538–L547](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L538-L547) | 주소 계산과 scale 읽기 |
| [L576–L598](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L576-L598) | FP8 512 B 읽기 → BF16 변환 → shared memory 쓰기 + 짝 CTA로 복사 |
| [L601–L623](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L601-L623) | RoPE 128 B 읽기(변환 없음) |

- **읽기 팁:** 이 부분은 일반 CUDA 포인터 코드라 CuTe를 몰라도 읽힘. 계산 부분(L186 · L366 이후)은 건너뜀.

**알게 되는 것**
- **흩어 읽기의 실제 단위:** warp의 load 명령 하나가 서로 다른 토큰 8개에서 연속 64 B씩을 읽음. 656 B 행은 32 B 경계에 맞지 않음(L584 주석).
- **인덱스 → 주소 대기:** 다음 블록 인덱스를 미리 읽어 두는 방식으로 숨김.
- **병목은 메모리가 아니라 변환임:** 토큰 1개에 행렬곱은 약 34 cycle, FP8 → BF16 변환은 최소 약 50 cycle이 듦(H800, SM 1개). 그래서 CTA 2개가 변환을 반씩 나눠 맡음.
- **성능:** 410 TFLOPS임(H800, 배치 128 · top-k 2,048).
- **dense와 비교:** 2,048토큰을 처리하는 시간이 dense 커널로 약 3,000토큰을 처리하는 시간과 비슷함.

### 2-2. 비교: dense MLA decode는 어떻게 읽나

| 읽을 것 | 범위 |
|---|---|
| [A Deep-Dive Into the New Flash MLA Kernel](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250422-new-kernel-deep-dive.md) | 첫 절 "A Theoretical Analysis of the MLA Algorithm"과 "Discussion of Technical Details"의 첫 항목만 |
| [dense/splitkv_mla.cuh L36–L50](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L36-L50) | KV 타일을 TMA로 복사하는 부분 |

**알게 되는 것**
- **병목 판단식:** KV 1 B를 읽을 때 계산은 약 2 × (head 수 × query 수)회임. H800에서는 이 값이 128 이상이면 계산 병목임.
- **dense의 읽기 방식:** 64토큰 블록을 64 × 64 타일 9개로 나눠 TMA로 복사함. sparse는 이 TMA 명령 자리에 스레드의 행 단위 load가 들어간 것임.
- **기준 성능:** 메모리 병목 설정에서 3,000 GB/s, 계산 병목 설정에서 660 TFLOPS임(H800).

### 2-3. MLA가 아닐 때: FlashInfer

| 읽을 것 | 범위 |
|---|---|
| [FlashInfer (MLSys 2025)](https://arxiv.org/abs/2501.01005) | §3.2.1 Global to Shared Memory Data Movement · Appendix B Overhead of Sparse Gathering |

**알게 되는 것**
- **흩어진 행 읽기:** 128 B 폭의 LDGSTS(cp.async)로 shared memory에 모음. TMA는 연속 KV에만 씀.
- **손해 크기:** 토큰 단위로 흩어 읽어도 dense 대비 decode는 1% 이내, prefill은 약 10% 차이남.
- **prefill 손해의 원인:** 주소 계산에 레지스터를 써서 KV 타일을 작게 잡아야 함.

### 2단계 정리

| 사례 | 흩어진 KV를 읽는 방법 | 손해가 생기는 곳 | 공개 수치 |
|---|---|---|---|
| dense MLA(기준) | TMA 타일 복사 | 해당 없음 | 3,000 GB/s · 660 TFLOPS |
| sparse MLA, Hopper | 스레드 128-bit load (warp 명령 하나에 토큰 8개 × 64 B) | FP8 변환 | 2,048토큰 ≈ dense 3,000토큰 시간 |
| GQA sparse, FlashInfer | 128 B LDGSTS | prefill 레지스터 부족 | decode 1% 이내 · prefill 약 10% |

**마치면 답할 수 있는 질문**
- 인덱스 하나가 shared memory의 BF16 행이 되기까지 어떤 명령이 몇 번 나가는가?
- 같은 2,048토큰인데 sparse가 dense보다 느린 이유는 메모리인가, 계산인가?

---

## 3단계. 프로파일링

**준비**
- **GPU:** H100 또는 H200. 이 PC(Intel Arc 140V)에서는 돌릴 수 없음.
- **코드:** FlashMLA `ba89a34` 커밋(CUDA 12.8 이상). 사용할 스크립트는 `tests/test_flash_mla_sparse_decoding.py`와 `tests/test_flash_mla_dense_decoding.py`임.
- **권한:** Nsight Compute는 GPU 성능 카운터 권한이 필요함. 클라우드 컨테이너는 막혀 있는 경우가 많으므로(`ERR_NVGPUCTRPERM`), 빌리기 전에 확인함.

**실험 3개**

| 실험 | 같게 두는 것 | 알게 되는 것 |
|---|---|---|
| ① sparse decode: 인덱스 무작위 vs 연속(0 ~ 2,047). 배치 1과 128에서 각각 | 커널 · 바이트 | 흩어 읽기 자체가 만드는 손해. 배치가 작을 때 손해가 드러나는지 |
| ② sparse(연속 인덱스) vs dense decode(2,048토큰) | 토큰 수 | FP8 변환과 커널 구조 차이의 비용 |
| ③ ①과 ②를 Nsight Compute로 측정 | — | 원인이 메모리인지 계산인지 |

- **연속 인덱스 만들기:** 테스트 스크립트에서 인덱스를 만드는 부분만 바꿈.
- **시간 재기:** 워밍업 후 여러 번 재서 중앙값을 씀.

**Nsight Compute에서 볼 것**
- `gpu__time_duration.sum`: 커널 시간
- `dram__bytes_read.sum`: HBM에서 실제로 읽은 바이트. 이론값(2,048 × 656 B × 배치)과 비교함
- `dram__throughput.avg.pct_of_peak_sustained_elapsed`: HBM 대역폭 사용률
- Warp State의 stall 이유: Long Scoreboard는 메모리 대기, Math Pipe Throttle은 계산 포화

| 관측 | 해석 |
|---|---|
| 무작위 ≈ 연속이고 계산 쪽 stall이 큼 | 흩어 읽기 손해가 계산에 가려짐. FlashMLA 문서와 같은 결론 |
| 배치 1에서만 차이가 크고 Long Scoreboard가 큼 | 동시에 나가는 읽기가 부족해 메모리 지연이 드러남 |
| 실제 읽기 바이트가 이론값보다 많음 | 32 B 경계 낭비나 중복 읽기가 있음 |

---

## 나중에 볼 것

필요해질 때만 봄.

| 언제 | 읽을 것 |
|---|---|
| GQA 블록 sparse 모델(QSA 등)을 볼 때 | [NSA](https://arxiv.org/abs/2502.11089) §3.4 Kernel Design · [FSA](https://arxiv.org/abs/2508.18224) §3.1. head가 8개 미만이면 tensor core 크기에 맞추려 채우는 손해가 생김 |
| Blackwell과 비교할 때 | [PTX gather4](https://docs.nvidia.com/cuda/parallel-thread-execution/#tensor-tiled-scatter4-gather4-modes) · [FlashMLA sm100 sparse decode L508–L536](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L508-L536). TMA가 흩어진 행 4개를 한 번에 모음 |
| 선택 단계(indexer · top-k) 비용을 볼 때 | [vLLM DeepSeek-V3.2 블로그](https://vllm.ai/blog/2025-09-29-deepseek-v3-2) · [DeepGEMM README](https://github.com/deepseek-ai/DeepGEMM)의 "V3.2 MQA kernels for the indexer" |
| 커널의 split-KV · combine · block table이 궁금할 때 | [Flash-Decoding 블로그](https://crfm.stanford.edu/2023/10/12/flashdecoding.html) · [PagedAttention](https://arxiv.org/abs/2309.06180) §4.1–4.3 |
| MLA · DSA 원 논문 | [DeepSeek-V2](https://arxiv.org/abs/2405.04434) §2.1 · [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) §2.1 · §2.3 |
| 시뮬레이터 효율 표를 만들 때 | 흩어 읽기만 재는 간단한 커널(행 크기 64 B ~ 8 KB). 서빙 1스텝 시간 비중은 Nsight Systems로 측정 |
| 공식 문서로 더 깊게 | [CUDA Programming Guide 4.13 비동기 복사](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html) · [Hopper In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) · [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) |
| 주의해서 볼 것 | [Intel 2603.13430](https://arxiv.org/abs/2603.13430)의 "sparse 7.3% vs dense 36%"는 단순 구현(`gather()` 후 일반 attention) 수치라 상용 커널 효율로 쓰지 않음 |
