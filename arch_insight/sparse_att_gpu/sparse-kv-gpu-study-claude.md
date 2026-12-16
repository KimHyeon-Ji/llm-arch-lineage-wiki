# Sparse attention의 흩어진 KV 읽기 — Hopper GPU에서의 실제 동작과 비효율

<sub>기준: DeepSeek-V3.2 DSA · FlashMLA sparse decode 커널(Hopper FP8, 공개 커밋 [`ba89a34`](https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7)) · 성능 수치는 DeepSeek 공개 문서(H800) · 그림: [figures-claude/make_figures.py](figures-claude/make_figures.py) · 2026-12-14</sub>

> **먼저 읽기:** GPU의 구조 · load 명령 · 주소 계산이 낯설면 기초편 [sparse-kv-gpu-basics-claude.md](sparse-kv-gpu-basics-claude.md)를 먼저 봄. 이 문서의 결론을 쉬운 말로 정리한 것도 그 문서 5장에 있음.

| **요약** |
|---|
| ① Hopper의 TMA는 고정 간격 타일만 옮겨서, top-k로 고른 KV 행은 스레드가 주소를 계산해 직접 읽음. warp의 load 명령 1번이 토큰 8개에서 64 B씩 읽음 |
| ② 행 하나(656 B)는 연속이라 섹터 낭비는 2.4%로 작음. 인덱스 → 주소 대기는 다음 블록 인덱스를 미리 읽고 버퍼 2개를 번갈아 써서 숨김 |
| ③ FlashMLA에서 먼저 병목이 된 것은 읽기가 아니라 FP8→BF16 변환임. CTA 2개가 변환을 나눠 맡아 250 → 410 TFLOPS가 됨. 흩어 읽기의 실제 HBM 효율은 공개 수치가 없음 → 약 70% 아래로 떨어지면 읽기가 병목이 되므로 실측으로 확인할 대상 |

### 이 보고서에서 쓰는 말

| 말 | 뜻 |
|---|---|
| SM | GPU의 연산 코어 묶음. H800에 132개. CTA 1개가 SM 1개를 씀 |
| warp · lane | 같은 명령을 함께 실행하는 스레드 32개 묶음 · 그 안의 스레드 1개 |
| warpgroup (WG) | warp 4개 = 스레드 128개. Hopper 행렬곱 명령의 실행 단위 |
| CTA | thread block. SM 1개에서 함께 도는 스레드 묶음 |
| cluster | 서로의 shared memory에 직접 쓸 수 있게 묶인 CTA들 (Hopper부터) |
| shared memory | SM 안의 작은 작업 공간. 읽어 온 KV 행을 모아 두고 행렬곱에 씀 |
| 섹터 | 메모리 요청의 최소 단위, 32 B |
| TMA | Hopper의 복사 장치. 명령 1개로 규칙적인 사각 타일을 통째 복사 |
| LDGSTS (cp.async) | 스레드마다 주소를 지정해 global → shared memory로 바로 복사하는 명령 |
| 변환 (역양자화) | FP8로 저장한 값을 BF16으로 바꾸고 scale을 곱하는 일 |
| cycle | GPU 클록 1번. H800 문서 기준 1.83 GHz |

---

## 1. 기초 — GPU의 메모리 읽기

### 1.1 데이터 경로

![KV가 HBM에서 계산 유닛까지 오는 길](figures-claude/f01-data-path.png)

- **KV cache는 HBM에 있음:** SM이 쓰려면 L2를 거쳐 레지스터나 shared memory로 가져와야 함.
- **길은 두 가지:** 스레드 load는 레지스터로 가져옴. LDGSTS · TMA는 레지스터를 거치지 않고 shared memory로 바로 넣음.
- **계산 유닛도 두 종류:** tensor core는 행렬곱(QKᵀ · PV)만 함. 변환 · softmax 같은 나머지 연산은 CUDA core가 함.
- **HBM 대역폭은 SM 132개가 나눠 씀:** SM 1개 몫은 cycle당 약 14 B임(3.35 TB/s ÷ 132 ÷ 1.83 GHz). 3.1절에서 씀.

※ 출처: [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)(L2 50 MB) · [FlashMLA dense 설계 문서](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250422-new-kernel-deep-dive.md)(H800 3.35 TB/s, SM당 레지스터 65,536개)

### 1.2 warp와 섹터

![warp의 load 명령 1번이 섹터 몇 개가 되나](figures-claude/f02-warp-sector.png)

- **warp = 스레드 32개:** load 명령 하나를 32개가 동시에 내고, 하드웨어는 그 주소들을 32 B 섹터로 묶어 요청함.
- **① 주소가 이어져 있으면:** 섹터 수가 최소이고 낭비가 없음.
- **② 4 B씩 흩어져 있으면:** 섹터마다 28 B를 버림. 같은 128 B를 얻는 데 8배를 요청함.
- **③ FlashMLA sparse:** 토큰은 흩어져 있어도 명령 1번에 토큰마다 64 B를 연속으로 읽고, 명령 11번으로 행 656 B 전체를 읽음. 그래서 ②처럼 나빠지지 않음.
- **핵심:** 흩어진 KV라도 "한 행 안에서는 연속"이라는 점이 중요함. 행이 섹터(32 B)보다 충분히 크면 바이트 낭비는 작음.

※ 출처: [CUDA Best Practices Guide 10.2.1 Coalesced Access to Global Memory](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory)

### 1.3 global → shared memory 복사 방법 3가지

![global memory → shared memory로 옮기는 방법 3가지](figures-claude/f03-copy-methods.png)

- **dense KV:** page 안의 행이 연속이라 TMA 명령 하나로 타일을 통째 옮김.
- **Hopper TMA의 한계:** 고정 간격(stride) 타일만 옮김. top-k로 고른 행은 위치가 제각각이라 TMA로 옮길 수 없음. FlashInfer 논문도 "Hopper Architecture's TMA only supports fixed-stride accesses"라고 적음.
- **그래서 sparse 커널은 스레드가 주소를 계산해 직접 읽음:** FlashMLA는 스레드 load를 쓰고, FlashInfer는 LDGSTS를 씀.
- **FlashMLA의 선택:** 레지스터를 거치는 스레드 load를 씀. 읽은 FP8 값을 레지스터에서 바로 BF16으로 바꿔 shared memory에 씀(2.3절).
- **참고 — Blackwell:** TMA gather4가 있어 행 번호 4개를 주면 4행을 한 번에 모음. FlashMLA의 Blackwell 커널은 이 명령을 씀.

※ 출처: [FlashInfer (MLSys 2025)](https://arxiv.org/abs/2501.01005) §3.2.1 · Appendix B · [CUDA Programming Guide 4.13](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html) · [PTX ISA .tile::gather4](https://docs.nvidia.com/cuda/parallel-thread-execution/#tensor-tiled-scatter4-gather4-modes)

### 1.4 읽기와 계산을 겹치는 구조

![읽기와 계산을 겹치는 구조](figures-claude/f04-producer-consumer.png)

- **역할 분리:** 읽기 담당 warp와 계산 담당 warp를 나눔. FlashAttention-3가 정리한 warp specialization 구조임.
- **버퍼 교대:** 버퍼 2개 이상을 번갈아 씀. 다음 블록 읽기와 현재 블록 계산이 동시에 진행됨.
- **결과:** 커널 시간은 대략 "읽기와 계산 중 긴 쪽"이 됨. 그래서 "흩어 읽기가 느린가"보다 "읽기가 계산보다 긴가"가 중요함.

※ 출처: [FlashAttention-3](https://arxiv.org/abs/2407.08608) §3.1

| **핵심** — Hopper에서 흩어진 KV 행은 TMA로 못 옮겨서 스레드가 직접 읽음. 하지만 행 하나는 연속이라 바이트 낭비는 작고, 읽기는 계산과 겹쳐 숨을 수 있음 |
|---|

---

## 2. FlashMLA sparse decode 커널 동작

- **커널:** DeepSeek이 공개한 DSA(DeepSeek-V3.2)용 decode attention 커널임.
- **확인 방법:** 설계 문서와 코드(커밋 `ba89a34`)를 같이 보고 확인함.
- **기준 커밋인 이유:** 현재 main은 2026-09-30 버전부터 Hopper 지원을 뺐음.

### 2.1 입력: top-k 인덱스와 KV 행

![커널 입력 — top-k 인덱스와 KV 행](figures-claude/f05-index-kvrow.png)

- **인덱스 목록:** DSA의 indexer가 query마다 토큰 2,048개를 고름. 커널은 그 위치 목록(인덱스)을 받음.
- **block table 조회 없음:** 인덱스에는 page 번호가 이미 들어 있음(page 번호 × 64 + page 안 위치). 커널 안에서 block table을 찾지 않고 곱셈 · 나머지로 주소를 바로 계산함.
- **토큰 1개 = 656 B 행:** FP8 값 512 B + scale 16 B + RoPE 128 B로 이뤄짐. RoPE는 정확도 때문에 BF16으로 둠.
- **−1 = 빈 자리:** 값을 0으로 만들고 softmax에서 −∞로 가림.

※ 출처: [FlashMLA README](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md)(FP8 형식 · 인덱스 형식) · [코드 L538–L547](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L538-L547)

### 2.2 커널 구성: CTA 2개 · warpgroup 3개

![커널 구성 — CTA 2개가 한 쌍, CTA마다 warpgroup 3개](figures-claude/f06-cta-roles.png)

- **head 나누기:** MLA decode는 head 128개가 KV 한 행을 같이 쓰는 MQA 형태임. CTA 2개가 head를 64개씩 나눠 맡음.
- **CTA 구성:** CTA 1개는 SM 1개를 쓰고, 스레드 384개 = warpgroup 3개로 이뤄짐.
- **역할:**
  - WG2: 읽기 · 변환
  - WG0: QKᵀ → softmax → PV 왼쪽 절반(256차원)
  - WG1: PV 오른쪽 절반(256차원)
- **레지스터 배분:** 계산 담당에 더 많이 줌(스레드당 192개 · 160개 vs 152개). 계산 담당은 출력 행렬을 레지스터에 들고 있어야 하기 때문임.
- **KV 버퍼:** shared memory에 2개(각 64토큰, BF16)를 둠. MLA에서는 같은 행을 K로도 V로도 씀(V = 앞 512차원).

※ 출처: [config.h L31–L34](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/config.h#L31-L34) · 코드 [L186](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L186) · [L366](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L366) · [L454](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L454)

### 2.3 행을 읽는 방법

![행을 읽는 방법 — warp 명령 1번 = 토큰 8개 × 64 B](figures-claude/f07-lane-map.png)

- **CTA 분담:** 64토큰 블록을 CTA 2개가 32토큰씩 나눠 읽음(CTA 0 = 0~31번, CTA 1 = 32~63번).
- **warp · lane 분담:** warp 1개가 토큰 8개를 맡고, 토큰 1개를 lane 4개가 나눠 읽음. 그래서 명령 1번에 토큰 8개 × 64 B를 읽음.
- **명령 수:** 명령 11번(FP8 8 + scale 1 + RoPE 2)으로 행 전체를 읽음. CTA 1개는 블록마다 warp 명령 44번을 냄.
- **섹터 낭비:** 656 B 행은 32 B 경계에 맞지 않아 섹터 21개(672 B)를 건드림. 낭비는 2.4%임(page 시작이 32 B 정렬이라는 가정). 코드 주석에도 "gK_base may not be aligned to 32B"라고 적혀 있음.
- **load 명령 힌트:**
  - L1 evict_last: 코드 주석은 이유를 두 가지로 적음. 행 시작이 32 B 경계에 맞지 않을 수 있음(V3.2), 그리고 여러 힌트 중 가장 빨랐음(V4에서 잼).
  - L2::256B: L2에 256 B를 미리 가져오라는 힌트임. 실제 HBM 읽기량에 주는 영향은 공개 자료가 없어 실측 대상임.

※ 출처: 코드 [L454–L463](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L454-L463) · [L576–L598](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L576-L598) · [dequant.h](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/components/dequant.h)(load 명령)

### 2.4 crossover: 변환 나눠 맡기

![crossover — FP8→BF16 변환을 CTA 2개가 반씩 나눠 맡음](figures-claude/f08-crossover.png)

- **변환 과정:** 토큰 1개(값 512개)를 FP8 → half → FP32 → BF16으로 바꾼 뒤 scale을 곱함. H800에는 FP8 → BF16 직접 변환 명령이 없음.
- **원래 병목:** 행렬곱은 34 cycle, 변환은 50 cycle이 듦. 그래서 변환이 병목이었음(문서 표현: "dequantization-bound").
- **해결 아이디어:** MLA는 head 128개가 같은 행을 씀. 그래서 한 CTA가 변환한 BF16 행을 다른 CTA도 그대로 쓸 수 있음.
- **방법:** 각 CTA가 절반만 읽고 변환한 뒤, st.async로 상대 CTA의 shared memory에도 씀. 변환 몫과 global memory에서 가져오는 양이 모두 절반이 됨.
- **결과:** 250 → 410 TFLOPS(H800, 배치 128 · head 128 · query 2개 · top-k 2,048).

※ 출처: [FlashMLA Hopper FP8 sparse 설계 문서](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md)

### 2.5 겹침: 버퍼 2개 + 인덱스 미리 읽기

![FlashMLA sparse decode의 실제 겹침](figures-claude/f09-flashmla-pipeline.png)

- **버퍼 교대:** WG2가 블록 n+1을 다른 버퍼에 채우는 동안, WG0 · WG1은 블록 n을 계산함.
- **인덱스 대기 숨기기:** 인덱스를 읽어야 주소가 나오는데, 다음 블록의 인덱스를 미리 레지스터에 읽어 두어 이 대기를 줄임.
- **신호 주고받기:** WG2는 버퍼를 다 채우면 "준비됨" 신호를 냄. 계산 담당은 버퍼를 다 쓰면 "비었음" 신호를 냄.
- **두 계산 담당의 협업:** softmax 결과는 WG0이 shared memory에 두고, WG1이 가져다 PV 오른쪽 절반을 계산함.

### 2.6 코드에서 확인할 곳

| 줄 (`splitkv_mla.cuh`) | 내용 |
|---|---|
| [L454–L463](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L454-L463) | 읽기 담당 warpgroup 시작, 토큰 · lane 배치 |
| [L515–L521](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L515-L521) | 다음 블록 인덱스 미리 읽기 |
| [L538–L547](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L538-L547) | 주소 계산 · scale 읽기 |
| [L576–L598](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L576-L598) | FP8 읽기 → 변환 → shared memory + 상대 CTA |
| [L601–L623](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L601-L623) | RoPE 읽기 (변환 없음) |
| [L628–L645](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L628-L645) | 유효 토큰 표시 · 버퍼 준비 신호 |
| [L186](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L186) · [L366](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L366) 이후 | 계산 담당 WG0 · WG1 |

- **읽기 팁:** 읽기 담당 부분(L454–L660)은 일반 CUDA 포인터 코드라 CuTe를 몰라도 읽힘.

| **핵심** — 커널은 인덱스로 주소를 계산해 토큰 행을 64 B씩 나눠 읽고, 바로 BF16으로 바꿔 shared memory에 넣음. CTA 2개가 이 일을 반씩 나누고, 버퍼 2개와 인덱스 미리 읽기로 계산과 겹침 |
|---|

---

## 3. 병목 분석

### 3.1 토큰 1개당 시간 (cycle)

![토큰 1개를 처리할 때 SM 1개가 쓰는 시간](figures-claude/f10-cycles-per-token.png)

- **문서의 단순 모델:** 행렬곱과 변환은 서로 다른 유닛이 동시에 하므로, 긴 쪽이 속도를 정함.
- **crossover 효과:** crossover 전에는 변환(50)이 행렬곱(34)보다 길어 병목이었음. crossover 후에는 변환이 25로 줄어 행렬곱보다 짧아짐.
- **HBM 읽기(계산값):** CTA 1개는 토큰당 328 B(행의 절반)를 읽음. SM 1개의 HBM 몫이 cycle당 약 13.9 B이므로 약 24 cycle이 듦.
- **효율 문턱:** 흩어 읽기 효율이 피크의 약 70% 이상이면 읽기는 행렬곱 뒤에 숨음. 그 아래로 떨어지면 읽기가 병목이 됨.
- **현실적인 상한:** 연속 읽기의 현실적인 상한은 피크의 약 90%임(dense 커널 3,000 GB/s ÷ 3.35 TB/s).
- **H200이면:** HBM 4.8 TB/s라 읽기는 약 16 cycle임. 효율 약 49%까지 숨음.
- **주의:** 읽기 계산값은 SM 132개가 모두 일하고 HBM 대역폭을 고르게 나눈다는 가정의 추정임. 실제 효율은 6장 방법으로 잼.

### 3.2 공개 성능 수치 (H800)

| 조건 | 수치 | 의미 |
|---|---|---|
| dense decode, 메모리 병목 설정 | 3,000 GB/s | 연속 읽기로 피크(3.35 TB/s)의 약 90% |
| dense decode, 계산 병목 설정 | 640~660 TFLOPS | 문서마다 640 · 660으로 다름 |
| sparse decode, crossover 전 | 250 TFLOPS | 변환이 병목 |
| sparse decode, crossover 후 (top-k 2,048) | 410 TFLOPS | 배치 128 · head 128 · query 2개 |
| sparse decode, top-k 32,768 | 460 TFLOPS | top-k가 작을수록 커널 시작 · 마무리 비중이 커짐 |
| sparse 2,048토큰의 실행 시간 | dense 약 3,000토큰과 같음 | attention 커널끼리 비교 |

※ 출처: [FlashMLA README (ba89a34)](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md) · [dense 설계 문서](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250422-new-kernel-deep-dive.md) · [sparse 설계 문서](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md)

### 3.3 dense와 비교

![dense와 sparse의 KV 읽기 비교](figures-claude/f11-dense-vs-sparse.png)

- **dense:** page 64행이 연속이라 TMA 명령 9개로 끝남. 변환도 없음.
- **sparse:** 32행이 흩어져 있어 warp 명령 44번이 필요하고 변환도 해야 함. 대신 읽는 토큰 수가 2,048개로 고정됨.
- **토큰당 비용:** 같은 시간에 dense는 약 3,000토큰, sparse는 2,048토큰을 처리함. sparse가 토큰 1개당 약 1.5배 비쌈.
- **언제 sparse가 빠른가:** 문맥이 약 3,000토큰보다 길면 sparse attention 커널이 더 빠르고, 문맥이 길수록 차이가 커짐. 단, 이 비교에는 indexer · top-k 시간이 빠져 있음.

| **핵심** — FlashMLA에서 흩어 읽기는 지금 병목이 아님. 원래 병목은 변환이었고, crossover 후에는 행렬곱이 가장 김. 흩어 읽기는 효율이 약 70% 아래로 떨어질 때만 병목이 됨(H800 추정) |
|---|

---

## 4. 다른 구현 비교 — FlashInfer

| 항목 | 내용 |
|---|---|
| 대상 | MLA가 아닌 일반 attention (query head 32 · KV head 32 · head 차원 128) |
| 흩어 읽는 단위 | page 크기 1, 즉 토큰 1개씩 |
| 읽는 방법 | 128 B 폭 LDGSTS. 행의 마지막 차원(head 차원)이 연속이라 묶어 읽기가 유지됨 |
| 손해 (dense 대비) | decode: 1% 이내 · prefill: 약 10% |
| prefill 손해 이유 | dense는 TMA를 쓰지만 sparse는 LDGSTS + 주소 계산을 씀 → 레지스터를 더 써서 KV 타일을 작게 잡아야 함 |

- **decode:** 흩어진 행이 수백 B 이상이면 흩어 읽기 자체의 손해는 거의 없음.
- **손해가 생기는 곳:** "TMA를 못 써서 생기는 부수 비용(레지스터 · 명령 수)"에서 주로 생김. 이 비용은 계산이 많은 prefill에서 드러남.
- **FlashMLA와 같은 방향:** 바이트 낭비보다 커널 구조(누가 읽고 언제 계산하나)가 손해를 정함.

※ 출처: [FlashInfer (MLSys 2025)](https://arxiv.org/abs/2501.01005) §3.2.1 · Appendix B Overhead of Sparse Gathering

| **핵심** — 일반 attention에서도 토큰 단위 흩어 읽기의 decode 손해는 1% 이내임. 손해는 TMA를 못 써서 레지스터와 명령이 늘어나는 prefill에서 약 10% 생김 |
|---|

---

## 5. 흩어진 KV 읽기 비효율 정리

| 손해 요인 | 크기 | FlashMLA의 대응 | 근거 |
|---|---|---|---|
| 섹터 끝단 낭비 | 2.4% (656 B 행 → 섹터 21개 672 B) | 없음 (작음) | 계산 · 코드 주석 |
| 인덱스 → 주소 대기 | 공개 수치 없음 | 다음 블록 인덱스 미리 읽기 | 코드 |
| TMA를 못 써서 늘어난 명령 · 레지스터 | FlashInfer: decode 1% 이내 · prefill 약 10% | 읽기 전담 warpgroup + 버퍼 2개 | FlashInfer · 코드 |
| FP8 변환 계산 | 50 cycle > 행렬곱 34 cycle | crossover로 25 cycle | DeepSeek 문서 |
| 작은 top-k의 시작 · 마무리 | top-k 2,048: 410 vs 32,768: 460 TFLOPS | — | DeepSeek 문서 |
| 실제 HBM 흩어 읽기 효율 | 공개 수치 없음 | — | 약 70% 아래면 병목 (계산값) |

- **공개 자료로 말할 수 있는 것:** 잘 짠 커널에서는 흩어 읽기의 바이트 낭비와 대기가 작거나 숨겨짐. FlashMLA에서는 변환이 먼저 병목이었음.
- **공개 자료로 말할 수 없는 것:** FlashMLA가 흩어 읽을 때 실제로 내는 HBM 대역폭(피크 대비 %)은 공개되지 않음. 직접 재야 함(6장).
- **비슷한 측정으로 좁힌 범위:** 다른 GPU · 다른 커널의 공개 측정값으로는 80%대로 추정됨. 근거와 조건은 기초편 [sparse-kv-gpu-basics-claude.md](sparse-kv-gpu-basics-claude.md) 5.6절에 정리함.
- **주의할 수치:** Intel 논문([2603.13430](https://arxiv.org/abs/2603.13430))은 H200에서 HBM 사용률이 sparse 7.3%, dense 36%라고 보고함. 하지만 이 수치는 KV를 `gather()`로 새 텐서에 모은 뒤 일반 attention을 돌린 단순 구현에서 나왔음. 위 커널들의 효율로 쓰지 않음.

| **핵심** — 흩어 읽기의 손해는 바이트보다 커널 구조(명령 · 레지스터 · 대기)에서 생기고, 잘 짠 decode 커널에서는 대부분 숨음. 남은 미지수는 실제 HBM 효율 하나이며, 이것은 측정으로 확인해야 함 |
|---|

---

## 6. 실측 방법

**준비**
- **GPU:** H100 또는 H200.
- **코드:** FlashMLA `ba89a34` 커밋(CUDA 12.8 이상).
  - `tests/test_flash_mla_sparse_decoding.py`
  - `tests/test_flash_mla_dense_decoding.py`
- **권한:** Nsight Compute는 GPU 성능 카운터 권한이 필요함. 클라우드 컨테이너는 막혀 있는 경우가 많음(`ERR_NVGPUCTRPERM`).

| 실험 | 같게 두는 것 | 알 수 있는 것 |
|---|---|---|
| ① sparse decode: 인덱스 무작위 vs 연속(0 ~ 2,047). 배치 1과 128에서 각각 | 커널 · 바이트 | 흩어 읽기 자체가 만드는 손해. 배치가 작을 때 손해가 드러나는지 |
| ② sparse(연속 인덱스) vs dense decode(2,048토큰) | 토큰 수 | FP8 변환과 커널 구조 차이의 비용 |
| ③ ①과 ②를 Nsight Compute로 측정 | — | 원인이 메모리인지 계산인지 |

**Nsight Compute에서 볼 지표**
- `gpu__time_duration.sum`: 커널 시간
- `dram__bytes_read.sum`: HBM에서 실제로 읽은 바이트. 이론값(2,048 × 656 B × 배치)과 비교해 L2::256B 힌트의 영향을 확인함
- `dram__throughput.avg.pct_of_peak_sustained_elapsed`: HBM 대역폭 사용률. 3.1절의 70% 문턱과 비교함
- Warp State의 stall 이유: Long Scoreboard는 메모리 대기, Math Pipe Throttle은 계산 포화

| 관측 | 해석 |
|---|---|
| 무작위 ≈ 연속이고 계산 쪽 stall이 큼 | 흩어 읽기가 계산에 가려짐. 3장 결론과 같음 |
| 배치 1에서만 차이가 크고 Long Scoreboard가 큼 | 동시에 나가는 읽기가 부족해 메모리 지연이 드러남 |
| 실제 읽기 바이트가 이론값보다 많음 | 섹터 경계 낭비나 L2 미리 가져오기로 읽기량이 늘어남 |

- **캐시 설정:** Nsight Compute는 측정마다 캐시를 비우는 것이 기본값임. L2 재사용을 볼 때는 `--cache-control none`을 씀. 시간은 워밍업 후 여러 번 재서 중앙값을 씀.

---

## 참고 — 출처

| 출처 | 이 보고서에서 쓴 내용 |
|---|---|
| [FlashMLA: Hopper FP8 sparse decoding deep dive (2025-09)](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md) | 656 B 형식 · 변환 cycle · crossover · 250 / 410 / 460 TFLOPS · dense 3,000토큰 비교 |
| [FlashMLA: New kernel deep dive (2025-04)](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250422-new-kernel-deep-dive.md) | dense의 TMA 타일 9개 · 3 TB/s · H800 스펙 · 레지스터 수 |
| [FlashMLA README (ba89a34)](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md) | 인덱스 형식 · −1 · 성능 수치 · 테스트 스크립트 |
| [FlashMLA 코드 (ba89a34)](https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse) | warpgroup 역할 · lane 배치 · load 명령 · 주소 계산 · 버퍼 수 |
| [FlashMLA 코드 (main, Blackwell)](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L508-L536) | TMA gather4 사용 |
| [FlashInfer (MLSys 2025)](https://arxiv.org/abs/2501.01005) §3.2.1 · Appendix B | LDGSTS · TMA 고정 간격 한계 · decode 1% / prefill 10% |
| [FlashAttention-3](https://arxiv.org/abs/2407.08608) §3.1 | producer · consumer 구조 |
| [CUDA Best Practices Guide 10.2.1](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory) | 32 B 섹터 단위 요청 |
| [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) | cluster · 분산 shared memory · TMA · L2 50 MB |
| [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) §2.1 | DSA · top-k 2,048 · MLA의 MQA 형태 |

## 부록 — 계산값

| 값 | 계산 | 출처 |
|---|---|---|
| 행렬곱 34 cycle | 64 head × (576 + 512) × 2 ÷ 4,096 FLOP/cycle | 문서 |
| 변환 50 cycle | (1/64 + 1/64 + 1/16 + 1/256) × 512 | 문서 |
| 변환 25 cycle | 50 ÷ 2 (CTA 2개가 나눠 맡음) | 문서 값으로 계산 |
| SM 1개의 HBM 몫 13.9 B/cycle | 3.35 TB/s ÷ 132 ÷ 1.83 GHz | 계산 |
| 읽기 24 cycle | 328 B (행의 절반) ÷ 13.9 B/cycle | 계산 |
| 효율 문턱 70% · H200 49% | 24 ÷ 34 · (24 × 3.35 ÷ 4.8) ÷ 34 | 계산 |
| 섹터 21개 · 낭비 2.4% | 행 시작이 섹터 경계 또는 16 B 어긋남 → 둘 다 21개(672 B) · 16 ÷ 672 | 계산 (page 시작 32 B 정렬 가정) |
| warp 명령 44번 | warp 4개 × (FP8 8 + scale 1 + RoPE 2) | 코드 |
