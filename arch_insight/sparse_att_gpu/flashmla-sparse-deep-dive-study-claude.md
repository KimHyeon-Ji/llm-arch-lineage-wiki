# FlashMLA FP8 sparse 디코딩 커널 — 기초부터 풀어 읽기

<sub>공부 자료 · 원문: [A Deep Dive Into The Flash MLA FP8 Decoding Kernel on Hopper](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md) (DeepSeek, 2025-09-29) · 한국어 번역: [flashmla-sparse-deep-dive-ko-claude.md](flashmla-sparse-deep-dive-ko-claude.md) · 그림: [figures-claude/make_deepdive_figures.py](figures-claude/make_deepdive_figures.py) · 2026-12-15</sub>

| **요약** |
|---|
| ① DeepSeek-V3.2는 문맥을 128K로 늘리면서 KV cache를 FP8로 저장함. 토큰 1개 행이 1,152 B → 656 B가 됨 |
| ② 대신 커널이 FP8을 BF16으로 되돌리는 변환(50 cycle)이 행렬곱(34 cycle)보다 오래 걸려 병목이 됨 |
| ③ head 128개가 같은 KV 행을 쓰므로, CTA 2개가 변환을 반씩 맡고 Hopper의 분산 shared memory로 결과를 나눔(crossover). 250 → 410 TFLOPS |

### 이 문서 읽는 법

- **순서:** 1장에서 기본 개념을 먼저 익히고, 2장에서 원문을 절 순서대로 읽음. 3장은 정리와 확인 문제임.
- **원문 인용:** 2장의 인용 블록(`>`)은 번역본 문장을 그대로 옮긴 것임. 바로 아래에 그림과 풀이가 있음.
- **표시:** 원문 숫자로 직접 계산한 값은 "계산값", 원문에 근거가 없는 해석은 "(추정)"으로 표시함.
- **같은 틀의 그림 3장:** 1.5절 · 2.3절 · 2.4절의 cycle 예산 그림은 같은 틀에서 바뀐 부분만 노랗게 칠함. 세 장을 나란히 보면 이야기 전체가 보임.

### 이 문서에서 쓰는 말

| 말 | 뜻 |
|---|---|
| decode | 모델이 답을 토큰 하나씩 만드는 단계 |
| KV cache | 지난 토큰들의 key · value를 저장해 둔 것. GPU 메모리(HBM)에 있음 |
| MQA | query head 여러 개가 key · value head 하나를 같이 쓰는 attention |
| MLA | DeepSeek의 attention. KV를 압축한 행 하나로 저장하고, decode 때는 MQA 모양으로 동작함 |
| DSA · top-k | DeepSeek Sparse Attention. query마다 토큰 2,048개(top-k)만 골라 attention을 계산함 |
| SM | GPU의 독립된 코어. H800에 132개 |
| CTA | thread block. 함께 도는 스레드 묶음. 이 커널에서는 SM 1개에 CTA 1개 |
| warp · warpgroup | 스레드 32개 묶음 · warp 4개(스레드 128개) 묶음 |
| Tensor Core · CUDA core | 행렬곱 전용 유닛 · 그 밖의 일반 연산 유닛 |
| MMA · GEMM | 행렬 곱셈-덧셈 명령(Tensor Core가 실행) · 행렬곱 연산 |
| shared memory | SM 안의 작은 작업 공간. CTA 안의 스레드가 같이 씀 |
| cluster · DSM | Hopper부터 생긴 CTA 묶음 · 묶인 CTA끼리 서로의 shared memory를 쓰는 기능(Distributed Shared Memory) |
| 양자화 · 역양자화 | 값을 작은 형식(FP8)으로 바꿔 저장 · 계산용 형식(BF16)으로 되돌림. 이 문서에서는 역양자화를 "변환"이라고도 씀 |
| cycle | GPU 클록 1번. H800 기준 1.83 GHz |
| FLOP · TFLOPS | 연산 1개 · 1초에 1조 개 연산 |

---

## 0. 한눈에 보기

![원문의 이야기 흐름](figures-claude/d01-big-picture.png)

- **원문의 이야기는 한 줄임:** KV cache를 줄이려고 FP8을 썼더니 FP8 → BF16 변환이 새 병목이 됨. 그래서 같은 KV 행을 쓰는 CTA 2개가 변환을 나눠 맡음.
- **숫자 세 개만 기억하면 됨:** 토큰 1개당 행렬곱 34 cycle, 변환 50 cycle, crossover 후 변환 25 cycle.
- **나머지는 이 숫자들의 근거임:** 34는 Tensor Core 속도에서, 50은 CUDA core의 변환 명령 속도에서 나옴(2.3절). 25는 50을 CTA 2개가 나눈 값임(2.4절).
- **결과:** H800에서 250 → 410 TFLOPS가 됨(2.6절).

---

## 1. 기본 개념

### 1.1 decode와 KV cache

![decode 한 step — 새 토큰 1개가 지난 토큰들의 KV를 읽음](figures-claude/d02-decode-kvcache.png)

- **decode:** 모델이 답을 토큰 하나씩 만드는 단계임. 토큰 하나를 만들 때마다 모든 layer를 한 번씩 지나감.
- **KV cache:** 지난 토큰들의 key · value를 저장해 둔 것임. 매번 다시 계산하지 않으려고 HBM에 쌓아 둠. 토큰이 하나 늘 때마다 layer마다 한 행씩 늘어남.
- **step마다 다시 읽음:** 새 토큰의 query는 지난 토큰들의 KV와 attention을 계산함. 그래서 토큰 하나를 만들 때마다 KV cache를 HBM에서 다시 읽어야 함.
- **dense와 sparse:** dense attention은 지난 토큰을 전부 읽음. DeepSeek-V3.2의 DSA는 indexer가 고른 2,048개만 읽음. 원문의 커널이 이 "고른 토큰만 읽는" sparse 커널임.
- **sparse 접근이 까다로운 이유:** 고른 2,048개는 메모리 곳곳에 흩어져 있음. 연속된 덩어리를 한 번에 옮기는 방식을 쓸 수 없음. 원문이 말하는 "sparse한 메모리 접근 패턴"이 이것임.

### 1.2 MLA decode는 MQA 모양

![MLA decode는 MQA 모양 — query head 128개가 KV 행 1개를 같이 씀](figures-claude/d03-mla-mqa.png)

- **MHA와 MQA:** 보통 attention(MHA)은 query head마다 자기 key · value head가 있음. MQA는 query head 여러 개가 key · value head 하나를 같이 씀.
- **MLA decode:** MLA는 토큰 1개의 KV를 압축된 latent 512개 + 위치 정보(RoPE) 64개 = 값 576개짜리 행 하나로 저장함. decode 때는 query head 128개가 이 행 하나를 같이 씀. 그래서 MQA와 모양이 같음.
- **`head_dim_k = 576`, `head_dim_v = 512`:** 같은 행을 K로 쓸 때는 576개 전부(QKᵀ), V로 쓸 때는 앞 512개만(PV) 씀.
- **head 1개가 토큰 1개에 하는 일:** QKᵀ에서 곱셈-덧셈 576번, PV에서 512번. 이 1,088이라는 숫자가 2.3절 계산에 다시 나옴.
- **CTA가 head를 나눔:** 이 커널은 CTA 1개가 head 64개를 맡음. 그래서 head 128개 = CTA 2개.
- **64개씩 나누는 이유 (원문에 없음, 계산값):** CTA는 출력(head 64개 × 512개, FP32)을 레지스터에 들고 있어야 함. 64 × 512 × 4 B = 128 KB로 SM 레지스터(256 KB)의 절반임. head 128개를 한 CTA가 맡으면 256 KB가 되어 레지스터가 모자람.
- **이 절의 핵심:** CTA 2개가 같은 KV 행을 씀 → 같은 행을 두 번 변환할 필요가 없음. 이것이 2.4절 crossover의 출발점임.

### 1.3 숫자 형식과 양자화

![숫자 형식 — 비트를 어디에 쓰나](figures-claude/d04-number-formats.png)

- **비트의 쓰임:** 부동소수점 수는 부호 · 지수 · 가수로 나뉨. 지수 비트는 표현 범위(얼마나 크고 작은 수까지)를, 가수 비트는 자릿수(얼마나 정밀하게)를 정함.
- **BF16과 FP16:** 둘 다 2 B임. BF16은 지수가 8비트라 FP32와 범위가 같음. FP16은 가수가 많아 더 정밀하지만 최대 65,504까지만 표현함.
- **FP8 e4m3:** 1 B임. 이름의 e4m3는 지수(exponent) 4비트 · 가수(mantissa) 3비트라는 뜻임. 최대 448까지만 표현하고 자릿수도 적음.
- **커널 안의 역할 분담:** 저장은 FP8(작게), 행렬곱 입력은 BF16, 행렬곱 결과를 더해 가는 값은 FP32(정확하게).

![타일 단위 양자화 — 값 128개마다 scale 1개](figures-claude/d05-tile-quant.png)

- **양자화:** 큰 형식(BF16)의 값을 작은 형식(FP8)으로 바꿔 저장하는 일임. 역양자화는 그 반대로 되돌리는 일임.
- **scale이 필요한 이유:** 값을 FP8 범위(±448) 안에 넣어야 함. 묶음에서 가장 큰 절댓값이 448이 되도록 나누는 비율이 scale임. 쓸 때는 FP8 값에 scale을 다시 곱함.
- **타일 단위(1 × 128):** 값 128개마다 scale을 따로 둠. 큰 값 하나가 있어도 그 타일만 영향을 받고, 다른 타일의 작은 값들은 제 자릿수를 지킴.
- **오차:** 가수가 3비트라 반올림 오차가 생김. 그림의 예에서는 0.75가 0.771로 돌아옴(약 3%). 그래서 정밀도에 민감한 RoPE 64개는 양자화하지 않음(2.2절).
- **주의:** 그림의 숫자는 이해를 돕는 예시임. scale을 "가장 큰 절댓값 ÷ 448"로 잡는 것은 흔한 방식이며, 원문에는 scale을 구하는 식이 없음.

### 1.4 GPU 안의 일꾼과 작업 공간

![GPU 안의 일꾼과 작업 공간 (H800)](figures-claude/d06-gpu-units.png)

- **SM:** GPU 안의 독립된 코어임. H800에는 132개가 있음.
- **CTA (thread block):** 함께 도는 스레드 묶음임. 이 커널은 SM 1개에 CTA 1개만 올림. 그래서 "CTA 1개 = SM 1개"로 생각하면 됨.
- **warp · warpgroup:** 스레드 32개가 warp이고, 같은 명령을 함께 실행함. warp 4개가 warpgroup이고, Hopper 행렬곱 명령의 단위임. 이 커널의 CTA는 스레드 384개 = warpgroup 3개임.
- **두 종류의 일꾼:** Tensor Core는 행렬곱(MMA)만 아주 빠르게 함. CUDA core는 그 밖의 연산(변환 · softmax · 주소 계산)을 함. 둘은 동시에 일할 수 있음.
- **작업 공간:** 레지스터는 스레드마다 따로 가짐. shared memory는 CTA 안의 스레드가 같이 씀. 원래 다른 CTA의 shared memory는 볼 수 없음 — Hopper의 cluster가 이 벽을 엶(2.5절).
- **HBM (global memory):** KV cache가 있는 큰 메모리임. 모든 CTA가 볼 수 있지만 SM에서 멀고 느림.

### 1.5 cycle 예산과 병목

![토큰 1개당 cycle 예산 ① 행렬곱만 있을 때](figures-claude/d07a-budget-mma-only.png)

- **cycle:** GPU 클록 1번임. H800은 1초에 약 18억 3천만 번(1.83 GHz) 돎.
- **처리량을 시간으로 바꾸기:** "SM 1개가 cycle당 X개를 처리"한다면, 일 N개에는 N ÷ X cycle이 듦. 원문은 모든 비용을 "토큰 1개당 cycle"로 바꿔 비교함.
- **겹쳐 돌기:** 변환(CUDA core)과 행렬곱(Tensor Core)은 다른 일꾼이 함. 토큰 2를 변환하는 동안 토큰 1을 행렬곱할 수 있음. 컨베이어 벨트의 두 공정과 같음.
- **병목:** 두 공정이 겹쳐 돌면 토큰 1개 시간 = 둘 중 긴 쪽임. 긴 쪽을 병목이라 부름. 짧은 쪽 일꾼은 기다리며 놂.
- **그림 ①:** BF16 KV처럼 변환이 없으면 Tensor Core가 쉬지 않고 토큰을 34 cycle마다 하나씩 끝냄. 2.3절과 2.4절에서 같은 틀에 변환을 더해 봄.

---

## 2. 원문 따라 읽기

### 2.1 도입 — 왜 FP8 KV cache인가

> DeepSeek-V3.2를 출시하면서 모델의 문맥 길이를 64K 토큰에서 128K 토큰으로 두 배 늘렸습니다. 이 때문에 GPU 메모리 부담이 크게 늘었습니다(128K 토큰짜리 요청 하나에 필요한 KV cache는 $576 \times 2 \times 62 \times 128 \times 1024 = 8.72\ \mathrm{GiB}$입니다). 그러면 메모리 부족(OOM) 오류가 나거나, 배치를 작게 잡을 수밖에 없어 GPU를 충분히 활용하지 못하게 됩니다. 이를 해결하려고 DeepSeek-V3.2에 FP8 KV cache를 도입했습니다.
>
> 하지만 고성능 디코딩 커널을 작성하기는 쉽지 않습니다. 역양자화가 필요하고, 메모리 접근 패턴이 sparse하기 때문입니다. 이 글에서는 Hopper GPU용 새 FP8 sparse 디코딩 커널을 만든 과정을 공유합니다. 먼저 FP8 KV cache 형식을 설명하고, 이어서 클록 사이클을 이론적으로 분석한 뒤, 마지막으로 새 커널에 쓴 기법을 자세히 소개합니다.

![요청 1개의 KV cache 크기](figures-claude/d08-kv-size.png)

- **식 풀기:** 576(토큰 1개 행의 값 수) × 2 B(BF16 값 1개) = 1,152 B가 토큰 1개 · layer 1개의 KV임. 여기에 layer 62개와 토큰 131,072개(128K)를 곱하면 8.72 GiB.
- **62 (추정):** 원문에 설명이 없음. DeepSeek-V3 계열은 본 layer 61개 + MTP layer 1개라 합이 62개임. MTP는 다음 토큰을 하나 더 미리 예측하는 보조 layer임.
- **왜 문제인가:** KV cache는 요청마다 따로 쌓임. 요청 하나가 8.72 GiB면 GPU 메모리에 동시에 올릴 수 있는 요청 수(배치)가 줄어듦. 넘치면 메모리 부족(OOM) 오류가 남.
- **배치가 작으면 손해인 이유:** decode는 step마다 모델 가중치도 읽음. 배치가 크면 한 번 읽은 가중치로 여러 요청을 계산하지만, 작으면 계산 유닛이 메모리만 기다리며 놂. 원문의 "GPU를 충분히 활용하지 못함"이 이 뜻임.
- **FP8의 효과 (계산값):** 같은 요청을 656 B 형식으로 저장하면 4.96 GiB임. 약 43% 줄어 64K · BF16 때(4.36 GiB)와 비슷해짐. 문맥을 두 배로 늘린 부담을 FP8로 거의 상쇄한 셈임.
- **어려움 두 가지:** 원문은 고성능 커널이 어려운 이유로 역양자화와 sparse 메모리 접근을 듦. 원문의 나머지는 이 중 역양자화를 다룸.

### 2.2 FP8 KV cache 형식

> Multi-head Latent Attention(MLA) 알고리즘의 디코딩 단계는 Multi-Query Attention(MQA)과 비슷하게 동작합니다. query head가 128개, key head가 1개이고, `head_dim_k = 576`, `head_dim_v = 512`입니다.
>
> 정확도를 유지하면서 KV cache 크기를 줄이려고 세밀한 양자화 방법을 씁니다. 구체적으로는 토큰마다 KV cache의 앞 512개 원소에 타일 단위 양자화(타일 크기 $1 \times 128$)를 적용합니다. 그 결과 `float8_e4m3` 값 512개와 `float32` scale factor 4개가 나옵니다. 나머지 64개 원소(RoPE 부분)는 정밀도 손실에 민감해서 양자화하지 않습니다. 따라서 GPU 메모리에서 토큰 하나의 KV cache는 656바이트를 차지하며, `float8_e4m3` 512개, `float32` 4개, `bfloat16` 64개로 이뤄집니다.
>
> 커널 안에서는 먼저 `float8_e4m3` 값 512개를 `bfloat16` 512개로 역양자화합니다. 그다음 RoPE 부분의 원래 `bfloat16` 값 64개를 이어 붙입니다. 마지막으로 행렬 곱셈-덧셈(MMA) 연산으로 `bfloat16` 정밀도의 MQA 계산을 합니다. 즉 MMA의 입력은 `bfloat16`, 출력은 `float32`입니다. 이는 QK GEMM과 attention 점수-V GEMM 모두에 해당합니다.

![FP8 KV 행 — 토큰 1개의 값 576개가 656 B가 됨](figures-claude/d09-kv-row.png)

- **첫 문단:** 1.2절 내용 그대로임. query head 128개가 key head 1개(KV 행 하나)를 같이 씀.
- **앞 512개 (latent):** 128개씩 타일 4개로 나눔. 타일마다 FP8 값 128개(128 B) + FP32 scale 1개(4 B)가 됨. 합치면 FP8 512 B + scale 16 B.
- **뒤 64개 (RoPE):** 토큰의 위치 정보를 담은 부분임. 원문은 "정밀도 손실에 민감"해서 BF16 그대로(128 B) 둔다고 함.
- **656 B:** 512 + 16 + 128 = 656 B. BF16 그대로일 때(1,152 B)의 57%임. 그림에서 아래 줄이 위 줄보다 짧은 만큼 줄어든 것임.
- **커널 안 순서:** ① FP8 512개를 BF16 512개로 되돌림(scale 곱함) ② RoPE 64개를 뒤에 붙여 BF16 576개 행을 만듦 ③ Tensor Core가 BF16 입력으로 행렬곱하고, 결과는 FP32로 더해 감.
- **GEMM 두 개:** QK GEMM은 q와 K 행을 곱해 attention 점수를 냄. 점수-V GEMM(PV)은 softmax를 거친 점수로 V 행들을 가중합함. 두 행렬곱 모두 BF16 입력 · FP32 출력임.
- **궁금할 점 — 왜 FP8 행렬곱을 바로 쓰지 않나 (추정):** Hopper Tensor Core는 FP8 입력도 받음. 그러려면 q와 softmax 점수까지 FP8로 낮춰야 하고, 128개마다 바뀌는 scale을 행렬곱 중간에 따로 처리해야 함. 정확도와 구현이 모두 까다로워지는 것이 이유로 보이지만, 원문에는 이유가 적혀 있지 않음.

### 2.3 클록 사이클 이론 분석

> 핵심 문제는 Tensor Core(MMA 계산 담당)는 매우 빠른데, CUDA Core에서 하는 역양자화는 그 속도를 따라가지 못한다는 점입니다.
>
> NVIDIA GPU의 기본 단위는 SM(Stream Multiprocessor)입니다. SM 하나를 GPU 안의 독립된 코어라고 생각하면 됩니다. 단순하게 SM 하나만 보겠습니다. SM 하나는 클록 사이클당 MMA FLOP 4096개를 처리할 수 있습니다(H800 기준 `989 TFlops / 1830 MHz / 132 SMs`로 계산). 우리 커널에서는 CTA 하나가 SM 하나에서 돌고, SM 하나에는 CTA 하나만 배정됩니다. CTA(CUDA thread block) 하나가 query head 64개를 맡도록 하면, K/V 토큰 하나당 MMA 연산에 $64 \times (576+512) \times 2 / 4096 \approx 34$ 사이클만 있으면 됩니다.

![행렬곱 34 cycle은 어디서 나오나](figures-claude/d10-mma-flops.png)

- **4,096 FLOP/cycle:** H800의 행렬곱 최대 성능 989 TFLOPS를 클록(1.83 GHz)과 SM 수(132)로 나눈 값임(계산하면 약 4,094). SM 1개가 1 cycle에 할 수 있는 행렬곱 양임.
- **토큰 1개의 일:** head 64개가 각각 QKᵀ에서 576번, PV에서 512번 곱셈-덧셈을 함. 곱셈과 덧셈을 FLOP 2개로 세면 64 × 1,088 × 2 = 139,264 FLOP.
- **34 cycle:** 139,264 ÷ 4,096 ≈ 34. Tensor Core가 쉬지 않을 때 토큰 1개에 드는 최소 시간임. 이후 모든 비교의 기준선임.
- **"CTA 1개 = SM 1개"가 중요한 이유:** SM 1개의 속도를 CTA 1개가 독차지한다고 보고 계산하기 때문임.

> 그러나 H800은 `float8_e4m3`를 `bfloat16`으로 바로 변환할 수 없습니다. 그래서 토큰 하나의 KV cache를 역양자화하려면 다음 단계가 필요합니다.
>
> 1. `float8_e4m3` → `half` 변환
> 2. `half` → `float32` 변환
> 3. `float32` → `bfloat16` 변환
> 4. 변환된 `bfloat16` 값에 `float32` scale factor 곱하기
>
> [NVIDIA 문서](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#throughput-of-native-arithmetic-instructions)에 따르면 토큰 하나를 역양자화하는 데 최소 $(\frac{1}{64} + \frac{1}{64} + \frac{1}{16} + \frac{1}{256}) \times 512 \approx 50$ 사이클이 듭니다! MMA 연산에 필요한 34 사이클보다 훨씬 많으므로, 이 커널은 **역양자화 병목(dequantization-bound)** 입니다. 이 문제를 그대로 두면 역양자화가 성능 병목이 되어, 강력한 Tensor Core를 제대로 쓰지 못합니다.

![변환 50 cycle은 어디서 나오나](figures-claude/d11-dequant-steps.png)

- **4단계를 거치는 이유:** H800에는 FP8 → BF16 직접 변환 명령이 없음. 그래서 FP8 → half(FP16) → FP32 → BF16으로 돌아가고, 마지막에 scale을 곱함.
- **분수의 뜻:** NVIDIA 문서에는 명령마다 "SM 1개가 cycle당 처리하는 결과 수"가 표로 나와 있음. 64개라면 값 1개에 1/64 cycle이 듦. 원문의 분수 4개는 위 4단계에 순서대로 대응함.
- **토큰 1개 = FP8 값 512개:** 단계별로 8 + 8 + 32 + 2 = 50 cycle. 가장 큰 몫은 FP32 → BF16 변환(32 cycle, 전체의 64%)임.
- **RoPE는 빠짐:** RoPE 64개는 처음부터 BF16이라 변환할 것이 없음. 그래서 576개가 아니라 512개만 셈.
- **"최소"인 이유:** 표의 최대 처리량으로 계산했기 때문임. 실제로는 이보다 더 걸릴 수 있음.

![토큰 1개당 cycle 예산 ② FP8 변환이 붙으면 — 변환 병목](figures-claude/d07b-budget-dequant.png)

- **같은 틀에 변환을 더하면:** 토큰 1개 시간 = max(34, 50) = 50 cycle이 됨.
- **Tensor Core가 놂:** 토큰마다 16 cycle씩 변환이 끝나기를 기다림. 단순 모델로 Tensor Core가 일하는 비율은 최대 68%임.
- **역양자화 병목(dequantization-bound):** 가장 비싼 일꾼(Tensor Core)이 상대적으로 단순한 변환 작업을 기다리는 상태임. 원문이 풀려는 문제가 바로 이것임.
- **단순 모델의 한계:** 이 계산은 "무엇이 먼저 막히나"를 보는 용도임. 실제 이전 커널은 250 TFLOPS로, 989의 68%(약 670)보다 훨씬 낮음. 읽기 대기, softmax, 동기화 같은 다른 비용이 모델에 빠져 있기 때문임.

### 2.4 Crossover

> 계속하기 전에 중요한 사실 하나를 짚고 가겠습니다. MQA이므로, 같은 query 토큰 안의 모든 query head는 같은 key head를 봅니다.
>
> DeepSeek-V3.2의 query head는 모두 128개이고, CTA 하나는 query head 64개를 맡는다는 점을 떠올려 보세요. 서로 다른 query head 묶음을 처리하는 CTA 두 개가 역양자화한 K/V 값을 "공유"할 수 있다면, CTA마다 KV cache의 **절반**만 역양자화하면 됩니다. 아주 좋은 일이죠! 이 방법을 "crossover"라고 부릅니다. 감수분열([Meiosis](https://en.wikipedia.org/wiki/Meiosis)) 중 일어나는 염색체 교차([Chromosomal crossover](https://en.wikipedia.org/wiki/Chromosomal_crossover))에서 아이디어를 얻었기 때문입니다.
>
> 다음 질문은 이것을 CUDA로 어떻게 구현하느냐입니다. NVIDIA Hopper 아키텍처 이전에는 CTA 사이에 데이터를 주고받으려면 global memory나 L2 cache를 거쳐야 했는데, 둘 다 느립니다. 하지만 강력한 Distributed Shared Memory가 새 해법이 되었습니다.

![crossover — FP8→BF16 변환을 CTA 2개가 반씩 나눠 맡음](figures-claude/f08-crossover.png)

- **중복된 일:** crossover 전에는 CTA 0과 CTA 1이 같은 64토큰을 각자 읽고 변환함. 두 CTA가 만든 BF16 행은 똑같음 — 같은 일을 두 번 한 셈임.
- **아이디어:** 각 CTA가 절반(32토큰)만 변환하고 결과를 서로 건네줌. CTA마다 변환량이 절반이 됨.
- **전제 조건:** 모든 head가 같은 KV 행을 본다는 MQA 모양(1.2절)이 있어야 함. head마다 KV가 다른 MHA라면 나눌 수 없음.
- **이름의 유래:** 감수분열 때 짝지은 염색체 두 개가 일부 구간을 서로 맞바꾸는 현상(염색체 교차)에서 따옴. 짝지은 CTA 두 개가 변환 결과를 맞바꾸는 모양이 같음.
- **Hopper 이전의 걸림돌:** CTA의 shared memory는 자기만 볼 수 있었음. 주고받으려면 global memory나 L2에 쓰고 다시 읽어야 해서 느림. 변환을 아낀 만큼 전달에서 다시 잃음.

![토큰 1개당 cycle 예산 ③ crossover 후 — 변환이 행렬곱 뒤에 숨음](figures-claude/d07c-budget-crossover.png)

- **같은 틀에서:** 변환이 50 → 25 cycle로 줄어 행렬곱 34보다 짧아짐. 토큰 1개 시간 = max(34, 25) = 34.
- **병목이 바뀜:** 이제 CUDA core가 토큰마다 9 cycle씩 쉬고, Tensor Core는 쉬지 않음. 다시 행렬곱이 속도를 정함.
- **계산값 표시:** 25 cycle은 원문에 직접 적혀 있지 않음(50 ÷ 2로 계산).

### 2.5 해결책: Distributed Shared Memory

> Distributed Shared Memory(DSM)는 Hopper 아키텍처에서 CTA Cluster(thread block cluster)와 함께 새로 도입된 기능입니다. 같은 cluster 안의 CTA들은 서로의 shared memory에 직접 접근할 수 있습니다. 자세한 내용은 [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)를 참고하세요.
>
> 사용 방법은 다음과 같습니다. CTA를 크기 2인 cluster로 실행합니다. cluster 안의 각 CTA는 같은 query 토큰의 query head 64개를 맡습니다. 각 CTA는 다음 단계를 수행합니다.
>
> 1. 양자화된 K/V의 *절반*을 global memory에서 읽습니다. 성능을 높이려고 폭 128비트의 넓은 `__ldg` load를 씁니다.
> 2. 자기가 맡은 절반을 CUDA Core에서 역양자화합니다.
> 3. 역양자화한 K/V를 자기 shared memory에 저장합니다.
> 4. 동시에 `st.async`로, 역양자화한 K/V를 cluster 안 다른 CTA의 shared memory에도 씁니다.
>
> 이 작업들 사이의 동기화에는 CTA Cluster에서 쓸 수 있는 또 하나의 강력한 프로그래밍 기본 요소인 [cluster transaction barrier](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)를 씁니다. 데이터 교환이 끝나면 각 CTA는 역양자화된 K와 V 값 *전체*를 자기 shared memory에 갖게 되고, 이를 써서 MMA 연산을 합니다.

![cluster와 분산 shared memory(DSM)로 crossover 구현](figures-claude/d12-dsm-steps.png)

- **cluster:** Hopper에서 새로 생긴 단위임. CTA 여러 개(여기서는 2개)를 묶어 가까운 SM들에 함께 올림.
- **DSM:** cluster 안의 CTA는 서로의 shared memory를 직접 읽고 씀. global memory를 거치지 않으므로 빠름.
- **① `__ldg` 128-bit:** 스레드 하나가 한 번에 16 B를 읽는 넓은 load임. 읽기 전용 데이터 경로를 씀. 같은 양을 더 적은 명령으로 읽음. 64토큰 블록 중 CTA 0은 앞 32토큰, CTA 1은 뒤 32토큰을 읽음.
- **② 변환:** 자기 몫 32토큰만 CUDA core로 FP8 → BF16 변환함. 그래서 CTA마다 변환량이 절반이 됨.
- **③ · ④ 두 곳에 씀:** 변환한 값을 자기 shared memory에 쓰고, 같은 값을 `st.async`로 상대 CTA의 shared memory에도 씀. `st.async`는 다른 CTA의 shared memory에 비동기로 쓰는 명령이라, 쓰고 나서 기다리지 않고 다음 일을 함.
- **⑤ cluster transaction barrier:** "받을 바이트 수"를 미리 정해 두고, 그만큼 도착하면 통과하는 barrier임. `st.async`는 도착할 때 상대 쪽 barrier에 "몇 바이트 왔음"을 알림. 상대 몫이 다 오기 전에 행렬곱을 시작하지 않게 막음.
- **⑥ 결과:** 각 CTA는 절반만 읽고 변환했지만, 끝나면 BF16 64토큰 전체를 자기 shared memory에 가짐. 이것으로 자기 head 64개의 행렬곱을 함. HBM에서 가져오는 양도 CTA마다 절반이 됨.

### 2.6 성능

> 이 기법들로 H800 SXM5 GPU에서 계산 병목(compute-bound) 설정(batch_size=128, num_heads=128, s_q=2, topk=2048)으로 410 TFLOPS를 달성했습니다. crossover 기법이 없던 이전 FP8 sparse 디코딩 커널의 250 TFLOPS보다 크게 향상된 수치입니다.

![성능 — 원문 수치 (H800 SXM5)](figures-claude/d13-perf.png)

- **TFLOPS:** 1초에 하는 연산 수(조 단위)임. 원문은 행렬곱 FLOP(토큰마다 head × 1,088 × 2)만 셈. 변환 연산은 세지 않음.
- **설정 읽기:** 요청 128개(batch_size)가 step마다 query 토큰 2개(s_q)씩 내고, query 토큰마다 head 128개가 KV 2,048개(topk)를 봄. s_q = 2인 이유는 원문에 없음 — 토큰 2개를 한 번에 검증하는 MTP 디코딩 설정으로 보임(추정).
- **계산 병목 설정인 이유 (계산값):** KV 1 B를 읽을 때마다 행렬곱 약 425 FLOP를 함(128 × 1,088 × 2 ÷ 656 B). H800은 1 B를 읽는 시간에 약 295 FLOP(989 TFLOPS ÷ 3.35 TB/s)를 할 수 있으므로, 이 설정은 계산이 읽기보다 오래 걸림.
- **250 → 410:** 약 1.64배임. 같은 일을 하는 시간이 약 39% 줄어든 것과 같음(1 − 250 ÷ 410).
- **커널 시간 감각 (계산값):** 이 설정의 행렬곱은 128 × 2 × 128 × 2,048 × 1,088 × 2 ≈ 146 GFLOP임. 410 TFLOPS면 약 0.36 ms가 걸림.

> 이 수치는 이전 `bfloat16` dense 디코딩 커널의 최고치 640 TFLOPS보다는 여전히 낮습니다. 한 가지 이유는 이것이 **sparse** 커널이고 topk가 2048밖에 안 된다는 점입니다. topk가 작으면, 긴 문맥으로 dense 디코딩할 때보다 커널의 prologue와 epilogue가 차지하는 오버헤드 비중이 커집니다. topk를 32768처럼 더 크게 잡으면 이 커널은 최대 460 TFLOPS까지 냅니다.

![top-k가 작으면 시작 · 마무리의 비중이 커짐](figures-claude/d14-overhead.png)

- **prologue · epilogue:** 커널의 시작 부분(초기화, 첫 데이터 읽기)과 마무리 부분(결과 정리 · 쓰기)임. top-k와 상관없이 드는 고정 비용임.
- **top-k가 작으면:** 본 계산(토큰 2,048개)이 짧아서 고정 비용의 비중이 커짐. 긴 문맥 dense 커널은 본 계산이 길어 고정 비용이 묻힘.
- **크기 감 잡기 (추정):** "커널 시간 = 고정 비용 + 토큰당 비용 × top-k"로 놓고 410 · 460 두 수치에 맞추면, 고정 비용은 토큰 약 270개를 처리하는 시간임. top-k 2,048에서는 시간의 약 12%, 32,768에서는 약 1%임.
- **남는 차이:** top-k를 키워도 460이라 dense 640과 차이가 남음. 원문도 top-k를 "한 가지 이유"라고만 함. 나머지 원인은 원문에 없음.
- **비교할 때 주의:** dense 커널은 BF16 KV라 변환이 없고, KV가 연속이라 읽기도 단순함. 같은 조건의 비교가 아님.

> 다른 관점에서 보면, 위 설정에서 이 커널의 실행 시간은 시퀀스 길이가 약 3000일 때의 dense 디코딩 커널과 비슷합니다. 시퀀스 길이가 3000을 넘으면 새 커널의 성능 이점은 더 커집니다. 이는 DeepSeek Sparse Attention 알고리즘이 효과적이라는 점도 보여 줍니다.

![attention 커널 시간 — dense는 문맥 길이에 비례, sparse는 고정](figures-claude/d15-dense-vs-sparse.png)

- **sparse 커널 시간은 문맥 길이와 무관함:** 문맥이 얼마든 2,048개만 처리함. dense 커널 시간은 문맥 길이에 비례함.
- **토큰 1개당은 sparse가 비쌈:** 같은 시간에 dense는 약 3,000토큰, sparse는 2,048토큰을 처리함. sparse가 토큰당 약 1.5배 비쌈(변환 · 흩어진 읽기 · 고정 비용).
- **약 3,000토큰이 손익분기점:** 문맥이 이보다 길면 sparse 커널이 빠름. 128K 문맥에서는 dense 커널이 약 44배 오래 걸림(계산값).
- **주의:** 이 비교는 attention 커널만 봄. 토큰을 고르는 indexer는 문맥 전체를 훑으므로 그 시간이 따로 듦.
- **원문의 결론:** 이것이 DSA가 긴 문맥에서 효과적이라는 근거임.

---

## 3. 정리

### 3.1 흐름 표

| 단계 | 내용 | 숫자 |
|---|---|---|
| 문제 | 문맥 128K → 요청당 KV cache가 큼 | 8.72 GiB (BF16) |
| 해결 ① | FP8 KV cache: latent 512개는 타일 단위 FP8, RoPE 64개는 BF16 그대로 | 토큰당 1,152 → 656 B |
| 새 문제 | FP8 → BF16 변환이 행렬곱보다 오래 걸림 (H800에는 직접 변환 명령이 없음) | 토큰당 변환 50 > 행렬곱 34 cycle |
| 해결 ② | crossover: CTA 2개가 변환을 반씩 맡고, DSM(`st.async` + cluster barrier)으로 결과를 교환 | 변환 25 cycle |
| 결과 | H800 SXM5, batch 128 · head 128 · s_q 2 | 250 → 410 TFLOPS (top-k 32,768이면 460) |

### 3.2 계산값 모음

| 값 | 계산 | 출처 |
|---|---|---|
| KV 8.72 GiB | 576 × 2 B × 62 × 131,072 | 원문 |
| KV 4.96 GiB (FP8) · 4.36 GiB (64K BF16) | 656 B × 62 × 131,072 · 576 × 2 B × 62 × 65,536 | 계산 |
| 656 B | 512 + 4 × 4 + 64 × 2 | 원문 |
| 4,096 FLOP/cycle | 989 TFLOPS ÷ 1.83 GHz ÷ 132 | 원문 |
| 행렬곱 34 cycle | 64 × (576 + 512) × 2 ÷ 4,096 | 원문 |
| 변환 50 cycle | (1/64 + 1/64 + 1/16 + 1/256) × 512 = 8 + 8 + 32 + 2 | 원문 (단계별 값은 계산) |
| 변환 25 cycle | 50 ÷ 2 | 계산 |
| Tensor Core 사용률 68% | 34 ÷ 50 | 계산 |
| 출력 레지스터 128 KB | 64 head × 512 × 4 B | 계산 |
| KV 1 B당 425 FLOP · H800 경계 295 FLOP/B | 128 × 1,088 × 2 ÷ 656 · 989 ÷ 3.35 | 계산 |
| 고정 비용 ≈ 토큰 270개 · 12% | 410 · 460 두 점에 직선 모델을 맞춤 | 추정 |
| 128K에서 약 44배 | 131,072 ÷ 3,000 | 계산 |

### 3.3 스스로 확인하기

<details>
<summary>1. 토큰 1개의 FP8 KV 행은 왜 656 B인가?</summary>

latent 512개는 FP8로 512 B, 128개마다 FP32 scale이 하나씩이라 4개 × 4 B = 16 B. RoPE 64개는 BF16 그대로라 128 B. 합계 656 B.
</details>

<details>
<summary>2. CTA 1개가 토큰 1개를 행렬곱하는 데 왜 34 cycle인가?</summary>

head 64개 × (QKᵀ 576 + PV 512) × 2 FLOP = 139,264 FLOP. SM 1개는 cycle당 4,096 FLOP를 처리하므로 139,264 ÷ 4,096 ≈ 34.
</details>

<details>
<summary>3. 변환 50 cycle 중 가장 큰 몫은 어느 단계인가?</summary>

FP32 → BF16 변환. SM이 cycle당 16개만 처리해서 값 512개에 32 cycle이 듦(전체의 64%).
</details>

<details>
<summary>4. crossover가 가능한 조건 두 가지는?</summary>

① MQA 모양이라 모든 head가 같은 KV 행을 봄 → 한 CTA가 변환한 결과를 다른 CTA도 그대로 쓸 수 있음. ② Hopper의 cluster · DSM으로 CTA끼리 shared memory를 직접 주고받을 수 있음 → global memory를 거치지 않아 빠름.
</details>

<details>
<summary>5. crossover 후에는 무엇이 병목인가?</summary>

행렬곱(Tensor Core). 변환이 25 cycle로 줄어 34 cycle 행렬곱 뒤에 숨음. 이제는 CUDA core가 토큰마다 9 cycle 쉼.
</details>

<details>
<summary>6. top-k 2,048에서 TFLOPS가 dense보다 낮은 이유로 원문이 든 것은?</summary>

top-k가 작아 본 계산이 짧으므로, 커널 시작(prologue)과 마무리(epilogue)의 고정 비용 비중이 커짐. top-k를 32,768로 키우면 460 TFLOPS까지 오름.
</details>

<details>
<summary>7. 문맥이 1,000토큰인 요청이면 sparse 커널이 유리한가?</summary>

아님. 원문 기준으로 top-k 2,048 sparse 커널 시간은 dense 약 3,000토큰과 같음. 문맥이 그보다 짧으면 dense 커널이 더 빠름.
</details>

---

## 더 볼 것

| 자료 | 내용 |
|---|---|
| [flashmla-sparse-deep-dive-ko-claude.md](flashmla-sparse-deep-dive-ko-claude.md) | 이 문서의 바탕인 원문 한국어 번역 (역주 포함) |
| [sparse-kv-gpu-basics-claude.md](sparse-kv-gpu-basics-claude.md) | GPU가 메모리를 읽는 기본 동작(구조 · load 명령 · 주소 계산)과 "흩어 읽기는 비효율적인가"의 결론 |
| [sparse-kv-gpu-study-claude.md](sparse-kv-gpu-study-claude.md) | 원문이 다루지 않은 "흩어진 KV 읽기" 쪽 분석 — warp · 섹터, TMA를 못 쓰는 이유, 코드 줄 번호, HBM 효율 문턱 |
| [원문 (영어)](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md) | FlashMLA 저장소 커밋 `ba89a34` 기준 |
| [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) | cluster · DSM · transaction barrier 공식 설명 |
| [CUDA Best Practices Guide — 명령 처리량 표](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#throughput-of-native-arithmetic-instructions) | 변환 50 cycle 계산에 쓴 처리량 |
