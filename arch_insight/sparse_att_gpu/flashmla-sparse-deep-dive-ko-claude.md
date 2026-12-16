# Hopper용 Flash MLA FP8 디코딩 커널 깊이 보기 (한국어 번역)

<sub>원문: [A Deep Dive Into The Flash MLA FP8 Decoding Kernel on Hopper](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md) · DeepSeek, 2025-09-29 · FlashMLA 저장소 커밋 `ba89a34` 기준 · 원문 라이선스 MIT (Copyright (c) 2025 DeepSeek) · 번역 2026-12-14</sub>

> **번역 메모:** 원문 내용을 빼거나 더하지 않고 옮겼습니다. 수식과 수치도 원문 그대로입니다. 이해를 돕는 설명은 **역주**로 따로 표시했고, 원문에는 없는 내용입니다.

**역주: 읽기 전에 알아 둘 말**

| 말 | 뜻 |
|---|---|
| MQA (Multi-Query Attention) | query head 여러 개가 key · value head 하나를 같이 쓰는 attention |
| SM | GPU의 연산 코어 묶음. H800에는 132개 |
| CTA | thread block. SM 하나에서 함께 도는 스레드 묶음 |
| MMA | 행렬 곱셈-덧셈. Tensor Core가 처리함 |
| 역양자화 (dequantization) | FP8로 저장한 값을 계산용 BF16으로 되돌리는 일. CUDA Core가 처리함 |
| shared memory | SM 안의 작은 작업 공간. 읽어 온 KV를 모아 두고 MMA에 씀 |

---

DeepSeek-V3.2를 출시하면서 모델의 문맥 길이를 64K 토큰에서 128K 토큰으로 두 배 늘렸습니다. 이 때문에 GPU 메모리 부담이 크게 늘었습니다(128K 토큰짜리 요청 하나에 필요한 KV cache는 $576 \times 2 \times 62 \times 128 \times 1024 = 8.72\ \mathrm{GiB}$입니다). 그러면 메모리 부족(OOM) 오류가 나거나, 배치를 작게 잡을 수밖에 없어 GPU를 충분히 활용하지 못하게 됩니다. 이를 해결하려고 DeepSeek-V3.2에 FP8 KV cache를 도입했습니다.

> **역주:** 576은 토큰 하나의 KV 행 차원, 2는 BF16 1개의 바이트 수, 128 × 1024는 128K 토큰입니다. 62는 원문에 설명이 없습니다.

하지만 고성능 디코딩 커널을 작성하기는 쉽지 않습니다. 역양자화가 필요하고, 메모리 접근 패턴이 sparse하기 때문입니다. 이 글에서는 Hopper GPU용 새 FP8 sparse 디코딩 커널을 만든 과정을 공유합니다. 먼저 FP8 KV cache 형식을 설명하고, 이어서 클록 사이클을 이론적으로 분석한 뒤, 마지막으로 새 커널에 쓴 기법을 자세히 소개합니다.

## FP8 KV cache 형식

Multi-head Latent Attention(MLA) 알고리즘의 디코딩 단계는 Multi-Query Attention(MQA)과 비슷하게 동작합니다. query head가 128개, key head가 1개이고, `head_dim_k = 576`, `head_dim_v = 512`입니다.

정확도를 유지하면서 KV cache 크기를 줄이려고 세밀한 양자화 방법을 씁니다. 구체적으로는 토큰마다 KV cache의 앞 512개 원소에 타일 단위 양자화(타일 크기 $1 \times 128$)를 적용합니다. 그 결과 `float8_e4m3` 값 512개와 `float32` scale factor 4개가 나옵니다. 나머지 64개 원소(RoPE 부분)는 정밀도 손실에 민감해서 양자화하지 않습니다. 따라서 GPU 메모리에서 토큰 하나의 KV cache는 656바이트를 차지하며, `float8_e4m3` 512개, `float32` 4개, `bfloat16` 64개로 이뤄집니다.

> **역주:** 512 B + 4 × 4 B + 64 × 2 B = 512 + 16 + 128 = 656 B입니다. 타일 크기 1 × 128은 값 128개마다 scale 1개를 둔다는 뜻입니다.

커널 안에서는 먼저 `float8_e4m3` 값 512개를 `bfloat16` 512개로 역양자화합니다. 그다음 RoPE 부분의 원래 `bfloat16` 값 64개를 이어 붙입니다. 마지막으로 행렬 곱셈-덧셈(MMA) 연산으로 `bfloat16` 정밀도의 MQA 계산을 합니다. 즉 MMA의 입력은 `bfloat16`, 출력은 `float32`입니다. 이는 QK GEMM과 attention 점수-V GEMM 모두에 해당합니다.

## 클록 사이클 이론 분석

핵심 문제는 Tensor Core(MMA 계산 담당)는 매우 빠른데, CUDA Core에서 하는 역양자화는 그 속도를 따라가지 못한다는 점입니다.

NVIDIA GPU의 기본 단위는 SM(Stream Multiprocessor)입니다. SM 하나를 GPU 안의 독립된 코어라고 생각하면 됩니다. 단순하게 SM 하나만 보겠습니다. SM 하나는 클록 사이클당 MMA FLOP 4096개를 처리할 수 있습니다(H800 기준 `989 TFlops / 1830 MHz / 132 SMs`로 계산). 우리 커널에서는 CTA 하나가 SM 하나에서 돌고, SM 하나에는 CTA 하나만 배정됩니다. CTA(CUDA thread block) 하나가 query head 64개를 맡도록 하면, K/V 토큰 하나당 MMA 연산에 $64 \times (576+512) \times 2 / 4096 \approx 34$ 사이클만 있으면 됩니다.

> **역주:** 576은 QKᵀ에서, 512는 PV에서 head 하나가 토큰 하나에 대해 하는 곱셈 수입니다. × 2는 곱셈과 덧셈을 FLOP 2개로 센 것입니다.

그러나 H800은 `float8_e4m3`를 `bfloat16`으로 바로 변환할 수 없습니다. 그래서 토큰 하나의 KV cache를 역양자화하려면 다음 단계가 필요합니다.

1. `float8_e4m3` → `half` 변환
2. `half` → `float32` 변환
3. `float32` → `bfloat16` 변환
4. 변환된 `bfloat16` 값에 `float32` scale factor 곱하기

[NVIDIA 문서](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#throughput-of-native-arithmetic-instructions)에 따르면 토큰 하나를 역양자화하는 데 최소 $(\frac{1}{64} + \frac{1}{64} + \frac{1}{16} + \frac{1}{256}) \times 512 \approx 50$ 사이클이 듭니다! MMA 연산에 필요한 34 사이클보다 훨씬 많으므로, 이 커널은 **역양자화 병목(dequantization-bound)** 입니다. 이 문제를 그대로 두면 역양자화가 성능 병목이 되어, 강력한 Tensor Core를 제대로 쓰지 못합니다.

> **역주:** 분수 4개는 위 4단계에 하나씩 대응하며, 값 1개를 처리하는 데 SM이 쓰는 사이클입니다(NVIDIA 문서의 "SM당 사이클당 처리량"의 역수). 여기에 값 개수 512를 곱해 토큰 하나의 사이클을 구합니다.

## Crossover

계속하기 전에 중요한 사실 하나를 짚고 가겠습니다. MQA이므로, 같은 query 토큰 안의 모든 query head는 같은 key head를 봅니다.

DeepSeek-V3.2의 query head는 모두 128개이고, CTA 하나는 query head 64개를 맡는다는 점을 떠올려 보세요. 서로 다른 query head 묶음을 처리하는 CTA 두 개가 역양자화한 K/V 값을 "공유"할 수 있다면, CTA마다 KV cache의 **절반**만 역양자화하면 됩니다. 아주 좋은 일이죠! 이 방법을 "crossover"라고 부릅니다. 감수분열([Meiosis](https://en.wikipedia.org/wiki/Meiosis)) 중 일어나는 염색체 교차([Chromosomal crossover](https://en.wikipedia.org/wiki/Chromosomal_crossover))에서 아이디어를 얻었기 때문입니다.

다음 질문은 이것을 CUDA로 어떻게 구현하느냐입니다. NVIDIA Hopper 아키텍처 이전에는 CTA 사이에 데이터를 주고받으려면 global memory나 L2 cache를 거쳐야 했는데, 둘 다 느립니다. 하지만 강력한 Distributed Shared Memory가 새 해법이 되었습니다.

## 해결책: Distributed Shared Memory

Distributed Shared Memory(DSM)는 Hopper 아키텍처에서 CTA Cluster(thread block cluster)와 함께 새로 도입된 기능입니다. 같은 cluster 안의 CTA들은 서로의 shared memory에 직접 접근할 수 있습니다. 자세한 내용은 [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)를 참고하세요.

사용 방법은 다음과 같습니다. CTA를 크기 2인 cluster로 실행합니다. cluster 안의 각 CTA는 같은 query 토큰의 query head 64개를 맡습니다. 각 CTA는 다음 단계를 수행합니다.

1. 양자화된 K/V의 *절반*을 global memory에서 읽습니다. 성능을 높이려고 폭 128비트의 넓은 `__ldg` load를 씁니다.
2. 자기가 맡은 절반을 CUDA Core에서 역양자화합니다.
3. 역양자화한 K/V를 자기 shared memory에 저장합니다.
4. 동시에 `st.async`로, 역양자화한 K/V를 cluster 안 다른 CTA의 shared memory에도 씁니다.

이 작업들 사이의 동기화에는 CTA Cluster에서 쓸 수 있는 또 하나의 강력한 프로그래밍 기본 요소인 [cluster transaction barrier](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)를 씁니다. 데이터 교환이 끝나면 각 CTA는 역양자화된 K와 V 값 *전체*를 자기 shared memory에 갖게 되고, 이를 써서 MMA 연산을 합니다.

> **역주:** CTA마다 역양자화하는 양이 절반이 되므로, 토큰 하나당 역양자화 사이클은 약 50에서 25로 줄어 MMA의 34보다 작아집니다. 원문에는 이 계산이 직접 적혀 있지 않습니다.

## 성능

이 기법들로 H800 SXM5 GPU에서 계산 병목(compute-bound) 설정(batch_size=128, num_heads=128, s_q=2, topk=2048)으로 410 TFLOPS를 달성했습니다. crossover 기법이 없던 이전 FP8 sparse 디코딩 커널의 250 TFLOPS보다 크게 향상된 수치입니다.

이 수치는 이전 `bfloat16` dense 디코딩 커널의 최고치 640 TFLOPS보다는 여전히 낮습니다. 한 가지 이유는 이것이 **sparse** 커널이고 topk가 2048밖에 안 된다는 점입니다. topk가 작으면, 긴 문맥으로 dense 디코딩할 때보다 커널의 prologue와 epilogue가 차지하는 오버헤드 비중이 커집니다. topk를 32768처럼 더 크게 잡으면 이 커널은 최대 460 TFLOPS까지 냅니다.

> **역주:** prologue는 커널 시작 부분(초기화, 첫 데이터 읽기), epilogue는 마무리 부분(결과 정리와 쓰기)입니다. topk가 작으면 본 계산 시간이 짧아서 이 두 부분의 비중이 커집니다.

다른 관점에서 보면, 위 설정에서 이 커널의 실행 시간은 시퀀스 길이가 약 3000일 때의 dense 디코딩 커널과 비슷합니다. 시퀀스 길이가 3000을 넘으면 새 커널의 성능 이점은 더 커집니다. 이는 DeepSeek Sparse Attention 알고리즘이 효과적이라는 점도 보여 줍니다.

---

<sub>이 글을 기본 개념부터 문단별로 풀어 쓴 공부 자료는 [flashmla-sparse-deep-dive-study-claude.md](flashmla-sparse-deep-dive-study-claude.md)에 있습니다. 그림과 코드로 풀어 쓴 해설은 [sparse-kv-gpu-study-claude.md](sparse-kv-gpu-study-claude.md) 2.4절(crossover)과 3장(병목 분석)에 있습니다.</sub>
