# top-k 선택 — 고르는 방법과 맡는 유닛에 따라 디바이스 차이가 큼

<sub>[목록](README.md) · [1 투영](01-projection.md) · [2 색인 점수](02-index-score.md) · **3 top-k 선택** · [4 고른 KV 읽기](04-kv-gather.md) · [5 attention 계산](05-attention.md)</sub>

<sub>기준: DSA (DeepSeek-V3.2) · decode 1스텝 · 층 1개 · 쿼리 1개 · 문맥 128K (후보 131,072개 → 2,048개) · 2026-12-29</sub>

> **요약**
>
> - **점수 131,072개에서 큰 2,048개의 위치를 고름**
>   - 비교라서 행렬 유닛을 못 쓰고, 이 시간은 전체 시간에 그대로 더해짐
> - **고르는 방법 · 맡는 유닛 · 한 번에 다루는 후보 수가 시간을 정함**
> - **GPU는 세서 빨리 고르고, TPU · Ascend는 정렬이라 오래 걸림**
>   - 쿼리 1개에 GPU 약 76 µs, Trainium2 약 110 µs (계산값), TPU 약 1.3 ms (색인 점수 포함)
> - **공개 구현은 근사 선택 · 전용 유닛 · 고르는 층 줄이기로 시간을 줄임**

## 1. 하는 일 — 점수를 모두 보고, 큰 2,048개의 위치를 고름

![top-k 선택 — 하는 일](../figures-claude/x06-op-topk.png)

- **비교를 차례로 반복하는 시간이 top-k 선택의 시간을 정함**
  - 읽는 점수는 0.5 MB로 작지만, 행렬 유닛을 못 써서 색인 점수보다 오래 걸리기 쉬움. 결과는 위치 2,048개(8 KB)임
- **전체를 봐야 고를 수 있어서, 여러 코어에 나누기 어려움**
  - 나눠 고르면 모아서 한 번 더 골라야 함. 그래서 쿼리 1개를 코어 1개가 맡는 경우가 많음
- **앞뒤 연산과 겹치지 못함**
  - 색인 점수가 끝나야 시작하고, 고른 KV 읽기는 top-k 선택이 끝나야 시작함

## 2. 처리 시간에 영향을 주는 요소

- **A. 세서 고르면 점수를 몇 번만 훑지만, 정렬하면 비교를 여러 단계 반복함**

  ![고르는 방법](../figures-claude/p3a-select.png)

  - 세기는 앞자리로 칸을 나눠 개수를 세고, k개에 닿는 경계 칸만 다시 셈. 일이 후보 수에 비례함
  - 정렬은 둘씩 비교해 줄 세운 뒤 앞에서 k개를 가져감. 후보가 늘수록 비교 단계도 늘어남
  - top-k 전용 명령도 일이 후보 수에 비례함

  <details>
  <summary>세기 예시 — 점수 16개에서 큰 4개 고르기</summary>

  ![세기 예시](../figures-claude/t06b-topk-example.png)

  - 점수마다 앞자리 칸의 개수에 1을 더해서, 1번 훑으면 칸마다 개수가 나옴
  - 큰 칸부터 개수를 더해 4개에 닿는 칸(7xx)을 찾음. 그보다 큰 칸은 고르고, 작은 칸은 버림
  - 경계 칸만 다음 자리로 다시 세서 남은 2개를 채움. GPU는 칸 2,048개(2진수 11자리)로 같은 일을 함

  </details>

- **B. 넓은 유닛이 top-k 선택만 맡을수록 빨리 끝남**
  - 점수가 메모리를 한 번 더 거치거나, 다른 일과 유닛을 나눠 쓰면 그만큼 기다림
- **C. 한 번에 다루는 후보가 많을수록 한 번에 고름**

  ![한 번에 다루는 후보 수](../figures-claude/p3c-candidates.png)

  - 한도가 작으면 나눠 고른 뒤, 남은 후보에서 한 번 더 고름

## 3. 디바이스별 차이 — GPU는 세서 빨리 고르고, TPU · Ascend는 정렬이라 오래 걸림

![top-k 선택 — 디바이스별 차이](../figures-claude/p3-devices.png)

- **쿼리 1개에 GPU 약 76 µs, Trainium2 약 110 µs (계산값), TPU 약 1.3 ms (색인 점수 포함)가 걸림**
  - Ascend 910C · Groq LPU는 공개된 시간이 없고, HBM 밖 메모리는 GPU와 같음

### 3.1 A. 고르는 방법 — GPU는 세고, TPU · Ascend는 정렬함

![top-k 선택 A 고르는 방법](../figures-claude/x24-topk-a.png)

- **GPU는 많아야 4번 훑어서 고름**
- **TPU는 정확한 top-k가 전체 정렬로 돌아서 약 1.3 ms가 걸림**
  - 색인 점수 포함이고 대부분 정렬 시간임 (GLM-5.2 크기)
- **Trainium2는 전용 명령이 점수 1개에 4 cycle씩 씀**
- **Groq LPU는 공개 자료에 정렬 명령이 없어서, 다른 명령을 엮어야 함 (추정)**

### 3.2 B. 맡는 유닛 — Ascend는 점수가 메모리를 한 번 더 거치고, Trainium2는 유닛을 나눠 씀

![top-k 선택 B 맡는 유닛](../figures-claude/x25-topk-b.png)

- **GPU는 SM 1개의 스레드 512개가 256개씩 나눠 셈**
  - 메모리 속도는 8% 정도만 씀. 반복과 스레드끼리 기다리는 시간이 시간을 정해서, 색인 점수의 약 30배가 걸림
- **TPU는 TensorCore의 벡터 유닛이 정렬함**
  - 정렬 전용 유닛(SparseCore)에 맡기는 공개 구현도 있음 (4장)
- **Ascend 910C는 행렬 코어가 메모리에 쓴 점수를 벡터 코어가 다시 읽어 정렬함**
- **Trainium2는 GpSimd(코어 8개)가 top-k와 고른 KV 읽기의 복사 명령을 모두 맡음**
  - 그래서 한쪽이 길어지면 다른 쪽이 기다림

### 3.3 C. 한 번에 다루는 후보 수 — Ascend · Trainium2는 나눠 고른 뒤 합침

![top-k 선택 C 한 번에 다루는 후보 수](../figures-claude/x26-topk-c.png)

<sub>맨 아래 회색 줄 = 공개 구현의 대응 (4장)</sub>

- **GPU는 후보 131,072개를 한 번에 셈**
  - 칸별 개수만 버퍼에 두면 돼서, 나눠 고르거나 합칠 일이 없음
- **Ascend 910C는 구간마다 정렬한 뒤 합침**
  - k는 2,048까지이고 입력은 INT8만 받음 (950은 k 8,192와 FP8을 지원함)
- **Trainium2는 명령 1개에 6.5만 개 미만만 넣을 수 있어서, 두 번에 나눠 고름**
  - 8묶음으로 나눠 고르고(약 56 µs), 남은 16,384개에서 한 번 더 고름(약 56 µs). 합쳐 약 110 µs임 (계산값)

<details>
<summary>시간을 어림하는 식</summary>

- **GPU B200**: 14 µs + 0.47 ns × 후보 수 (128K → 약 76 µs)
- **Trainium2**: 단계마다 (4 × 묶음의 후보 수 + k) cycle ÷ 1.2 GHz. 128K는 2단계 (16,384개씩 8묶음 → 16,384개)
- **TPU Ironwood**: 공개된 식 없음 (정렬 기반 · 128K 쿼리 1개에 약 1.3 ms, SparseCore면 약 0.23 ms · 색인 점수 포함)

</details>

## 4. 비효율을 줄이는 방법 — 정렬을 피하거나, 다른 유닛에 맡기거나, 고르는 횟수를 줄임

| 디바이스 · 구현 | 하는 일 | 줄이는 요소 | 공개된 효과 |
|---|---|---|---|
| TPU · sglang-jax (기본) | 후보를 근사로 넉넉히 추린 뒤, 그 안에서만 정확히 고름 (근사) | A 고르는 방법 | 1.35 → 0.35 ms · 정확한 top-k와 88 ~ 95% 겹침 |
| TPU · sglang-jax 옵션 | SparseCore가 자릿수별로 세서 고름 (정확) | A · B 맡는 유닛 | 색인 점수 + top-k: 1.31 → 0.23 ms |
| TPU · sglang-jax 옵션 | 페이지마다 가장 큰 점수로 페이지를 바로 고름 (근사) | C 후보 수 | 후보 131,072개 → 2,048개 (64토큰 페이지) |
| Ascend · vllm-ascend | 8토큰 블록마다 가장 큰 점수로 먼저 추리고, 여러 층이 후보를 같이 씀 (근사) | C · 고르는 횟수 | 개발 중 (성능 검증 전) |
| 모델 · GLM-5.2 | 78층 중 21층에서만 고르고, 나머지 57층은 앞 층의 선택을 다시 씀 | 고르는 횟수 | 색인 점수 · top-k 선택이 약 1/4로 줄어듦 |

<sub>TPU 수치는 Ironwood · 128K · GLM-5.2 크기 (색인 head 32개 · k 2,048) · 쿼리 1개 · 근사 top-k의 겹침은 무작위 데이터 88% (PR), 코드 주석 95% · SparseCore top-k는 점수가 8,192개 이상일 때만 씀</sub>

- **근사 방법과 고르는 층 줄이기는 모델 쪽 확인이 필요함**
  - 근사는 고르는 행이 정확한 top-k와 조금 다르고, 고르는 층 줄이기는 모델이 그렇게 학습되어 있어야 함
- **페이지째로 고르면, 고른 KV 읽기도 페이지째로 읽어서 함께 빨라짐** → [4. 고른 KV 읽기](04-kv-gather.md)

## 출처

| 출처 | 쓴 내용 |
|---|---|
| GPU: [vLLM top-k 커널][vl-topk] · [TensorRT-LLM top-k 블로그][b29] · [GVR 논문][gvr] | 칸 세기 (스레드 512개 · 최대 4번) · 시간 식 · 약 76 µs |
| TPU: [sglang-jax 근사 top-k][sgjax-ref] · [sglang-jax 페이지 선택][sgjax-be] · [sglang-jax SparseCore top-k PR][sgjax-sc] · [sglang-jax DSA PR][sgjax-pr] · [SparseCore][sc] | 정렬 약 1.3 ms · 근사 top-k · SparseCore top-k · 페이지 선택 |
| Ascend: [Quant Lightning Indexer][qli] · [indexer 2단계 top-k 설계][qli-2lv] · [CANN 분리 구조][cann-arch] | 정렬 · 병합 · k 제한 · INT8 · head 합은 행렬 코어 · 블록 단위 후보 |
| Trainium: [topk 명령][trn-topk] · [GLM top-k 커널][trn-gtk] · [NKI Trainium2 구조 가이드][trn-arch] | 4 cycle · 명령 1개의 후보 한도 · 나눠 고른 뒤 병합 · GpSimd 코어 8개 · 1.2 GHz |
| Groq: [Hot Chips 34 발표][hc34] · [ISC 2020 발표][groq20] | 명령 종류 |
| 모델: [GLM-5 (MaxText)][glm5] | 고르는 층 수 |

[vl-topk]: https://github.com/vllm-project/vllm/blob/df833f56604230b808bd8059426af1d1c206e9d6/csrc/attention/dsa/topk/top_k_per_row.cu#L16-L33
[b29]: https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog29_GVR_V2_Self_Sampling_Exact_TopK_for_Sparse_Attention.html
[gvr]: https://arxiv.org/abs/2604.22312
[sgjax-ref]: https://github.com/sgl-project/sglang-jax/blob/b3e3e16b2d3f0281a9e23f547cd4382f4a166eb6/python/sgl_jax/srt/kernels/dsa/ref.py#L202-L210
[sgjax-be]: https://github.com/sgl-project/sglang-jax/blob/b3e3e16b2d3f0281a9e23f547cd4382f4a166eb6/python/sgl_jax/srt/layers/attention/dsa_sparse_backend.py#L53-L57
[sgjax-sc]: https://github.com/sgl-project/sglang-jax/pull/1642
[sgjax-pr]: https://github.com/sgl-project/sglang-jax/pull/1478
[sc]: https://docs.jax.dev/en/latest/pallas/tpu/sparsecore.html
[qli]: https://github.com/vllm-project/vllm-ascend/blob/main/csrc/attention/quant_lightning_indexer_v2/README.md
[qli-2lv]: https://github.com/vllm-project/vllm-ascend/blob/main/csrc/attention/quant_lightning_indexer_v2/docs/qli_v2_two_level_topk_design.md
[cann-arch]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/82RC1/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html
[trn-topk]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.topk.html
[trn-gtk]: https://github.com/aws-neuron/nki-library/blob/2.34/src/nkilib_src/nkilib/experimental/mla/glm/glm_indexer_topk.py
[trn-arch]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/guides/architecture/trainium2_arch.html
[hc34]: https://hc34.hotchips.org/assets/program/conference/day2/Machine%20Learning/HotChips34%20-%20Groq%20-%20Abts%20-%20final.pdf
[groq20]: https://mlhardware.github.io/2020/groq.pdf
[glm5]: https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/models/glm5.md
