# 색인 점수 — 색인 키 전체를 이어서 읽는 행렬곱이라 디바이스 차이가 작음

<sub>[목록](README.md) · [1 투영](01-projection.md) · **2 색인 점수** · [3 top-k 선택](03-topk.md) · [4 고른 KV 읽기](04-kv-gather.md) · [5 attention 계산](05-attention.md)</sub>

<sub>기준: DSA (DeepSeek-V3.2) · decode 1스텝 · 층 1개 · 쿼리 1개 · 문맥 128K · 2026-12-29</sub>

> **요약**
>
> - **색인 키 전체를 읽는 시간이 색인 점수의 시간을 정함**
>   - 고르기 전이라 전체를 읽어야 해서, 문맥이 길수록 길어짐
> - **여러 코어가 나눠 읽고 읽기와 계산을 겹치면, 메모리 속도를 다 씀**
> - **어느 디바이스에서나 비슷하고, 메모리 속도만큼 차이가 남**
>   - Ascend는 행렬 코어가 head별 점수를 합치는 일까지 맡음

## 1. 하는 일 — 색인 키를 이어서 읽어, 토큰마다 점수 1개를 만듦

![색인 점수](../figures-claude/p2-op-index.png)

- **행렬 유닛이 색인 q와 색인 키 타일을 곱해 head별 점수를 만듦**
  - 색인 q(head 64개)는 칩에 두고, 색인 키를 타일로 나눠 끝까지 읽음
- **벡터 유닛이 head별 점수를 합쳐, 토큰마다 점수 1개로 줄임**
  - ReLU와 head 가중치를 적용한 뒤 더하고, 점수 131,072개(0.5 MB)만 메모리에 씀
- **색인 키 행(132 B)은 KV 행(656 B)의 약 1/5임**
  - 이 작은 키만 읽어서 중요한 토큰을 고름
- **토큰마다 점수가 따로 나와서, 여러 코어에 나눠도 합칠 일이 없음**

## 2. 처리 시간에 영향을 주는 요소 — 읽기를 쉬지 않게 하는 것이 핵심임

- **A. 나눠 읽는 코어가 많을수록 메모리 속도를 다 씀**
  - 코어 1개가 동시에 보내는 읽기 요청에는 한도가 있어서, 일부 코어만 읽으면 메모리 속도를 다 못 씀
- **B. 다음 타일 읽기와 지금 타일 계산을 겹치면, 긴 쪽 시간만 걸림**

  ![다음 타일 읽기와 겹치기](../figures-claude/p2b-overlap.png)

- **C. 행렬 유닛과 벡터 유닛이 같은 코어에 있으면, head별 점수가 칩 안에서 넘어감**

  ![행렬 ↔ 벡터 유닛의 위치](../figures-claude/p2c-units.png)

  - 다른 코어에 있으면 중간 결과를 메모리에 썼다가 다시 읽음

## 3. 디바이스별 차이 — 메모리 속도만큼 차이가 나고, Ascend는 계산 순서를 바꿈

![색인 점수 — 디바이스별 차이](../figures-claude/p2-devices.png)

- **HBM 디바이스는 모두 읽기가 시간을 정해서, 메모리 속도만큼 차이가 남**
  - 색인 키 1 B마다 계산은 약 124번이고, HBM 디바이스는 1 B를 읽는 동안 230 ~ 313번 계산함 (BF16)
  - GPU는 SM 148개가 구간을 나눠 읽고(SM마다 약 900행), 읽기와 곱하기를 겹침
- **Ascend 910C는 행렬 코어가 head 합까지 끝내고 점수 1개만 넘김**
  - head별 점수(토큰마다 64개)를 벡터 코어로 그대로 넘기면 메모리 왕복이 크게 늘기 때문임
  - 이 점수는 벡터 코어가 다시 읽어 top-k를 고름 → [3. top-k 선택](03-topk.md)
- **색인 점수보다 뒤의 top-k 선택이 더 오래 걸리기 쉬움**
  - GPU에서 쿼리 1개의 top-k 선택은 색인 점수의 약 30배임

<sub>GPU 시간은 DeepGEMM 커널 기준 · 막대 = 공개 스펙의 메모리 속도 비율 (Ascend 910C는 추정) · Ascend 910C는 FP8이 없어 INT8로 계산함</sub>

## 4. 비효율을 줄이는 방법 — 모델 설계로 읽는 색인 키를 줄임

- **고르는 층을 줄이면 색인 점수도 그만큼 줄어듦**
  - GLM-5.2는 78층 중 21층에서만 고르고 나머지는 앞 층의 선택을 다시 써서, 색인 점수와 top-k 선택이 약 1/4임
  - 모델이 그렇게 학습되어 있어야 함 (DeepSeek-V3.2는 층마다 고름)
- **여러 토큰이 색인 키 1개를 같이 쓰면 읽는 양이 줄어듦**
  - CSA(DeepSeek-V4)는 4토큰을 압축한 행마다 색인 키 1개를 둬서, 색인 키를 1/4만 읽음

## 출처

| 출처 | 쓴 내용 |
|---|---|
| DeepSeek-V3.2 config · [공식 inference 코드][v32] | 색인 점수 식 · 색인 키 형식 · head 64개 |
| [DeepGEMM 색인 점수 커널][dg-mqa] | GPU에서 SM이 구간을 나누는 방법 · 읽기와 곱하기 겹치기 |
| Ascend: [CANN 분리 구조][cann-arch] · [Quant Lightning Indexer][qli] | 행렬 · 벡터 코어 분리 · INT8 · head 합은 행렬 코어 |
| 모델: [GLM-5 (MaxText)][glm5] · [DeepSeek-V4][v4] | 고르는 층 수 · CSA 색인 키 |

[v32]: https://github.com/deepseek-ai/DeepSeek-V3.2-Exp
[dg-mqa]: https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/jit_kernels/impls/sm100_mqa_logits.hpp#L15-L17
[cann-arch]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/82RC1/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html
[qli]: https://github.com/vllm-project/vllm-ascend/blob/main/csrc/attention/quant_lightning_indexer_v2/README.md
[glm5]: https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/models/glm5.md
[v4]: https://arxiv.org/abs/2606.19348
