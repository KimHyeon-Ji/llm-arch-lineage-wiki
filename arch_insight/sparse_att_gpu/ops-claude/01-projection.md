# 투영 · 출력 투영 — 가중치를 이어서 읽는 행렬곱이라 디바이스 차이가 작음

<sub>[목록](README.md) · **1 투영** · [2 색인 점수](02-index-score.md) · [3 top-k 선택](03-topk.md) · [4 고른 KV 읽기](04-kv-gather.md) · [5 attention 계산](05-attention.md)</sub>

<sub>기준: DSA (DeepSeek-V3.2) · decode 1스텝 · 층 1개 · 쿼리 1개 · 문맥 128K · 2026-12-29</sub>

> **요약**
>
> - **가중치를 끝까지 읽는 시간이 투영의 시간을 정함**
>   - sparse여도 dense와 같은 계산이고, 문맥 길이와 상관없음
> - **쿼리가 많을수록 같은 가중치 읽기로 더 많은 일을 함**
>   - 쿼리가 약 100 ~ 300개를 넘으면 계산이 시간을 정함
> - **디바이스 차이는 메모리 속도만큼만 남**

## 1. 하는 일 — 가중치를 읽어 쿼리와 새 행을 만듦

![투영](../figures-claude/p1-op-proj.png)

- **투영은 이번 토큰의 입력에 가중치를 곱해 쿼리 2개와 새 행 2개를 만듦**
  - 쿼리 q는 attention 계산이, 색인 q는 색인 점수가 씀
  - 새 KV 행(656 B)과 새 색인 키 행(132 B)은 메모리의 KV cache와 색인 키 끝에 붙여 씀
- **출력 투영은 attention 계산의 출력을 모델 차원으로 되돌림**
  - 읽는 가중치(134 MB)만 다르고, 하드웨어가 하는 일은 투영과 같음
- **토큰마다 따로 계산해서, 여러 코어에 나눠도 합칠 일이 없음**

## 2. 처리 시간에 영향을 주는 요소 — 메모리 속도와 함께 계산하는 쿼리 수

- **가중치 읽기 시간은 메모리 속도가 정함**
  - 가중치는 붙은 주소에 있어서, 어느 디바이스든 메모리 속도를 거의 다 씀. 그래서 코어 수나 최소 읽기 단위의 영향이 작음
- **쿼리가 많을수록 쿼리 1개에 드는 시간이 줄어듦**
  - 한 번 읽은 가중치로 여러 쿼리를 함께 계산함. 가중치 1 B마다 계산이 약 2번 × 쿼리 수라서, 쿼리가 많아지면 계산이 시간을 정함
- **가중치 형식이 작을수록 읽는 양이 줄어듦**
  - FP8 가중치는 1 B, BF16은 2 B임

## 3. 디바이스별 차이 — 메모리 속도에 비례하고, Groq LPU만 계산이 정함

![투영 — 디바이스별 차이](../figures-claude/p1-devices.png)

- **쿼리가 적으면 시간은 메모리 속도에 반비례함**
  - TPU는 GPU와 비슷하고, Ascend 910C · Trainium2는 약 2.5 ~ 2.8배 걸림
- **쿼리가 많으면 계산 속도가 차이를 냄**
  - BF16으로 계산하면 쿼리 약 115 ~ 155개부터 계산이 시간을 정함. FP8로 계산하면 이 경계가 약 2배임
  - FP8 행렬곱이 없는 디바이스는 다른 형식으로 계산함 (Ascend 910C는 INT8, Groq 1세대는 FP16)
- **Groq LPU는 읽기보다 칩 수가 문제임**
  - 쿼리 몇 개부터 계산이 시간을 정함. 가중치를 SRAM(칩 1개에 230 MB)에 다 담아야 해서, 여러 칩에 나눠 담음

<sub>메모리 속도 · 계산 속도는 공개 스펙 (Ascend 910C 메모리 속도는 910B 다이 2개로 추정) · 오른쪽 막대 = 계산 속도 (BF16, Groq는 FP16) ÷ 메모리 속도 ÷ 2 (FP8 가중치 1 B마다 쿼리 1개에 계산 2번)</sub>

## 4. 비효율을 줄이는 방법 — 쿼리를 모으거나 커널을 합침

- **쿼리를 많이 모아 함께 계산하면, 같은 가중치 읽기로 더 많은 쿼리를 처리함**
- **투영과 attention 계산을 한 커널로 합치면, 만든 쿼리를 메모리에 쓰지 않고 칩 안에 둠**
  - Trainium AWS NKI 커널: 385.8 → 340.2 µs (커널 주석의 값) → [5. attention 계산](05-attention.md)

## 출처

| 출처 | 쓴 내용 |
|---|---|
| DeepSeek-V3.2 config · [공식 inference 코드][v32] | 가중치 크기 · 새 행 크기 |
| 디바이스 스펙: [Ironwood][tpu7x] · [CloudMatrix384 논문][cm384] · [Trainium2][trn2] · [Groq Hot Chips 34][hc34] | 메모리 속도 · 계산 속도 · FP8 지원 |
| [Trainium 투영 + attention 합친 커널][trn-blk] | 385.8 → 340.2 µs |

[v32]: https://github.com/deepseek-ai/DeepSeek-V3.2-Exp
[tpu7x]: https://docs.cloud.google.com/tpu/docs/tpu7x
[cm384]: https://arxiv.org/html/2506.12708v3
[trn2]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/arch/neuron-hardware/trainium2.html
[hc34]: https://hc34.hotchips.org/assets/program/conference/day2/Machine%20Learning/HotChips34%20-%20Groq%20-%20Abts%20-%20final.pdf
[trn-blk]: https://github.com/aws-neuron/nki-library/blob/2.34/src/nkilib_src/nkilib/experimental/deepseek_v32/mla_attention_block_gather_decode/mla_attention_block_gather_decode.py
