# attention 계산 — 계산이 시간을 정하고, Ascend 910C만 중간 결과가 메모리를 거침

<sub>[목록](README.md) · [1 투영](01-projection.md) · [2 색인 점수](02-index-score.md) · [3 top-k 선택](03-topk.md) · [4 고른 KV 읽기](04-kv-gather.md) · **5 attention 계산**</sub>

<sub>기준: DSA (DeepSeek-V3.2) · decode 1스텝 · 층 1개 · 쿼리 1개 · 문맥 128K (고른 행 2,048개 · q head 128개) · 2026-12-29</sub>

> **요약**
>
> - **고른 KV 읽기가 모아 온 행으로 QKᵀ → softmax → PV를 계산함**
>   - q head 128개가 같은 행을 함께 써서 읽은 양에 비해 계산이 많음. 그래서 계산이 시간을 정함
> - **행렬 유닛과 벡터 유닛의 위치, 나눠 맡기와 합치기가 시간을 정함**
> - **GPU · TPU · Trainium2는 칩 안에서 끝나고, Ascend 910C는 타일마다 점수와 확률이 메모리를 오감**
>   - Ascend 950은 중간 결과를 칩 안에 둬서, decode에서 계산 속도 상한의 83%를 냄

## 1. 하는 일 — Q와 출력은 칩에 두고, 가져온 타일마다 계산함

![attention 계산 — 하는 일](../figures-claude/x08-op-attn.png)

- **타일마다 QKᵀ(행렬) → softmax(벡터) → PV(행렬)를 계산함**
  - Q와 출력 누적값은 칩에 두고, 모든 타일을 마친 뒤 출력을 1번 씀
- **계산이 시간을 정함**
  - KV 1 B마다 계산이 약 425번 필요한데, HBM 디바이스는 1 B를 읽는 동안 230 ~ 313번 계산함
  - KV는 FP8로 저장하지만, BF16으로 바꿔 계산함 (FlashMLA)
- **softmax가 고른 행 전체에 걸쳐 있어서, 여러 코어에 나누면 마지막에 합쳐야 함**

<details>
<summary>타일마다 softmax 하는 방법 (online softmax)</summary>

- **softmax는 원래 점수 전체의 최댓값과 합이 필요함**
  - 타일마다 지금까지의 최댓값과 합을 고치고 출력 누적값을 그만큼 다시 맞추면, 타일 단위로 끝낼 수 있음
- **나눠 계산할 때도 같은 방법으로 합침**
  - 코어마다 부분 출력과 최댓값 · 합을 남기면, 합치는 단계가 이 값으로 출력 1개를 만듦

</details>

## 2. 처리 시간에 영향을 주는 요소

- **A. 행렬 유닛과 벡터 유닛이 같은 코어에 있으면, 점수와 확률이 칩 안에서 넘어감**

  ![행렬 ↔ 벡터 유닛의 위치](../figures-claude/p2c-units.png)

  - 다른 코어에 있으면 타일마다 메모리에 썼다가 다시 읽음
- **B. 쿼리가 적으면 여러 코어에 나눌수록 빨리 끝나지만, 합치는 단계가 더해짐**

  ![나눠 맡기 · 합치기](../figures-claude/p5b-split.png)

  - 나누지 않으면 코어 1개만 일하고 나머지는 쉼. 쿼리가 코어 수보다 많으면 나눌 필요가 없음

## 3. 디바이스별 차이 — 대부분 칩 안에서 끝나고, Ascend 910C만 메모리를 거침

![attention 계산 — 디바이스별 차이](../figures-claude/x03-attn.png)

<sub>KV를 BF16으로 바꿔 계산해서, FP8 행렬곱이 없는 디바이스도 여기서는 차이가 작음 (FP8 차이는 투영 · 색인 점수에서 큼)</sub>

- **GPU · TPU · Trainium2는 QKᵀ → softmax → PV가 한 코어 안에서 이어짐**
- **Ascend 910C는 타일마다 점수와 확률이 메모리를 오감**
  - 학습용 sparse attention 커널(역전파)을 재 보니, 벡터 계산은 약 9.5%이고 메모리 읽기 · 쓰기가 약 55%, 스칼라 일이 약 15%였음
- **쿼리가 적으면 코어가 여러 개인 디바이스는 모두 나눠 맡고 합침 (B)**
  - GPU B200의 FlashMLA는 쿼리 1개(64행 타일 32개)를 SM 32개에 나눠서, 타일 1개와 합치기만큼만 걸림
- **Groq LPU도 계산이 시간을 정하지만, 용량이 먼저 문제임**
  - SRAM이 빨라서, 1 B를 읽는 동안 계산은 2.4번만 함
- **HBM 밖 메모리는 계산이 GPU와 같고, 전체 시간은 고른 KV 읽기가 정함**

<details>
<summary>GPU의 FlashMLA가 일을 나누는 방법</summary>

- **SM마다 같은 양의 일을 줌**
  - 타일 수에 쿼리마다 드는 고정 일(타일 5개분)을 더한 뒤 SM 수로 나눔. 그래서 쿼리가 SM 수(148)보다 적으면 쿼리 1개를 여러 SM이 나눠 맡음
- **head 128개는 64개씩 나눠 계산함**
  - head 128개의 출력 누적값(FP32)은 256 KB라서, SM 1개 안의 가장 빠른 저장 공간(256 KB)을 다 씀
  - H800은 SM 2개가 64개씩 동시에 맡고, B200용 FlashMLA는 64개씩 커널을 2번 실행함

</details>

## 4. 비효율을 줄이는 방법 — 중간 결과를 칩 안에 두거나, 유닛을 놀리지 않게 배치를 바꿈

- **Ascend 950은 확률을 행렬 · 벡터 유닛이 함께 쓰는 칩 안 버퍼(L1)에 둬서 메모리 왕복을 없앰**
  - DeepSeek이 공개한 Ascend용 FlashMLA는 decode에서 계산 속도 상한의 83%(360 TFLOPS)를 냄 (950 · DeepSeek V4.1 · prefill은 95%)
- **다른 디바이스는 배치를 바꾸거나 커널을 합쳐 메모리 왕복을 줄임**

| 디바이스 · 구현 | 하는 일 | 공개된 효과 |
|---|---|---|
| Trainium · AWS NKI | 칩마다 head가 1개라 원래 배치로는 버퍼 1줄만 씀. 점수를 키 방향으로 128줄에 펼쳐 softmax를 128줄 폭으로 돌림 | 521.5 → 402.2 µs (이 커널에서 가장 큰 개선) |
| Trainium · AWS NKI | 투영(QKV)과 attention 계산을 한 커널로 합쳐, 쿼리를 칩 안에 둠 | 385.8 → 340.2 µs |
| Ascend 950 · vllm-ascend | 고른 KV 읽기 · 불러오기 · 행렬곱 · softmax를 단계별로 겹쳐 돌리고, 고른 KV를 둘 자리를 3개 둠 | 공개된 단독 수치 없음 |

<sub>AWS 수치는 커널 주석의 값 (시험 크기 · 하드웨어 표기 없음)</sub>

## 출처

| 출처 | 쓴 내용 |
|---|---|
| GPU: [FlashMLA sparse 설계 문서][fm-sparse] · [FlashMLA B200 decode 커널][fm-b200] · [FlashMLA 나눠 맡기][fm-dispatch] | FP8 → BF16 변환 · online softmax · SM 32개에 나누기 · 고정 일 타일 5개분 · head 64개씩 |
| Ascend: [CANN 분리 구조][cann-arch] · [SLAI T-Rex 논문][trex] · [FlashMLA Ascend 설계 글][fmla-asc] · [sparse MLA 설계 문서][sfmla] | 행렬 · 벡터 코어 분리 · 학습 프로파일 · 950 칩 안 L1 · 83% · 단계별 겹치기 |
| Trainium: [MLA decode 커널 문서][trn-mla] · [DSA decode 커널 코드][trn-dsa] · [투영 + attention 합친 커널][trn-blk] | 128줄 폭 softmax · 521.5 → 402.2 µs · 385.8 → 340.2 µs |
| Groq: [Hot Chips 34 발표][hc34] | 계산 속도 · SRAM 대역폭 |

[fm-sparse]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md
[fm-b200]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm100/decode/sparse/head64/kernel.cuh#L567-L720
[fm-dispatch]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/api/sparse_decode.cpp#L125-L172
[cann-arch]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/82RC1/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html
[trex]: https://arxiv.org/html/2607.20145v1
[fmla-asc]: https://github.com/deepseek-ai/FlashMLA/blob/main/docs/20260930-ascend-prefill-deep-dive-zh.md
[sfmla]: https://github.com/vllm-project/vllm-ascend/blob/main/csrc/attention/sparse_flash_mla_vllm/docs/design.md
[trn-mla]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/library/api/mla-decode-attention.html
[trn-dsa]: https://github.com/aws-neuron/nki-library/blob/2.34/src/nkilib_src/nkilib/experimental/deepseek_v32/mla_decode_attention/mla_decode_attention.py
[trn-blk]: https://github.com/aws-neuron/nki-library/blob/2.34/src/nkilib_src/nkilib/experimental/deepseek_v32/mla_attention_block_gather_decode/mla_attention_block_gather_decode.py
[hc34]: https://hc34.hotchips.org/assets/program/conference/day2/Machine%20Learning/HotChips34%20-%20Groq%20-%20Abts%20-%20final.pdf
