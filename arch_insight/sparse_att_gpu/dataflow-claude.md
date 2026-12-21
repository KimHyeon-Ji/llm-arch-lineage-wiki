# Sparse attention 데이터 흐름 — dense와 다른 점 · 병목 · 주의할 점

<sub>대상: DSA · CSA/HCA · MSA · MSA2 · QSA · 범위: decode 1스텝 · 층 1개 · 쿼리 토큰 1개 · 근거: 공개 커널 코드 · 논문 · 공개 실측 (직접 GPU 실측 없음) · DSA는 H800, 나머지는 B200 기준 · 2026-12-21</sub>

| **요약** |
|---|
| ① **dense와 다른 점:** 고르는 종류는 모두 attention 앞에 색인 점수 · top-k를 더하고, KV는 고른 것만 읽음. attention 계산 폭은 문맥과 관계없이 640 ~ 2,051열로 고정되고, 문맥에 비례하는 일은 색인 키 읽기와 top-k로 옮겨 감. HCA는 고르지 않고 압축 엔트리를 전부 읽음. 저장할 때 CSA · HCA는 KV를(4 · 128토큰 → 1), MSA2 · QSA는 색인 키를(4토큰 → 1) 압축함 (스텝마다 새 토큰 1개분이라 문맥과 관계없음) |
| ② **병목:** 짧은 문맥에서는 attention 커널이 정함. q head가 많은 DSA · CSA는 계산(변환 포함), 적은 MSA · QSA는 읽기가 병목임. 긴 문맥에서는 색인 키 읽기와 top-k가 attention보다 커짐 (LongCat 실측: 1M에서 attention 부분의 90%). 요청이 적으면 커널마다 남는 고정 시간이 정함 (attention 커널 1번 약 12 ~ 19 µs · top-k 약 14 µs) |
| ③ **주의할 점:** q head 수(TP 포함) · KV 형식과 변환 · 읽기 단위(토큰 / 블록) · top-k 시간 · 구현 경로(복사 여부 · 커널 수)에 따라 같은 알고리즘도 결과가 크게 달라짐 |

---

## 1. 공통 흐름 — 색인 점수 · top-k를 더하고, 고른 KV만 읽음

![종류별 읽기 형태](figures-claude/z01-shapes.png)

- **공통:** 색인 키 전부를 연속으로 읽어 점수를 내고(초록), top-k로 고른 KV만 흩어 읽음(파랑). 색인 점수 · top-k는 attention 앞의 별도 커널이라 시간이 그대로 더해짐
- **차이:** 고르는 단위(토큰 · 압축 엔트리 · 블록), 읽기 단위(288 B ~ 16 KiB), KV 1행을 같이 쓰는 q head 수(12 ~ 128개)가 다름
- **저장할 때 압축(⓪):** CSA · HCA는 KV를, MSA2 · QSA는 색인 키를 몇 토큰마다 1행으로 줄여 저장함. 스텝마다 새 토큰 1개분만 처리해 문맥과 관계없음. CSA · HCA · QSA는 별도 커널이라 요청이 적을 때 커널 고정 시간이 더해짐

| 단계 | dense | sparse | 문맥 T가 길어질 때 |
|---|---|---|---|
| ⓪ KV 저장 | 새 토큰 KV 1행 추가 | 새 토큰의 색인 키도 추가. CSA · HCA는 4 · 128토큰마다 가중합해 압축 엔트리 1행, MSA2 · QSA는 4토큰마다 색인 키 1행으로 압축 | 그대로 (스텝마다 새 토큰 1개분) |
| ① 쿼리 q | 입력 × W | 같음 | 그대로 |
| ② 색인 점수 | 없음 | 색인 q × 색인 키 T행 (행렬곱, CSA · MSA2 · QSA는 T/4행) · 색인 키를 모두 연속으로 읽음. 블록을 고르면 블록마다 점수 1개로 묶음 (MSA: 블록 안 최댓값) | T에 비례 |
| ③ top-k | 없음 | 점수 N개 중 k개의 위치를 고름 · 점수 배열을 약 6번 훑음 | 후보 수에 비례 + 고정 시간 |
| ④ KV 읽기 | T행 연속 읽기 | 고른 k행만 흩어 읽기. DSA · CSA는 계산 전에 FP8 · FP4 → BF16 변환 | 그대로 (k행 고정) |
| ⑤ attention | QK · softmax · PV를 T열로 계산 | 같은 식을 k열로 계산 | 그대로 |
| ⑥ 출력 투영 | 출력 × W | 같음 | 그대로 |

---

## 2. 종류별 데이터 흐름

### 2.1 DSA — 토큰을 골라 행 1개(656 B)씩 흩어 읽음

![행렬로 본 attention 연산 — Full MLA와 DSA](figures-claude/s01-matrix.png)

- **dense와 다른 점:** ②③을 더하고, ④에서 KV cache T행 대신 고른 2,048행만 읽음. ⑤의 점수 · 확률이 T열에서 2,048열로 고정됨. KV 행은 FP8 656 B(값 512 · scale 16 · RoPE 128)라 계산 전에 BF16으로 변환함
- **병목:** attention은 compute-bound임. head 128개가 행 1개를 같이 쓰고 변환이 더해져 계산이 읽기의 3.5배라, 흩어 읽기는 계산 뒤에 숨음. 문맥이 길면 색인 키(토큰당 132 B)를 모두 읽는 시간이 커져 128K에서 DSA 시간의 약 70%임 (추정)
- **주의할 점:** 실제 비용은 FP8 → BF16 변환임 (변환을 CTA 2개가 나눠 맡은 뒤 250 → 410 TFLOPS). GPU당 head가 78개보다 적으면(TP2 이상) 읽기가 더 길어질 수 있음. dense보다 빨라지는 문맥은 약 3,000토큰임

### 2.2 CSA · HCA — 저장할 때 압축하고, CSA는 그중에서 고름

![행렬로 본 attention 연산 — Full MLA · HCA · CSA](figures-claude/c01-matrix.png)

- **dense와 다른 점:** KV를 저장할 때 CSA는 4토큰, HCA는 128토큰을 엔트리 1개로 압축함 (⓪ 별도 커널: 토큰마다 투영 1번 + 4 · 128토큰마다 가중합). CSA는 색인 키도 따로 4토큰 → 1로 압축하고, 압축 엔트리 T/4개 중 512개를 고름. HCA는 고르지 않고 전부 읽음. 둘 다 압축하지 않은 최근 128행(창)을 점수 · PV에 같이 써서 계산 폭이 CSA 640열 · HCA T/128 + 128열임
- **병목:** attention은 compute-bound임 (head 64개 · FP8 · FP4 → BF16 변환 · 계산이 읽기의 3.0배). 복사 장치(TMA gather4)가 흩어진 행을 shared memory로 바로 모아 흩어 읽기 손해가 없음. 남는 비용은 별도 커널인 압축 · 색인 점수 · top-k임. 압축은 스텝마다 새 토큰 1개분이라 문맥과 관계없고, 색인 점수 · top-k는 문맥에 비례함
- **주의할 점:** 요청이 적으면 top-k가 dense attention만큼 걸림 (후보 1개 = 4토큰에 0.47 ns, dense가 4토큰을 계산하는 시간 0.51 ns). 그래서 층 사이 재사용 비율이 손익을 정함 (V4.1은 HCA를 없애고 38층 중 8층만 새로 선택). 행렬곱을 변환 없이 FP8로 하면 memory-bound로 바뀜

### 2.3 MSA · MSA2 — 블록을 골라 블록째 읽음

![행렬로 본 attention 연산 — GQA (dense) · MSA · MSA2](figures-claude/m01-matrix.png)

- **dense와 다른 점:** 토큰마다 색인 키(FP8 128 B)를 두고 블록 안 최댓값을 블록 점수로 씀. KV head 4개가 각자 128토큰 블록 16개(2,048토큰)를 골라 블록째(9 ~ 16 KiB) 읽음. MSA2는 head 128개가 KV 1개(K = V, 256폭 중 RoPE를 뺀 앞 192폭이 V)를 같이 쓰고, 16토큰 블록(4 KiB) 128개를 고름. 색인 키는 저장할 때 4토큰을 1개(FP4)로 줄임
- **병목:** MSA attention은 memory-bound(head 16개 · 읽기가 계산의 18배)지만, 블록이 커서 연속 읽기 수준으로 읽음. 1M decode 속도 향상(7.6배)이 읽는 양 감소(7.9배)와 거의 같음. 긴 문맥에서는 색인 키 읽기가 대부분임 (1M · 요청 64개에서 MSA 시간의 97% · 추정)
- **주의할 점:** 색인 키가 KV의 1/8이라 dense 대비 속도 향상이 8배를 넘지 못함. 추측 토큰(MTP)은 토큰마다 블록을 따로 골라 따로 읽음. MSA2는 KV를 SSD에 두고 HBM을 캐시로 씀 (적중률 91.5%)

### 2.4 QSA — 블록을 고르고 토큰 단위로 읽음

![행렬로 본 attention 연산 — GQA (dense) · QSA](figures-claude/q01-matrix.png)

- **dense와 다른 점:** 저장할 때 4토큰 키를 평균 → 정규화 → 위치 회전해 색인 키 1개(토큰당 64 B)로 만들고 (⓪ 별도 커널), 이것으로 4토큰 블록 512개를 고름. 선택 결과는 q head 24개 · KV head 2개가 같이 씀. 고른 KV는 토큰 1개 · KV head 1개의 K 또는 V(BF16 512 B)씩 읽음 (2,051행 = 2,048 + 채우는 중인 마지막 블록 최대 3행)
- **병목:** attention은 memory-bound(head 12개 · 읽기가 계산의 23배)라, 흩어 읽기의 HBM 효율이 곧 속도임. 쿼리가 많으면 74 ~ 78%임. 쿼리가 적으면 효율보다 커널 고정 시간(약 12 ~ 19 µs)이 시간을 정함 (쿼리 1개의 읽기는 0.3 ~ 0.6 µs)
- **주의할 점:** NVIDIA 기본 경로는 고른 KV를 새 버퍼에 복사한 뒤 dense 커널로 읽어 attention 시간이 2.2 ~ 2.9배임 (decode 1스텝 +13%). 요청이 적으면 커널 고정 시간과 top-k 때문에 dense보다 빨라지는 문맥이 약 92K ~ 200K로 늦어짐 (요청 64개는 약 3.5K · 추정)

---

## 3. 병목 정리 — 문맥 길이와 요청 수에 따라 옮겨 감

| 종류 | 읽는 양 (dense 대비) | attention 커널 | 흩어 읽기의 영향 | 긴 문맥에서 큰 비용 | 요청이 적을 때 커지는 비용 (공통: 커널 고정 시간) |
|---|---|---|---|---|---|
| DSA | 4K 40% · 128K 12% | compute-bound (변환) | 계산 뒤에 숨음 | 색인 키 읽기 (128K에서 약 70%) | 선택 단계 (배치 1에서 층마다 약 40 ~ 47 µs) |
| CSA | 8K 13.5% · 1M 5.7% (V4.0 형식 584 B) | compute-bound (변환) | 없음 (TMA gather4) | 색인 키 읽기 · top-k | top-k · 압축 커널 (층 사이 재사용이 손익을 정함) |
| HCA | 8K 2.3% · 1M 0.8% | compute-bound | 고르지 않음 (전부 연속 읽기) | 압축 엔트리 T/128개 | 압축 커널 (top-k 없음) |
| MSA | 8K 37.5% · 1M 12.7% | memory-bound | 거의 없음 (블록 9 ~ 16 KiB) | 색인 키 읽기 (KV의 1/8) | top-k (1M에서 MSA 시간의 37%) |
| MSA2 | — | 계산 ≈ 읽기 (스펙 기준) | 미확인 (커널 비공개) | 색인 키 읽기 · top-k | 미확인 |
| QSA | 8K 28.2% · 128K 4.7% | memory-bound | 쿼리가 많으면 74 ~ 78% | 색인 키 읽기 · top-k | attention 커널 약 12 ~ 19 µs · top-k · 색인 키 압축 커널 |

| **판정 — 병목은 문맥 길이와 요청 수에 따라 옮겨 감.** 짧은 문맥에서는 attention 커널이 시간을 정하고, q head 수에 따라 계산(DSA · CSA) 또는 읽기(MSA · QSA)가 병목임. 긴 문맥에서는 모든 종류에서 색인 키 읽기와 top-k가 커짐. 요청이 적으면 쿼리 1개의 일이 1 µs 안팎이라, 커널마다 남는 고정 시간과 top-k 고정 시간이 시간을 정함 |
|---|

---

## 4. 주의 깊게 볼 것

| 볼 것 | 이유 | 확인할 곳 |
|---|---|---|
| KV 1행을 같이 쓰는 q head 수 (GPU 1장 기준) | compute-bound · memory-bound가 이것으로 갈림. TP로 head를 나누면 읽기는 그대로이고 계산만 줄어듦 | 모델 config의 head 수 ÷ TP · 커널이 받는 head 수 |
| KV 저장 형식과 변환 | 행 크기가 원소 수 × dtype이 아님 (DSA 656 B). FP8 · FP4 → BF16 변환이 compute-bound 커널의 실제 비용임 | 커널의 KV 형식 · 행렬곱 입력 형식 |
| 저장할 때의 압축 | 압축 비율(4 · 128토큰 → 1)이 읽는 행 수와 색인 키 크기를 정함. 압축 자체는 문맥과 관계없지만 커널 수를 늘림 | 모델 config의 압축 비율 · 압축 대상(KV · 색인 키) · 압축 커널 유무 |
| 읽기 단위와 저장 배치 | 블록째 이어진 KV(MSA 9 ~ 16 KiB)는 연속 읽기 수준이고, 토큰 단위(QSA 512 B)는 쿼리가 많아도 74 ~ 78%임 | KV cache 페이지 크기 · 커널이 한 번에 읽는 크기 |
| 색인 키 크기 · top-k 후보 수 | 둘 다 문맥에 비례하고 attention 앞에 그대로 더해짐. top-k는 읽는 바이트로 계산되지 않음 (쿼리 1개 약 14 µs + 후보 1만 개당 약 4.7 µs · B200) | 색인 키 형식 · 후보 단위 (토큰 · 블록) · 층 사이 재사용 비율 |
| 구현 경로 | 같은 알고리즘도 복사 경로면 attention이 2.2 ~ 2.9배임 (QSA). 커널을 나눈 방식에 따라 숨는 비용이 다름 | attention 커널의 인덱스 입력 · 앞단 복사 커널 유무 · 커널 수 |
| 쿼리 수 (배치 × 추측 토큰) | 쿼리가 적으면 HBM 효율보다 커널마다 남는 고정 시간이 시간을 정함. split-KV · 직접 읽기 · 커널 합치기로 크게 줄었지만 커널 1번에 약 12 ~ 19 µs가 남음 | 서빙 배치 크기 · MTP 설정 · 층마다 커널 수 · split 수 |

---

## 출처

| 출처 | 쓴 내용 |
|---|---|
| 커널 코드: FlashMLA (`98cea92` · `ba89a34`) · MiniMax-AI/MSA (`nv_dev` `0fb4f84`) · SGLang (`9aa213f`) · [FlashMLA sparse 설계 문서][fm-sparse-doc] | KV 행 형식 · 적재 방식 · 변환 비용 (250 → 410 TFLOPS) · 복사 경로 |
| [DeepSeek-V4][v4] · [V4.1][v41] · [MSA][msa] · [MSA2][msa2] · [MiniMax-M4][m4] · [MFlashKV][mfkv] · [QSA (Qwen3.8)][qsa] | 구조 · 압축 · 블록 선택 · 1M 속도 · SSD 저장 |
| [GVR][gvr] · [LongCat][longcat] | top-k 실측 (B200) · 선택 단계 비중 |
| [SGLang PR #51976][pr51976] · [AMD aiter PR #6670][aiter] | QSA 흩어 읽기 효율 · 복사 경로 · decode 1스텝 시간 |
| [SGLang PR #45196][pr45196] · [vLLM PR #68842][v68842] · [Multi-layer Indexer][mli] | 소배치 커널 시간 · split-KV · 배치 1 선택 단계 시간 |

[fm-sparse-doc]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md
[v4]: https://arxiv.org/abs/2606.19348
[v41]: https://arxiv.org/abs/2609.19969
[msa]: https://arxiv.org/abs/2606.13392
[msa2]: https://arxiv.org/abs/2612.07395
[m4]: https://arxiv.org/abs/2612.11484
[mfkv]: https://arxiv.org/abs/2612.09588
[qsa]: https://arxiv.org/abs/2608.30320
[gvr]: https://arxiv.org/abs/2604.22312
[longcat]: https://arxiv.org/abs/2608.01662
[pr51976]: https://github.com/sgl-project/sglang/pull/51976
[aiter]: https://github.com/ROCm/aiter/pull/6670
[pr45196]: https://github.com/sgl-project/sglang/pull/45196
[v68842]: https://github.com/vllm-project/vllm/pull/68842
[mli]: https://arxiv.org/abs/2611.03768
