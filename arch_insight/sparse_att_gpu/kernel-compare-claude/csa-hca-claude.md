# CSA · HCA 흩어진 KV 읽기의 GPU 효율 — 간결판

<sub>기준: FlashMLA SM100 sparse decode 커널 (DeepSeek-V4.1 형식 · B200 · 커밋 [`98cea92`][fm]) · 비교: Full MLA (같은 차원 가정) · Hopper V4.0 커널 (커밋 [`ba89a34`][fmb]) · 차원: DeepSeek-V4-Flash · 그림: [make_csa_figures.py](figures/make_csa_figures.py) · 2026-12-21</sub>

| **요약** |
|---|
| ① **구조:** CSA는 4토큰을 엔트리 1개로 압축해 저장하고, 색인으로 512개만 선택함. HCA는 128토큰을 1개로 압축하고 선택하지 않고 전부 읽음. 둘 다 최근 원본 128행(창)을 같이 읽음 |
| ② **검증:** 흩어 읽기 · 변환 · 창 합치기는 attention 커널 안에서 계산과 겹침. 엔트리 1개의 계산 시간이 읽기 시간의 약 3배인 계산 병목이라 HBM 사용률은 33% 이하임 (B200 · 공개 최대 성능 기준). 숨기지 못한 것은 별도 커널인 색인 점수 · top-k · 압축임 |
| ③ **결론:** DSA와 같은 결론. 흩어 읽기는 병목이 아님. 행렬곱을 변환 없이 FP8로 하면 읽기 시간이 계산 시간의 2.3배가 되어 흩어 읽기 효율이 곧 속도가 됨. V4.1은 HCA를 없애고 선택 결과를 층끼리 재사용함 |

---

## 1. 비교 대상

| 항목 | Full MLA (기준) | HCA | CSA |
|---|---|---|---|
| 읽는 KV | 지난 토큰 전부 (T행) | 압축 엔트리 전부 (T/128행) + 창 128행 | 선택한 엔트리 512행 + 창 128행 |
| 엔트리 1개 | 토큰 1개 | 토큰 128개를 압축 | 토큰 4개를 압축 |
| 엔트리 크기 | — | V4.0: FP8 584 B · V4.1: FP8 528 B 또는 FP4 288 B | 같음 |
| KV 적재 방식 (HBM → shared memory) | SM100용 커널 없음 | TMA gather4 (CSA와 같은 커널) | TMA gather4 |
| 공개 성능 (B200) | — | sparse decode 최대 1,024 TFLOPS (공통 커널) | 같음 |

- **V4-Flash 차원:** head 64개가 KV head 1개(512폭, 마지막 64 = RoPE)를 같이 씀. 43층 = 창만 쓰는 층 2 + CSA 21 + HCA 20 ([config][hf-f])
- **Full MLA는 가정한 기준임:** 같은 저장소에 SM100용 dense MLA decode 커널이 없음 ([README][fm-readme]). HCA도 dense 전용 커널 없이, 모든 엔트리를 선택한 것처럼 인덱스를 넘겨 CSA와 같은 커널을 씀
- **V4.1-Flash에는 HCA가 없음** (5절)

---

## 2. 구조 차이 — 압축한 뒤 선택함

![행렬로 본 attention 연산 — Full MLA · HCA · CSA](figures/c01-matrix.png)

- **차이:** HCA는 KV를 128분의 1로 압축해 전부 읽음(④). CSA는 4분의 1로 압축한 엔트리에 DSA와 같은 색인 점수를 매겨 512개를 선택함(② · ③). 두 구조 모두 압축하지 않은 최근 128행(창)을 같은 attention에 넣음
- **같은 부분:** attention 식(⑤)은 Full MLA와 같고, 점수 폭만 T열에서 640열(CSA) · T/128 + 128열(HCA)로 줄어듦

![스텝마다 읽는 캐시 양](figures/c02-read-bytes.png)

- **읽는 양:** Full MLA 대비 CSA 13.5%(8K) → 5.7%(1M), HCA 2.3% → 0.8%. HCA는 색인이 없어 가장 적게 읽음
- **흩어 읽기의 몫:** CSA의 선택한 엔트리는 8K에서 7.8%, 1M에서 0.06%임. 긴 문맥에서는 CSA가 읽는 양 대부분이 색인 키(연속 읽기)임

---

## 3. 추가 연산 — 커널 안의 연산은 숨기고, 선택 단계는 숨기지 못함

![Full MLA 대비 추가 연산과 처리 방식](figures/c03-added-ops.png)

- **압축:** 토큰마다 투영 1번, 4토큰마다 겹치는 8줄을 가중합해 엔트리 1줄을 만듦 ([V4 참조 코드][v4-model]). 배포 엔진(SGLang)은 이를 커널 1개로 합쳐 HBM 왕복을 5번 → 2번으로 줄였음 ([LMSYS][lmsys])
- **색인 점수 · top-k:** DSA와 같은 방식이고 별도 커널임. 훑는 대상이 T → T/4로 줄었지만 문맥에 비례함. top-k는 작은 배치에서 약 15 µs (단순 구현은 100 µs 넘음 — [LMSYS][lmsys])
- **흩어 읽기 · 변환 · 창:** FlashMLA 커널 1개 안에서 처리함. warp마다 역할이 정해져 있음 (읽기 · 인덱스 · 행렬곱 · 변환 128스레드 · softmax 128스레드 — [config.h][h64-cfg]). 창 128행과 선택한 512행을 같은 반복문에서 차례로 읽음 ([kernel.cuh][h64-swa])

| **판정 — 커널 안의 일은 숨김, 선택 단계는 숨기지 못함.** 흩어 읽기 · 변환 · 창 합치기는 attention 커널 안에서 계산과 겹침. 색인 점수 · top-k · 압축은 별도 커널이라 그대로 시간이 듦 ([선택 단계 문서](select-claude.md)) |
|---|

---

## 4. 흩어 읽기 — 적재 방식과 HBM 사용률

### 4.1 적재 방식 — Blackwell에서는 복사 장치가 흩어진 행을 모음

![선택한 엔트리의 적재 방식](figures/c04-copy.png)

- **Hopper (V4.0):** DSA와 같은 방식. 스레드가 행마다 주소를 계산하고 FP8 · RoPE · scale을 3갈래로 읽은 뒤 레지스터에서 변환함 ([sm90 코드][sm90])
- **Blackwell (V4.1):** TMA gather4 명령 1개가 흩어진 4행을 한 번에 복사함. 64행 블록 = 명령 16개이고 스레드 1개가 명령을 보냄. V4.1은 scale을 데이터 옆에 붙여 행 1개를 한 번에 복사함 ([kernel.cuh L507–L536][h64-load] · [형식][kvfmt])
- **버리는 바이트:** 528 B 행 = 섹터 17개(3%), 288 B 행 = 섹터 9개(0%)
- **동시 읽기 요청량:** CTA 1개가 최대 128행(FP8 약 68 KB · FP4 약 37 KB)의 읽기를 동시에 진행함. B200 HBM 대역폭을 채우는 데 SM 1개당 필요한 양(약 18 ~ 32 KB)보다 큼

| **판정 — DSA의 실제 비용이 사라짐.** DSA에서 실제 비용이던 "스레드가 KV를 직접 복사하는 일"을 복사 장치가 맡음. 남은 일은 변환임 |
|---|

### 4.2 계산 병목 — 계산 시간이 읽기 시간의 약 3배

![엔트리 1개를 처리하는 시간](figures/c05-hbm.png)

- **계산:** 공개 최대 1,024 TFLOPS는 B200 BF16 스펙의 46%임. 행렬곱은 BF16으로 하고, 그 앞에 FP8 · FP4 → BF16 변환이 있음 ([config.h][h64-mma]). FP4는 저장만 줄이고 행렬곱을 빠르게 하지 않음 ([V4.1 논문][v41] §2.4.4)
- **읽기:** 권장 구성(창 FP8 · 압축 엔트리 FP4)이면 평균 336 B로, HBM 사용률은 33%임. 전부 FP8이어도 52%임
- **변환이 실제 비용임:** 변환 명령(`cvt.rn.bf16x2`)을 바로 쓰도록 CUDA 13.2 이상을 권장함 ([README][fm-readme] L86). Ascend 이식에서도 변환이 병목이었음 ([Ascend 문서][ascend])

| **판정 — 흩어 읽기는 병목이 아님 (실측 없음).** 엔트리 1개를 head 64개가 같이 쓰고, 행렬곱 앞에 변환이 있어 계산 시간이 읽기 시간의 약 3배임. 흩어 읽기로 HBM 효율이 떨어져도 계산 시간 안에 숨음 |
|---|

| 결론이 바뀌는 조건 | 결과 |
|---|---|
| 행렬곱을 변환 없이 FP8로 함 | 계산 0.029 ns < 읽기 0.066 ns → 흩어 읽기 효율이 곧 속도 |
| head를 tensor parallel로 나눠 32개 이하 | 행렬곱만 0.029 ns로 읽기(0.042 ns)보다 짧아짐 |
| head 128개 (V4-Pro) | 계산량 2배 → 계산 병목이 더 뚜렷해짐 |

<details>
<summary>계산 방법 — 엔트리 1개 기준</summary>

| 항목 | 계산식 | 값 |
|---|---|---|
| 엔트리 1개의 계산 | head 64 × (QK 512 + PV 512) × 2 FLOP | 131,072 FLOP ([tests/lib.py][lib] 식) |
| 계산 시간 (실제) | ÷ 공개 최대 1,024 TFLOPS | 0.128 ns |
| 계산 시간 (행렬곱만) | ÷ B200 BF16 스펙 2,250 TFLOPS | 0.058 ns |
| 읽기 (권장 구성) | (창 128 × 528 B + 선택한 512 × 288 B) ÷ 640 = 336 B ÷ 8,000 GB/s | 0.042 ns → 0.042 ÷ 0.128 = 33% |
| 읽기 (전부 FP8) | 528 B ÷ 8,000 GB/s | 0.066 ns → 52% |
| FP8로 바로 곱함 | 131,072 ÷ FP8 스펙 4,500 TFLOPS | 0.029 ns |

- **1,024 TFLOPS:** README의 "최대" 값. 벤치마크는 head 64 · 128, query 4개, 배치 64 ~ 512이고 어느 조건의 값인지는 밝히지 않음 ([test-sparse-decode.py][test]). head 64의 실제 값이 더 낮으면 계산 시간이 길어져 결론은 더 강해짐
- **SM 1개당 필요한 동시 읽기 요청량:** 8,000 GB/s × 왕복 330 ~ 600 ns ÷ SM 148개 ≈ 18 ~ 32 KB. 왕복 시간은 A100 실측(331 ns)과 부하 시 증가를 가정한 범위임

</details>

---

## 5. V4.1에서 바뀐 것 — HCA를 없애고 선택 결과를 재사용

| 항목 | V4-Flash | V4.1-Flash |
|---|---|---|
| 층 구성 | 43층 = 창만 2 + CSA(압축 4) 21 + HCA(압축 128) 20 | 40층 = 창만 2 + 압축 2 · 18층 + 압축 없음 · 20층 |
| 선택 | 모든 CSA 층이 새로 선택함 | 새로 선택함 · 후보 안에서 다시 선택함 · 앞 층 결과 재사용 중 하나. 새로 선택하는 층은 38개 중 8개 (21%) |
| 색인 | head 64 × 128, 따로 압축 | head 32 × 128, 색인 키를 주 KV에서 만듦 |
| KV 형식 | FP8 584 B (값 · scale을 따로 둠) | FP8 528 B · FP4 288 B (scale을 값 옆에) |
| GPU | Hopper · Blackwell | Blackwell 전용 |

- **근거:** [V4.1 논문][v41] §2.3 · §4.2.1, [V4.1 config][hf-41]. 18층 = 3 × [새로 1 + 재사용 5], 20층 = 5 × [새로 또는 후보 안에서 1 + 재사용 3]
- **의미:** HCA 층(선택하지 않고 전부 읽음)을 없애고, 선택하는 비용을 층 사이 재사용으로 줄인 방향임. 흩어 읽기 경로는 같은 커널임

---

## 6. 결론

| **결론** — CSA · HCA의 흩어 읽기도 DSA처럼 계산 시간 안에 숨음. 엔트리 1개를 head 64개가 같이 쓰고, 행렬곱 앞에 FP8 · FP4 → BF16 변환이 있기 때문임. 남는 비용은 별도 커널인 색인 점수 · top-k · 압축임 |
|---|

- **DSA와 같은 점:** 행 1개를 많은 head가 같이 써서 계산 병목. 실제 비용은 변환임
- **DSA와 다른 점:** Blackwell의 복사 장치(TMA gather4)가 흩어진 행을 모아 "스레드가 직접 복사하는 일"이 없어짐. 행이 528 B · 288 B로 작아져 읽기는 더 짧아짐
- **바뀔 수 있는 지점:** 변환 없는 FP8 행렬곱이 쓰이면 읽기 시간이 계산 시간보다 길어짐. 그때는 흩어 읽기 효율이 곧 속도임

### 시뮬레이터 입력값

| 항목 | CSA 층 | HCA 층 |
|---|---|---|
| 읽는 KV (요청 1개 · 스텝 1번) | (512 + 128) × 엔트리 크기 | (T/128 + 128) × 엔트리 크기 |
| 엔트리 크기 | V4.0 584 B · V4.1 FP8 528 B / FP4 288 B | 같음 |
| 계산량 | 엔트리 수 × 131,072 FLOP | 같음 |
| 계산 효율 | B200 BF16 스펙 대비 약 46% (공개 최대) | 같은 커널 |
| `read_efficiency` | 적용 안 함 (계산 병목) | 적용 안 함 |
| 선택 단계 | 색인 키 T/4 × 132 B 읽기 + top-k (T/4개 중 512) | 없음 |
| 압축 | 토큰마다 투영 1번 + 4토큰마다 가중합 | 128토큰마다 가중합 |

### 남은 확인

| 확인할 것 | 방법 |
|---|---|
| 1,024 TFLOPS의 조건 (head 64 · 128) | FlashMLA 벤치마크를 head 64 · query 1로 다시 실행 |
| 실제 HBM 사용률 (환산값 33%) | Nsight Compute `dram__throughput.avg.pct_of_peak_sustained_elapsed` |
| CSA 층과 HCA 층의 decode 시간, 색인 · top-k · 압축 커널 시간 | 문맥 32K · 128K · 1M에서 Nsight Systems |

---

## 출처

| 출처 | 쓴 내용 |
|---|---|
| FlashMLA `98cea92` ([README][fm-readme] · [head64 커널][h64-load] · [config.h][h64-cfg] · [KV 형식][kvfmt] · [tests/lib.py][lib]) | 528 B · 288 B 형식 · TMA gather4 · warp 역할 · BF16 행렬곱 · 1,024 TFLOPS · CUDA 13.2 |
| FlashMLA `ba89a34` ([README][fmb-readme] · [sm90 코드][sm90]) | V4.0 584 B 형식 · Hopper 읽기 방식 |
| [DeepSeek-V4 논문][v4] · [V4.1 논문][v41] · [V4-Flash config][hf-f] · [V4.1 config][hf-41] · [V4 참조 코드][v4-model] | 층 구성 · 압축 · 창 · V4.1 모드 · FP4 |
| [LMSYS DeepSeek-V4 블로그][lmsys] · [Ascend 문서][ascend] | 압축 커널 · top-k 15 µs · 변환 병목 |

[fm]: https://github.com/deepseek-ai/FlashMLA/tree/98cea9223f942d0dac14e19a7151da860207d169
[fm-readme]: https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md
[h64-load]: https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L507-L536
[h64-swa]: https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L123-L126
[h64-cfg]: https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L63
[h64-mma]: https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L174-L181
[kvfmt]: https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/kv_cache_format.h#L5-L19
[lib]: https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/tests/lib.py#L509
[test]: https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/tests/test-sparse-decode.py#L129-L140
[ascend]: https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20260930-ascend-prefill-deep-dive.md
[fmb]: https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7
[fmb-readme]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md
[sm90]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L455-L660
[v4]: https://arxiv.org/abs/2606.19348
[v41]: https://arxiv.org/abs/2609.19969
[hf-f]: https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json
[hf-41]: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json
[v4-model]: https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/inference/model.py
[lmsys]: https://www.lmsys.org/blog/2026-04-25-deepseek-v4/
