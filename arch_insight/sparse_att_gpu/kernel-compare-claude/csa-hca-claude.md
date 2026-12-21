# CSA · HCA 흩어진 KV 읽기의 GPU 효율 — 간결판

<sub>기준: FlashMLA SM100 sparse decode 커널 (DeepSeek-V4.1 형식 · B200 · 커밋 [`98cea92`][fm]) · 비교: Full MLA (같은 차원 가정) · Hopper V4.0 커널 (커밋 [`ba89a34`][fmb]) · 차원: DeepSeek-V4-Flash · 그림: [make_csa_figures.py](figures/make_csa_figures.py) · 2026-12-21</sub>

| **요약** |
|---|
| ① **병목 — compute-bound라 HBM 효율의 영향이 없음.** 엔트리 1개를 q head 64개가 같이 쓰고 FP8 · FP4 → BF16 변환이 더해져, 계산이 읽기의 3.0배임. HBM 효율이 33% 아래로 떨어져야 memory-bound가 됨 |
| ② **HBM 효율 요인 — 3가지 모두 문제 없음.** CTA 1개가 최대 128행(37 ~ 68 KB)을 동시에 읽어 필요량(SM당 18 ~ 32 KB)보다 크고, 복사 장치(TMA gather4)가 흩어진 행을 shared memory로 바로 모음 |
| ③ **선택 단계 — 압축 · 색인 점수 · top-k는 숨기지 못함.** 모두 attention 앞의 별도 커널임. top-k는 쿼리마다 약 14 µs + 후보 수 비례임 |
| ④ **Full MLA 대비 시간 — 요청이 많으면 모든 문맥에서 빠름 (추정).** 요청 64개에서 8K 16% → 1M 5%(19배)임. 요청 1개는 top-k가 dense attention만큼 걸려, V4.1처럼 21% 층만 새로 선택해야 빨라짐 (1M 층 평균 22%) |

---

## 1. 구조 — 압축한 뒤 선택함

![행렬로 본 attention 연산 — Full MLA · HCA · CSA](figures/c01-matrix.png)

- **CSA · HCA:** CSA는 4토큰을 엔트리 1개로 압축하고, DSA와 같은 색인 점수로 512개를 선택함. HCA는 128토큰을 엔트리 1개로 압축하고 전부 읽음. 둘 다 압축하지 않은 최근 128행(창)을 같이 읽음
- **읽는 양:** Full MLA 대비 CSA 13.5%(8K) → 5.7%(1M), HCA 2.3% → 0.8%. 긴 문맥에서 CSA가 읽는 양 대부분은 연속으로 읽는 색인 키이고, 선택한 엔트리는 1M에서 0.06%임
- **V4.1:** HCA를 없애고 38층 중 8층만 새로 선택함 (나머지는 앞 층 결과 재사용). KV 형식은 FP8 528 B · FP4 288 B이고 Blackwell 전용임

<details>
<summary>차원 · 읽는 양 · V4.1 변경</summary>

| 항목 | Full MLA (기준) | HCA | CSA |
|---|---|---|---|
| 읽는 KV | 지난 토큰 전부 (T행) | 압축 엔트리 전부 (T/128행) + 창 128행 | 선택한 엔트리 512행 + 창 128행 |
| 엔트리 크기 | — | V4.0 FP8 584 B · V4.1 FP8 528 B 또는 FP4 288 B | 같음 |

- **V4-Flash:** head 64개가 KV head 1개(512폭, 마지막 64 = RoPE)를 같이 씀. 43층 = 창만 쓰는 층 2 + CSA 21 + HCA 20 ([config][hf-f])
- **Full MLA는 가정한 기준임:** 같은 저장소에 SM100용 dense MLA decode 커널이 없음 ([README][fm-readme]). HCA도 모든 엔트리를 선택한 것처럼 인덱스를 넘겨 CSA와 같은 커널을 씀

![스텝마다 읽는 캐시 양](figures/c02-read-bytes.png)

| 항목 | V4-Flash | V4.1-Flash |
|---|---|---|
| 층 구성 | 43층 = 창만 2 + CSA(압축 4) 21 + HCA(압축 128) 20 | 40층 = 창만 2 + 압축 2 · 18층 + 압축 없음 · 20층 |
| 선택 | 모든 CSA 층이 새로 선택함 | 새로 선택 · 후보 안에서 다시 선택 · 앞 층 결과 재사용 중 하나. 새로 선택하는 층은 38개 중 8개 (21%) |
| 색인 | head 64 × 128, 따로 압축 | head 32 × 128, 색인 키를 주 KV에서 만듦 |
| KV 형식 | FP8 584 B (값 · scale을 따로 둠) | FP8 528 B · FP4 288 B (scale을 값 옆에) |

- **근거:** [V4.1 논문][v41] §2.3 · §4.2.1, [V4.1 config][hf-41]

</details>

---

## 2. 병목 — compute-bound라 HBM 효율의 영향이 없음

![엔트리 1개를 처리하는 시간](figures/c05-hbm.png)

- **계산:** 공개 최대 1,024 TFLOPS는 B200 BF16 스펙의 46%임. 행렬곱 앞의 FP8 · FP4 → BF16 변환이 실제 비용임 (CUDA 13.2 이상 권장 — [README][fm-readme] L86. Ascend 이식에서도 변환이 병목 — [Ascend 문서][ascend])
- **읽기:** 권장 구성(창 FP8 · 압축 엔트리 FP4)이면 엔트리 평균 336 B로, 읽기 시간이 계산의 33%임. 전부 FP8이어도 52%임
- **결론이 바뀌는 조건:** 행렬곱을 변환 없이 FP8로 하면 읽기가 계산의 2.3배가 되어 memory-bound로 바뀜

| **판정 — compute-bound (실측 없음).** 계산이 읽기의 3.0배라, HBM 효율이 33% 아래로 떨어지기 전까지 흩어 읽기가 속도에 영향을 주지 않음 |
|---|

<details>
<summary>계산 방법 · 결론이 바뀌는 조건 — 엔트리 1개 기준</summary>

| 항목 | 계산식 | 값 |
|---|---|---|
| 엔트리 1개의 계산 | head 64 × (QK 512 + PV 512) × 2 FLOP | 131,072 FLOP ([tests/lib.py][lib] 식) |
| 계산 시간 (실제) | ÷ 공개 최대 1,024 TFLOPS | 0.128 ns |
| 계산 시간 (행렬곱만) | ÷ B200 BF16 스펙 2,250 TFLOPS | 0.058 ns |
| 읽기 (권장 구성) | (창 128 × 528 B + 선택한 512 × 288 B) ÷ 640 = 336 B ÷ 8,000 GB/s | 0.042 ns → 0.042 ÷ 0.128 = 33% |
| 읽기 (전부 FP8) | 528 B ÷ 8,000 GB/s | 0.066 ns → 52% |
| FP8로 바로 곱함 | 131,072 ÷ FP8 스펙 4,500 TFLOPS | 0.029 ns |

| 결론이 바뀌는 조건 | 결과 |
|---|---|
| 행렬곱을 변환 없이 FP8로 함 | 계산 0.029 ns < 읽기 0.066 ns → memory-bound · HBM 효율이 곧 속도 |
| head를 tensor parallel로 나눠 32개 이하 | 행렬곱만 0.029 ns로 읽기(0.042 ns)보다 짧아짐 |
| head 128개 (V4-Pro) | 계산량 2배 → compute-bound가 더 뚜렷해짐 |

- **1,024 TFLOPS:** README의 "최대" 값. 벤치마크는 head 64 · 128, query 4개, 배치 64 ~ 512이고 어느 조건의 값인지는 밝히지 않음 ([test-sparse-decode.py][test]). head 64의 실제 값이 더 낮으면 계산 시간이 길어져 결론은 더 강해짐

</details>

---

## 3. HBM 효율 요인 — 3가지 모두 문제 없음

![선택한 엔트리의 적재 방식](figures/c04-copy.png)

| 요인 | CSA 커널 | 판정 |
|---|---|---|
| ① 동시 읽기 요청량 | CTA 1개가 최대 128행(FP8 약 68 KB · FP4 약 37 KB)을 동시에 읽음. 복사 장치(TMA gather4)가 명령 1개로 흩어진 4행을 shared memory에 바로 모음 | 필요량(SM당 18 ~ 32 KB)보다 큼 |
| ② 읽기 단위 크기 | 528 B (FP8) · 288 B (FP4). 32 B 섹터에 맞지 않아 버리는 바이트 3% · 0% | 무작위 읽기 실험 74 ~ 84% 구간 (A100 256 ~ 512 B) |
| ③ 읽는 범위 (TLB) | 층 1개의 KV가 최대 약 9 GB (B200 HBM 180 GB ÷ CSA 21층) | A100 TLB 범위(64 GB)보다 좁아 해당 가능성 낮음 |

- **Hopper(V4.0)와 다른 점:** Hopper는 스레드가 행마다 주소를 계산하고 값 · RoPE · scale을 3갈래로 읽었음 ([sm90 코드][sm90]). Blackwell은 스레드 1개가 명령 16개(64행 블록)를 보내고, scale을 값 옆에 붙여 행 1개를 한 번에 읽음 ([kernel.cuh L507–L536][h64-load] · [형식][kvfmt])
- **필요량:** 8,000 GB/s × 왕복 330 ~ 600 ns ÷ SM 148개 ≈ 18 ~ 32 KB. 왕복 시간은 A100 실측(331 ns)과 부하 시 증가를 가정한 범위임

| **판정 — 흩어 읽기의 손해가 없음.** 동시 읽기 요청량이 필요량보다 크고, DSA의 실제 비용이던 "스레드가 KV를 직접 복사하는 일"이 Blackwell 복사 장치로 없어짐. 남은 비용은 변환임 |
|---|

---

## 4. 선택 단계 — 커널 안의 일은 숨기고, 압축 · 색인 점수 · top-k는 숨기지 못함

![Full MLA 대비 추가 연산과 처리 방식](figures/c03-added-ops.png)

- **커널 안 (숨김):** 흩어 읽기 · FP8 · FP4 → BF16 변환 · 창 합치기를 FlashMLA 커널 1개가 처리함. warp마다 읽기 · 인덱스 · 행렬곱 · 변환 · softmax 역할이 나뉘어 서로 겹침 ([config.h][h64-cfg] · [kernel.cuh][h64-swa])
- **별도 커널 (숨기지 못함):** 압축(토큰마다 투영 1번 + 4토큰마다 가중합 — [V4 참조 코드][v4-model])과 색인 점수 · top-k임. 색인 점수는 색인 키(4토큰마다 132 B)를 모두 읽어 문맥에 비례함
- **top-k:** 후보 T/4개 중 512개를 고름. 쿼리마다 약 14 µs + 후보 1만 개당 약 4.7 µs (B200 실측 — [GVR 논문][gvr] Table 6)라 1M(후보 262K)에서 약 140 µs임. 작은 배치 약 15 µs라는 배포 설명과 맞음 ([LMSYS][lmsys]). V4.1은 38층 중 8층만 새로 선택해 이 비용을 21%로 줄임

| **판정 — 커널 안의 일은 숨기고, 선택 단계는 숨기지 못함.** 압축 · 색인 점수 · top-k는 그대로 시간이 들고, 층 사이 재사용 비율이 이 비용을 정함 |
|---|

---

## 5. Full MLA 대비 시간 — 요청이 많으면 모든 문맥에서 빠르고, 요청 1개는 층 사이 재사용이 있어야 빠름

![Full MLA 대비 CSA 층 시간](figures/c06-latency.png)

- **요청 64개 — 모든 문맥에서 빠름:** attention은 압축(4토큰 → 1)과 선택(512개)으로 문맥과 관계없이 엔트리 640개만 계산함 (요청 64개 5.2 µs). 남는 비용은 색인 키 읽기(dense의 3.6%)와 top-k라, 1M에서도 dense의 5%임
- **요청 1개 — 새로 선택하는 층은 1M까지 dense와 비슷하거나 느림:** top-k는 쿼리 1개를 CTA 1개가 맡아 후보 1개(4토큰)에 0.47 ns가 걸림. dense가 4토큰을 계산하는 시간(0.51 ns)과 비슷함. 요청이 많으면 top-k가 요청마다 나란히 실행되어, 요청 1개당 몫이 작아짐
- **층 사이 재사용이 요청 1개의 손익을 정함:** V4.1처럼 21% 층만 새로 선택하면 층 평균이 65%(8K) → 22%(1M)로 모든 문맥에서 빠름. HCA 층은 선택 단계 없이 엔트리 T/128개 + 창 128행만 읽어 dense의 0.8 ~ 2.3%임

| **판정 (추정) — 요청이 많으면 CSA가 모든 문맥에서 빠르고, 1M에서 약 19배임.** 요청이 적으면 top-k가 dense attention만큼 걸려, 층 사이 재사용 비율이 손익을 정함 |
|---|

<details>
<summary>추정 방법 · 값 · 결론이 바뀌는 조건</summary>

- **조건:** B200 · decode 1스텝 · attention 층 1개 · 요청마다 쿼리 토큰 1개 · GPU 1장이 층 전체를 처리함. 시간 = 커널마다 max(계산, 읽기)를 더함
- **dense (Full MLA):** 토큰 1개 = 131,072 FLOP ÷ 1,024 TFLOPS = 0.128 ns. FP8 528 B 읽기(0.073 ns)보다 길어 compute-bound임. B200용 dense MLA decode 커널이 공개되지 않아 CSA 커널과 같은 계산 효율로 둠
- **CSA attention:** (창 128 + 선택 512) × 0.128 ns = 0.082 µs (요청 1개)
- **색인 점수:** 요청마다 T/4 × 132 B ÷ (8 TB/s × 90%). 행렬곱(후보당 16,384 FLOP · FP8 스펙)보다 읽기가 김
- **top-k:** 쿼리 1개 = min(14.3 µs + 0.472 ns × N, 11.2 µs × N ÷ 8,192) · N = T/4. 쿼리 148개(SM 수)까지 나란히 실행함. B200 · 후보 8K ~ 128K 실측에 맞춘 값이고, 후보 8K 아래는 8K 실측에 비례해 줄임
- **V4.1 층 평균:** 색인 점수 · top-k × 8/38
- **뺀 것:** 압축 커널(스텝마다 새 토큰 1개분) · 커널 실행 고정 시간(수 µs, 커널 수가 많은 CSA에 불리) · 점수 배열 쓰기 · HBM 용량

| 문맥 | 요청 1개 · dense | CSA 선택 층 | CSA 층 평균 | 요청 64개 · dense | CSA 선택 층 | CSA 층 평균 |
|---|---|---|---|---|---|---|
| 8K | 1.0 µs | 2.9 µs (278%) | 0.7 µs (65%) | 67 µs | 10 µs (16%) | 6.3 µs (9.4%) |
| 32K | 4.2 µs | 11 µs (273%) | 2.5 µs (59%) | 268 µs | 26 µs (9.7%) | 9.6 µs (3.6%) |
| 128K | 17 µs | 30 µs (181%) | 6.5 µs (39%) | 1,074 µs | 73 µs (6.8%) | 20 µs (1.8%) |
| 1M | 134 µs | 143 µs (106%) | 30 µs (22%) | 8,590 µs | 451 µs (5.2%) | 99 µs (1.2%) |

| 결론이 바뀌는 조건 | 결과 |
|---|---|
| top-k가 쿼리 1개를 여러 CTA로 나눔 (후보 20만 개 이상에서 CTA 10개를 쓰는 구현) | 요청 1개의 top-k가 줄어 새로 선택하는 층도 긴 문맥에서 빨라짐 |
| dense MLA의 계산 효율이 1,024 TFLOPS보다 낮음 (head 64 · 쿼리 1개 조건 미확인) | dense가 느려져 CSA가 더 유리함 |
| 요청 1개 · 짧은 문맥 | 두 쪽 모두 수 µs라 커널 실행 고정 시간이 차이를 정함 |

</details>

---

## 6. 시뮬레이터 입력값

| 항목 | CSA 층 | HCA 층 |
|---|---|---|
| 읽는 KV (요청 1개 · 스텝 1번) | (512 + 128) × 엔트리 크기 | (T/128 + 128) × 엔트리 크기 |
| 엔트리 크기 | V4.0 584 B · V4.1 FP8 528 B / FP4 288 B | 같음 |
| 계산량 · 계산 효율 | 엔트리 수 × 131,072 FLOP · B200 BF16 스펙 대비 약 46% (공개 최대) | 같은 커널 |
| 병목 · HBM 효율 | compute-bound → HBM 효율 적용 안 함 | 같음 |
| 선택 단계 | 색인 키 T/4 × 132 B 읽기 + top-k (쿼리마다 14.3 µs + 0.472 ns × T/4, 쿼리 148개까지 나란히) | 없음 |
| 층 사이 재사용 | V4.1: 38층 중 8층만 새로 선택 (선택 단계 × 8/38) | — |
| 압축 | 토큰마다 투영 1번 + 4토큰마다 가중합 | 128토큰마다 가중합 |

| 남은 확인 | 방법 |
|---|---|
| 1,024 TFLOPS의 조건 (head 64 · 128) | FlashMLA 벤치마크를 head 64 · query 1로 다시 실행 |
| 실제 HBM 사용률 (환산값 33%) | Nsight Compute `dram__throughput.avg.pct_of_peak_sustained_elapsed` |
| 압축 · 색인 점수 · top-k 커널 시간 | 문맥 32K · 128K · 1M, 요청 1 · 64개에서 Nsight Systems (요청 1개의 top-k가 CTA를 몇 개 쓰는지 포함) |

---

## 출처

| 출처 | 쓴 내용 |
|---|---|
| FlashMLA `98cea92` ([README][fm-readme] · [head64 커널][h64-load] · [config.h][h64-cfg] · [KV 형식][kvfmt] · [tests/lib.py][lib]) | 528 B · 288 B 형식 · TMA gather4 · warp 역할 · BF16 행렬곱 · 1,024 TFLOPS · CUDA 13.2 |
| FlashMLA `ba89a34` ([README][fmb-readme] · [sm90 코드][sm90]) | V4.0 584 B 형식 · Hopper 읽기 방식 |
| [DeepSeek-V4 논문][v4] · [V4.1 논문][v41] · [V4-Flash config][hf-f] · [V4.1 config][hf-41] · [V4 참조 코드][v4-model] | 층 구성 · 압축 · 창 · V4.1 모드 · FP4 |
| [LMSYS DeepSeek-V4 블로그][lmsys] · [Ascend 문서][ascend] | 압축 커널 · top-k 15 µs · 변환 병목 |
| [GVR 논문][gvr] | top-k B200 실측 (후보 8K ~ 128K) |

[fm]: https://github.com/deepseek-ai/FlashMLA/tree/98cea9223f942d0dac14e19a7151da860207d169
[fm-readme]: https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md
[h64-load]: https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L507-L536
[h64-swa]: https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L123-L126
[h64-cfg]: https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L63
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
[gvr]: https://arxiv.org/abs/2604.22312
