# MSA · MSA2 흩어진 KV 읽기의 GPU 효율 — 간결판

<sub>기준: MiniMax-AI/MSA `nv_dev` 브랜치의 B200 sparse decode 커널 (KV NVFP4 · 커밋 [`0fb4f84`][nv]) · 차원: MiniMax-M3 · 비교: GQA dense (같은 차원) · MSA2 (MiniMax-M4): 논문만 · 그림: [make_msa_figures.py](figures/make_msa_figures.py) · 2026-12-21</sub>

| **요약** |
|---|
| ① **구조:** MSA는 KV head 4개가 각자 128토큰 블록 16개(2,048토큰)를 선택함. 선택하려고 토큰마다 색인 키 128 B를 전부 읽음. MSA2는 head 128개가 KV 1개를 같이 쓰고, 16토큰 블록 128개를 선택함 |
| ② **검증:** 블록 1개가 연속 16 KiB(FP8)라 흩어 읽기도 연속 읽기와 같은 속도로 읽힘. 대신 토큰 1개의 읽기 시간이 계산 시간의 약 18배인 읽기 병목이라 HBM 읽기 속도가 곧 attention 속도임. 문맥이 16K를 넘으면 색인 키가 선택한 KV보다 많아짐 |
| ③ **결론:** DSA · CSA와 반대로 읽기가 병목임. 흩어짐 자체의 손해는 작아서 시뮬레이터에서는 "읽는 바이트 ÷ HBM 대역폭"으로 충분함. MSA2는 head 수를 늘려 계산 시간과 읽기 시간을 비슷하게 맞췄고, 블록을 SSD 페이지(4 KiB)에 맞춰 KV를 SSD에 둠 |

---

## 1. 비교 대상

| 항목 | GQA dense (기준) | MSA (M3) | MSA2 (M4) |
|---|---|---|---|
| head | q 64개 · KV 4개 · 폭 128 → KV 1개를 q 16개가 같이 씀 | 같음 | q 128개 · KV 1개 · 폭 256, K와 V가 같은 벡터 |
| 읽는 KV | T행 전체 | KV head마다 블록 16개 = 2,048행 | 블록 128개 = 2,048행 |
| 블록 1개 | — | 128토큰 · K · V 각 16 KiB (FP8) | 16토큰 = 4 KiB (SSD 페이지 1개) |
| 색인 키 | — | 토큰마다 1개 (FP8 128 B) | 4토큰마다 1개 · FP4 |
| 공개 커널 | FlashInfer · CUTLASS 기반 dense | B200 전용 (`nv_dev` 브랜치) · Hopper 없음 | 없음 |

- **M3 층 구성:** 60층 = full attention 3 + MSA 57 ([config][hf-m3]). M4는 68층 모두 MSA2 ([M4 보고서][m4] §2.1)
- **공개 상태 (2026-12-21):**
  - `main` 브랜치는 SM100(B200)만 지원하고 sparse decode가 없음. 호출하면 "not implemented"가 남 ([interface.py][main-ni] · [README][main-gpu])
  - B200 sparse decode는 `nv_dev` 브랜치의 KV NVFP4 커널뿐임. 이 브랜치는 MiniMax가 아니라 커뮤니티가 관리함 ([main README][main-nv]). KV BF16 · FP8 decode는 외부 FlashInfer 바이너리를 씀 ([nv_dev README][nv-fi])
  - 논문의 H800 수치를 낸 Hopper 커널, MSA2 커널은 모두 공개되지 않음. `main` README는 MSA2 커널이 `nv_dev`에 있다고 적었지만, 실제 `nv_dev`에는 MSA v1 코드만 있음

---

## 2. 구조 차이 — 블록 단위로 선택함

![행렬로 본 attention 연산 — GQA (dense) · MSA · MSA2](figures/m01-matrix.png)

- **MSA:** 토큰마다 색인 키를 두고(②), 블록 안 최댓값을 블록 점수로 씀. KV head마다 블록 16개를 선택하고(③), 선택한 블록을 블록 단위로 읽음(④) ([MSA 논문][msa] §3.1)
- **MSA2:** 4토큰을 색인 키 1개로 합치고 FP4로 저장함. head 128개가 KV 1개를 같이 쓰고, 블록이 16토큰으로 작아짐. KV 1개를 K와 V로 같이 쓰고, V는 RoPE를 뺀 192폭만 씀 ([MSA2 논문][msa2] §2.2)

![스텝마다 읽는 캐시 양](figures/m02-read-bytes.png)

- **읽는 양:** GQA dense 대비 8K에서 37.5%, 1M에서 12.7%. 선택한 블록은 문맥과 관계없이 2 MiB로 고정임
- **색인 키가 대부분임:** 색인 키는 항상 12.5%(1,024 B 중 128 B)임. 문맥 16K부터는 색인 키가 선택한 KV보다 많음. 긴 문맥에서 MSA가 읽는 양 대부분은 연속으로 읽는 색인 키임

---

## 3. 추가 연산 — 블록 읽기 · 변환은 숨기고, 선택 단계는 숨기지 못함

![GQA (dense) 대비 추가 연산과 처리 방식](figures/m03-added-ops.png)

- **색인 점수:** 별도 커널이고 문맥에 비례함. MSA2에서 문맥 1M decode 시 층 시간 중 색인의 몫은 배치 2에서 16%, 배치 64에서 56%, 배치 128에서 63%였음 ([MFlashKV][mfkv] §3)
- **top-k:** 블록 단위라 후보가 적음 (1M에서 T/128 = 8,192개). TensorRT-LLM 방식(히스토그램 + 삽입 정렬)을 가져와 씀 ([sparse_topk_select.cuh][main-topk])
- **추측 토큰(MTP):** 토큰 8개(본 토큰 1 + 추측 7)가 각자 블록을 선택하고, 커널도 토큰마다 따로 읽음 ([커널 README][q8-mtp]). 여러 토큰이 같은 블록을 선택하면 같은 블록을 다시 읽음

| **판정 — 블록 읽기 · 변환은 숨김, 선택 단계는 숨기지 못함.** 블록 읽기와 NVFP4 → FP8 변환은 attention 커널 안에서 겹침. 색인 점수 · top-k는 별도 커널이고, 긴 문맥에서는 색인 키 읽기가 가장 큼 ([선택 단계 문서](select-claude.md)) |
|---|

---

## 4. 흩어 읽기 — 적재 방식과 HBM

### 4.1 적재 방식 — 블록 1개 = TMA 명령 1번

![선택한 블록의 적재 방식](figures/m04-copy.png)

- **적재 단위:** 페이지 = 블록 = 128토큰임. K 또는 V 타일 1개(NVFP4 값 8 KiB + scale 1 KiB = 9,216 B)를 TMA 명령 1번으로 복사함 ([traits L69 · L105][q8-tr-tma] · [데이터 형식][q8-fmt])
- **warp 역할:** 16개 = softmax 4 · 보정 4 · 행렬곱 1 · 페이지 주소 1 · 스케줄 1 · 읽기 1 · 변환 4 ([traits L24–L39][q8-tr-warp])
- **동시 읽기 요청량:** 읽기 버퍼 8단 × 9 KiB = CTA 1개당 최대 72 KiB ([traits L50–L56][q8-tr-stage]). B200 HBM 대역폭을 채우는 데 SM 1개당 약 18 ~ 32 KB가 필요하므로 충분함
- **버리는 바이트:** 없음. 블록 1개가 연속 9 KiB(32 B 섹터 288개)임

| **판정 — 흩어짐 손해가 거의 없음.** 블록이 커서 선택한 블록을 읽는 일이 연속 읽기와 같음. DSA(행 656 B)나 CSA(행 288 ~ 528 B)보다 읽기 단위가 약 15 ~ 30배 큼 |
|---|

### 4.2 읽기 병목 — 읽기 시간이 계산 시간의 약 18배

![토큰 1개를 처리하는 시간](figures/m05-hbm.png)

- **MSA:** KV 1개를 q head 16개만 같이 써서 계산 시간이 짧음. 행렬곱을 FP8 스펙으로 계산해도 읽기 시간이 18배(FP8 KV) · 10배(NVFP4 KV) 김
- **실측과 일치함:** 논문의 1M decode 속도 향상 7.6배(H800)는 읽는 양 비율 7.9배(= 1 ÷ 0.127)와 거의 같음 ([MSA 논문][msa] Fig. 4). vLLM도 decode가 "메모리 대역폭에 묶인다"고 적음 ([vLLM M3.1][vllm])
- **MSA2:** head 128개가 KV 1개를 같이 써서 계산 시간과 읽기 시간이 거의 같음. 실제 계산 효율이 스펙의 80%보다 낮으면 계산 병목이 됨

| **판정 — 읽기 병목 (공개 HBM 사용률 없음).** MSA는 읽은 바이트에 비례해 시간이 듦. 다만 블록 단위로 연속으로 읽어서, 흩어 읽기 효율은 연속 읽기와 같은 수준으로 볼 수 있음 |
|---|

| 결론이 바뀌는 조건 | 결과 |
|---|---|
| 추측 토큰 8개 (MTP) | 토큰마다 따로 읽음 → 선택한 KV 읽기가 최대 8배. 겹친 블록이 L2에서 읽히면 줄어듦 (확인 안 됨) |
| MSA2처럼 블록이 16토큰으로 작아짐 | 블록 1개가 여전히 4 KiB라 버리는 바이트는 없음. 블록 수가 8배라 같은 대역폭을 내려면 더 많은 읽기 요청을 동시에 진행해야 함 |
| prefill (쿼리 많음) | 선택한 블록을 여러 쿼리가 다시 읽음 → 반복 순서를 바꿔 KV 블록을 한 번만 읽음 (4.3) |

<details>
<summary>계산 방법 — 토큰 1개 기준</summary>

| 항목 | 계산식 | 값 |
|---|---|---|
| MSA 계산 | KV head 4 × q head 16 × 2 × (QK 128 + PV 128) | 32,768 FLOP |
| MSA 계산 시간 | ÷ B200 FP8 스펙 4,500 TFLOPS | 0.007 ns |
| MSA 읽기 (FP8) | KV head 4 × (K 128 + V 128) × 1 B = 1,024 B ÷ 8,000 GB/s | 0.128 ns → 계산의 18배 |
| MSA 읽기 (NVFP4) | 타일 9,216 B × (K, V) 2 × KV head 4 ÷ 128토큰 = 576 B | 0.072 ns → 계산의 10배 |
| MSA2 계산 | q head 128 × 2 × (QK 256 + PV 192) | 114,688 FLOP → 0.025 ns |
| MSA2 읽기 | 256 B (K = V · FP8) | 0.032 ns → 계산의 1.3배 |
| 읽는 양 비율 (1M) | 색인 128 B ÷ 1,024 B + 선택한 2 MiB ÷ (1M × 1,024 B) | 12.5% + 0.2% = 12.7% → 7.9배 |

- **행렬곱은 FP8:** 쿼리 FP8 · KV NVFP4 → FP8로 변환한 뒤 FP8로 곱함 ([커널 README][q8-fmt] L7). 계산 시간은 스펙 기준이라 실제보다 짧게 잡은 값임
- **SM 1개당 필요한 동시 읽기 요청량:** 8,000 GB/s × 왕복 330 ~ 600 ns ÷ SM 148개 ≈ 18 ~ 32 KB

</details>

### 4.3 prefill — 반복 순서를 바꿔 KV 블록을 한 번만 읽음

| 항목 | 내용 |
|---|---|
| 문제 | 쿼리마다 블록을 선택하므로, 쿼리 기준으로 반복하면(Q-outer) 같은 KV 블록을 선택한 쿼리 수만큼 다시 읽음 |
| MSA의 방법 (KV-outer) | KV 블록 1개를 shared memory에 두고, 그 블록을 선택한 쿼리들을 차례로 가져와 계산함. 부분 결과는 따로 모아 합침 ([prefill 커널][main-kvo] · [MSA 논문][msa] §4.2) |
| B200 실측 (Fireworks, FP8) | 약 980 TFLOPS · HBM 4.1 TB/s. FlashInfer의 Q-outer보다 1.9 ~ 2.4배 빠름 ([Fireworks][fw]) |
| MSA2 | head 128개가 쿼리 타일을 채워서 다시 Q-outer로 바꿈 ([MSA2 논문][msa2] §4.2.1) |

---

## 5. MSA2에서 바뀐 것

### 5.1 head 수와 블록 크기를 HW에 맞춤

| 항목 | MSA (M3) | MSA2 (M4) | 바꾼 이유 (논문) |
|---|---|---|---|
| KV를 같이 쓰는 q head | 16 | 128 | 같은 KV 1바이트로 하는 계산이 8배 → 읽기 병목이 풀림. K = V라 읽는 양도 절반 |
| head 폭 | 128 | 256 (V는 192) | exp 1번당 행렬곱을 2배로 늘려 softmax 시간을 행렬곱 안에 숨김. V에서 RoPE를 빼 FP8로도 정확도 유지 |
| 블록 | 128토큰 | 16토큰 = 4 KiB | 계산과 읽기 비율이 블록 크기와 무관해짐. SSD 페이지 1개와 같아 SSD에서 읽을 때 낭비 없음. 블록 번호가 16비트에 들어감 (1M ÷ 16 = 65,536) |
| 색인 | 토큰마다 키 1개 | 4토큰 → 키 1개 · FP4 | 색인 cache · 계산이 1/4 |
| 선택하는 시점 | 같은 층 | 2층 앞 상태로 미리 선택함 | 점수 계산 · SSD 읽기를 앞 층 계산과 겹침 |
| decode 속도 (MSA = 1) | 1 | 8.00 | attention 커널만 비교 · 색인 · top-k 제외 · GPU 종류는 밝히지 않음 |

- **근거:** [MSA2 논문][msa2] §2.2 · §3.1 · §3.3 · §4.1 · Fig. 13, [M4 보고서][m4] §2.4 · §3.1
- **층 사이 재사용은 안 함:** 이웃한 층이 선택한 블록은 32K에서 60% 넘게 겹침. 그런데 그대로 재사용하면 RULER multi-key 정확도가 크게 떨어져서 MSA2는 층마다 새로 선택함 ([MSA2 논문][msa2] App. D). 층 사이 재사용을 쓰는 DeepSeek-V4.1과 반대임

### 5.2 KV를 SSD에 두기 (MFlashKV)

![MSA2의 KV를 SSD에 두기](figures/m06-offload.png)

- **HBM에 두는 것:** 압축한 색인 키, sink · 최근 블록(고정), GPU마다 LRU 캐시 1개. 캐시에 없는 블록만 NVMe에서 4 KiB씩 읽고, GPU가 NVMe 명령을 직접 만들어 CPU를 거치지 않음 ([MFlashKV][mfkv])
- **캐시 적중률이 높은 이유:** 추측 토큰 8개 × 128 = 1,024번 선택 결과가 블록 294 ~ 311개에 몰림. 다음 스텝에도 약 2/3를 다시 선택함. 그래서 적중률이 91.5%(안정 상태)임
- **결과:** 처리량 53.8K tok/s (전부 HBM에 둘 때 38.8K). 768세션에서 전부 HBM 대비 99.3% (TPOT 25 ms 안) ([MFlashKV][mfkv] Table 3)

| **판정 — HBM 밖에 KV를 둘 수 있는 구조.** 블록 = SSD 페이지, 2층 앞에서 미리 선택, 높은 재선택 비율 덕분에 SSD 읽기를 계산 시간 안에 숨김 |
|---|

---

## 6. 결론

| **결론** — MSA는 KV 1개를 q head 16개만 같이 써서 읽기가 병목임. 하지만 128토큰 블록을 연속으로 읽어 흩어짐 자체의 손해는 거의 없음. 속도는 "읽는 바이트 ÷ HBM 대역폭"으로 정해지고, 긴 문맥에서는 색인 키 읽기가 가장 큼 |
|---|

- **DSA · CSA와 다른 점:** 읽기 병목임. HBM 대역폭과 KV 형식(NVFP4)이 속도를 바로 바꿈
- **흩어 읽기 효율은 문제가 아님:** 읽기 단위가 9 ~ 16 KiB 연속이고, 읽기 버퍼가 최대 72 KiB라 연속 읽기와 같은 수준임
- **MSA2의 방향:** KV를 공유하는 head 수를 늘려 계산 시간과 읽기 시간을 맞추고, 블록을 SSD 페이지에 맞춰 HBM 밖 저장을 열었음

### 시뮬레이터 입력값

| 항목 | MSA (M3) | MSA2 (M4) |
|---|---|---|
| 읽는 KV (요청 1개 · 쿼리 토큰 1개 · 층 1개) | KV head 4 × 16블록 × 32 KiB = 2 MiB (FP8) · NVFP4면 1.1 MiB | 128블록 × 4 KiB = 512 KiB |
| 계산량 | 2,048토큰 × 32,768 FLOP | 2,048토큰 × 114,688 FLOP |
| 병목 | 읽기 → 읽는 바이트 ÷ HBM 대역폭 | 균형 → 둘 다 계산해 긴 쪽 |
| `read_efficiency` | 연속 읽기와 같은 값 (블록 16 KiB) | 연속 읽기와 같은 값 (블록 4 KiB) |
| 선택 단계 | 색인 키 T × 128 B 읽기 + top-k (T/128개 중 16, KV head마다) | 색인 키 T/4개 (FP4) 읽기 + top-k (T/16개 중 128) |
| 추측 토큰 (MTP) | 선택한 KV 읽기 × 토큰 수 (L2 재사용은 빼고) | 1,024번 선택함 → 블록 약 300개만 읽음 |
| KV를 SSD에 둠 | — | HBM 캐시 미적중 비율 8.5% × 4 KiB ÷ SSD 대역폭, 계산과 겹침 |

### 남은 확인

| 확인할 것 | 방법 |
|---|---|
| decode 실제 HBM 사용률 (공개 값 없음) | `nv_dev` 커널 벤치마크 + Nsight Compute `dram__throughput` |
| 추측 토큰끼리 겹친 블록의 L2 재사용 여부 | 같은 벤치마크에서 `q_len_per_req` 1 · 8로 L2 적중률 비교 |
| 색인 점수 · top-k 커널 시간 | 문맥 32K · 128K · 1M, 배치 1 · 64에서 Nsight Systems |
| MSA2 커널의 실제 계산 효율 | 커널 공개 후 다시 확인 |

---

## 출처

| 출처 | 쓴 내용 |
|---|---|
| MSA `nv_dev` `0fb4f84` ([커널 README][q8-fmt] · [traits][q8-tr-tma] · [브랜치 README][nv-fi]) | NVFP4 형식 · 9,216 B 타일 · warp 역할 · 8단 버퍼 · MTP · 외부 FlashInfer |
| MSA `main` `3418b9c` ([README][main-nv] · [interface.py][main-ni] · [top-k][main-topk] · [prefill 커널][main-kvo]) | 공개 상태 · sparse decode 없음 · top-k 방식 · KV-outer |
| [MSA 논문][msa] · [MSA2 논문][msa2] · [M4 보고서][m4] · [MFlashKV][mfkv] · [M3 config][hf-m3] | 구조 · 1M 속도 · MSA2 설계 이유 · SSD 저장 · 색인 비중 |
| [vLLM M3.1 블로그][vllm] · [Fireworks 블로그][fw] | 색인 키 128 B · decode 메모리 병목 · prefill B200 실측 |

[nv]: https://github.com/MiniMax-AI/MSA/tree/0fb4f84eba9a36a244f8952d6d89dbc33085c121
[q8-fmt]: https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/inference/msa_v1/attention/decode/q8kv4/README.md#L52-L64
[q8-mtp]: https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/inference/msa_v1/attention/decode/q8kv4/README.md#L73-L74
[q8-tr-tma]: https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/inference/msa_v1/attention/decode/q8kv4/csrc/include/sm100/common/sm100_fmha_q8kv4_traits.hpp#L69-L105
[q8-tr-warp]: https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/inference/msa_v1/attention/decode/q8kv4/csrc/include/sm100/common/sm100_fmha_q8kv4_traits.hpp#L24-L39
[q8-tr-stage]: https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/inference/msa_v1/attention/decode/q8kv4/csrc/include/sm100/common/sm100_fmha_q8kv4_traits.hpp#L50-L56
[nv-fi]: https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/README.md#L258-L262
[main-nv]: https://github.com/MiniMax-AI/MSA/blob/3418b9cf6811c501b75efb6a399c42713d65a8f8/README.md#L25-L27
[main-gpu]: https://github.com/MiniMax-AI/MSA/blob/3418b9cf6811c501b75efb6a399c42713d65a8f8/README.md#L52
[main-ni]: https://github.com/MiniMax-AI/MSA/blob/3418b9cf6811c501b75efb6a399c42713d65a8f8/python/fmha_sm100/cute/interface.py#L1578-L1579
[main-topk]: https://github.com/MiniMax-AI/MSA/blob/3418b9cf6811c501b75efb6a399c42713d65a8f8/python/fmha_sm100/csrc/include/sparse_topk_select.cuh#L11-L20
[main-kvo]: https://github.com/MiniMax-AI/MSA/blob/3418b9cf6811c501b75efb6a399c42713d65a8f8/python/fmha_sm100/cute/src/sm100/fwd/atten_fwd.py#L88-L142
[hf-m3]: https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/8f11016727d9e05be3ca12d45ce8ad88ccb2bafe/config.json
[msa]: https://arxiv.org/abs/2606.13392
[msa2]: https://arxiv.org/abs/2612.07395
[m4]: https://arxiv.org/abs/2612.11484
[mfkv]: https://arxiv.org/abs/2612.09588
[vllm]: https://vllm.ai/blog/2026-10-23-minimax-m31-flash
[fw]: https://fireworks.ai/research/minimax-m3-sparse-attention-kernel-blackwell
