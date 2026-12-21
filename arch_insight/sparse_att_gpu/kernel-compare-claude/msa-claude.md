# MSA · MSA2 흩어진 KV 읽기의 GPU 효율 — 간결판

<sub>기준: MiniMax-AI/MSA `nv_dev` 브랜치의 B200 sparse decode 커널 (KV NVFP4 · 커밋 [`0fb4f84`][nv]) · 차원: MiniMax-M3 · 비교: GQA dense (같은 차원) · MSA2 (MiniMax-M4): 논문만 · 그림: [make_msa_figures.py](figures/make_msa_figures.py) · 2026-12-21</sub>

| **요약** |
|---|
| ① **병목 — memory-bound라 HBM 효율이 곧 속도임.** KV 1개를 q head 16개만 같이 써서 읽기가 계산의 18배임. 1M decode 속도 향상(7.6배)이 읽는 양 감소(7.9배)와 거의 같음 |
| ② **HBM 효율 요인 — 블록이 커서 연속 읽기 수준 (추정).** 블록 1개가 연속 9 ~ 16 KiB이고 CTA당 읽기 버퍼가 72 KiB라 흩어짐의 손해가 거의 없음 (코드 확인 · 실측 없음) |
| ③ **선택 단계 — 색인 키 읽기가 가장 큼.** 색인 점수 · top-k는 별도 커널이고, 문맥 16K부터 색인 키를 읽는 양이 선택한 KV보다 많음. top-k는 후보가 블록 단위라 작음 |
| ④ **GQA 대비 시간 — 약 2.5K부터 빠르고, 긴 문맥에서는 8배 안쪽에서 멈춤 (추정).** 요청 64개에서 8K 38% → 1M 13%(7.7배)로 논문 실측과 맞음. 한계는 색인 키 읽기(KV의 1/8)임 |
| ⑤ **MSA2 — 계산과 읽기를 맞추고 KV를 SSD에 둠.** head 128개가 KV 1개를 같이 쓰고, 블록을 SSD 페이지와 같은 4 KiB로 줄여 HBM 캐시 적중률 91.5%로 처리량을 높임 |

---

## 1. 구조 — 블록 단위로 선택함

![행렬로 본 attention 연산 — GQA (dense) · MSA · MSA2](figures/m01-matrix.png)

- **MSA:** 토큰마다 색인 키(FP8 128 B)를 두고, 블록 안 최댓값을 블록 점수로 씀. KV head 4개가 각자 128토큰 블록 16개(2,048토큰)를 선택해 블록 단위로 읽음 ([MSA 논문][msa] §3.1)
- **읽는 양:** GQA dense 대비 8K 37.5% → 1M 12.7%. 색인 키가 항상 12.5%라, 문맥 16K부터 선택한 KV(2 MiB 고정)보다 많음
- **공개 상태:** B200 sparse decode는 커뮤니티가 관리하는 `nv_dev` 브랜치의 KV NVFP4 커널뿐임. Hopper 커널과 MSA2 커널은 공개되지 않음 ([main README][main-nv] · [interface.py][main-ni])

<details>
<summary>차원 · 읽는 양 · 공개 상태</summary>

| 항목 | GQA dense (기준) | MSA (M3) | MSA2 (M4) |
|---|---|---|---|
| head | q 64개 · KV 4개 · 폭 128 → KV 1개를 q 16개가 같이 씀 | 같음 | q 128개 · KV 1개 · 폭 256, K와 V가 같은 벡터 |
| 읽는 KV | T행 전체 | KV head마다 블록 16개 = 2,048행 | 블록 128개 = 2,048행 |
| 블록 1개 | — | 128토큰 · K · V 각 16 KiB (FP8) | 16토큰 = 4 KiB (SSD 페이지 1개) |
| 색인 키 | — | 토큰마다 1개 (FP8 128 B) | 4토큰마다 1개 · FP4 |

- **층 구성:** M3 60층 = full attention 3 + MSA 57 ([config][hf-m3]). M4는 68층 모두 MSA2 ([M4 보고서][m4] §2.1)
- **공개 상태:** `main` 브랜치는 SM100만 지원하고 sparse decode가 없음 ("not implemented"). `nv_dev`의 KV BF16 · FP8 decode는 외부 FlashInfer 바이너리를 씀 ([nv_dev README][nv-fi]). `main` README는 MSA2 커널이 `nv_dev`에 있다고 적었지만 실제로는 MSA v1 코드만 있음

![스텝마다 읽는 캐시 양](figures/m02-read-bytes.png)

</details>

---

## 2. 병목 — memory-bound라 HBM 효율이 곧 속도임

![토큰 1개를 처리하는 시간](figures/m05-hbm.png)

- **memory-bound:** KV 1개를 q head 16개만 같이 써서, 행렬곱을 FP8 스펙으로 계산해도 읽기 시간이 18배(FP8 KV) · 10배(NVFP4 KV)임
- **실측과 일치함:** 1M decode 속도 향상 7.6배(H800)가 읽는 양 비율 7.9배와 거의 같음 ([MSA 논문][msa] Fig. 4). vLLM도 decode가 메모리 대역폭에 묶인다고 적음 ([vLLM M3.1][vllm])
- **MSA2는 균형:** head 128개가 KV 1개를 같이 써서 계산과 읽기가 거의 같음 (스펙 기준). 실제 계산 효율이 80%보다 낮으면 compute-bound가 됨

| **판정 — memory-bound (공개 HBM 사용률 없음).** 시간은 읽는 바이트에 비례하고, HBM 효율이 그대로 속도가 됨 |
|---|

<details>
<summary>계산 방법 — 토큰 1개 기준</summary>

| 항목 | 계산식 | 값 |
|---|---|---|
| MSA 계산 | KV head 4 × q head 16 × 2 × (QK 128 + PV 128) | 32,768 FLOP → FP8 스펙 4,500 TFLOPS로 0.007 ns |
| MSA 읽기 (FP8) | KV head 4 × (K 128 + V 128) × 1 B = 1,024 B ÷ 8,000 GB/s | 0.128 ns → 계산의 18배 |
| MSA 읽기 (NVFP4) | 타일 9,216 B × (K, V) 2 × KV head 4 ÷ 128토큰 = 576 B | 0.072 ns → 계산의 10배 |
| MSA2 계산 · 읽기 | q head 128 × 2 × (QK 256 + PV 192) = 114,688 FLOP · 256 B (K = V · FP8) | 0.025 ns · 0.032 ns → 1.3배 |
| 읽는 양 비율 (1M) | 색인 128 B ÷ 1,024 B + 선택한 2 MiB ÷ (1M × 1,024 B) | 12.5% + 0.2% = 12.7% → 7.9배 |

- **행렬곱은 FP8:** 쿼리 FP8 · KV NVFP4 → FP8로 변환한 뒤 곱함 ([커널 README][q8-fmt] L7). 계산 시간은 스펙 기준이라 실제보다 짧게 잡은 값임

</details>

---

## 3. HBM 효율 요인 — 블록이 커서 연속 읽기 수준

![선택한 블록의 적재 방식](figures/m04-copy.png)

| 요인 | MSA 커널 | 판정 |
|---|---|---|
| ① 동시 읽기 요청량 | 읽기 버퍼 8단 × 9 KiB = CTA 1개당 최대 72 KiB ([traits L50–L56][q8-tr-stage]). 블록 1개(K 또는 V 타일 9,216 B)를 TMA 명령 1번으로 shared memory에 바로 적재함 ([traits][q8-tr-tma] · [형식][q8-fmt]) | 필요량(SM당 18 ~ 32 KB)보다 큼 |
| ② 읽기 단위 크기 | 연속 9 KiB (NVFP4) · 16 KiB (FP8). 버리는 바이트 0% | 연속 읽기에 가까움 (추정 · 4 KiB 이상 실측 없음) |
| ③ 읽는 범위 (TLB) | 층 1개의 KV가 최대 약 3 GB (B200 HBM 180 GB ÷ 60층) | A100 TLB 범위(64 GB)보다 좁아 해당 가능성 낮음 |

- **prefill:** 쿼리마다 블록을 선택해서, 쿼리 기준으로 반복하면 같은 블록을 여러 번 읽음. MSA는 KV 블록 기준으로 반복해 블록을 한 번만 읽고, B200에서 FlashInfer보다 1.9 ~ 2.4배 빠름 (약 980 TFLOPS · HBM 4.1 TB/s — [Fireworks][fw] · [prefill 커널][main-kvo])

| **판정 — 흩어짐의 손해가 거의 없음.** 읽기 단위가 DSA · CSA보다 15 ~ 30배 커서, 선택한 블록을 연속 읽기와 같은 효율로 읽음. 시뮬레이터에서는 연속 읽기 효율을 그대로 씀 |
|---|

---

## 4. 선택 단계 — 블록 읽기 · 변환은 숨기고, 색인 점수 · top-k는 숨기지 못함

![GQA (dense) 대비 추가 연산과 처리 방식](figures/m03-added-ops.png)

- **커널 안 (숨김):** 블록 읽기와 NVFP4 → FP8 변환. warp 16개가 읽기 · 변환 · 행렬곱 · softmax 등으로 역할을 나눠 서로 겹침 ([traits L24–L39][q8-tr-warp])
- **별도 커널 (숨기지 못함):** 색인 점수 · top-k. 색인 키(토큰마다 128 B)가 KV의 1/8이라, 문맥 16K부터 선택한 KV(2 MiB)보다 많이 읽음. MSA2 1M decode에서 층 시간 중 색인 몫은 배치 2에서 16%, 배치 128에서 63%임 ([MFlashKV][mfkv] §3)
- **추측 토큰(MTP):** 토큰 8개가 각자 블록을 선택하고 커널도 토큰마다 따로 읽음. 같은 블록을 선택하면 다시 읽음 ([커널 README][q8-mtp])

| **판정 — 블록 읽기 · 변환은 숨기고, 선택 단계는 숨기지 못함.** 긴 문맥에서는 색인 키 읽기가 가장 큼. top-k는 후보가 블록 단위(1M에서 KV head마다 8,192개)라 작음 |
|---|

---

## 5. GQA 대비 시간 — 약 2.5K부터 빠르고, 긴 문맥에서는 색인 키 읽기가 한계

![GQA (dense) 대비 MSA 층 시간](figures/m07-latency.png)

- **약 2.5K부터 빠름:** 선택한 KV는 문맥과 관계없이 2,048토큰(2 MiB)이고, 색인 키는 KV의 1/8임. 문맥이 선택하는 토큰 수(2,048)보다 조금만 길어도 dense보다 읽는 양이 적음. 요청 1개 · 64개 모두 같음
- **긴 문맥에서는 8배 안쪽에서 멈춤:** 1M에서 색인 키 읽기가 MSA 시간의 97%임 (요청 64개). 속도 향상은 KV ÷ 색인 키 = 8배를 넘지 못하고, 추정 7.7배는 논문 실측 7.6배(H800)와 맞음
- **요청 1개는 top-k 몫이 더해짐:** top-k는 요청 37개(KV head 4개 × 37 = SM 148개)까지 같은 시간에 끝나, 요청이 1개면 그 시간을 혼자 씀. 1M에서 11 µs로 MSA 시간의 37%이고, 속도 향상은 4.9배임

| **판정 (추정) — 문맥 약 2.5K부터 MSA가 빠르고, 긴 문맥에서는 약 8배에서 멈춤.** 남는 비용은 색인 키 읽기(KV의 1/8)이고, 요청이 적으면 top-k가 더해짐 |
|---|

<details>
<summary>추정 방법 · 값 · 결론이 바뀌는 조건</summary>

- **조건:** B200 · decode 1스텝 · MSA 층 1개 · 요청마다 쿼리 토큰 1개 · KV FP8 · GPU 1장이 층 전체를 처리함. 시간 = 커널마다 max(계산, 읽기)를 더함
- **dense (GQA):** 요청마다 T × 1,024 B ÷ (8 TB/s × 90%). 연속 읽기 효율 90%는 H800 dense 커널 실측을 B200에도 쓴 값임
- **MSA attention:** 요청마다 2,048토큰 × 1,024 B = 2 MiB를 같은 효율로 읽음 (블록이 연속 16 KiB라 연속 읽기로 봄)
- **색인 점수:** 요청마다 T × 128 B를 같은 효율로 읽음 (decode에서는 행렬곱보다 읽기가 김)
- **top-k:** KV head마다 블록 T/128개 중 16개. 쿼리 1개 = min(14.3 µs + 0.472 ns × N, 11.2 µs × N ÷ 8,192) ([GVR 논문][gvr] Table 6 · B200 radix 실측에 맞춘 값). SM 148개만큼 나란히 실행함
- **뺀 것:** 커널 실행 고정 시간 · 점수 배열 쓰기 · HBM 용량

| 문맥 | 요청 1개 · dense | MSA | 요청 64개 · dense | MSA |
|---|---|---|---|---|
| 8K | 1.2 µs | 0.5 µs (45%) | 75 µs | 28 µs (38%) |
| 32K | 4.7 µs | 1.2 µs (26%) | 298 µs | 57 µs (19%) |
| 128K | 19 µs | 4.0 µs (22%) | 1,193 µs | 171 µs (14%) |
| 1M | 149 µs | 30 µs (20%) | 9,544 µs | 1,234 µs (13%) |

| 결론이 바뀌는 조건 | 결과 |
|---|---|
| 요청 1개는 읽을 양(2 MiB)이 B200이 늘 보내 둬야 하는 양(약 3 MB)보다 적음 | HBM 효율이 90%보다 낮을 수 있음. attention이 10배 느려져도(2.9 µs) 128K에서 36%로 결론은 같고, 손익 분기는 약 25K로 늦어짐 |
| MSA 자체 top-k ([top-k][main-topk])는 후보가 적음 | 위 식보다 짧을 수 있음 → 요청 1개의 긴 문맥 결과가 좋아짐 |
| 추측 토큰 8개 (MTP) | MSA는 토큰마다 따로 읽어 선택한 KV 읽기가 8배인데, dense는 토큰 8개가 KV를 한 번 같이 읽음. 손익 분기가 약 18K로 늦어짐 (겹친 블록의 L2 재사용은 빼고) |

- **MSA2:** 커널이 공개되지 않아 비교하지 않음

</details>

---

## 6. MSA2 — head 수 · 블록 크기를 HW에 맞추고 KV를 SSD에 둠

![MSA2의 KV를 SSD에 두기](figures/m06-offload.png)

- **계산과 읽기를 맞춤:** KV를 같이 쓰는 q head를 16 → 128개로 늘려 같은 KV로 하는 계산이 8배가 됨. K = V라 읽는 양도 절반임. 스펙 기준으로 계산 시간과 읽기 시간이 거의 같음 ([MSA2 논문][msa2] §2.2)
- **블록 = SSD 페이지:** 블록을 128 → 16토큰(4 KiB)으로 줄여 SSD 페이지 1개와 맞춤. 2층 앞 상태로 미리 선택해 점수 계산 · SSD 읽기를 앞 층 계산과 겹침 ([MSA2 논문][msa2] §3.1 · §3.3)
- **SSD에 KV를 둠:** HBM에는 색인 키 · 최근 블록 · LRU 캐시만 두고, 캐시에 없는 블록만 NVMe에서 4 KiB씩 읽음. 추측 토큰 8개의 선택이 블록 약 300개에 몰려 적중률이 91.5%이고, 처리량은 53.8K tok/s (전부 HBM에 둘 때 38.8K)임 ([MFlashKV][mfkv] Table 3)

| **판정 — HBM 밖에 KV를 둘 수 있는 구조.** 블록 = SSD 페이지, 2층 앞에서 미리 선택, 높은 재선택 비율로 SSD 읽기를 계산 시간 안에 숨김. 층 사이 재사용은 정확도가 크게 떨어져 쓰지 않음 ([MSA2 논문][msa2] App. D) |
|---|

<details>
<summary>MSA2 변경 상세 · 결론이 바뀌는 조건</summary>

| MSA2 변경 | MSA (M3) | MSA2 (M4) | 바꾼 이유 (논문) |
|---|---|---|---|
| head 폭 | 128 | 256 (V는 192) | exp 1번당 행렬곱을 2배로 늘려 softmax 시간을 행렬곱 안에 숨김. V에서 RoPE를 빼 FP8로도 정확도 유지 |
| 블록 | 128토큰 | 16토큰 = 4 KiB | 계산과 읽기 비율이 블록 크기와 무관해짐. 블록 번호가 16비트에 들어감 (1M ÷ 16 = 65,536) |
| 색인 | 토큰마다 키 1개 | 4토큰 → 키 1개 · FP4 | 색인 cache · 계산이 1/4 |
| decode 속도 (MSA = 1) | 1 | 8.00 | attention 커널만 비교 · 색인 · top-k 제외 · GPU 종류는 밝히지 않음 |

- **근거:** [MSA2 논문][msa2] §2.2 · §3.1 · §3.3 · §4.1 · Fig. 13, [M4 보고서][m4] §2.4 · §3.1. prefill은 head 128개가 쿼리 타일을 채워서 다시 쿼리 기준 반복으로 바꿈 (§4.2.1)

| 결론이 바뀌는 조건 | 결과 |
|---|---|
| 추측 토큰 8개 (MTP) | 토큰마다 따로 읽음 → 선택한 KV 읽기가 최대 8배. 겹친 블록이 L2에서 읽히면 줄어듦 (확인 안 됨) |
| 블록이 16토큰으로 작아짐 (MSA2) | 블록 1개가 4 KiB라 버리는 바이트는 없음. 블록 수가 8배라 같은 대역폭을 내려면 동시 읽기 요청이 더 많아야 함 |

</details>

---

## 7. 시뮬레이터 입력값

| 항목 | MSA (M3) | MSA2 (M4) |
|---|---|---|
| 읽는 KV (요청 1개 · 쿼리 토큰 1개 · 층 1개) | KV head 4 × 16블록 × 32 KiB = 2 MiB (FP8) · NVFP4면 1.1 MiB | 128블록 × 4 KiB = 512 KiB |
| 계산량 | 2,048토큰 × 32,768 FLOP | 2,048토큰 × 114,688 FLOP |
| 병목 · HBM 효율 | memory-bound · 연속 읽기 효율 | 균형 (둘 다 계산해 긴 쪽) · 연속 읽기 효율 |
| 선택 단계 | 색인 키 T × 128 B 읽기 + top-k (KV head마다 T/128개 중 16 · 쿼리마다 14.3 µs + 0.472 ns × T/128, SM 수만큼 나란히) | 색인 키 T/4개 (FP4) 읽기 + top-k (T/16개 중 128) |
| 추측 토큰 (MTP) | 선택한 KV 읽기 × 토큰 수 (L2 재사용은 빼고) | 1,024번 선택 → 블록 약 300개만 읽음 |
| KV를 SSD에 둠 | — | HBM 캐시 미적중 비율 8.5% × 4 KiB ÷ SSD 대역폭, 계산과 겹침 |

| 남은 확인 | 방법 |
|---|---|
| decode 실제 HBM 사용률 (공개 값 없음 · 요청 1개 포함) | `nv_dev` 커널 벤치마크 + Nsight Compute `dram__throughput` |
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
| [GVR 논문][gvr] | top-k B200 실측 (후보 8K ~ 128K) |

[nv]: https://github.com/MiniMax-AI/MSA/tree/0fb4f84eba9a36a244f8952d6d89dbc33085c121
[q8-fmt]: https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/inference/msa_v1/attention/decode/q8kv4/README.md#L52-L64
[q8-mtp]: https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/inference/msa_v1/attention/decode/q8kv4/README.md#L73-L74
[q8-tr-tma]: https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/inference/msa_v1/attention/decode/q8kv4/csrc/include/sm100/common/sm100_fmha_q8kv4_traits.hpp#L69-L105
[q8-tr-warp]: https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/inference/msa_v1/attention/decode/q8kv4/csrc/include/sm100/common/sm100_fmha_q8kv4_traits.hpp#L24-L39
[q8-tr-stage]: https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/inference/msa_v1/attention/decode/q8kv4/csrc/include/sm100/common/sm100_fmha_q8kv4_traits.hpp#L50-L56
[nv-fi]: https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/README.md#L258-L262
[main-nv]: https://github.com/MiniMax-AI/MSA/blob/3418b9cf6811c501b75efb6a399c42713d65a8f8/README.md#L25-L27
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
[gvr]: https://arxiv.org/abs/2604.22312
