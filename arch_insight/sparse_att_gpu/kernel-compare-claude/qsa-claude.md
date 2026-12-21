# QSA 흩어진 KV 읽기의 GPU 효율 — 간결판

<sub>기준: SGLang의 QSA decode 경로 (커밋 [`9aa213f`][s]) · 차원: Qwen3.8-Flash-Next · 비교: GQA dense (같은 차원) · 실측: B200 (SGLang PR) · MI355X (AMD PR) · 비교 실측: A100 무작위 읽기 · H800 dense · 그림: [make_qsa_figures.py](figures/make_qsa_figures.py) · 2026-12-21</sub>

| **요약** |
|---|
| ① **병목 — memory-bound라 HBM 효율이 곧 속도임.** KV 1개를 q head 12개만 같이 써서 읽기가 계산의 23배임 |
| ② **HBM 효율 요인 — 동시 읽기 요청량이 정함.** 쿼리 1개 3% → 128 ~ 256개 74 ~ 78%로, 쿼리가 많으면 같은 512 B 무작위 읽기 실험(A100 84%)과 비슷함 |
| ③ **선택 단계 · 복사 — 모두 별도 커널.** 색인 점수 · top-k에 더해, SGLang B200 기본 경로는 선택한 KV를 새 버퍼에 복사해 attention이 직접 읽기의 2.2 ~ 2.9배 걸림 |
| ④ **GQA 대비 시간 — 요청 64개는 약 3.5K부터, 요청 1개는 약 200K부터 빠름 (추정).** 요청 64개는 1M에서 4%(24배)임. 요청 1개는 HBM 효율 3%와 top-k 때문에 1M에서도 55%임 |

---

## 1. 구조 — 4토큰 블록을 선택함

![행렬로 본 attention 연산 — GQA (dense) · QSA](figures/q01-matrix.png)

- **QSA:** 4토큰 키를 평균해 색인 키 1개(BF16, 토큰당 64 B)로 만들고, 쿼리 토큰마다 블록 512개(2,048토큰)를 선택함. 선택 결과를 head 24개 · KV head 2개가 같이 씀. 읽기 단위는 토큰 1개 · KV head 1개의 K 또는 V(BF16 512 B)임
- **읽는 양:** GQA dense 대비 8K 28.2% → 128K 4.7%. 색인 키가 선택한 KV보다 많아지는 문맥은 BF16 KV 약 66K, FP4 KV 약 18K임

<details>
<summary>차원 · 읽는 양</summary>

| 항목 | GQA dense (기준) | QSA |
|---|---|---|
| head | q 24개 · KV 2개 · 폭 256 → KV 1개를 q 12개가 같이 씀 | 같음 |
| 읽는 KV | T행 전체 | 블록 512개 = 2,048행 + 채우는 중인 마지막 블록의 0 ~ 3행 |
| KV 형식 | BF16 2,048 B/토큰 | BF16 기본 · FP8 · FP4 (Blackwell 자동 선택) |

- **층 구성:** 48층 = linear attention 36 + QSA 12 (4층마다 1개) ([config][hf]). sink · 창 없이 채우는 중인 마지막 블록만 항상 포함함 ([논문][p] 식 19 · [kernel.py][s-expand])

![스텝마다 읽는 캐시 양](figures/q02-read-bytes.png)

</details>

---

## 2. 병목 — memory-bound라 HBM 효율이 곧 속도임

![토큰 1개를 처리하는 시간](figures/q04-hbm.png)

- **memory-bound:** KV 1개를 q head 12개만 같이 써서, 행렬곱을 BF16 스펙으로 계산해도 읽기 시간이 23배(BF16 KV) · 6배(FP4 KV)임
- **결과:** attention 시간 = 읽는 바이트 ÷ (HBM 스펙 × HBM 효율). 비교한 종류 중 HBM 효율이 실제로 속도를 정하는 경우임

| **판정 — memory-bound.** 계산 실측이 없어도 읽기가 23배 길어 결론이 같음. HBM 효율이 절반이면 attention 시간이 2배임 |
|---|

---

## 3. HBM 효율 요인 — 동시 읽기 요청량이 정함

| 요인 | QSA | 판정 |
|---|---|---|
| ① 동시 읽기 요청량 | 쿼리 수(decode: 배치 크기 × 요청당 쿼리 토큰 수)에 따라 바뀜 | 영향 큼: 쿼리 1개 3% → 128 ~ 256개 74 ~ 78% |
| ② 읽기 단위 크기 | BF16 512 B · FP8 256 B · FP4 값 128 B + scale 16 B | BF16은 연속 읽기보다 12 ~ 16%p 낮음. FP8은 49%로 원인 미확인 |
| ③ 읽는 범위 (TLB) | 층 1개의 KV가 최대 약 15 GB (B200 HBM 180 GB ÷ QSA 12층) | A100 TLB 범위(64 GB)보다 좁아 해당 가능성 낮음 |

### 3.1 동시 읽기 요청량 — 쿼리 수가 많아야 효율이 나옴

![QSA가 선택한 KV를 읽을 때의 HBM 효율 — 공개 실측과 비교](figures/q06-concurrency.png)

- **쿼리가 많으면 74 ~ 78%:** MI355X 쿼리 128개 78% · B200 쿼리 256개 74%로, 같은 512 B 무작위 읽기 실험(A100 84%)과 비슷하고 연속 읽기(90%)보다 12 ~ 16%p 낮음. B200 쿼리 64개는 53%임
- **쿼리가 적으면 크게 낮음:** 쿼리 1개는 3%임 (토큰마다 무작위 위치를 읽는 최악 조건 — [AMD aiter PR][aiter]). 동시 읽기 요청량이 적어 HBM 대역폭 대부분이 쓰이지 않음. B200에서 쿼리 1 ~ 32개는 공개 실측이 없음

### 3.2 읽기 단위 크기 — KV 형식별 예상 효율 (추정)

| KV 형식 | 읽기 단위 | 가장 가까운 공개 실측 | 예상 HBM 효율 |
|---|---|---|---|
| BF16 (기본) | 512 B | 쿼리 128 ~ 256개 74 ~ 78% · 64개 53% · 1개 3% | 쿼리가 많으면 70%대 · 64개 50%대 · 적으면 크게 낮음 |
| FP8 | 256 B | MI355X 쿼리 128개 49% | 50% 안팎. A100 무작위 256 B(74%)보다 낮아 읽기 단위만으로는 설명되지 않음 |
| FP4 | 값 128 B + scale 16 B | QSA 값 없음 · A100 무작위 128 B 65% | BF16보다 낮을 수 있음 |

| **판정 — 흩어짐 자체보다 동시 읽기 요청량이 효율을 정함.** 쿼리가 많으면 HBM 스펙의 74 ~ 78%로 연속 읽기와 차이가 작고, 쿼리가 적으면 크게 떨어짐 |
|---|

---

## 4. 선택 단계 · 복사 — 모두 별도 커널로 실행됨

![GQA (dense) 대비 추가 연산과 처리 방식](figures/q03-added-ops.png)

- **색인 점수 · top-k:** 별도 커널임 ([mqa.py][s-score] · [fast_topk][s-topk]). 색인 키(토큰마다 64 B)를 모두 읽고, top-k는 쿼리마다 약 14 µs + 후보 1만 개당 약 4.7 µs임 (B200 실측 — [GVR 논문][gvr] Table 6). 블록이 512개 이하인 짧은 문맥은 생략하고, MTP draft 단계는 앞 선택 결과를 다시 씀 ([LMSYS][b1])
- **선택한 KV 복사 — HBM 효율이 아니라 읽는 바이트를 늘림:** NVIDIA 기본 경로는 선택한 KV를 읽어 새 버퍼에 쓰고, dense 커널이 다시 읽음 ([fused_kv.py][s-fused]). 선택한 KV가 HBM을 3번 거침

![선택한 KV를 읽는 방법에 따른 attention 시간](figures/q05-copy.png)

- **B200 실측:** 쿼리 256개에서 기본 경로 262 µs, 직접 읽기 91 µs, 하한 84 µs. 쿼리 64개에서 70 · 32 · 21 µs. 하한 = 선택한 KV를 스펙의 80%(6.4 TB/s)로 한 번 읽는 시간 ([SGLang PR #51976][pr51976])
- **구현 상태:** 기본 경로는 64토큰 페이지 33개 버퍼에 복사한 뒤 FlashInfer dense decode를 씀 ([backend][s-default]). 직접 읽기 커널은 아직 PR이고 BF16만 지원함. H100 · H200 경로는 FlashAttention 3가 복사 없이 읽음 ([backend][s-sm90] · [vLLM qsa.py][v-qsa])

| **판정 — 모두 숨기지 못함.** 색인 점수 · top-k는 attention 앞에 그대로 더해지고, 복사 경로는 attention 시간을 직접 읽기의 2.2 ~ 2.9배로 만듦 |
|---|

---

## 5. GQA 대비 시간 — 요청 64개는 약 3.5K부터, 요청 1개는 약 200K부터 빠름

![GQA (dense) 대비 QSA 층 시간](figures/q07-latency.png)

- **요청 64개 — 약 3.5K부터 빠름:** 선택한 KV(2,051토큰)를 HBM 효율 53%로 읽는 시간은 dense가 약 3,500토큰을 읽는 시간과 같음. 그보다 긴 문맥부터 빠르고, 1M에서 24배임. 남는 비용은 색인 키 읽기(KV의 1/32)와 top-k임
- **요청 1개 — 약 200K부터 빠름:** 쿼리 1개는 효율이 3%라 선택한 KV를 읽는 데 17.5 µs가 걸림 (dense 약 60K토큰분). top-k도 후보 1개(4토큰)에 0.47 ns로, dense가 4토큰을 읽는 시간(1.1 ns)의 약 40%임. 그래서 1M에서도 dense의 55%임
- **결론이 바뀌는 조건:** 기본 경로(복사)면 요청 64개의 손익 분기가 약 8K로 늦어짐. 쿼리 1개의 KV를 여러 SM이 나눠 읽으면(split-KV) 요청 1개의 손익 분기가 크게 앞당겨지지만, B200 쿼리 1 ~ 32개 실측은 없음

| **판정 (추정) — 요청이 많으면 약 3.5K부터 QSA가 빠르고, 1M에서 약 24배임.** 요청이 적으면 선택한 KV를 읽는 효율(3%)과 top-k가 손익을 정해, 약 200K부터 빨라짐 |
|---|

<details>
<summary>추정 방법 · 값 · 논문 수치와 비교</summary>

- **조건:** B200 · decode 1스텝 · QSA 층 1개 · 요청마다 쿼리 토큰 1개 · KV BF16 · 직접 읽기 · GPU 1장이 층 전체를 처리함 (TP 없음). 시간 = 커널마다 max(계산, 읽기)를 더함
- **dense (GQA):** 요청마다 T × 2,048 B ÷ (8 TB/s × 90%). 연속 읽기 효율 90%는 H800 dense 커널 실측을 B200에도 쓴 값임
- **QSA attention:** 요청마다 2,051 × 2,048 B ÷ (8 TB/s × HBM 효율). 효율은 쿼리 1개 3%(MI355X) · 64개 53%(B200) 실측
- **색인 점수:** 요청마다 T × 64 B ÷ (8 TB/s × 90%)
- **top-k:** 쿼리마다 블록 T/4개 중 512개. min(14.3 µs + 0.472 ns × N, 11.2 µs × N ÷ 8,192) ([GVR 논문][gvr] Table 6 · B200 radix 실측에 맞춘 값). 쿼리 148개(SM 수)까지 나란히 실행함
- **뺀 것:** 색인 키 압축 커널 · 커널 실행 고정 시간 · 점수 배열 쓰기 · HBM 용량 (요청 64개 × 128K 이상은 GPU 1장에 들어가지 않음)

| 문맥 | 요청 1개 · dense | QSA | 요청 64개 · dense | QSA |
|---|---|---|---|---|
| 8K | 2.3 µs | 20 µs (874%) | 149 µs | 71 µs (48%) |
| 32K | 9.3 µs | 29 µs (311%) | 597 µs | 93 µs (16%) |
| 128K | 37 µs | 48 µs (130%) | 2,386 µs | 168 µs (7.0%) |
| 1M | 298 µs | 165 µs (55%) | 19,089 µs | 798 µs (4.2%) |

- **TP8이면:** GPU마다 dense KV는 절반(1,024 B/토큰)이 되지만 색인 키 · top-k는 그대로라, 긴 문맥 속도 향상이 줄어듦
- **논문 수치와 비교:** 1M에서 decode 커널이 FlashInfer GQA보다 4.9배 빠름 ([논문][p] Fig. 6). 읽는 양으로 기대되는 값(약 30배)보다 훨씬 작음. 시험이 쿼리 16개로 쿼리 수가 적은 조건이고, 논문은 원인을 밝히지 않음

</details>

---

## 6. 시뮬레이터 입력값

| 항목 | 값 |
|---|---|
| 읽는 KV (요청 1개 · 쿼리 토큰 1개 · 층 1개) | 2,051 × KV 크기 (BF16 2,048 B · FP8 1,024 B · FP4 576 B) |
| 계산량 · 병목 | 2,051 × 24,576 FLOP · memory-bound |
| HBM 효율 | 쿼리 수에 따라 바꿈 (쿼리 1개 약 3% · 64개 약 50% · 128 ~ 256개 약 75%) |
| 복사 여부 | 복사 경로면 선택한 KV 바이트 × 3 (읽기 + 쓰기 + 다시 읽기), 직접 읽기면 × 1 |
| 선택 단계 | 색인 키 T × 64 B 읽기 + top-k (쿼리마다 14.3 µs + 0.472 ns × T/4, 쿼리 148개까지 나란히). 블록 512개 이하면 생략. MTP draft 단계는 생략 |

| 남은 확인 | 방법 |
|---|---|
| 쿼리 수 · KV 형식별 HBM 효율 (B200, 현재 쿼리 64 · 256개 두 점뿐) | SGLang QSA decode 벤치마크를 쿼리 1 ~ 256개 · BF16 · FP8 · FP4로 실행 |
| FP8 효율이 낮은 원인 | 같은 벤치마크에서 Nsight Compute로 warp 정지 원인 확인 |
| 색인 점수 · top-k 시간 | 문맥 32K · 128K · 1M에서 Nsight Systems |

<details>
<summary>계산 방법 · 실측 조건</summary>

| 항목 | 계산식 | 값 |
|---|---|---|
| 토큰 1개 계산 | q head 24 × 2 × (QK 256 + PV 256) | 24,576 FLOP → BF16 스펙 2,250 TFLOPS로 0.011 ns |
| 토큰 1개 읽기 (BF16) | KV head 2 × (K 256 + V 256) × 2 B = 2,048 B ÷ 8,000 GB/s | 0.256 ns → 계산의 23배 |
| 토큰 1개 읽기 (FP4) | KV head 2 × 2 × (값 128 B + scale 16 B) = 576 B | 0.072 ns → 계산의 6배 |
| B200 환산 (쿼리 256개) | 256 × 2,051 × 1,024 B (GPU 1장 = KV head 1개) ÷ 91 µs | 5.9 TB/s = 스펙의 74% |
| B200 환산 (쿼리 64개) | 64 × 2,051 × 1,024 B = 134 MB ÷ 32 µs | 4.2 TB/s = 스펙의 53% · 스펙대로면 17 µs |
| 색인 키 > 선택한 KV | T × 64 B > 2,051 × 2,048 B | T > 약 66K (FP4 KV: 약 18K) |

- **실측 조건:** B200 = QSA 층 1개 · TP8 · KV BF16 · 문맥 32K. MI355X = TP1 · 쿼리 1개 · 128개 · HBM에 캐시 없음(cold). 직접 읽기 적용 시 요청 256개 decode 1스텝이 17.42 → 15.44 ms
- **비교 값:** A100 = 모든 SM의 모든 warp가 무작위 위치를 읽음 · 범위 64 GB 이하 ([Walker 2024][walker]). 연속 읽기 = H800 FlashMLA dense 커널의 KV 읽기 3,000 GB/s ([dense 설계 문서][fm-dense])

</details>

---

## 출처

| 출처 | 쓴 내용 |
|---|---|
| SGLang `9aa213f` ([backend 기본][s-default] · [H100 경로][s-sm90] · [복사 커널][s-fused] · [펼치기][s-expand] · [색인 점수][s-score] · [top-k][s-topk] · [색인 cache][s-pool]) | 경로별 읽기 방법 · 복사 · 색인 키 64 B · 블록 펼치기 |
| [SGLang PR #51976][pr51976] · [AMD aiter PR #6670][aiter] | B200 기본 · 직접 읽기 · 하한 시간 · MI355X 쿼리 수별 대역폭 |
| [Walker 2024][walker] · [FlashMLA dense 설계 문서][fm-dense] | 비교 기준: A100 무작위 읽기 (128 · 256 · 512 B씩) · H800 연속 읽기 90% |
| [Qwen3.8 config][hf] · [논문][p] · [LMSYS 블로그][b1] · [vLLM qsa.py][v-qsa] | 차원 · 구조 · MTP 재사용 · vLLM 경로 · 1M 속도 |
| [GVR 논문][gvr] | top-k B200 실측 (후보 8K ~ 128K) |

[s]: https://github.com/sgl-project/sglang/tree/9aa213f253d3f42eff25e8ec9580fda03e8fe3a1
[s-default]: https://github.com/sgl-project/sglang/blob/9aa213f253d3f42eff25e8ec9580fda03e8fe3a1/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py#L2271-L2474
[s-sm90]: https://github.com/sgl-project/sglang/blob/9aa213f253d3f42eff25e8ec9580fda03e8fe3a1/python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py#L2700-L2719
[s-fused]: https://github.com/sgl-project/sglang/blob/9aa213f253d3f42eff25e8ec9580fda03e8fe3a1/python/sglang/srt/layers/attention/qsa/fused_kv.py#L7-L202
[s-expand]: https://github.com/sgl-project/sglang/blob/9aa213f253d3f42eff25e8ec9580fda03e8fe3a1/python/sglang/srt/layers/attention/qsa/kernel.py#L157-L260
[s-score]: https://github.com/sgl-project/sglang/blob/9aa213f253d3f42eff25e8ec9580fda03e8fe3a1/python/sglang/srt/layers/attention/qsa/mqa.py#L319-L417
[s-topk]: https://github.com/sgl-project/sglang/blob/9aa213f253d3f42eff25e8ec9580fda03e8fe3a1/python/sglang/kernels/ops/attention/fast_topk.py#L17-L69
[s-pool]: https://github.com/sgl-project/sglang/blob/9aa213f253d3f42eff25e8ec9580fda03e8fe3a1/python/sglang/srt/mem_cache/qsa_kv_pool.py#L85-L100
[v-qsa]: https://github.com/vllm-project/vllm/blob/df833f56604230b808bd8059426af1d1c206e9d6/vllm/models/qwen4_exp/nvidia/ops/qsa.py#L88-L200
[pr51976]: https://github.com/sgl-project/sglang/pull/51976
[aiter]: https://github.com/ROCm/aiter/pull/6670
[hf]: https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/main/config.json
[p]: https://arxiv.org/abs/2608.30320
[b1]: https://www.lmsys.org/blog/2026-08-26-qwen-flash-next
[walker]: https://arxiv.org/abs/2405.11425
[fm-dense]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250422-new-kernel-deep-dive.md
[gvr]: https://arxiv.org/abs/2604.22312
