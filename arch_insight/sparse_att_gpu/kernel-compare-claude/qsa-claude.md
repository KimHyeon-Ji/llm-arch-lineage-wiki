# QSA 흩어진 KV 읽기의 GPU 효율 — 간결판

<sub>기준: SGLang의 QSA decode 경로 (커밋 [`9aa213f`][s]) · 차원: Qwen3.8-Flash-Next · 비교: GQA dense (같은 차원) · 실측: B200 (SGLang PR) · MI355X (AMD PR) · 비교 실측: A100 무작위 읽기 · H800 dense · 그림: [make_qsa_figures.py](figures/make_qsa_figures.py) · 2026-12-21</sub>

| **요약** |
|---|
| ① **구조:** 4토큰 블록마다 색인 키 1개를 두고 블록 512개(2,048토큰)를 선택함. 선택 결과를 head 24개 · KV head 2개가 같이 씀. 읽기 단위는 토큰 1개 · KV head 1개의 K 또는 V(BF16 512 B)임 |
| ② **검증:** 토큰 1개의 읽기 시간이 계산 시간의 약 23배인 읽기 병목이라 HBM 읽기 속도가 곧 속도임. 그런데 NVIDIA용 기본 경로는 선택한 KV를 새 버퍼에 복사한 뒤 dense 커널을 돌려서, 하한의 약 3배 시간이 걸림 (B200 실측) |
| ③ **결론:** 흩어 읽기 효율이 실제로 속도를 정하는 경우임. 효율을 가장 크게 바꾸는 것은 동시에 처리하는 쿼리 수와 구현(복사 여부)임. 토큰마다 무작위 위치여도 쿼리 128개를 함께 처리하면 HBM 스펙의 78%가 나옴. 같은 크기를 무작위로 읽는 실험(A100 84%)과 같은 수준임 |

---

## 1. 비교 대상

| 항목 | GQA dense (기준) | QSA |
|---|---|---|
| head | q 24개 · KV 2개 · 폭 256 → KV 1개를 q 12개가 같이 씀 | 같음 |
| 읽는 KV | T행 전체 | 블록 512개 = 2,048행 + 채우는 중인 마지막 블록의 0 ~ 3행 |
| 색인 키 | — | 4토큰마다 1개 (BF16 128폭 = 토큰당 64 B) |
| 선택 단위 | — | 쿼리 토큰마다 1번. head 24개 · KV head 2개가 같이 씀 |
| KV 형식 | BF16 2,048 B/토큰 | BF16 기본 · FP8 · FP4 (Blackwell 자동 선택) |

- **층 구성:** 48층 = linear attention 36 + QSA 12 (4층마다 1개) ([config][hf])
- **sink · 창 없음:** 항상 포함하는 것은 채우는 중인 마지막 블록의 토큰뿐임 ([논문][p] 식 19 · [kernel.py][s-expand])

| 구현 | 선택한 KV를 읽는 방법 |
|---|---|
| SGLang · B200 (기본) | 선택한 KV를 64토큰 페이지 33개(2,112행) 버퍼에 복사 → FlashInfer dense decode ([backend][s-default]) |
| SGLang · H100 · H200 | 선택한 자리를 페이지 크기 1인 표로 넘김 → FlashAttention 3가 복사 없이 직접 읽음 · BF16만 ([backend][s-sm90]) |
| vLLM | Triton split-K 커널 1개가 블록 번호를 받아 복사 없이 직접 읽음 ([vLLM qsa.py][v-qsa]) |
| AMD · 기타 | 전용 직접 읽기 커널 (MI355X FlyDSL 등) |

---

## 2. 구조 차이 — 4토큰 블록을 선택함

![행렬로 본 attention 연산 — GQA (dense) · QSA](figures/q01-matrix.png)

- **차이:** 4토큰 키를 평균해 색인 키 1개로 만들고(②), 점수 상위 512블록을 선택함(③). 블록 1개 = 4토큰이라 선택한 KV는 토큰 2,051개를 따로 읽는 것과 거의 같음(④)
- **같은 부분:** attention 식(⑤)은 GQA와 같고, 점수 폭만 T열에서 2,051열로 줄어듦

![스텝마다 읽는 캐시 양](figures/q02-read-bytes.png)

- **읽는 양:** GQA dense 대비 8K에서 28.2%, 128K에서 4.7%. 색인 키는 항상 3.1%(2,048 B 중 64 B)임
- **색인 키가 선택한 KV를 넘는 지점:** BF16 KV에서는 문맥 약 66K, FP4 KV에서는 약 18K임

---

## 3. 추가 연산 — 모두 별도 커널로 실행됨

![GQA (dense) 대비 추가 연산과 처리 방식](figures/q03-added-ops.png)

- **색인 점수 · top-k:** TileLang 점수 커널과 top-k 커널이 별도로 실행됨 ([mqa.py][s-score] · [fast_topk][s-topk]). 블록이 512개 이하인 짧은 문맥은 점수 계산을 건너뜀
- **선택한 KV 복사:** 기본 경로에서는 HBM의 선택한 KV를 읽고, 새 버퍼에 쓰고, dense 커널이 다시 읽음 ([fused_kv.py][s-fused]). 선택한 KV를 3번 읽고 씀
- **추측 토큰(MTP):** draft 단계는 앞에서 선택 결과를 그대로 다시 쓰고, 색인 · top-k 단계를 건너뜀 ([LMSYS][b1])

| **판정 — 숨기지 못함.** 색인 점수 · top-k · 복사가 모두 별도 커널임. 특히 복사는 기본 경로의 attention 시간을 약 3배로 만듦 (4.1) |
|---|

---

## 4. 흩어 읽기 — 구현과 HBM

### 4.1 기본 경로는 복사해서 읽음 — 하한의 약 3배

![선택한 KV를 읽는 방법에 따른 attention 시간](figures/q05-copy.png)

- **기본 경로:** 쿼리 256개에서 262 µs. 선택한 KV를 HBM에서 한 번만 읽는 하한(84 µs)의 3.1배임. 하한은 스펙의 80%(6.4 TB/s)로 읽는 시간임 ([SGLang PR #51976][pr51976])
- **직접 읽기:** 선택한 자리를 바로 읽으면 91 µs로 하한의 92% 수준임. 이 커널은 아직 PR이고 BF16만 지원함
- **효과:** 요청 256개 decode 1스텝이 17.42 → 15.44 ms (11% 단축)

| **판정 — 구현이 가장 큰 변수.** 같은 GPU · 같은 바이트에서도 복사 여부로 attention 시간이 약 3배 차이 남. 시뮬레이터에서 "선택한 KV를 복사하는지 여부"를 입력값으로 둬야 함 |
|---|

### 4.2 읽기 병목 — 읽기 시간이 계산 시간의 약 23배

![토큰 1개를 처리하는 시간](figures/q04-hbm.png)

- **계산 시간이 짧음:** KV 1개를 q head 12개만 같이 씀. 행렬곱을 BF16 스펙으로 계산해도 읽기 시간이 23배(BF16 KV) · 6배(FP4 KV) 김
- **결과:** attention 속도 = 읽는 바이트 ÷ 실제 HBM 읽기 속도. 그래서 실제 HBM 읽기 속도(흩어 읽기 효율)가 그대로 속도가 됨

### 4.3 HBM 효율 — 쿼리 수가 많으면 무작위 읽기 실험과 같은 수준

![QSA가 선택한 KV를 읽을 때의 HBM 효율 — 공개 실측과 비교](figures/q06-concurrency.png)

- **HBM 효율 = 실제 읽기 속도 ÷ HBM 스펙.** QSA는 읽기가 속도를 정해서 이 값이 곧 attention 속도임. 비교 기준은 연속 읽기 90%(H800 dense 커널)와, 같은 512 B를 무작위 위치에서 읽는 실험 84%(A100)임
- **쿼리 수가 많으면 74 ~ 78%, 적으면 크게 낮음:** MI355X 쿼리 128개 78% · B200 쿼리 256개 74%로 무작위 읽기 실험과 같은 수준임. B200 쿼리 64개는 53%임. 토큰마다 무작위 위치를 읽는 최악 조건에서 쿼리 1개는 3%로, 동시 읽기 요청량이 적어 HBM 대역폭 대부분이 쓰이지 않음 ([AMD aiter PR][aiter])
- **FP8은 효율이 낮음:** 읽는 양이 절반인데 시간은 20%만 줄어 49%임. A100 무작위 읽기는 256 B씩도 74%라 읽기 단위 크기만으로는 설명되지 않음. 변환이 더해진 영향일 수 있음 (원인 미확인)

| **판정 — 흩어짐보다 동시 읽기 요청량이 중요함.** 512 B 읽기 단위를 무작위로 읽어도 쿼리 수가 많으면 HBM 스펙의 74 ~ 78%로, 같은 크기의 무작위 읽기 실험(84%)이나 연속 읽기(90%)와 차이가 작음. 쿼리 수가 적으면 대부분의 시간이 HBM 응답 대기임 |
|---|

| KV 형식 | 읽기 단위 | 가장 가까운 공개 실측 | 예상 HBM 효율 (추정) |
|---|---|---|---|
| BF16 (기본) | 512 B | 쿼리 128 ~ 256개 74 ~ 78% · 64개 53% · 1개 3% | 쿼리가 많으면 70%대 · 64개 50%대 · 적으면 크게 낮음 |
| FP8 | 256 B | MI355X 쿼리 128개 49% | 50% 안팎 (원인 미확인) |
| FP4 | 값 128 B + scale 16 B | QSA 값 없음 · A100 무작위 128 B씩 65% | 공개 값 없음. 읽기 단위가 작아 BF16보다 낮을 수 있음 |

| 결론이 바뀌는 조건 | 결과 |
|---|---|
| 배치가 작음 (쿼리 1 ~ 8개) | HBM 사용률이 낮음 → 고정 시간(커널 시작 · 응답 대기)이 속도를 정함 |
| 직접 읽기 커널이 기본이 됨 | 기본 경로의 3배 손해가 없어짐 → 하한의 90%대 |

<details>
<summary>계산 방법</summary>

| 항목 | 계산식 | 값 |
|---|---|---|
| 토큰 1개 계산 | q head 24 × 2 × (QK 256 + PV 256) | 24,576 FLOP → BF16 스펙 2,250 TFLOPS로 0.011 ns |
| 토큰 1개 읽기 (BF16) | KV head 2 × (K 256 + V 256) × 2 B = 2,048 B ÷ 8,000 GB/s | 0.256 ns → 계산의 23배 |
| 토큰 1개 읽기 (FP4) | KV head 2 × 2 × (값 128 B + scale 16 B) = 576 B | 0.072 ns → 계산의 6배 |
| 색인 키 | BF16 128폭 × 2 B ÷ 4토큰 | 64 B/토큰 = KV의 3.1% |
| B200 환산 대역폭 (쿼리 256개) | 256 × 2,051 × 1,024 B (GPU 1장 = KV head 1개) ÷ 91 µs | 5.9 TB/s = 스펙의 74% |
| B200 환산 대역폭 (쿼리 64개) | 64 × 2,051 × 1,024 B = 134 MB ÷ 32 µs | 4.2 TB/s = 스펙의 53% |
| 쿼리 64개를 시간으로 보면 | 134 MB ÷ 8 TB/s | 스펙대로 17 µs · 직접 읽기 커널 32 µs · 기본 경로 70 µs |
| 색인 키 > 선택한 KV | T × 64 B > 2,051 × 2,048 B | T > 약 66K (FP4 KV: 약 18K) |

- **실측 조건:** B200 = QSA 층 1개 · TP8 · KV BF16 · 문맥 32K. MI355X = TP1 · 쿼리 1개 · 128개 · HBM에 캐시 없음(cold)
- **비교 값:** A100 = 모든 SM의 모든 warp가 무작위 위치를 읽음 · 범위 64 GB 이하 ([Walker 2024][walker]). 연속 읽기 = H800 FlashMLA dense 커널의 KV 읽기 3,000 GB/s ([dense 설계 문서][fm-dense])
- **논문 수치와 비교:** 1M에서 decode 커널이 FlashInfer GQA보다 4.9배 빠름 ([논문][p] Fig. 6). 읽는 양으로 기대되는 값(약 30배)보다 훨씬 작음. 시험이 요청 4개 · 쿼리 토큰 4개(쿼리 16개)로 쿼리 수가 적은 조건과 일치하는 결과이나, 논문은 원인을 밝히지 않음

</details>

---

## 5. 결론

| **결론** — QSA는 KV 1개를 q head 12개만 같이 써서 읽기가 속도를 정함. 이때 실제 읽기 속도를 정하는 것은 흩어짐 자체보다 동시에 처리하는 쿼리 수와 구현(복사 여부)임 |
|---|

- **DSA · CSA와 다른 점:** 읽기가 계산 시간 안에 숨지 않음. HBM 효율이 그대로 속도임
- **MSA와 다른 점:** 읽기 단위가 512 B로 작아(MSA는 9 ~ 16 KiB) 동시 읽기 요청량의 영향을 더 크게 받음
- **구현이 아직 초기 단계임:** NVIDIA 기본 경로가 복사를 하고, 직접 읽기 커널은 PR 단계임. 열린 QSA decode PR이 20개가 넘음

### 시뮬레이터 입력값

| 항목 | 값 |
|---|---|
| 읽는 KV (요청 1개 · 쿼리 토큰 1개 · 층 1개) | 2,051 × KV 크기 (BF16 2,048 B · FP8 1,024 B · FP4 576 B) |
| 계산량 | 2,051 × 24,576 FLOP |
| 병목 | 읽기 |
| `read_efficiency` | 동시에 처리하는 쿼리 수에 따라 바꿈 (쿼리 1개 약 3% · 64개 약 50% · 128 ~ 256개 약 75%) |
| 구현 배수 | 복사 경로면 선택한 KV 바이트 × 3 (읽기 + 쓰기 + 다시 읽기), 직접 읽기면 × 1 |
| 선택 단계 | 색인 키 T × 64 B 읽기 + top-k (T/4개 중 512). 블록 512개 이하면 생략 |
| 추측 토큰 (MTP) | draft 단계는 선택 단계 생략 |

### 남은 확인

| 확인할 것 | 방법 |
|---|---|
| 쿼리 수 · 읽기 단위 크기별 HBM 효율 (B200, 현재 쿼리 64 · 256개 두 점뿐) | SGLang QSA decode 벤치마크를 쿼리 1 ~ 256개 · BF16 · FP8 · FP4로 실행 |
| FP8 효율이 낮은 원인 | 같은 벤치마크에서 Nsight Compute로 warp 정지 원인 확인 |
| 색인 점수 · top-k 시간 | 문맥 32K · 128K · 1M에서 Nsight Systems |

---

## 출처

| 출처 | 쓴 내용 |
|---|---|
| SGLang `9aa213f` ([backend 기본][s-default] · [H100 경로][s-sm90] · [복사 커널][s-fused] · [펼치기][s-expand] · [색인 점수][s-score] · [top-k][s-topk] · [색인 cache][s-pool]) | 경로별 읽기 방법 · 복사 · 색인 키 64 B · 블록 펼치기 |
| [SGLang PR #51976][pr51976] · [AMD aiter PR #6670][aiter] | B200 기본 · 직접 읽기 · 하한 시간 · MI355X 쿼리 수별 대역폭 |
| [Walker 2024][walker] · [FlashMLA dense 설계 문서][fm-dense] | 비교 기준: A100 무작위 읽기 (128 · 256 · 512 B씩) · H800 연속 읽기 90% |
| [Qwen3.8 config][hf] · [논문][p] · [LMSYS 블로그][b1] · [vLLM qsa.py][v-qsa] | 차원 · 구조 · MTP 재사용 · vLLM 경로 · 1M 속도 |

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
