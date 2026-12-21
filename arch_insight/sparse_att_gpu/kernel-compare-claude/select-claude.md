# 선택 단계 (색인 점수 · top-k · 재사용) — 간결판

<sub>대상: DSA · CSA · MSA · QSA 공통 · 근거: TensorRT-LLM · vLLM · DeepGEMM 코드와 공개 실측 (B200 중심) · 그림: [make_select_figures.py](figures/make_select_figures.py) · 2026-12-21</sub>

| **요약** |
|---|
| ① **구성:** 색인 점수(행렬곱)와 top-k(같은 점수 배열을 여러 번 훑음) 2단계임. 둘 다 attention 커널 밖의 별도 커널이고, 시간이 문맥에 비례함 |
| ② **비중:** decode에서 문맥이 길수록 커짐. 문맥 4K에서 26%, 128K에서 61%, 1M에서 90% (색인 점수 + top-k ÷ 선택 + attention, LongCat · 배치 4). prefill에서도 문맥 128K에서 층 시간의 47%임 |
| ③ **시뮬레이터:** 색인 점수는 지금 기능(행렬곱 + 읽기)으로 표현됨. top-k는 행렬곱이 아니고 HBM 대역폭도 약 8%만 써서 roofline 식으로 계산되지 않음. "쿼리마다 고정 시간 + 후보당 시간" 식이 별도로 필요함. 층 사이 · 스텝 사이 재사용 비율로 횟수를 줄임 |

---

## 1. 선택 단계의 구성

![선택 단계의 흐름](figures/k01-pipeline.png)

| 종류 | 색인 키 (토큰당) | 후보 N | 선택 개수 k | 선택 결과를 같이 쓰는 head |
|---|---|---|---|---|
| DSA (DeepSeek-V3.2) | 132 B (FP8 128 + scale 4) | T | 2,048 | 128 |
| CSA (DeepSeek-V4-Flash) | 33 B (4토큰마다 132 B) | T/4 | 512 | 64 |
| MSA (MiniMax-M3) | 128 B (FP8) | 블록 T/128개 | 블록 16개 | KV head 1개 몫 (16) |
| MSA2 (MiniMax-M4) | 4토큰마다 1개 · FP4 | 블록 T/16개 | 블록 128개 | 128 |
| QSA (Qwen3.8) | 64 B (4토큰마다 BF16 256 B) | 블록 T/4개 | 블록 512개 | 24 |

- **색인 점수:** 색인 q(head 4 ~ 64개 × 128)와 색인 키를 곱함. DSA는 후보 1개에 16,384 FLOP, 키 132 B라 바이트당 계산이 작음. 그래서 decode에서는 키를 읽는 시간이 김 ([NVIDIA][ncd] · [DeepGEMM 시험 코드][dg-test])
- **점수 배열:** 두 커널을 합치지 않으면 점수를 HBM에 썼다가 top-k가 다시 읽음. vLLM은 B200 prefill에서 두 커널을 합쳐 배열을 쓰지 않음 ([fused_mqa_topk][vl-fused])
- **top-k:** 점수를 4번(16 → 11 → 11 → 10비트)에 나눠 히스토그램을 만들고 후보를 좁힘. 단계마다 배열을 다시 훑어서, 배열을 모두 약 6번 읽음 ([GVR 논문][gvr] §2.2 · [vLLM top-k][vl-topk])

---

## 2. 비중 — 문맥이 길수록 attention보다 커짐

![decode 층 시간 중 선택 단계의 비중](figures/k02-share.png)

- **decode:** attention은 문맥과 관계없이 약 0.10 ms인데, 선택 단계는 0.034 ms(4K) → 0.930 ms(1M)로 늘어남 ([LongCat][longcat] Table 1)
- **다른 실측도 같은 경향:**
  - V3.2 prefill, 128K: 층 시간의 47% ([NVIDIA][ncd] Fig. 1)
  - DSA 모델 decode, 200K: 약 43% (색인을 4분의 1로 줄이면 58 → 86 tok/s, H100 — [IndexCache][idxcache] Table 1)
  - MSA2 decode, 1M: 배치 2에서 16%, 배치 128에서 63% ([MFlashKV][mfkv] §3)
- **배치 1에서는 고정 시간:** V3.2 · 8 × H200에서 층마다 약 40 ~ 47 µs이고, 문맥 10K · 128K에서 거의 같음 ([Multi-layer Indexer][mli] Table 1에서 환산)

| **판정 — 긴 문맥에서는 선택 단계가 attention보다 오래 걸림.** 시뮬레이터에서 빠지면 긴 문맥 decode 시간을 크게 낮게 예측함. 짧은 문맥 · 작은 배치에서는 고정 시간이 큼 |
|---|

---

## 3. top-k — 행렬곱이 아니며 HBM 대역폭의 약 8%만 사용함

![top-k 시간](figures/k03-topk.png)

- **후보 수에 비례:** B200 · 쿼리 1개에서 후보 8K → 128K일 때 11 → 76 µs. 같은 후보의 색인 키를 HBM에서 한 번 읽는 시간(128K에서 2.5 µs)의 30배임 ([GVR 논문][gvr] Table 6)
- **HBM 사용률이 낮은 이유:** 쿼리 1개의 점수 배열을 CTA 1개(스레드 512개)가 맡고, shared memory 히스토그램을 갱신하며 훑음. V3.2 조건 평균으로 B200 HBM의 8.3%만 씀 ([GVR V2 블로그][b29])
- **구현 차이가 큼:** 쿼리 64개 × 후보 9,295개에서 torch.topk 106 µs, 전용 커널 14.3 µs (7.4배 — [TensorRT-LLM][b15] Table 1)
- **쿼리가 많을 때:** 쿼리마다 CTA가 따로 실행되어 병렬로 처리함. 쿼리 64개를 14.3 µs에 처리해, 쿼리 1개 시간(약 18 µs)과 비슷한 수준임

| **판정 — roofline 식으로 계산되지 않음.** 바이트 ÷ 대역폭으로 계산하면 실제 시간의 약 30분의 1로 나옴. "쿼리마다 고정 시간 + 후보당 시간 × N" 식이 별도로 필요함 |
|---|

---

## 4. 재사용 — 층 사이 · 스텝 사이

![층마다 새로 선택하는 비율](figures/k04-layer-reuse.png)

- **층 사이:** 새로 선택하지 않는 층은 색인 점수 · top-k를 건너뛰고 앞 층의 인덱스를 씀. GLM-5.2는 78층 중 21층만 새로 선택하고, 1M에서 토큰당 계산이 2.9배 적음 ([GLM-5.2 config][glm-cfg] · [GLM-5.2 블로그][glm-blog])
- **정확도 저하는 작음:** 4층마다 1번만 선택하면 긴 문맥 점수가 50.2 → 49.9 ([IndexCache][idxcache] Table 2). 단, MSA2는 이웃 층의 선택 결과가 60% 넘게 같아도 재사용하면 정확도가 크게 떨어져 재사용하지 않음 ([MSA2 논문][msa2] App. D)

![이전 스텝과 선택 결과가 겹치는 비율](figures/k05-step-overlap.png)

- **스텝 사이:** 이웃한 두 스텝의 top-k가 47 ~ 72% 겹침 ([GVR V2 블로그][b29])
- **GVR:** 이전 스텝 결과를 시작값으로 써서 훑는 횟수를 3 ~ 4번에서 1 ~ 2번으로 줄임. 결과는 정확한 top-k와 같음. top-k가 평균 1.88배 빨라지고, 문맥 100K에서 토큰당 시간이 7.5% 줄었음 (B200 × 8 · 배치 1 · MTP 없음 — [GVR 논문][gvr] Table 12)
- **추측 토큰(MTP):** QSA · LongCat · GLM-5.2는 draft 단계에서 선택 단계를 건너뛰고 앞 결과를 씀

| **판정 — 재사용 비율이 선택 단계 시간을 그대로 줄임.** 층 사이 재사용은 횟수를 21 ~ 50%로, 스텝 사이 재사용은 top-k 시간을 약 절반으로 줄임. 둘 다 시뮬레이터 입력값으로 둘 수 있음 |
|---|

---

## 5. 결론

| **결론** — 선택 단계는 attention 커널 밖의 별도 커널이고, 긴 문맥에서는 attention보다 오래 걸림. 색인 점수는 행렬곱 + 읽기로 표현되지만, top-k는 roofline 식으로 계산되지 않아 별도 모델링이 필요함 |
|---|

### 시뮬레이터 입력값

| 항목 | 식 | 값 |
|---|---|---|
| 색인 점수 · 읽기 | 요청 수 × N × 색인 키 크기 | 1절 표 |
| 색인 점수 · 계산 | 쿼리 수 × N × 2 × 색인 head × 128 | DSA 16,384 FLOP/후보 |
| 점수 배열 | 커널을 합치지 않으면 쿼리 수 × N × 4 B 쓰기 + top-k가 약 6번 읽음 | 합친 커널이면 0 |
| top-k | 쿼리마다 a + b × N. 쿼리 수가 SM 수를 넘으면 순차 처리 | B200 radix: a ≈ 14 µs, b ≈ 0.47 ns · GVR: a ≈ 19 µs, b ≈ 0.19 ns |
| 층 사이 재사용 | 위 세 항목 × 새로 선택하는 층 비율 | DSA 1 · MSA2 1 · LongCat 0.5 · GLM-5.2 0.27 · V4.1 0.21 |
| 스텝 사이 재사용 | top-k 시간 ÷ 속도 향상 | GVR 평균 1.88배 |
| 추측 토큰 (MTP) | draft 단계에서 선택 단계 생략 여부 | QSA · LongCat · GLM-5.2: 생략 |

<details>
<summary>top-k 식을 만든 방법</summary>

- **실측:** B200 · 쿼리 1개 · k = 2,048 · 점수 FP32 · L2 비움. 후보 8K · 16K · 32K · 64K · 128K에서 radix 11.2 · 22.0 · 32.9 · 47.9 · 76.1 µs, GVR 16.5 · 21.9 · 26.1 · 31.9 · 43.4 µs ([GVR 논문][gvr] Table 6)
- **직선 맞춤:** radix ≈ 14.3 µs + 0.472 ns × N, GVR ≈ 18.8 µs + 0.188 ns × N. 8K 점은 직선보다 아래임 (후보가 적으면 일찍 끝남)
- **HBM 대비:** 후보 1개당 약 6번 × 4 B = 24 B를 읽으므로, 쿼리 1개 처리 시 약 51 GB/s만 씀 (B200 실측 대역폭 6.9 TB/s의 0.7%)
- **적용 범위:** 후보 20만 개 이상은 쿼리 1개에 CTA 10개를 씀. 후보가 2,048개 이하면 정렬 없이 끝남

</details>

### 남은 확인

| 확인할 것 | 방법 |
|---|---|
| top-k 시간 표 (쿼리 1 ~ 1,024개 · 후보 8K ~ 1M · B200 · H200) | TensorRT-LLM · vLLM top-k 벤치마크 |
| 색인 점수 커널의 실제 HBM 사용률 | DeepGEMM MQA logits 벤치마크 + Nsight Compute |
| 재사용 비율과 정확도의 관계 | 모델별 긴 문맥 평가 (시뮬레이터 범위 밖) |

---

## 출처

| 출처 | 쓴 내용 |
|---|---|
| [GVR 논문][gvr] · [GVR V2 블로그][b29] · [TensorRT-LLM V3.2 블로그][b15] · [NVIDIA co-design 블로그][ncd] | top-k 방식 · B200 실측 · HBM 사용률 · 스텝 사이 겹침 · prefill 비중 |
| [LongCat][longcat] · [IndexCache][idxcache] · [Multi-layer Indexer][mli] · [MFlashKV][mfkv] · [MSA2 논문][msa2] | decode 비중 · 층 사이 재사용과 정확도 · 배치 1 고정 시간 |
| [GLM-5.2 config][glm-cfg] · [GLM-5.2 블로그][glm-blog] · [DeepGEMM 시험 코드][dg-test] · [vLLM top-k][vl-topk] · [vLLM 합친 커널][vl-fused] | IndexShare · 색인 키 132 B · top-k 일정 · 커널 합치기 |

[ncd]: https://developer.nvidia.com/blog/co-designing-sparse-attention-for-efficient-long-context-inference/
[b15]: https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog15_Optimizing_DeepSeek_V32_on_NVIDIA_Blackwell_GPUs.html
[b29]: https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog29_GVR_V2_Self_Sampling_Exact_TopK_for_Sparse_Attention.html
[gvr]: https://arxiv.org/abs/2604.22312
[longcat]: https://arxiv.org/abs/2608.01662
[idxcache]: https://arxiv.org/abs/2603.12201
[mli]: https://arxiv.org/abs/2611.03768
[mfkv]: https://arxiv.org/abs/2612.09588
[msa2]: https://arxiv.org/abs/2612.07395
[glm-cfg]: https://huggingface.co/zai-org/GLM-5.2/blob/main/config.json
[glm-blog]: https://huggingface.co/blog/zai-org/glm-52-blog
[dg-test]: https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/tests/test_attention.py#L279-L305
[vl-topk]: https://github.com/vllm-project/vllm/blob/df833f56604230b808bd8059426af1d1c206e9d6/csrc/attention/dsa/topk/top_k_per_row.cu#L16-L33
[vl-fused]: https://github.com/vllm-project/vllm/blob/df833f56604230b808bd8059426af1d1c206e9d6/csrc/attention/dsa/fused_mqa_topk/fused_mqa_topk.cu#L4-L14
