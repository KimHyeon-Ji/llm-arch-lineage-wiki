# Sparse attention 디바이스별 동작 입문 — 같은 일을 디바이스마다 다르게 처리함

<sub>앞 문서: [하드웨어 동작 입문](sparse-attention-tensor-dataflow-claude.md) (단계 ① ~ ⑥ · 메모리와 칩 · 유닛 3가지) · 기준: DSA decode 1스텝 · 층 1개 · 요청 1개 · 문맥 128K · 디바이스: GPU B200 (기준) · TPU Ironwood · Ascend 910C · Trainium2 · Groq LPU · HBM 밖 메모리 · 근거: 공개 스펙 · 구조 문서 · 공개 코드 · 공개 실측 (직접 실측 없음. GPU 밖 수치는 대부분 문서 값과 그로부터의 추정) · 2026-12-28</sub>

| **요약** |
|---|
| ① **해야 하는 일은 디바이스와 관계없이 같음.** ② 색인 점수 · ⑤ attention은 행렬곱이라 어느 디바이스든 비슷하게 처리함. 차이는 ③ top-k · ④ 모아 오기 · 저장 용량에서 남 |
| ② **GPU는 흩어 읽기에 유리함.** KV를 읽는 스레드가 주소도 직접 만들고 수천 개가 동시에 읽어서, 흩어 읽는 비용이 거의 드러나지 않음. TPU · Ascend · Trainium은 스칼라 코어가 행마다 복사 명령을 내서, 명령 시간이 데이터 이동 시간보다 길어짐 |
| ③ **sparse는 읽는 양만 줄이고 저장량은 줄이지 않음.** 메모리가 작은 Groq LPU와, KV를 HBM 밖에 두는 경우는 저장 용량 · 전송이 먼저 병목이 됨 |

**읽는 순서:** 1 해야 하는 일 → 2 비교할 디바이스 → 3 ④ 모아 오기 → 4 ③ top-k → 5 ⑤ attention → 6 저장 → 7 정리 → 8 시뮬레이터 입력값

<details>
<summary>이 문서에서 쓰는 말</summary>

| 말 | 뜻 |
|---|---|
| 복사 장치 (DMA) · 복사 명령 | 메모리 사이 복사를 맡는 장치 · 그 장치에 주는 명령. 명령 1개가 "어디서 · 어디로 · 얼마나"를 담음 |
| 스칼라 코어 | 주소 계산 · 반복 제어처럼 숫자를 1개씩 처리하는 작은 코어. TPU · Ascend는 이 코어가 복사 명령을 냄 |
| 스레드 | GPU에서 같은 프로그램을 동시에 돌리는 실행 단위. 수천 개 이상이 동시에 돎 |
| 행렬 코어 · 벡터 코어 | Ascend는 행렬 유닛과 벡터 유닛이 서로 다른 코어에 있음 (Cube · Vector) |
| SRAM | 칩 안 메모리. HBM보다 훨씬 빠르지만 작음 |
| graph | 여러 연산을 미리 묶어 한 번에 실행하는 단위 |
| 최소 읽기 단위 | 메모리가 한 번에 내주는 가장 작은 크기 (GPU 32 B · TPU 512 B · SSD 4 KiB) |

</details>

---

## 1. 해야 하는 일은 디바이스와 관계없이 같음

![디바이스가 바뀌어도 해야 하는 일은 같음](figures-claude/x01-need.png)

- **② · ⑤는 행렬곱이 중심임:** 행렬 유닛이 있는 디바이스면 비슷하게 처리함. ②는 색인 키를 이어서 읽고, ⑤는 칩 안에서 계산함
- **③ · ④는 행렬곱이 아님:** ③은 비교 · 세기, ④는 주소 계산 + 흩어 읽기임. 이 일을 맡는 하드웨어가 디바이스마다 달라서 차이가 큼
- **저장량은 sparse여도 그대로임:** 요청 1개(61층 · 128K)마다 KV + 색인 키 6.3 GB를 메모리에 둬야 함

---

## 2. 비교할 디바이스 — GPU를 기준으로 5가지를 봄

| 디바이스 | GPU와 다른 점 | 메모리 (칩 1개) |
|---|---|---|
| **GPU B200** (기준) | — | HBM 192 GB · 8 TB/s |
| **TPU Ironwood** | 스칼라 코어가 복사 명령을 냄 · top-k가 정렬 기반 | HBM 192 GiB · 7.37 TB/s |
| **Ascend 910C** | 행렬 코어와 벡터 코어가 따로 있음 · FP8 없음 | HBM 128 GB · 약 3.2 TB/s (추정) |
| **Trainium2** | 범용 코어(GpSimd)가 복사 명령을 만듦 · 작은 전송이 비효율 | HBM 96 GiB · 2.9 TB/s |
| **Groq LPU** | HBM 없이 칩 안 SRAM만 씀 | SRAM 230 MB · 80 TB/s |
| **HBM 밖 메모리** | GPU는 그대로 두고 KV만 CPU 메모리 · SSD에 둠 | PCIe 5 64 GB/s · NVLink-C2C 450 GB/s |

- **고른 기준:** GPU와 구조가 다른 디바이스를 유형마다 1개씩 고름. AMD GPU는 구조가 B200과 같아서 뺌
- **GPU 밖 수치는 덜 확실함:** 대부분 문서 값과 그로부터의 추정임. Ascend 대역폭은 910B(1.6 TB/s) 다이 2개로 추정한 값임

---

## 3. ④ 모아 오기 — 주소를 만드는 곳이 디바이스마다 다름

![④ 모아 오기 — 디바이스별](figures-claude/x02-gather.png)

- **GPU — 읽는 스레드가 주소도 만듦:** 스레드 수천 개가 각자 주소를 계산해 바로 읽기를 보냄. 최소 읽기 단위가 32 B로 작아서, 656 B 행을 흩어 읽어도 버리는 양은 약 2%임
- **TPU · Ascend · Trainium — 스칼라 코어가 행마다 복사 명령을 냄:** 고른 행이 2,048개면 명령도 2,048개임. TPU는 명령 1개에 약 50 ns라 명령 내기에만 약 100 µs가 듦. 같은 양의 데이터 이동은 약 0.4 µs임 (추정)
- **HBM 밖 메모리 — 연결이 느리고 최소 읽기 단위가 큼:** PCIe · NVLink-C2C 대역폭은 HBM의 1 ~ 6%임. SSD는 4 KiB 단위로 읽어서 656 B 행 1개에도 4 KiB를 읽음. 읽기 1번에 왕복 1 ~ 32 µs가 걸림
- **대응 — 한 번에 읽는 크기를 키우고 미리 읽음:** TPU용 DSA 구현(sglang-jax)은 토큰 대신 64토큰 페이지를 골라 명령 수를 줄임. MSA2는 SSD 페이지(4 KiB)에 맞춘 16토큰 블록을 고르고 2층 앞을 미리 읽어서, KV를 HBM 밖에 두고도 전부 HBM에 둔 경우의 99.3% 처리량을 냄

<details>
<summary>디바이스별 수치</summary>

| 디바이스 | 주소를 만드는 곳 | 최소 읽기 단위 | 비고 |
|---|---|---|---|
| GPU B200 | 읽는 스레드가 직접 | 32 B | 512 B씩 흩어 읽을 때 효율이 연속 읽기보다 약 5%p 낮음 |
| TPU Ironwood | 스칼라 코어 → 복사 명령 | 512 B (HBM에 512 B 타일로 저장) | 명령 1개 약 50 ns · 모아 읽기 · 정렬 전용 유닛(SparseCore)이 있지만 DSA에 쓴 공개 구현은 없음 |
| Ascend 910C | 스칼라 유닛이 행마다 복사 | 512 B | Huawei 커널 문서도 흩어 읽기로 이동 시간이 늘어난다고 적음 · 명령 수를 줄이고 이동을 합쳐 최적화함 |
| Trainium2 | 범용 코어(GpSimd)가 명령을 만듦 | 2 KiB 이상 권장 | 전송 1번에 약 1.3 µs · AWS DSA 커널은 실제 바이트의 16배를 옮김 (8.4 MB → 약 134 MB) · Trainium3는 계산 명령이 칩 안에서 직접 골라 읽는 기능을 더함 |
| Groq LPU | Gather 명령 | 320 B | 읽는 개수는 컴파일 때 고정 |
| HBM 밖 | GPU 스레드 | 128 B (CPU 메모리) · 4 KiB (SSD) | 왕복 1 ~ 1.6 µs (PCIe) · 약 32 µs (SSD) · 토큰 단위로 CPU 메모리에서 읽는 기존 시스템은 실행 시간의 92 ~ 97%를 전송에 씀 |

</details>

---

## 4. ③ top-k — 고르는 방법이 디바이스마다 다름

| 디바이스 | 고르는 방법 | 걸리는 시간 |
|---|---|---|
| GPU B200 | 정렬하지 않고 점수 구간별 개수를 셈 | 쿼리 1개 · 후보 128K에 약 76 µs |
| TPU | 정렬 기반 | 상위 2%를 고르는 데 점수 행렬곱의 27배 (TPU v5e) |
| Ascend 910C | 색인 점수 커널 안에서 함께 함 | k ≤ 2,048만 지원 |
| Trainium | top-k 명령 (Trainium3부터) · 한 번에 후보 6.5만 개 미만 | 후보 6.5만 개 · k 2,048에 약 220 µs (문서 식으로 계산) |
| Groq LPU | 정렬 명령 없음 (공개 자료 기준) | — |

- **top-k가 끝나야 ④가 시작함:** ④의 주소가 top-k 결과라서, top-k가 느린 만큼 attention이 늦게 시작함
- **문맥이 길수록 오래 걸림:** 후보 수(= 문맥 길이)에 비례해 늘어남. 요청이 적으면 이 시간이 그대로 드러남
- **TPU 구현은 고르는 단위를 바꿈:** 64토큰 페이지마다 최댓값 1개를 점수로 써서, 후보 수를 64분의 1로 줄임

---

## 5. ⑤ attention — 대부분 칩 안에서 끝나고, Ascend는 메모리를 거침

![⑤ attention — 디바이스별](figures-claude/x03-attn.png)

- **GPU · TPU · Trainium — 한 코어 안에서 이어짐:** 행렬 유닛과 벡터 유닛이 같은 코어에 있어서, 점수 → softmax → PV가 칩 안에서 바로 넘어감
- **Ascend 910C — 행렬 코어와 벡터 코어가 다름:** 점수와 확률을 메모리에 썼다가 다른 코어가 다시 읽음. 학습 프로파일에서 sparse attention 커널 시간 중 벡터 계산은 약 9.5%였고, 나머지는 데이터 이동 · 주소 계산이었음
- **FP8 행렬곱이 없는 디바이스는 BF16 속도로 계산함:** Ascend 910C · Groq 1세대가 해당함. 다음 세대 Ascend 950은 FP8 · 128 B 접근 단위 · 스레드 방식 주소 계산을 더해 이 문제를 고침
- **계산과 읽기 중 무엇이 시간을 정하는지는 HBM 디바이스끼리 같음:** 4종 모두 계산 스펙 ÷ 대역폭이 비슷해서(1 B당 230 ~ 313번), DSA · CSA는 계산이, MSA · QSA는 읽기가 시간을 정함. SRAM만 쓰는 Groq는 모든 종류에서 계산이, HBM 밖은 모든 종류에서 읽기가 정함

---

## 6. 저장 — sparse는 저장량을 줄이지 않음

| 요청 1개 · 문맥 128K | 저장량 (KV + 색인 키) | 칩 1개에 담는 요청 수 (B200 · TPU · Ascend · Trainium2) | Groq LPU |
|---|---|---|---|
| DSA · 61층 | 6.3 GB (Full MLA의 1.2배) | 30 · 32 · 20 · 16개 | 요청 1개에 칩 27개 |
| CSA + HCA · 43층 | 0.51 GB (압축 전의 15%) | 378 · 406 · 252 · 203개 | 요청 1개에 칩 2.2개 |

<sub>칩 1개에 담는 요청 수 = 칩 메모리 ÷ 요청 1개의 저장량 (가중치 · 작업 공간 제외) · DSA 행 656 B + 색인 키 132 B · CSA · HCA 행 584 B + 색인 키 132 B (V4-Flash) · 다음 세대 LPU(500 MB)는 DSA 요청 1개에 칩 13개</sub>

- **DSA는 저장량이 오히려 늘어남:** 색인 키 때문에 Full MLA의 1.2배임. 읽는 양을 줄이는 방식이라 HBM 디바이스에서는 이득이 크지만, 용량이 작은 디바이스에는 도움이 안 됨
- **Groq LPU는 용량이 먼저 병목이 됨:** 칩마다 SRAM 230 MB라 128K 요청 1개에 칩 27개가 필요함. 실제 배포에서는 요청의 92 ~ 97%가 8K 토큰 미만이고, 다음 세대(NVIDIA Groq 3 LPX)는 attention과 KV를 GPU에 두고 FFN만 LPU가 맡음
- **저장할 때 압축하는 종류만 용량 문제를 줄임:** CSA + HCA는 압축 전의 15%만 저장함

---

## 7. 정리 — 병목이 되는 단계가 디바이스마다 다름

![정리 — 디바이스 × 단계](figures-claude/x04-summary.png)

| **핵심 — GPU는 ③ · ④ · ⑤가 모두 sparse에 유리해서, 흩어 읽는 비용이 거의 드러나지 않음.** 다른 디바이스는 ④ 행마다 내는 복사 명령 · ③ top-k · 저장 용량 중 하나가 먼저 병목이 됨. 블록 단위로 고르는 종류(MSA)와 저장할 때 압축하는 종류(CSA · HCA)가 디바이스 영향을 덜 받음 |
|---|

---

## 8. 시뮬레이터 입력값 — 같은 식에 디바이스마다 값만 바꿈

- **식의 틀은 그대로임:** 단계 시간 = 읽기 시간과 계산 시간 중 긴 쪽 + 고정 시간
- **GPU에서 0이던 항 3개가 다른 디바이스에서 생김:** 행마다 드는 명령 시간(TPU · Ascend · Trainium), 행렬 ↔ 벡터 코어가 메모리로 주고받는 양(Ascend), 미리 읽기로 숨기지 못한 왕복 시간(HBM 밖)

| 입력값 | 뜻 | GPU (B200) | 다른 디바이스 |
|---|---|---|---|
| `issue_time` | 고른 행 1개의 주소 계산 · 복사 명령 시간 | 0 (읽기와 겹쳐 드러나지 않음) | TPU 약 50 ns · Trainium 전송마다 약 1.3 µs · Ascend 행마다 스칼라 복사 |
| `unit_move_bytes` | 행렬 ↔ 벡터 코어가 메모리로 주고받는 양 | 0 (같은 코어 안) | Ascend: 점수 · 확률 |
| `exposed_round_trip` | 미리 읽기로 숨기지 못한 왕복 시간 | 0 | PCIe 1 ~ 1.6 µs · SSD 약 32 µs (미리 읽는 층 수만큼 줄어듦) |
| `topk_latency(device)` | 쿼리마다 top-k 시간 | 14 µs + 0.47 ns × 후보 수 | Trainium (4 × 후보 수 + k) cycle · TPU 정렬 기반 (공개 식 없음) |
| `read_efficiency(read_unit)` | 한 번에 읽는 크기별 실제 읽기 속도 비율 | 512 B에서 연속 읽기보다 약 5%p 낮음 | TPU 512 B 단위로 올림 · Trainium 2 KiB 미만에서 급감 · SSD 4 KiB 단위로 올림 |
| `effective_peak` | 실제로 쓰는 행렬곱 속도 | BF16 · FP8 스펙 | FP8이 없으면 BF16 스펙 (Ascend 910C · Groq 1세대) |
| `fixed_time` | 커널 · graph 실행마다 드는 시간 | 커널마다 약 12 ~ 19 µs | Ascend graph마다 0.6 ~ 0.8 ms · Trainium 명령마다 약 100 cycle |
| 저장 위치 · 용량 | KV가 들어가는 메모리와 그 크기 | HBM 192 GB | Groq SRAM 230 MB · HBM 밖 (대역폭 · 최소 단위 · HBM 캐시 적중률) |

<details>
<summary>식</summary>

```python
attn_latency = max(read_bytes / (bandwidth * read_efficiency(read_unit)),
                   flops / effective_peak,
                   selected_rows * issue_time) + unit_move_bytes / bandwidth + exposed_round_trip + fixed_time
select_latency = idx_latency + topk_latency(device)
```

</details>

---

## 출처

| 출처 | 쓴 내용 |
|---|---|
| GPU: [FlashMLA sparse 설계 문서][fm-sparse] · [GVR 논문][gvr] · [AMD aiter PR #6670][aiter] · [Walker 2024][walker] | 기준값: 변환 · top-k 식 · 고정 시간 · 흩어 읽기 효율 |
| TPU: [Ironwood 문서][tpu7x] · [Pallas TPU 하드웨어][pallas-hw] · [TPU 시스템 구조][tpu-arch] · [SparseCore][sc] · [Ragged Paged Attention 논문][rpa] · [Muse Spark on TPU v7][muse] · [근사 top-k 논문][atopk] · [sglang-jax attention backend][sgjax] | 스펙 · 512 B 타일 · 복사 명령 약 50 ns · 복사 대역폭 · top-k 27배 · 페이지 단위 DSA |
| Ascend: [CANN 분리 구조][cann-arch] · [CANN 데이터 이동][cann-move] · [CloudMatrix384 논문][cm384] · [vllm-ascend SFA 커널][sfa] · [SFA cube 커널 코드][sfa-cube] · [Quant Lightning Indexer][qli] · [SLAI T-Rex 논문][trex] · [Huawei 950 발표][a950] | 행렬 · 벡터 코어 분리 · 512 B 접근 단위 · 행마다 복사 · INT8 KV · indexer 제한 · graph 0.6 ~ 0.8 ms · 학습 프로파일 · 950 개선점 |
| Trainium: [Trainium2 구조][trn2] · [DMA 대역폭 가이드][trn-dma] · [DMA 명령 생성][trn-dge] · [topk 명령][trn-topk] · [MLA decode 커널 문서][trn-mla] · [DSA decode 커널 코드][trn-dsa] · [tensor indirection][trn-ind] | 스펙 · 2 KiB 권장 · 1.3 µs · GpSimd 명령 생성 · 16배 · top-k cycle 식 · 칩 안 직접 골라 읽기 |
| Groq: [Hot Chips 34 발표][hc34] · [ISC 2020 발표][groq20] · [SHIP (MLSys 2026)][ship] · [NVIDIA Groq 3 LPX][lpx] · [LPX 블로그][lpx-blog] | SRAM 용량 · 대역폭 · Gather 명령 · 320 B 단위 · 요청 길이 · attention은 GPU |
| HBM 밖: [EMOGI][emogi] · [Grace Hopper 측정][gh] · [MFlashKV][mfkv] · [MSA2][msa2] · [InfiniGen][infinigen] | 128 B 요청 · 왕복 시간 · SSD 32 µs · 4 KiB 블록 · 99.3% · 전송 비중 |

[fm-sparse]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md
[gvr]: https://arxiv.org/abs/2604.22312
[aiter]: https://github.com/ROCm/aiter/pull/6670
[walker]: https://arxiv.org/abs/2405.11425
[tpu7x]: https://docs.cloud.google.com/tpu/docs/tpu7x
[pallas-hw]: https://docs.jax.dev/en/latest/pallas/tpu/hardware.html
[tpu-arch]: https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm
[sc]: https://docs.jax.dev/en/latest/pallas/tpu/sparsecore.html
[rpa]: https://arxiv.org/html/2604.15464
[muse]: https://pytorch.org/blog/optimizing-muse-spark-open-on-tpu-v7-with-sglang-torchtpu/
[atopk]: https://arxiv.org/html/2506.04165v2
[sgjax]: https://github.com/sgl-project/sglang-jax/blob/main/docs/features/attention_backend.md
[cann-arch]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/82RC1/opdevg/Ascendcopdevg/atlas_ascendc_10_0008.html
[cann-move]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/82RC1/opdevg/Ascendcopdevg/atlas_ascendc_10_0010.html
[cm384]: https://arxiv.org/html/2506.12708v3
[sfa]: https://github.com/vllm-project/vllm-ascend/blob/main/csrc/attention/sparse_flash_attention_vllm/README.md
[sfa-cube]: https://github.com/vllm-project/vllm-ascend/blob/main/csrc/attention/sparse_flash_attention_vllm/op_kernel/arch22/sparse_flash_attention_vllm_service_cube_mla.h
[qli]: https://github.com/vllm-project/vllm-ascend/blob/main/csrc/attention/quant_lightning_indexer_v2/README.md
[trex]: https://arxiv.org/html/2607.20145v1
[a950]: https://www.huawei.com/en/news/2025/9/hc-xu-keynote-speech
[trn2]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/arch/neuron-hardware/trainium2.html
[trn-dma]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/deep-dives/nki-dma-bandwidth-guide.html
[trn-dge]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/deep-dives/nki-dge.html
[trn-topk]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/api/generated/nki.isa.topk.html
[trn-mla]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/library/api/mla-decode-attention.html
[trn-dsa]: https://github.com/aws-neuron/nki-library/blob/2.34/src/nkilib_src/nkilib/experimental/deepseek_v32/mla_decode_attention/mla_decode_attention.py
[trn-ind]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/deep-dives/nki-tensor-indirection.html
[hc34]: https://hc34.hotchips.org/assets/program/conference/day2/Machine%20Learning/HotChips34%20-%20Groq%20-%20Abts%20-%20final.pdf
[groq20]: https://mlhardware.github.io/2020/groq.pdf
[ship]: https://proceedings.mlsys.org/paper_files/paper/2026/file/9c20f16b05f5e5e70fa07e2a4364b80e-Paper-Conference.pdf
[lpx]: https://www.nvidia.com/en-au/data-center/lpx/
[lpx-blog]: https://developer.nvidia.com/blog/how-nvidia-groq-3-lpx-unlocks-ultrafast-interactivity-at-long-context-on-nvidia-vera-rubin
[emogi]: https://ar5iv.labs.arxiv.org/html/2006.06890
[gh]: https://arxiv.org/html/2408.11556v1
[mfkv]: https://arxiv.org/html/2612.09588
[msa2]: https://arxiv.org/abs/2612.07395
[infinigen]: https://arxiv.org/html/2406.19707
