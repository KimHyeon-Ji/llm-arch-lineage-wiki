# Sparse attention 커널 비교 — 흩어진 KV 읽기와 HBM 효율 (종합)

<sub>대상: DSA · CSA/HCA · MSA (→ MSA2) · QSA · 기준일 2026-12-21 · 근거: 공개 커널 코드 · 논문 · 공개 실측 (직접 GPU 실측 없음) · DSA는 H800, 나머지는 B200 기준</sub>

| **요약** |
|---|
| ① **HBM 효율의 영향 — memory-bound인 종류에만 영향을 줌.** KV 1행을 많은 q head가 같이 쓰는 MLA 계열(DSA · CSA, head 64 ~ 128개)은 계산 시간이 읽기 시간의 약 3배인 compute-bound라, 흩어 읽기 효율이 속도에 영향을 주지 않음. head가 적은 GQA 계열(MSA 16개 · QSA 12개)은 읽기 시간이 계산 시간의 18 ~ 23배인 memory-bound라 HBM 효율이 곧 속도임 |
| ② **흩어 읽기의 HBM 효율 — 요인 2가지 중 동시 읽기 요청량이 가장 큼.** 읽기 단위는 모든 종류가 32 B 섹터의 8배 이상이라 버리는 바이트는 4% 이하임. 다만 흩어 읽으면 HBM row를 자주 새로 열어, 512 B는 연속 읽기보다 6 ~ 16%p 낮고 256 B 이하는 실측이 적음. 효율을 크게 떨어뜨리는 것은 동시 읽기 요청량(보내 두고 응답을 기다리는 읽기 요청의 바이트 합)이 적을 때임 (쿼리 1개 3% → 128개 78%). 읽는 범위(TLB)는 커널 1번이 층 1개의 KV만 읽어 해당 가능성이 낮음 |
| ③ **구현 차이 — 복사 경로는 HBM 효율이 아니라 읽는 바이트를 늘림.** 선택한 KV를 새 버퍼에 복사한 뒤 읽으면 HBM을 3번 거쳐 시간이 2.2 ~ 2.9배임. 주요 공개 커널은 직접 읽고, QSA의 SGLang B200 기본 경로만 복사함 |
| ④ **선택 단계 — 긴 문맥에서 attention보다 오래 걸림.** 색인 점수 + top-k가 1M에서 decode 층 시간의 90%임. top-k는 점수 배열을 여러 번 훑는 연산이라 HBM 대역폭의 약 8%만 쓰고, FLOP이나 읽는 바이트로 시간이 계산되지 않음. 층 사이 · 스텝 사이 재사용으로 줄임 |

---

## 1. 비교 대상

| 종류 | 모델 | 선택 단위 | 읽기 단위 | KV 1행을 같이 쓰는 q head | 공개 커널 |
|---|---|---|---|---|---|
| DSA | DeepSeek-V3.2 · GLM-5.2 | 토큰 2,048개 | 656 B (FP8) | 128 | FlashMLA (H800 커널은 2026-09-30 이전 버전) |
| CSA · HCA | DeepSeek-V4 · V4.1 | 4토큰 압축 엔트리 512개 + 창 128행 (HCA는 압축 엔트리 전체) | 288 ~ 584 B | 64 | FlashMLA (V4.1은 Blackwell 전용) |
| MSA | MiniMax-M3 | 128토큰 블록 16개 (KV head마다) | 9 ~ 16 KiB | 16 | B200 전용 (커뮤니티 관리 브랜치) |
| MSA2 | MiniMax-M4 | 16토큰 블록 128개 | 4 KiB | 128 | 없음 (논문만) |
| QSA | Qwen3.8-Flash-Next | 4토큰 블록 512개 | 512 B (BF16) | 12 | SGLang · vLLM |

- **용어:**
  - 읽기 단위 = 선택한 KV를 HBM에서 한 번에 연속으로 읽는 크기 (토큰 1개의 KV 행 · 압축 엔트리 1개 · 블록 1개)
  - 쿼리 수 = 요청 수 × 요청당 쿼리 토큰 수 (MTP 포함). decode에서는 배치 크기 × (1 + 추측 토큰 수)
  - 동시 읽기 요청량 = GPU가 HBM에 보내 두고 응답을 기다리는 읽기 요청의 바이트 합. 배치 크기와 다른 GPU 메모리 쪽 양임 (4.2절)
- **근거 수준:** GPU로 직접 측정하지 않았음. 판정마다 코드 확인 · 공개 실측 · 스펙 환산 중 무엇인지 적음

---

## 2. 구조 — 모든 종류가 "색인 키 전체 읽기 → 점수 → top-k → 선택한 KV만 읽기" 순서

![종류별 읽기 형태](figures/z01-shapes.png)

- **공통점:** 색인 키(초록)는 모든 토큰을 연속으로 읽고, 선택한 KV(파랑)만 흩어서 읽음. 선택 단계는 attention 커널과 별도의 커널임
- **차이:** 읽기 단위 크기가 512 B(QSA) ~ 16 KiB(MSA)로 30배, KV 1행을 같이 쓰는 q head 수가 12 ~ 128개로 다름. q head 수가 compute-bound인지 memory-bound인지를 정함 (3절)

<details>
<summary>종류별 행렬 그림 — dense와 비교한 attention 연산</summary>

![DSA](../figures-claude/s01-matrix.png)

![CSA · HCA](figures/c01-matrix.png)

![MSA · MSA2](figures/m01-matrix.png)

![QSA](figures/q01-matrix.png)

</details>

---

## 3. HBM 효율의 영향 — memory-bound일 때만 속도에 영향을 줌

![읽기 단위 1개의 계산 시간과 읽기 시간](figures/z02-balance.png)

- **병목은 KV 1행을 같이 쓰는 q head 수로 정해짐:** KV 1행을 읽으면 그 행을 쓰는 q head 수만큼 계산함. head가 많으면 계산이 읽기보다 오래 걸려(compute-bound) 읽기 시간이 계산 뒤에 가려지고, head가 적으면 읽기가 더 오래 걸려(memory-bound) HBM 효율이 그대로 속도가 됨
- **compute-bound (DSA · CSA):** q head 64 ~ 128개가 KV 1행을 같이 쓰고 FP8 · FP4 → BF16 변환이 더해져, 계산 시간이 읽기 시간의 3 ~ 3.5배임 (HBM 사용률 29 ~ 33%)
- **memory-bound (MSA · QSA):** q head가 12 ~ 16개라 행렬곱을 스펙으로 계산해도 읽기 시간이 18 ~ 23배임. MSA의 1M decode 속도 향상(7.6배)이 읽는 양 감소(7.9배)와 거의 같음
- **균형 (MSA2):** head 128개가 K = V인 KV 1행(256 B)을 같이 써서 계산 시간과 읽기 시간이 거의 같음

| **판정 — compute-bound인 MLA 계열(DSA · CSA)에는 영향이 없고, memory-bound인 GQA 계열(MSA · QSA)에는 영향이 큼.** 병목은 KV 1행을 같이 쓰는 q head 수로 정해짐. B200 BF16 기준으로 KV 1바이트당 행렬곱이 약 280 FLOP을 넘으면(DSA 425 · CSA 390) compute-bound, 그 아래(MSA 32 · QSA 12)면 memory-bound임 |
|---|

<details>
<summary>결론이 바뀌는 조건</summary>

| 조건 | 영향 받는 종류 | 결과 |
|---|---|---|
| 행렬곱을 변환 없이 FP8로 함 | DSA · CSA · MSA2 | 계산이 약 2배 빨라져 memory-bound로 바뀜 → 흩어 읽기 효율이 곧 속도 |
| tensor parallel로 head를 나눔 | MLA 계열 | GPU마다 KV 1행을 통째로 읽어 읽기 시간은 그대로이고 계산 시간만 줄어듦 → 읽기 비중이 커짐 |
| 추측 토큰 (MTP) | 모두 | 선택한 KV를 여러 쿼리가 같이 쓰면 계산 비중이 커짐. 토큰마다 따로 선택하고 따로 읽는 커널(MSA)은 읽기도 늘어남 |
| prefill | 모두 | 쿼리가 많아 compute-bound임. 같은 KV 블록을 쿼리마다 다시 읽지 않도록 반복 순서를 바꿈 (MSA: KV 블록 기준으로 반복) |

</details>

<details>
<summary>계산 방법 — 바이트당 계산</summary>

| 종류 | 읽기 단위 1개의 계산 | 읽기 단위 1개의 읽기 | 바이트당 계산 |
|---|---|---|---|
| DSA | head 128 × 2 × (QK 576 + PV 512) = 278,528 FLOP | 656 B | 425 |
| CSA (V4.1) | head 64 × 2 × (512 + 512) = 131,072 FLOP | 평균 336 B (창 FP8 528 B · 선택한 엔트리 FP4 288 B) | 390 |
| MSA2 | head 128 × 2 × (256 + 192) = 114,688 FLOP | 256 B | 448 |
| MSA | KV head 4 × head 16 × 2 × (128 + 128) = 32,768 FLOP | 1,024 B (FP8) | 32 |
| QSA | head 24 × 2 × (256 + 256) = 24,576 FLOP | 2,048 B (BF16) | 12 |

- **판별 기준 = 계산 스펙 ÷ HBM 대역폭:** H800 BF16 865 TFLOPS ÷ 3,350 GB/s = 258, B200 BF16 2,250 ÷ 8,000 = 281, B200 FP8 4,500 ÷ 8,000 = 562 (FLOP/B). 바이트당 계산이 이보다 크면 compute-bound
- **실제 계산 효율을 넣으면 기준이 낮아짐:** DSA 커널은 410 TFLOPS(H800 · 변환 포함), CSA 커널은 공개 최대 1,024 TFLOPS(B200 BF16 스펙의 46%)라 실제 계산 시간은 스펙의 2배 이상임. 그래서 DSA는 읽기 시간의 3.5배, CSA는 3.0배가 됨
- **MSA · QSA · MSA2는 계산 실측이 없음:** 스펙으로 계산한 시간은 실제보다 짧음. MSA · QSA는 그래도 읽기 시간이 훨씬 길어 결론이 같음. MSA2는 계산 효율이 80%보다 낮으면 compute-bound가 됨

</details>

---

## 4. 흩어 읽기의 HBM 효율 — 요인 2가지, 가장 큰 것은 동시 읽기 요청량

- **HBM 효율 = 실제 읽기 속도 ÷ HBM 스펙.** memory-bound이면 읽기 시간 = 읽는 바이트 ÷ (HBM 스펙 × HBM 효율)이라, 효율이 절반이면 시간이 2배임. 연속 읽기(dense)도 90%임 (H800 dense 커널)
- **요인 2가지:** 읽기 단위 크기는 512 B 이상이면 연속 읽기보다 6 ~ 16%p 낮은 정도임. 효율을 크게 떨어뜨리는 것은 동시 읽기 요청량임. 선택한 KV를 복사한 뒤 읽는 구현은 HBM 효율과 별개라 5절에서 따로 다룸
- **읽는 범위(TLB)는 해당 가능성이 낮음:** 흩어 읽는 주소 범위가 TLB(주소 변환 기록)가 담는 범위를 넘으면 크게 느려짐 (A100 128 B씩: 64 GB 이하 65% → 78 GB 11%). 그러나 attention 커널 1번은 층 1개의 KV만 읽어, HBM 전체를 KV로 써도 범위가 3 ~ 15 GB로 A100 TLB 범위(64 GB)보다 좁음. H200 · B200의 TLB 범위는 공개되지 않음

| 요인 | 뜻 | 효율에 주는 영향 (공개 실측) |
|---|---|---|
| ① 읽기 단위 크기 | 선택한 KV를 한 번에 연속으로 읽는 크기 | 512 B 이상은 작음: 연속 읽기보다 6 ~ 16%p 낮음 · 256 B 이하는 실측이 적음 (MI355X 49%) |
| ② 동시 읽기 요청량 | 보내 두고 응답을 기다리는 HBM 읽기 요청의 바이트 합 | 가장 큼: 쿼리 1개 3% → 128개 78% |

### 4.1 읽기 단위 크기 — 섹터 낭비는 작고, 512 B 이하에서는 row 열기 손실이 있음

![읽기 단위 크기 — HBM은 32 B 단위로 가져옴](figures/z03-read-unit.png)

- **HBM은 32 B(섹터) 단위로 가져옴:** 필요한 바이트가 섹터의 일부뿐이어도 32 B를 통째로 가져옴. 흩어 읽어도 읽기 단위 안은 연속이라 버리는 것은 마지막 섹터의 남는 부분뿐임. 모든 종류가 섹터의 8배 이상이라 버리는 바이트는 4% 이하임
- **row 열기 손실:** HBM은 데이터를 꺼내기 전에 row(약 1 KB)를 열어야 함. 연속 읽기는 연 row를 끝까지 쓰지만, 흩어 읽기는 읽기 단위마다 다른 row를 염. 여는 시간은 요청이 여러 bank에 퍼져 있을 때만 가려져서, 읽기 단위가 작을수록 · 동시 읽기 요청량이 적을수록 손실이 커짐
- **실측:** 512 B는 연속 읽기(90%)보다 6 ~ 16%p 낮음 (A100 무작위 읽기 실험 84% · B200 · MI355X QSA 커널 74 ~ 78%). 시간으로 약 1.1 ~ 1.2배임. 256 B는 MI355X에서 49%로 크게 낮고 원인은 확인되지 않음. 4 KiB 이상은 실측이 없음

| 종류 | 읽기 단위 | 32 B 섹터와 비교 | 버리는 바이트 | 판정 |
|---|---|---|---|---|
| DSA | 656 B (토큰 1개의 KV 행) | 큼 · 20.5배 (섹터 21개) | 2.4% | compute-bound라 영향 없음 |
| CSA FP8 | 528 B (압축 엔트리 1개) | 큼 · 16.5배 (섹터 17개) | 3.0% | compute-bound라 영향 없음 |
| CSA FP4 | 288 B (압축 엔트리 1개) | 큼 · 9배 (섹터 9개) | 0% | compute-bound라 영향 없음 |
| MSA | 9 KiB (NVFP4) · 16 KiB (FP8) 블록 | 큼 · 288 · 512배 | 0% | 연속 읽기에 가까울 것으로 추정 (실측 없음) |
| MSA2 | 4 KiB 블록 | 큼 · 128배 | 0% | 연속 읽기에 가까울 것으로 추정 (실측 없음) |
| QSA BF16 | 512 B (토큰 1개의 K 또는 V) | 큼 · 16배 (섹터 16개) | 0% | 연속 읽기보다 12 ~ 16%p 낮음 (74 ~ 78%) |
| QSA FP8 | 256 B (토큰 1개의 K 또는 V) | 큼 · 8배 (섹터 8개) | 0% | 49%로 크게 낮음 (원인 미확인) |
| QSA FP4 | 값 128 B + scale | 큼 · 값만 4배 (scale은 따로 읽을 수 있음) | — | 실측 없음 · 더 낮을 수 있음 |
| (비교) 섹터보다 작은 예 | 4 B | 작음 · 1/8 (섹터 1개 중 4 B만 씀) | 87.5% | 가져온 바이트 대부분을 버림 |

### 4.2 동시 읽기 요청량 — 흩어 읽기에서 가장 큰 요인

![동시 읽기 요청량 — 보내 두고 응답을 기다리는 읽기 요청의 양](figures/z04-outstanding.png)

- **뜻:** GPU가 HBM에 보내 두고 응답을 기다리는 읽기 요청의 바이트 합임. 요청 1개가 HBM을 다녀오는 데 수백 ns가 걸려, 그동안 다른 요청이 보내져 있지 않으면 HBM이 쉼. 그래서 실제 대역폭 = 동시 읽기 요청량 ÷ 왕복 시간임
- **필요량:** B200 스펙(8 TB/s)을 내려면 SM 1개당 약 18 ~ 32 KB(512 B 요청 약 35 ~ 60개)를 항상 보내 둔 상태여야 함. H800은 SM당 8 ~ 15 KB로, 대역폭이 클수록 필요량이 커짐
- **sparse에서 부족해지기 쉬운 이유 3가지:**
  - **읽을 양 자체가 적음:** 쿼리 1개가 층 1개에서 읽는 KV는 선택한 2,051개분 2 ~ 4 MB(QSA)로, B200이 늘 보내 둬야 하는 양(약 3 MB)과 비슷함. 처리할 쿼리(decode: 배치 크기 × 요청당 쿼리 토큰 수)가 적으면 전부 한꺼번에 보내도 HBM이 차지 않음
  - **요청 1개가 작음:** 읽기 단위(512 B)마다 요청이 따로 나가서, SM당 18 ~ 32 KB를 채우려면 요청 35 ~ 60개를 동시에 보내야 함. dense는 명령 1개(TMA)로 KV 블록 전체(수십 KB)를 요청함
  - **주소를 먼저 알아야 함:** 인덱스를 읽어야 다음 주소를 알 수 있어, 인덱스를 미리 읽지 않으면 요청을 앞당겨 보낼 수 없음

![QSA 공개 실측 — 쿼리 수에 따른 HBM 효율](figures/z05-concurrency.png)

- **무엇을 잰 값인가:** QSA 커널이 쿼리마다 선택한 KV 2,051개를 512 B씩 흩어 읽을 때, 쿼리 수만 바꿔 공개한 읽기 속도임. MI355X는 AMD 전용 커널, B200은 SGLang 직접 읽기 커널의 값임
- **읽는 법:** 쿼리가 늘수록 동시에 보낼 요청이 늘어 3% → 53% → 74 ~ 78%로 오름. 128 ~ 256개에서는 같은 크기의 무작위 읽기 실험(84%)에 가까워, 남는 차이는 4.1절의 row 열기 손실 등임

| 종류 | SM당 동시 읽기 요청량 (커널 코드) | 결과 |
|---|---|---|
| DSA (H800) | 64행 버퍼 약 42 KB · 다음 블록의 인덱스를 미리 읽음 | 필요량(8 ~ 15 KB)보다 큼 · compute-bound라 영향 없음 |
| CSA (B200) | 최대 128행 (FP8 약 68 KB · FP4 약 37 KB) | 필요량(18 ~ 32 KB)보다 큼 · compute-bound라 영향 없음 |
| MSA (B200) | 8단 × 9 KiB = 72 KiB · 다음 블록의 인덱스를 미리 읽음 | 필요량보다 큼 → 연속 읽기 수준 (실측 없음) |
| MSA2 | 커널 비공개 | 미확인 |
| QSA | 쿼리 수에 따라 바뀜 | 쿼리 1개 3% · 64개 53% · 128 ~ 256개 74 ~ 78% (B200 쿼리 1 ~ 32개는 실측 없음) |

| **판정 — 흩어 읽기의 HBM 효율을 크게 떨어뜨리는 것은 동시 읽기 요청량임. 읽기 단위는 512 B 이상이면 연속 읽기보다 6 ~ 16%p 낮은 정도이고, 256 B 이하는 실측이 적음.** DSA · CSA · MSA 커널은 읽기 버퍼가 커서 문제가 없고, QSA는 쿼리 수가 적을 때 크게 떨어짐 |
|---|

<details>
<summary>종류별 예상 HBM 효율 (추정) · 실측 조건과 계산</summary>

| 종류 | 읽기 단위 | 예상 HBM 효율 | 속도에 미치는 영향 |
|---|---|---|---|
| DSA · CSA | 288 ~ 656 B | 70 ~ 80%대 | 없음 (compute-bound · HBM 사용률 29 ~ 33%) |
| MSA | 9 ~ 16 KiB | 연속 읽기 수준 | 효율이 곧 속도 |
| MSA2 | 4 KiB | 80 ~ 90% | 효율만큼 속도가 바뀜 |
| QSA BF16 | 512 B | 쿼리가 많으면 70%대 · 적으면 크게 낮음 | 효율이 곧 속도 |
| QSA FP8 | 256 B | 50% 안팎 | 효율이 곧 속도 |

- 다른 GPU의 측정을 옮긴 추정이고, 직접 잰 값이 아님

- **MI355X QSA 전용 커널** ([AMD aiter PR][aiter]): 2,051토큰 · 토큰마다 무작위 위치 · BF16 · HBM에 캐시 없음. 쿼리 1개 0.22 TB/s (3%) · 128개 6.27 TB/s (78%) · FP8 쿼리 128개 3.95 TB/s (49%)
- **B200 QSA** ([SGLang PR #51976][pr51976]): 층 1개 · TP8 · BF16 · 문맥 32K. 쿼리 256개: 복사 경로 262 µs · 직접 읽기 91 µs · 하한 84 µs. 쿼리 64개: 70 · 32 · 21 µs. 하한 = 선택한 KV를 스펙의 80%(6.4 TB/s)로 한 번 읽는 시간. 쿼리 64개는 134 MB를 읽어 스펙대로면 17 µs임
- **필요량:** HBM 대역폭 × 왕복 330 ~ 600 ns ÷ SM 수. B200 8,000 GB/s · SM 148개 → 18 ~ 32 KB, H800 3,350 GB/s · SM 132개 → 8 ~ 15 KB. 왕복 시간은 A100 실측 331 ns에 부하 증가를 더한 가정임
- **DSA 커널 버퍼:** 64행 × 656 B 버퍼 2개 중 1개를 읽는 동안 다른 1개로 계산함
- **A100 무작위 읽기** ([Walker 2024][walker]): 모든 SM의 모든 warp가 무작위 위치를 읽음. 512 B 84% · 256 B 74% · 128 B 65% (128 B 값은 그림에서 눈금으로 읽은 값). 비교 기준 90%는 H800 dense 커널 값이라 GPU가 다름
- **row 크기 · 쿼리 1개의 읽는 양:** HBM row(page)는 pseudo-channel당 약 1 KB. QSA 쿼리 1개 · 층 1개 = 2,051 × 1,024 B ≈ 2.1 MB (B200 TP8 · KV head 1개) · 2,051 × 2,048 B ≈ 4.2 MB (MI355X TP1). B200이 늘 보내 둬야 하는 양 = 8 TB/s × 약 400 ns ≈ 3.2 MB
- **동시 읽기 요청량이 적어 낮게 나온 다른 예** ([Jain 외 2024][jain]): A100 embedding 조회(인덱스로 선택한 512 B 행을 읽음)가 SM당 warp 24개뿐이라 16.5%. 인덱스를 미리 읽고 warp 수를 조정하면 35%
- **읽는 범위의 상한:** B200 HBM 180 GB ÷ 층 수 → DSA 61층 약 3 GB · CSA 21층(KV 대부분을 가진 CSA 층) 약 9 GB · MSA 60층 약 3 GB · MSA2 68층 3 GB 이하 · QSA attention 12층 약 15 GB. KV cache를 층마다 따로 잡는 경우이며(SGLang · vLLM), 실제로는 가중치 · 활성값 몫만큼 더 작음. A100 값은 [Walker 2024][walker]
- **HBM 소자만 측정한 값** ([Shuhai 2020][shuhai]): bank 1개에서 매번 다른 row를 읽으면 32 B씩 4.5% · 256 B씩 35%. GPU에서는 요청이 여러 bank로 분산되어 회복됨

</details>

---

## 5. 구현 차이 — 복사 경로는 HBM을 거치는 바이트를 3배로 늘림

![구현 차이 — 직접 읽기와 복사 후 읽기](figures/z06-copy.png)

- **HBM 효율과는 별개임:** 직접 읽기는 attention 커널이 인덱스로 KV cache의 행을 바로 읽음 (선택한 KV가 HBM을 1번 거침). 복사 후 읽기는 별도 커널이 선택한 행을 새 버퍼에 모은 뒤 dense 커널이 그 버퍼를 읽음. HBM이 일하는 효율은 비슷해도 선택한 KV가 HBM을 3번 거치고(읽기 · 쓰기 · 다시 읽기) 커널이 1개 늘어남
- **어느 종류에서도 생길 수 있음:** 알고리즘이 아니라 커널 구현의 선택임. 이미 있는 dense 커널을 그대로 쓰는 초기 구현에서 주로 나타남. 복사 커널은 attention과 따로 실행되어 compute-bound인 종류에서도 그 시간이 더해짐
- **확인 방법:** 코드에서 attention 커널이 인덱스(또는 페이지 크기 1인 페이지 표)를 받는지, 그 앞에 선택한 KV를 모으는 커널이 있는지 보면 됨. 실행 기록(Nsight Systems)에서는 복사 커널과 HBM 쓰기로 보임

| 종류 | 공개 구현 | 복사 여부 |
|---|---|---|
| DSA | FlashMLA sparse decode: 인덱스로 행을 직접 읽음 · PyTorch 단순 구현: gather() 후 attention | 직접 읽기 (단순 구현은 복사 · 선택한 KV 바이트 기준으로 H200 HBM 스펙의 7.3% — [Levy 2026][levy]) |
| CSA | FlashMLA: 복사 장치(TMA gather4)가 흩어진 행을 shared memory로 바로 모음 | 직접 읽기 |
| MSA | MSA 커널: 블록마다 TMA 명령 1번으로 shared memory에 적재 | 직접 읽기 |
| MSA2 | 커널 비공개 | 미확인 |
| QSA | SGLang B200 기본: 복사 → FlashInfer dense · H100 · H200: FlashAttention 3 (페이지 크기 1인 페이지 표) · vLLM · AMD: 직접 읽기 커널 | B200 기본 경로만 복사 (직접 읽기보다 2.2 ~ 2.9배) |

| **판정 — 주요 공개 커널은 선택한 KV를 직접 읽음.** 복사하는 것은 QSA의 SGLang B200 기본 경로뿐이고, 직접 읽기보다 2.2 ~ 2.9배 느림. HBM 효율이 아니라 읽는 바이트가 3배가 되는 것으로 봐야 함 |
|---|

---

## 6. 숨기지 못한 비용 — 선택 단계 (색인 점수 + top-k)

![선택 단계의 흐름](figures/k01-pipeline.png)

- **하는 일:** attention 전에 쿼리마다 읽을 KV를 고름. 색인 점수는 색인 q와 모든 후보(문맥 토큰 또는 블록 N개)의 색인 키를 곱해 점수 N개를 냄 (행렬곱). top-k는 그중 큰 k개의 위치를 고르고, 이 인덱스가 attention이 읽을 KV임
- **숨지 않는 이유:** attention 커널 안에 더해진 연산(인덱스 읽기 · 변환)은 계산과 겹쳐 숨었지만, 선택 단계는 attention 앞의 별도 커널이라 시간이 그대로 더해짐. 또 attention은 k개만 다루는데 선택 단계는 N개 전부를 다룸

### 6.1 비중 — 문맥이 길수록 attention보다 오래 걸림

![decode 층 시간 중 선택 단계의 비중](figures/k02-share.png)

- **문맥 길이에 비례:** attention은 문맥과 관계없이 약 0.10 ms인데, 선택 단계는 4K 0.034 ms → 1M 0.930 ms로 늘어남. 1M에서 decode 층 시간의 90%임 (LongCat · 배치 4)
- **다른 실측도 같은 경향:** V3.2 prefill 128K 47% · DSA 모델 decode 200K 약 43% · MSA2 decode 1M 배치 128 63%

### 6.2 top-k — 점수 배열을 여러 번 훑는 연산이라 HBM 대역폭의 약 8%만 씀

![top-k의 동작 — radix select](figures/z08-topk.png)

- **연산 방식:** 점수 N개를 모두 정렬하지 않음. 점수의 비트를 앞에서부터 4번(16 → 11 → 11 → 10비트)에 나눠 히스토그램을 만들고, k번째 값이 든 칸만 남기며 좁힘. 이 과정에서 점수 배열을 약 6번 읽음
- **오래 걸리는 이유:** 쿼리 1개의 점수 배열을 CTA 1개(SM 1개)가 맡아 shared memory의 히스토그램을 갱신하며 훑음. 단계마다 앞 단계의 결과를 알아야 시작해 4단계가 차례로 진행됨. 그래서 행렬곱처럼 tensor core를 쓰지도, HBM 대역폭을 채우지도 못함

![top-k 시간](figures/k03-topk.png)

- **실측:** B200 · 쿼리 1개 · 후보 128K에서 76 µs로, 같은 후보의 색인 키를 HBM에서 한 번 읽는 시간(2.5 µs)의 30배임. 후보 수에 비례해 늘어나고, 후보가 적어도 약 14 µs의 고정 시간이 있음
- **구현에 따라 7배 차이:** 쿼리 64개 × 후보 9,295개에서 torch.topk 106 µs, 전용 커널 14.3 µs. 쿼리마다 CTA가 따로 실행되어, 쿼리 수가 SM 수 이하이면 쿼리 64개 시간이 쿼리 1개와 비슷함

### 6.3 따로 고려해야 하는 이유 — FLOP이나 읽는 바이트로 시간이 계산되지 않음

- **바이트 ÷ 대역폭으로는 크게 낮게 나옴:** top-k가 읽는 양(후보당 약 24 B)을 HBM 대역폭으로 나누면 후보 128K에서 1 µs도 안 되지만 실제는 76 µs임. 행렬곱도 아니라 FLOP으로도 계산되지 않음
- **고정 시간 + 후보 수 비례로 봐야 함:** B200 실측에 맞추면 쿼리마다 약 14 µs + 0.47 ns × 후보 수임. 이전 스텝 결과를 시작값으로 쓰는 방식(GVR)은 약 19 µs + 0.19 ns × 후보 수임
- **색인 점수는 일반 연산과 같음:** 행렬곱 + 색인 키 연속 읽기라, decode에서는 memory-bound, prefill에서는 compute-bound임

### 6.4 재사용 — 선택 횟수와 top-k 시간을 줄임

- **층 사이:** 앞 층의 선택 결과를 그대로 써서 새로 선택하는 층을 21 ~ 50%로 줄임 (V4.1 21% · GLM-5.2 27% · LongCat 50%). MSA2는 정확도가 떨어져 재사용하지 않음
- **스텝 사이:** 이웃한 두 스텝의 top-k가 47 ~ 72% 겹침. 이전 결과를 시작값으로 쓰면 top-k가 평균 1.88배 빨라지고, 결과는 정확한 top-k와 같음 (GVR)
- **추측 토큰(MTP):** QSA · LongCat · GLM-5.2는 draft 단계에서 선택 단계를 건너뜀

| **판정 — 긴 문맥에서는 선택 단계가 attention보다 오래 걸림.** top-k는 FLOP이나 읽는 바이트로 시간이 정해지지 않아, "쿼리마다 고정 시간 + 후보 수 비례"인 별도 비용으로 봐야 함. 재사용 비율만큼 이 비용이 줄어듦 |
|---|

---

## 7. 정리 — sparse attention에서 고려할 것

| 고려할 것 | 영향이 커지는 조건 | 종류별 | 관련 HW 기능 |
|---|---|---|---|
| ① 병목 (3절) | KV 1행을 같이 쓰는 q head가 적을수록 memory-bound | DSA · CSA compute-bound · MSA · QSA memory-bound · MSA2 균형 | 계산 스펙 ÷ HBM 대역폭. compute-bound 쪽의 실제 비용은 FP8 · FP4 → BF16 변환이라, 변환 없이 곱하는 HW에서는 MLA 계열도 memory-bound가 될 수 있음 |
| ② 읽기 단위 크기 (4.1) | memory-bound이고 읽기 단위가 512 B 이하 | QSA (BF16 512 B · FP8 256 B). MSA · MSA2는 4 KiB 이상 | HBM row 크기 · bank 수 |
| ③ 동시 읽기 요청량 (4.2) | memory-bound이고 쿼리 수(≈ 배치 크기)가 적음 | QSA (쿼리 1개 3% → 128개 78%). DSA · CSA · MSA는 커널 버퍼가 충분 | SM당 동시에 처리할 수 있는 읽기 요청량 (B200 필요량 SM당 18 ~ 32 KB) · 흩어진 행을 모으는 복사 장치(TMA gather4) |
| ④ 구현 차이 (5절) | 선택한 KV를 복사한 뒤 읽는 구현 | QSA의 SGLang B200 기본 경로 (2.2 ~ 2.9배) | — |
| ⑤ 선택 단계 (6절) | 문맥이 길수록 (1M에서 층 시간의 90%) | 모두. 재사용으로 새로 선택하는 층 21 ~ 50% (V4.1 · GLM-5.2 · LongCat) | top-k를 여러 SM이 나눠 처리하는 구조 · shared memory 원자 연산 처리량 |
| ⑥ KV 저장 위치 | KV를 HBM 밖(SSD)에 둠 | MSA2 (4 KiB 페이지 · HBM 캐시 적중 91.5%) | GPU가 직접 NVMe를 읽는 경로 · 4 KiB 읽기 처리량 |

| **판정 — sparse attention의 속도는 먼저 병목으로 갈림.** compute-bound(DSA · CSA)이면 흩어 읽기는 영향이 없고 변환 비용이 중요함. memory-bound(MSA · QSA)이면 동시 읽기 요청량과 읽기 단위가 HBM 효율을 정함. 문맥이 길면 종류와 관계없이 선택 단계가 가장 큰 비용임 |
|---|

---

## 출처

| 출처 | 쓴 내용 |
|---|---|
| 커널 코드: FlashMLA (`98cea92` · `ba89a34`) · MiniMax-AI/MSA (`3418b9c` · `nv_dev` `0fb4f84`) · SGLang (`9aa213f`) · vLLM (`df833f5`) · DeepGEMM (`09e7d8e`) | 읽기 단위 형식 · 적재 방식 · 버퍼 크기 · 선택 단계 커널 |
| [DeepSeek-V4][v4] · [V4.1][v41] · [MSA][msa] · [MSA2][msa2] · [MiniMax-M4][m4] · [MFlashKV][mfkv] · [QSA (Qwen3.8)][qsa] | 구조 · 1M 속도 · MSA2 설계 이유 · SSD 저장 |
| [GVR][gvr] · [GVR V2 블로그][b29] · [TensorRT-LLM V3.2 블로그][b15] · [NVIDIA co-design][ncd] · [LongCat][longcat] · [IndexCache][idxcache] | top-k 실측 · 선택 단계 비중 · 재사용 |
| [SGLang PR #51976][pr51976] · [AMD aiter PR #6670][aiter] · [Fireworks][fw] | B200 · MI355X 흩어 읽기 실측 · MSA prefill |
| [Walker 2024][walker] · [Jain 외 2024][jain] · [Levy 2026][levy] · [Shuhai 2020][shuhai] · FlashMLA dense 설계 문서 | 흩어 읽기 공개 실측 (A100 무작위 읽기 · embedding 조회 · H200 DSA 단순 구현 · HBM 소자) · H800 dense 90% |

[v4]: https://arxiv.org/abs/2606.19348
[v41]: https://arxiv.org/abs/2609.19969
[msa]: https://arxiv.org/abs/2606.13392
[msa2]: https://arxiv.org/abs/2612.07395
[m4]: https://arxiv.org/abs/2612.11484
[mfkv]: https://arxiv.org/abs/2612.09588
[qsa]: https://arxiv.org/abs/2608.30320
[gvr]: https://arxiv.org/abs/2604.22312
[b29]: https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog29_GVR_V2_Self_Sampling_Exact_TopK_for_Sparse_Attention.html
[b15]: https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog15_Optimizing_DeepSeek_V32_on_NVIDIA_Blackwell_GPUs.html
[ncd]: https://developer.nvidia.com/blog/co-designing-sparse-attention-for-efficient-long-context-inference/
[longcat]: https://arxiv.org/abs/2608.01662
[idxcache]: https://arxiv.org/abs/2603.12201
[pr51976]: https://github.com/sgl-project/sglang/pull/51976
[aiter]: https://github.com/ROCm/aiter/pull/6670
[fw]: https://fireworks.ai/research/minimax-m3-sparse-attention-kernel-blackwell
[walker]: https://arxiv.org/abs/2405.11425
[jain]: https://arxiv.org/abs/2410.22249
[levy]: https://arxiv.org/abs/2603.13430
[shuhai]: https://arxiv.org/abs/2005.04324
