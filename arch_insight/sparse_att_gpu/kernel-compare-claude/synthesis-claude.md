# Sparse attention 커널 비교 — 흩어진 KV 읽기와 HBM 효율 (종합)

<sub>대상: DSA · CSA/HCA · MSA (→ MSA2) · QSA · 기준일 2026-12-21 · 근거: 공개 커널 코드 · 논문 · 공개 실측 (직접 GPU 실측 없음) · DSA는 H800, 나머지는 B200 기준</sub>

| **요약** |
|---|
| ① **HBM 효율이 중요한가 — 종류에 따라 다름.** KV 1행을 많은 q head가 같이 쓰는 MLA 계열(DSA · CSA, head 64 ~ 128개)은 계산이 읽기의 약 3배라, 흩어 읽기 효율이 속도를 바꾸지 않음. head가 적은 GQA 계열(MSA 16개 · QSA 12개)은 읽기가 계산의 18 ~ 23배라 HBM 효율이 곧 속도임 |
| ② **흩어 읽기 시간을 가장 크게 좌우하는 것 — 동시에 걸어 둔 읽기 수.** 무작위 512 B 읽기에서 1행만 읽으면 HBM 스펙의 3%, 128행을 같이 읽으면 78%(28배)가 나옴. 다음은 읽는 바이트(KV 형식 · 고르는 수)와 구현의 복사(최대 3배)이고, 덩어리 크기(섹터 낭비 4% 이하)는 작음 |
| ③ **시뮬레이터 — 고르는 단계가 가장 큰 빈칸.** 긴 문맥 decode에서는 색인 점수 + top-k가 attention보다 오래 걸림 (1M에서 90%). top-k는 roofline 식으로 잡히지 않아 "행마다 고정 시간 + 후보당 시간" 식이 필요함. 흩어 읽기 효율은 읽기가 속도를 정하는 종류에만, 동시에 읽는 행 수에 따라 적용함 |
| ④ **HW — 변환 · 동시 요청 수 · top-k가 핵심.** MLA 계열은 FP8 · FP4 → BF16 변환 처리량, GQA 계열은 SM마다 걸어 둘 수 있는 읽기 양, 공통으로 top-k 처리가 속도를 정함 |

---

## 1. 비교 대상

| 종류 | 모델 | 고르는 단위 | 읽는 덩어리 | KV 1행을 같이 쓰는 q head | 공개 커널 |
|---|---|---|---|---|---|
| DSA | DeepSeek-V3.2 · GLM-5.2 | 토큰 2,048개 | 656 B (FP8) | 128 | FlashMLA (H800 커널은 Hopper를 지원하던 2026-09-30 이전 버전) |
| CSA · HCA | DeepSeek-V4 · V4.1 | 4토큰 압축 엔트리 512개 + 최근 창 128행 (HCA는 128토큰 압축 엔트리 전부) | 288 ~ 584 B | 64 | FlashMLA (V4.1 형식은 Blackwell 전용) |
| MSA | MiniMax-M3 | 128토큰 블록 16개 (KV head마다) | 9 ~ 16 KiB | 16 | B200 전용 · 커뮤니티 관리 브랜치 · Hopper 없음 |
| MSA2 | MiniMax-M4 | 16토큰 블록 128개 | 4 KiB | 128 | 없음 (논문만) |
| QSA | Qwen3.8-Flash-Next | 4토큰 블록 512개 | 512 B (BF16) | 12 | SGLang · vLLM (NVIDIA 기본 경로는 복사 후 dense) |

- **근거 수준:** GPU로 직접 재지 않았음. 판정마다 코드 확인 · 공개 실측 · 스펙 환산 중 무엇인지 적음
- **LongCat Sparse Attention**(DSA에 창 가지를 붙이고 2층마다 고름)은 고르는 단계 데이터로만 씀
- **V4.1은 HCA를 없앰:** 압축 4토큰 → 2토큰 또는 압축 없음으로 바꾸고, 38층 중 8층만 새로 고름

---

## 2. 구조 — 모두 "색인 키 전부 읽기 → 점수 → top-k → 고른 KV만 읽기"

![종류별 읽는 모양](figures/z01-shapes.png)

- **같은 점:** 색인 키(초록)는 모든 토큰을 연속으로 읽고, 고른 KV(파랑)만 흩어서 읽음. 고르는 단계는 attention 커널 밖의 별도 커널임
- **다른 점 ① 덩어리 크기:** 한 번에 이어서 읽는 크기가 512 B(QSA) ~ 16 KiB(MSA)로 30배 차이 남
- **다른 점 ② KV 1행을 같이 쓰는 q head 수:** 12 ~ 128개. 이 수가 계산과 읽기 중 어느 쪽이 긴지를 정함 (3절)

<details>
<summary>종류별 행렬 그림 — dense와 비교한 attention 연산</summary>

![DSA](../figures-claude/s01-matrix.png)

![CSA · HCA](figures/c01-matrix.png)

![MSA · MSA2](figures/m01-matrix.png)

![QSA](figures/q01-matrix.png)

</details>

---

## 3. HBM 효율이 중요한가 — q head 수가 갈림길

![덩어리 1개의 계산 시간과 읽기 시간](figures/z02-balance.png)

- **계산이 긴 쪽 (DSA · CSA):** q head 64 ~ 128개가 KV 1행을 같이 쓰고, FP8 · FP4 → BF16 변환이 더해져 계산이 읽기의 3 ~ 3.5배임. HBM은 29 ~ 33%만 일함
- **읽기가 긴 쪽 (MSA · QSA):** q head가 12 ~ 16개뿐이라 행렬곱을 스펙으로 셈해도 읽기가 18 ~ 23배 김. MSA 논문의 1M decode 속도 향상(7.6배)이 읽는 양 비율(7.9배)과 거의 같아, 읽기가 속도를 정한다는 해석과 맞음
- **경계 (MSA2):** head 128개가 K = V인 KV 1행(256 B)을 같이 써서 스펙 기준으로 계산과 읽기가 거의 같음. MiniMax는 MSA2로 바꾼 이유로 "같은 KV로 하는 계산이 8배"를 듦

| **판정 — MLA 계열은 중요하지 않고, GQA 계열은 중요함.** 흩어 읽기 효율이 속도를 바꾸는지는 KV 1행을 같이 쓰는 q head 수로 정해짐. B200 BF16 기준으로 KV 1바이트당 행렬곱이 약 280 FLOP을 넘으면(DSA 425 · CSA 390) 계산이 길고, 그 아래(MSA 32 · QSA 12)면 읽기가 김 |
|---|

| 결론이 바뀌는 조건 | 영향 받는 종류 | 결과 |
|---|---|---|
| 행렬곱을 변환 없이 FP8로 함 | DSA · CSA · MSA2 | 계산이 약 2배 빨라져 읽기가 길어짐 → 흩어 읽기 효율이 곧 속도 |
| tensor parallel로 head를 나눔 | MLA 계열 | GPU마다 KV 1행을 통째로 읽어 읽기는 그대로, 계산만 줄어듦 → 읽기 쪽으로 기울어짐 |
| 추측 토큰 (MTP) | 모두 | 고른 KV를 여러 쿼리가 같이 쓰면 계산 쪽으로 기울어짐. 토큰마다 따로 고르고 따로 읽는 커널(MSA)은 읽기도 늘어남 |
| prefill | 모두 | 쿼리가 많아 계산이 김. 같은 KV 블록을 쿼리마다 다시 읽지 않게 반복 순서를 바꿈 (MSA: KV 블록 기준으로 돎) |

<details>
<summary>계산 방법 — 바이트당 계산</summary>

| 종류 | 덩어리 1개의 계산 | 덩어리 1개의 읽기 | 바이트당 계산 |
|---|---|---|---|
| DSA | head 128 × 2 × (QK 576 + PV 512) = 278,528 FLOP | 656 B | 425 |
| CSA (V4.1) | head 64 × 2 × (512 + 512) = 131,072 FLOP | 평균 336 B (창 FP8 528 B · 고른 엔트리 FP4 288 B) | 390 |
| MSA2 | head 128 × 2 × (256 + 192) = 114,688 FLOP | 256 B | 448 |
| MSA | KV head 4 × head 16 × 2 × (128 + 128) = 32,768 FLOP | 1,024 B (FP8) | 32 |
| QSA | head 24 × 2 × (256 + 256) = 24,576 FLOP | 2,048 B (BF16) | 12 |

- **갈림 기준 = 계산 스펙 ÷ HBM 대역폭:** H800 BF16 865 TFLOPS ÷ 3,350 GB/s = 258, B200 BF16 2,250 ÷ 8,000 = 281, B200 FP8 4,500 ÷ 8,000 = 562 (FLOP/B). 바이트당 계산이 이보다 크면 계산이 김
- **실제 계산 효율을 넣으면 기준이 낮아짐:** DSA 커널은 410 TFLOPS(H800 · 변환 포함), CSA 커널은 공개 최대 1,024 TFLOPS(B200 BF16 스펙의 46%)라 실제 계산 시간은 스펙의 2배 이상임. 그래서 DSA는 읽기의 3.5배, CSA는 3.0배가 됨
- **MSA · QSA · MSA2는 계산 실측이 없음:** 스펙으로 셈한 계산 시간은 실제보다 짧음. MSA · QSA는 그래도 읽기가 훨씬 길어 결론이 같음. MSA2는 계산 효율이 80%보다 낮으면 계산이 더 김

</details>

---

## 4. 흩어 읽기 시간을 가장 크게 좌우하는 것 — 동시에 걸어 둔 읽기 수

![흩어 읽기 시간을 바꾸는 요인](figures/z03-factors.png)

- **1순위 동시에 걸어 둔 읽기 수:** HBM은 요청 1개에 답하는 데 수백 ns가 걸려, 그 사이 다른 요청을 많이 걸어 둬야 대역폭이 나옴. B200을 채우려면 SM 1개마다 약 18 ~ 32 KB를 읽는 중으로 둬야 함. CSA(최대 68 KB) · MSA(최대 72 KiB) 커널은 버퍼로 채우고, QSA는 쿼리 행 수(요청 × 쿼리 토큰)에 따라 3 ~ 78%가 됨
- **2 · 3순위 읽는 바이트와 구현:** KV 형식(BF16 → FP4면 3.6배 적음)과 고르는 수가 읽는 양을 정함. QSA의 NVIDIA 기본 경로는 고른 KV를 복사한 뒤 읽어서, 같은 바이트인데 하한의 약 3배가 걸림
- **덩어리 크기는 작은 요인:** 모든 커널의 덩어리가 32 B 섹터보다 훨씬 커서 버리는 바이트는 0 ~ 4%임. 다만 QSA FP8(256 B)이 BF16(512 B)보다 대역폭이 낮게 나온 실측이 있어, 256 B 이하는 확인이 필요함

| **판정 — 흩어짐 자체보다 "한 번에 얼마나 많이 걸어 두는가"가 중요함.** 덩어리가 섹터보다 크면, 행이 충분할 때 무작위로 흩어 읽어도 HBM 스펙의 70 ~ 80%가 나옴. 행이 적으면 HBM은 대부분 기다림 |
|---|

<details>
<summary>근거 — 실측 조건과 덩어리별 섹터</summary>

| 실측 | 조건 | 결과 |
|---|---|---|
| MI355X QSA 전용 커널 | 2,051토큰 · 토큰마다 무작위 위치 · BF16 · HBM에 캐시 없음 | 1행 0.22 TB/s (3%) · 128행 6.27 TB/s (78%) · FP8 128행 3.95 TB/s (49%) |
| B200 QSA | 층 1개 · TP8 · BF16 · 문맥 32K | 256행: 복사 경로 262 µs · 제자리 91 µs · 하한 84 µs. 64행: 70 · 32 · 21 µs. 하한 = 고른 KV를 스펙의 80%(6.4 TB/s)로 한 번 읽는 시간 |
| SM당 필요한 양 | 8,000 GB/s × 왕복 330 ~ 600 ns ÷ SM 148개 | 18 ~ 32 KB (왕복 시간은 A100 실측 331 ns에 부하 증가를 더한 가정) |

| 종류 | 덩어리 | 32 B 섹터 수 | 버리는 바이트 |
|---|---|---|---|
| DSA | 656 B | 21 | 2.4% |
| CSA V4.0 · V4.1 FP8 · V4.1 FP4 | 584 · 528 · 288 B | 19 · 17 · 9 | 4.1 · 3.0 · 0% |
| MSA FP8 · NVFP4 | 16 KiB · 9 KiB | 512 · 288 | 0% |
| MSA2 | 4 KiB | 128 | 0% |
| QSA BF16 · FP8 | 512 · 256 B | 16 · 8 | 0% |

- **인덱스 대기:** DSA · MSA 커널은 다음 블록의 인덱스를 미리 읽어 KV 읽기 뒤에 숨김
- **옮기는 방법:** Hopper DSA는 스레드가 행을 직접 옮기고, Blackwell CSA는 복사 장치(TMA gather4)가 명령 1개로 흩어진 4행을 모음. MLA 계열에서는 둘 다 계산 뒤에 숨음

</details>

### 공개 실측 — 요청이 충분하면 흩어 읽어도 스펙의 74 ~ 84%

![흩어 읽을 때의 HBM 효율 — 공개 실측](figures/z04-hbm-measured.png)

- **HBM 효율 = 실제 읽기 속도 ÷ HBM 스펙.** 이어서 읽어도 100%는 안 나옴. H800에서 dense 커널의 KV 읽기가 스펙의 90%임 (FlashMLA 공개 수치)
- **덩어리가 512 B 이상이고 요청을 충분히 겹쳐 내면 74 ~ 84%:** A100 무작위 읽기는 512 B씩 84%임. QSA가 고른 KV(512 B)는 MI355X 128행 78% · B200 256행 74%임. 연속 읽기보다 6 ~ 16%p 낮은 정도임
- **크게 떨어진 값은 원인이 밝혀져 있음:** 걸어 둔 요청이 적음(QSA 1행 3% · embedding 조회 16.5%), 복사한 뒤 읽음(DSA 단순 구현 7.3%), 읽는 범위가 TLB를 넘음(11%). 원인을 모르는 값은 QSA FP8(256 B) 49% 하나임

| **판정 — 흩어 읽기 자체로는 HBM 효율이 크게 떨어지지 않음.** 덩어리가 512 B 이상이고 요청을 충분히 겹쳐 내면 공개 실측은 스펙의 74 ~ 84%로, 연속 읽기(90%)와 차이가 작음. 크게 떨어지는 것은 걸어 둔 요청이 적을 때와 복사할 때임. B200에서 행이 적은 구간(1 ~ 32행)은 공개 값이 없고, 256 B 덩어리(QSA FP8)가 낮게 나온 원인은 모름 |
|---|

| 종류 | 덩어리 | 가장 가까운 공개 실측 | 예상 HBM 효율 (추정) | 속도에 미치는 영향 |
|---|---|---|---|---|
| DSA | 656 B | 무작위 512 B씩 84% (A100) | 80%대 | 없음. 커널이 HBM을 약 29%만 씀 (H800) |
| CSA | 288 ~ 528 B | 무작위 256 B씩 74% · 512 B씩 84% (A100) | 70 ~ 80%대 | 없음. 커널이 HBM을 약 33%만 씀 (B200) |
| MSA | 9 ~ 16 KiB | 연속 읽기 90% (H800 dense) | 연속 읽기 수준 | 효율이 그대로 속도가 됨 |
| MSA2 | 4 KiB | 512 B의 8배 → 연속 읽기에 가까움 | 80 ~ 90% | 효율만큼 속도가 바뀜 (스펙 기준으로 읽기가 조금 김) |
| QSA BF16 | 512 B | 128 ~ 256행 74 ~ 78% · 64행 53% · 1행 3% | 행이 많으면 70%대, 적으면 크게 낮음 | 효율이 그대로 속도가 됨 |
| QSA FP8 | 256 B | 128행 49% (MI355X) | 50% 안팎 | 효율이 그대로 속도가 됨 |

<details>
<summary>실측 조건과 시간으로 본 예</summary>

- **B200 · QSA 층 1개 · 문맥 32K · 64행:** 고른 KV 134 MB를 스펙(8 TB/s)대로 읽으면 17 µs. 제자리 커널은 32 µs(53%), 기본 경로(복사 후 dense)는 70 µs가 걸림
- **A100 무작위 읽기:** 모든 SM의 모든 warp가 무작위 위치를 읽음 · 읽는 범위 64 GB 이하 ([Walker 2024][walker]). 128 B 값은 그림에서 눈금으로 읽은 값임
- **embedding 조회:** 큰 표에서 인덱스로 행을 골라 읽는 연산이라 고른 KV 읽기와 모양이 같음. 미리 읽기를 넣고 warp 수를 조정하면 35%가 됨 ([Jain 외 2024][jain])
- **DSA 단순 구현:** H200 · gather()로 고른 KV를 복사한 뒤 일반 attention을 돌림 ([Levy 2026][levy])
- **HBM 소자만 잰 값:** bank 1개에서 매번 다른 row를 읽으면 32 B씩 4.5% · 256 B씩 35%까지 떨어짐. "흩어 읽으면 크게 떨어진다"는 예상의 근거가 이 값임. GPU에서는 요청이 여러 bank로 퍼져 회복됨 ([Shuhai 2020][shuhai])

</details>

---

## 5. 숨기지 못한 비용 — 고르는 단계

![decode에서 고르는 단계가 차지하는 몫](figures/k02-share.png)

- **문맥에 비례:** attention은 고른 수만큼만 읽어 시간이 거의 고정인데, 고르는 단계는 모든 토큰의 색인 키를 읽고 점수를 매김. 1M에서는 decode 층 시간의 90%임
- **다른 실측도 같은 방향:** V3.2 prefill 128K에서 층 시간의 47%, MSA2 decode 1M에서 배치 128일 때 63%

![top-k 시간](figures/k03-topk.png)

- **top-k는 행렬곱이 아님:** 점수 배열을 약 6번 훑어 상위 k개를 고름. 행 1개를 CTA 1개가 맡아 HBM 대역폭의 약 8%만 써서, 바이트 ÷ 대역폭으로 셈하면 실제의 약 30분의 1로 나옴
- **재사용으로 줄임:** 층 사이로는 새로 고르는 층을 21 ~ 50%로 줄임 (V4.1 21% · GLM-5.2 27% · LongCat 50%). 스텝 사이로는 이전 스텝 결과(47 ~ 72% 겹침)를 출발점으로 써서 top-k를 평균 1.88배 빠르게 함. MSA2는 재사용하면 정확도가 떨어져 층마다 새로 고름

| **판정 — 긴 문맥에서는 고르는 단계가 attention보다 큼.** 시뮬레이터에서 빼면 긴 문맥 decode 시간을 크게 낮게 봄. 재사용 비율이 이 비용을 그대로 줄임 |
|---|

---

## 6. 시뮬레이터에 넣을 것

| 중요도 | 항목 | 모델링 방법 | 종류별 값 |
|---|---|---|---|
| 필수 | 고른 KV 바이트 | 고른 덩어리 수 × 덩어리 크기 (형식으로 정함, 원소 수 × dtype이 아님) | DSA 2,048 × 656 B · CSA 640 × 평균 336 B · MSA KV head 4 × 16블록 × 32 KiB (K + V) = 2 MiB · MSA2 128 × 4 KiB · QSA 2,051 × 2,048 B |
| 필수 | 계산 효율 | 커널 공개 성능 ÷ 스펙 | DSA 0.41 (H800) · CSA 0.46 (B200) · MSA · QSA: 공개 값 없음 (읽기가 정해 영향 작음) |
| 필수 | 속도를 정하는 쪽 | max(계산 시간, 읽기 시간 ÷ 흩어 읽기 효율) | MLA 계열 = 계산 · GQA 계열 = 읽기 · MSA2 = 둘 다 셈 |
| 필수 | 고르는 단계 | 색인 점수 = 행렬곱 + 색인 키 읽기 (지금 기능). top-k = 행마다 a + b × N | B200 radix a ≈ 14 µs, b ≈ 0.47 ns · 재사용 시 GVR a ≈ 19 µs, b ≈ 0.19 ns |
| 필수 | 재사용 비율 | 고르는 단계 × 새로 고르는 층 비율. MTP draft 단계는 생략 여부 | DSA · MSA2 1 · LongCat 0.5 · GLM-5.2 0.27 · V4.1 0.21 |
| 조건부 | 흩어 읽기 효율 | 읽기가 속도를 정할 때만. 동시에 읽는 행 수의 함수 | 512 B 덩어리: 1행 약 3% · 64행 약 50% · 128 ~ 256행 약 75%. 4 KiB 이상 블록: 연속 읽기와 같음 |
| 조건부 | 구현 배수 | 복사 경로면 고른 KV 바이트 × 3 (읽기 + 쓰기 + 다시 읽기) | QSA NVIDIA 기본 경로 |
| 조건부 | 추측 토큰 | 토큰마다 따로 읽는 커널이면 읽기 × 토큰 수 | MSA 커널 |
| 선택 | KV 저장 위치 | HBM 밖에 두면 놓친 비율 × 덩어리 ÷ 링크 대역폭, 미리 읽기로 계산과 겹침 | MSA2: 놓친 비율 8.5% · 4 KiB |

<details>
<summary>식 — decode 1스텝 · 층 1개</summary>

- **attention:** t = max(FLOPs ÷ (스펙 × 계산 효율), 고른 KV 바이트 × 구현 배수 ÷ (HBM 대역폭 × 흩어 읽기 효율))
- **색인 점수:** t = max(쿼리 행 × N × 2 × 색인 head × 128 ÷ 스펙, 요청 수 × N × 색인 키 크기 ÷ HBM 대역폭). 두 커널을 합치지 않으면 점수 배열 쓰기(쿼리 행 × N × 4 B)를 더함
- **top-k:** t = a + b × N. 쿼리 행이 SM 수보다 많으면 ceil(행 수 ÷ SM 수)번 반복
- **층 합계:** attention + (색인 점수 + top-k) × 새로 고르는 층 비율

</details>

---

## 7. HW별 차이와 중요한 HW 기능

| GPU | 공개 커널 상황 | 달라지는 점 |
|---|---|---|
| Hopper (H800 · H100 · H200) | DSA · CSA(V4.0): 스레드가 행을 직접 옮김 · MSA: 없음 · QSA: FlashAttention 3가 제자리에서 읽음 (BF16만) | FlashMLA는 2026-09-30부터 Hopper를 빼서 최신 형식(V4.1)은 Blackwell 전용임. MSA · MSA2 커널도 Hopper용이 없음. MLA 계열은 계산 뒤에 숨어 문제 없음 |
| Blackwell (B200 · B300) | DSA · CSA: 복사 장치(TMA gather4) · FP4 저장 · MSA: NVFP4 커널 · QSA: 기본은 복사 경로 | 대역폭과 계산이 같이 늘어 BF16 기준 비율은 Hopper와 비슷함 (258 → 281 FLOP/B). FP8 행렬곱을 쓰면 2배(562)가 되어 MLA 계열도 읽기 쪽으로 기울 수 있음 |
| AMD MI355X | QSA 전용 제자리 커널 | HBM 8 TB/s · 동시에 읽는 행 수에 따라 HBM 스펙의 3% → 78% |
| Huawei Ascend 950 | CSA 이식 | 걸어 둘 수 있는 복사 요청이 16개(약 32토큰)뿐이고 변환이 병목. head 64에서 계산과 읽기가 비슷함 |

| 항목 (중요도) | 이유 | → 요구 |
|---|---|---|
| 저정밀 행렬곱 · 변환 처리량 (상) | MLA 계열의 실제 비용은 FP8 · FP4 → BF16 변환임. DSA 커널은 변환을 나눠 맡긴 뒤 250 → 410 TFLOPS, CSA 커널은 BF16 스펙의 46% | → 변환 없이 FP8 · FP4로 곱하는 행렬곱, 또는 변환 전용 처리량 |
| 걸어 둘 수 있는 읽기 양 (상) | GQA 계열은 읽기가 속도임. 512 B 무작위 읽기에서 1행 3% → 128행 78% | → SM마다 읽는 중으로 둘 수 있는 바이트 · 요청 수, 흩어진 행을 모으는 복사 장치 |
| top-k 처리 (중상) | 긴 문맥에서 고르는 단계가 attention보다 큼. top-k는 HBM 대역폭의 약 8%만 씀 | → 행 1개를 여러 SM이 나눠 처리하는 구조, shared memory 원자 연산 처리량 |
| 색인 키 읽기 · 저정밀 점수 (중) | 색인 키는 연속 읽기라 HBM 대역폭에 비례함. FP4 색인으로 decode 점수 계산이 최대 1.7배 빨라짐 (MiniMax-M3.1) | → HBM 대역폭, FP4 점수 계산 |
| HBM 밖 메모리 계층 (중) | MSA2는 KV를 SSD의 4 KiB 페이지에 두고 HBM 캐시 적중 91.5%로 처리량을 높임 (53.8K vs 전부 HBM 38.8K tok/s) | → GPU가 직접 NVMe를 읽는 경로, 4 KiB 단위 읽기 처리량 |
| L2 크기 (하) | 추측 토큰끼리 겹친 블록과 점수 배열을 L2에서 다시 읽을 수 있음 | → 영향 크기는 실측 필요 |

#### 대응 (시뮬레이터)

- **변환:** 커널별 계산 효율 계수로 넣음. FP8 직접 곱셈이 있는 HW는 계수를 바꿔 MLA 계열이 읽기 쪽으로 넘어가는지 확인
- **걸어 둘 읽기 양:** 흩어 읽기 효율은 GPU마다 동시에 읽는 행 수 · 덩어리 크기별 공개 실측값으로 둠. 식으로 만드는 일은 실측이 더 모인 뒤에 함
- **top-k:** GPU마다 a · b를 실측으로 채우고, 행 내부 병렬 기능이 있는 HW는 b를 줄임
- **메모리 계층:** KV 위치(HBM · SSD), 놓친 비율, 링크 대역폭을 입력값으로 둠

---

## 8. 남은 확인

| 확인할 것 | 방법 | 쓰는 곳 |
|---|---|---|
| 동시에 읽는 행 수 × 덩어리 크기별 흩어 읽기 대역폭 (H200 · B200) | 계산 없이 무작위 덩어리만 읽는 커널 · 행 1 ~ 256개 · 덩어리 256 B ~ 16 KiB | 흩어 읽기 효율 표 |
| top-k 시간 (행 1 ~ 1,024개 · 후보 8K ~ 1M) | TensorRT-LLM · vLLM top-k 벤치마크 | top-k a · b |
| MSA · QSA decode 커널의 실제 HBM 사용률 | Nsight Compute `dram__throughput` | 읽기 쪽 판정 확인 |
| CSA 1,024 TFLOPS의 조건 (head 64 · query 1) | FlashMLA sparse decode 벤치마크 | CSA 계산 효율 |

---

## 출처

| 출처 | 쓴 내용 |
|---|---|
| 커널 코드: FlashMLA (`98cea92` · `ba89a34`) · MiniMax-AI/MSA (`3418b9c` · `nv_dev` `0fb4f84`) · SGLang (`9aa213f`) · vLLM (`df833f5`) · DeepGEMM (`09e7d8e`) | 덩어리 형식 · 옮기는 방법 · 버퍼 크기 · 고르는 단계 커널 |
| [DeepSeek-V4][v4] · [V4.1][v41] · [MSA][msa] · [MSA2][msa2] · [MiniMax-M4][m4] · [MFlashKV][mfkv] · [QSA (Qwen3.8)][qsa] | 구조 · 1M 속도 · MSA2 설계 이유 · SSD 저장 |
| [GVR][gvr] · [GVR V2 블로그][b29] · [TensorRT-LLM V3.2 블로그][b15] · [NVIDIA co-design][ncd] · [LongCat][longcat] · [IndexCache][idxcache] | top-k 실측 · 고르는 단계 비중 · 재사용 |
| [SGLang PR #51976][pr51976] · [AMD aiter PR #6670][aiter] · [Fireworks][fw] · [vLLM M3.1][vllm] | B200 · MI355X 흩어 읽기 실측 · MSA prefill · FP4 색인 |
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
[vllm]: https://vllm.ai/blog/2026-10-23-minimax-m31-flash
[walker]: https://arxiv.org/abs/2405.11425
[jain]: https://arxiv.org/abs/2410.22249
[levy]: https://arxiv.org/abs/2603.13430
[shuhai]: https://arxiv.org/abs/2005.04324
