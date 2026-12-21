# Sparse attention의 decode 특성 — 시뮬레이터 모델링을 위한 정리

<sub>범위: decode · 층 1개의 attention 부분 · 종류: DSA (DeepSeek-V3.2) · CSA (DeepSeek-V4.1) · MSA (MiniMax-M3) · QSA (Qwen3.8) · 근거: 공개 커널 코드 · 논문 · 공개 실측 (직접 GPU 실측 없음) · 그림: [make_overview_figures.py](figures-claude/make_overview_figures.py) · 2026-12-21</sub>

| 항목 | 결론 |
|---|---|
| **바뀌는 것** (1절) | 읽는 KV가 문맥 전체에서 고른 k개로 줄고, k개를 고르는 선택 단계가 더해짐. 저장할 때의 압축(CSA · QSA)도 더해지지만 문맥과 관계없음 |
| **흩어 읽기** (2절) | 읽는 단위가 섹터보다 훨씬 크고 주소 대기 등은 커널이 숨겨서, 남는 손실은 row 열기 정도임 (512 B에서 약 5%p) |
| **병목** (3절) | MLA 방식은 compute-bound라 흩어 읽기 손실이 시간에 드러나지 않음. GQA 방식은 드러나지만 손실 자체가 작음 |
| **선택 단계** (4절) | 문맥에 비례해서, 긴 문맥에서는 attention보다 김. top-k는 roofline 밖의 연산이라 따로 식을 둠 |
| **고정 시간** (5절) | 요청이 적으면 커널마다 약 12 ~ 19 µs의 고정 시간이 시간을 정함 |
| **정리** (6절) | 더해지는 비용보다 줄어드는 읽기가 훨씬 커서, 긴 문맥 · 많은 요청에서 dense보다 크게 빠름 |

---

## 1. 바뀌는 것 — 읽는 KV를 k개로 줄이고, 선택 단계를 더함

![decode attention 1스텝 — dense와 sparse](figures-claude/o01-flow.png)

- **dense:** 스텝마다 지난 토큰 T개의 KV를 전부 연속으로 읽음. attention 시간이 문맥 T에 비례함
- **sparse:** 고르는 데만 쓰는 작은 키(색인 키)를 전부 읽어 점수를 내고, 점수 상위 k개(top-k)의 KV만 읽음. attention 계산은 dense와 같고 폭만 k로 줄어듦
- **저장:** 스텝마다 새 토큰의 KV와 색인 키를 1행씩 추가함. CSA는 KV와 색인 키를, QSA는 색인 키를 4토큰마다 1행으로 압축해 저장함 (별도 커널 · 스텝마다 새 토큰 1개분이라 문맥과 관계없음)

| 종류 | 모델 | KV 구조 | 고르는 것 |
|---|---|---|---|
| DSA | DeepSeek-V3.2 | MLA: KV 1개를 q head 128개가 같이 씀 | 토큰 2,048개 |
| CSA | DeepSeek-V4.1 | KV 1개를 q head 64개가 같이 씀 | 4토큰 압축 엔트리 512개 + 최근 128행 |
| MSA | MiniMax-M3 | GQA: KV head 1개를 q head 16개가 씀 | 128토큰 블록 16개 |
| QSA | Qwen3.8 | GQA: KV head 1개를 q head 12개가 씀 | 4토큰 블록 512개 |

---

## 2. 흩어 읽기 — 남는 손실은 row 열기뿐이고 작음

- **쟁점:** 고른 KV가 메모리 여기저기에 있어서 HBM 효율이 크게 떨어진다는 예상
- **보는 법:** 손실 원인을 읽는 단위의 크기(2.1)와, 주소를 알아내고 읽어 오는 과정(2.2)으로 나눠 봄

### 2.1 흩어 읽는 단위의 크기 — 섹터 낭비는 거의 없고, row 열기 손실만 조금 남음

**① 섹터 낭비 — 단위가 32 B보다 훨씬 커서 거의 없음**

- **섹터:** GPU는 HBM에서 32 B 단위(섹터)로 가져옴. 단위가 이보다 작으면 나머지를 버림 (4 B씩 흩어 읽으면 87.5%). "흩어 읽기는 느리다"는 예상은 주로 이런 경우에서 나옴
- **sparse attention:** 흩어 읽는 단위가 고른 것 1개(KV 행 또는 블록)라 32 B보다 훨씬 큼. 단위 안은 이어져 있어서, 버리는 것은 마지막 섹터의 남는 부분뿐임

| 종류 | 흩어 읽는 단위 | 단위 1개의 내용 | 섹터의 몇 배 | 버리는 비율 |
|---|---|---|---|---|
| DSA | 656 B | 토큰 1개의 KV 행 (FP8 값 512 B + scale 16 B + RoPE 128 B) | 20.5배 | 2.4% |
| CSA | 288 · 528 B | 압축 엔트리 1개 (FP4 · FP8) | 9 · 16.5배 | 0 · 3.0% |
| QSA | 512 B | 토큰 1개 · KV head 1개의 K 또는 V (BF16) | 16배 | 0% |
| MSA | 9 ~ 16 KiB | 128토큰 블록 1개의 K 또는 V | 288 ~ 512배 | 0% |

**② row 열기 — 단위마다 row를 새로 열어 약간 남음**

- **row:** HBM은 bank마다 row(약 1 KB)를 열어야 읽을 수 있음. 다른 row로 옮기려면 닫고 다시 열어야 하고, 그동안(수십 ns) 그 bank는 데이터를 내지 못함
- **흩어 읽으면:** 단위마다 다른 row라 새로 엶. 512 B 단위면 row를 1번 열어 512 B만 읽어서, 단위가 작을수록 여는 시간의 비중이 커짐
- **그래도 작은 이유:** 요청이 여러 채널 · bank에 나뉘어 들어가서, 한 bank가 row를 여는 동안 다른 bank가 데이터를 냄

**실측 — 단위가 클수록 연속 읽기에 가까움**

![흩어 읽는 단위가 클수록 HBM 효율이 연속 읽기에 가까워짐](figures-claude/o02-scatter-read.png)

- **단위별:** 128 B 65% → 256 B 74% → 512 B 84%이고, 연속 읽기는 90%임 (연속 읽기는 H800 값이라 GPU가 다름). 세 크기 모두 32 B보다 커서 섹터 낭비는 없고, 차이는 row 열기에서 옴
- **sparse attention:** 단위가 512 B 안팎(QSA · CSA · DSA)이고, 실제 QSA 커널도 85%로 실험값과 맞음. MSA 블록(9 ~ 16 KiB)은 연속 읽기에 가깝다고 봄 (실측 없음)

<details>
<summary>막대별 출처 · 측정 조건</summary>

| 막대 | 출처 | 측정 조건 |
|---|---|---|
| 무작위 읽기 65 · 74 · 84% | [Walker 2024][walker] | attention 커널이 아니라 메모리만 재는 측정 프로그램. A100의 모든 SM이 무작위 위치에서 같은 크기씩 읽음. 흩어짐 자체의 손해만 따로 잰 값 |
| QSA 커널 85% | [SGLang PR #51976][pr51976] | B200 · TP8 · BF16 · 문맥 32K · 쿼리마다 선택한 토큰 2,051개. 쿼리 64개 32 µs · 256개 91 µs를 "고정 시간 + 바이트 ÷ 읽기 속도"로 맞춘 읽기 속도. 고정 시간을 빼지 않으면 74%이고, 고정 시간은 5절에서 봄 |
| 연속 읽기 90% | [FlashMLA dense 설계 문서][fm-dense] | H800에서 dense decode 커널이 3,000 GB/s를 읽음 (스펙 3,350 GB/s) |

- **512 B로 보는 이유:** 흩어 읽기의 HBM 효율을 공개 실측한 sparse 커널은 QSA뿐이고, QSA의 단위가 512 B임. DSA · CSA는 compute-bound라 HBM 효율 실측이 공개되지 않음
- **한계:** 막대마다 GPU가 달라서(A100 · B200 · H800) 스펙 대비 비율로만 비교함

</details>

| **판정 — 섹터 낭비는 4% 이하이고, 남는 손실은 row 열기 정도임.** 512 B 단위에서 연속 읽기보다 약 5%p 낮음 (추정 · 무작위 읽기는 A100, 연속 읽기는 H800 값). 단위가 1 KB보다 큰 블록은 연속 읽기와 거의 같다고 봄 (추정) |
|---|

### 2.2 주소를 알아내고 읽어 오는 과정 — 커널 최적화로 숨김

| 항목 | 생기는 이유 | 커널의 해결 | 결과 |
|---|---|---|---|
| 주소 대기 | 읽을 KV의 번호(top-k 인덱스)도 HBM에 있어서, 인덱스를 읽어 온 뒤에야 KV를 읽음 (왕복 1번에 수백 ns) | 다음 블록의 인덱스를 미리 읽어 둠 | KV 읽기 뒤에 숨음 |
| 동시 요청량 | 왕복하는 동안 HBM이 쉬지 않으려면 SM마다 요청이 쌓여 있어야 함 (H800 8 ~ 15 KB · B200 18 ~ 32 KB) | 필요량보다 큰 읽기 버퍼를 둠 (DSA 42 KB · CSA 37 ~ 68 KB · MSA 72 KiB). 쿼리가 적으면 여러 SM이 나눠 읽음 (split-KV) | 쿼리가 많으면 채워짐. 적을 때는 5절에서 봄 |
| KV를 옮기는 방법 | Hopper의 복사 장치(TMA)는 흩어진 행을 옮기지 못해서, 스레드가 행마다 주소를 계산해 직접 읽음 (DSA 명령 9개 → 44개) | 읽기만 맡는 스레드가 계산과 동시에 돎. Blackwell은 흩어진 행을 모아 옮기는 TMA(gather4)가 있음 (CSA가 씀) | decode 속도 차이 1% 이내 ([FlashInfer][flashinfer]) |

- **주의 — 모은 뒤 읽는 구현:** 고른 KV를 새 버퍼에 모은 뒤 dense 커널로 읽으면(SGLang B200 기본 경로) KV가 HBM을 3번 거쳐서(읽기 · 쓰기 · 다시 읽기) decode 1스텝이 13% 늘어남. 흩어 읽기 손실(1.3%)의 약 10배임 (QSA · B200 · 요청 256개 · 문맥 32K · [SGLang PR #51976][pr51976])
- **해당 없음 — 읽는 범위 (TLB):** 무작위로 읽는 범위가 주소 변환 기록(TLB)이 담는 범위를 넘으면 효율이 크게 떨어짐 (A100 128 B씩: 65% → 11%). 커널 1번은 층 1개의 KV(3 ~ 15 GB)만 읽어 그 범위(A100 64 GB) 안임

| **판정 — 전용 커널에서는 커널 최적화로 숨김.** 모은 뒤 읽는 구현은 이 비용을 숨기지 못하고 오히려 늘리므로, 시뮬레이터는 구현 경로를 입력값으로 둠 |
|---|

---

## 3. 병목 — attention이 compute-bound면 흩어 읽기 효율이 드러나지 않음

- **쟁점:** decode attention은 memory-bound라서 흩어 읽기 손실이 시간에 그대로 드러난다는 예상. sparse attention 중에는 compute-bound인 종류(MLA 방식)가 있음

### 3.1 무엇이 정하나 — KV 1행을 같이 쓰는 q head 수

- **기준:** GPU는 1 B를 읽는 동안 200 ~ 300 FLOP을 계산할 수 있음 (BF16 스펙 ÷ HBM 대역폭, FP8로 곱하면 약 2배). KV 1 B당 계산이 이보다 많으면 compute-bound임
- **KV 1 B당 계산:** KV 1행을 읽으면 그 행을 같이 쓰는 q head 수만큼 곱하므로, q head 수에 비례함
- **일반 dense GQA:** q head 8개 안팎이 KV head 1개를 써서 KV 1 B당 약 8 FLOP임. "attention은 memory-bound"라는 인식은 여기서 나옴

### 3.2 종류별 결과 — MLA 방식은 compute-bound, GQA 방식은 memory-bound

![계산 시간 ÷ 읽기 시간 — GPU별 · 종류별](figures-claude/o03-balance-gpu.png)

- **MLA 방식 (DSA · CSA) — 흩어 읽기 효율이 시간에 드러나지 않음**
  - q head 128 · 64개가 KV 1개를 같이 쓰고, K와 V도 같은 벡터라 한 번 읽어 두 번 씀. KV 1 B당 390 ~ 425 FLOP임
  - 실제 커널은 FP8 · FP4 → BF16 변환까지 더해져 계산이 읽기의 3 ~ 3.5배임. 흩어 읽기 효율이 약 30% 아래로 떨어지기 전까지 시간이 같음
  - 참고: 2절의 dense MLA 커널은 KV를 BF16으로 저장해 KV 1 B당 242 FLOP이라 memory-bound였음. DSA는 KV를 FP8로 줄이고 변환이 더해져 compute-bound가 됨
- **GQA 방식 (MSA · QSA) — 드러나지만, 2절의 손실 자체가 작음**
  - q head 12 ~ 16개가 KV head 1개를 써서 KV 1 B당 12 ~ 32 FLOP임. dense GQA와 같은 쪽임
  - 계산 ÷ 읽기는 MSA 5 ~ 8% · QSA 4 ~ 6%로, 읽기가 계산의 13 ~ 25배임. MSA는 행렬곱을 FP8로 해서(KV NVFP4 → FP8) FP8 스펙으로 나눔
  - 흩어 읽기 효율이 시간에 그대로 드러나지만 손실이 작음. QSA는 고정 시간까지 손실로 쳐도 decode 1스텝의 1.3%이고 (요청 256개 · 문맥 32K), MSA는 attention 시간의 약 4%임

### 3.3 조건이 바뀌면 — 배치 · 문맥으로는 그대로이고, TP · MTP · FP8 행렬곱으로 바뀜

| 조건 | 계산 ÷ 읽기 | 이유 | DSA에서 |
|---|---|---|---|
| 배치 · 문맥 길이 | 그대로 | 요청마다 자기 KV를 읽고, 고르는 수 k가 고정임 | — |
| GPU (H100 → B200) | 거의 그대로 | 계산 스펙 ÷ 대역폭이 200 ~ 300 FLOP/B 안에서 움직임 | 144 ~ 206% |
| TP로 q head를 나눔 | 줄어듦 | GPU마다 KV 행은 통째로 읽고, 계산만 head 수만큼 줄어듦 | 행렬곱만 보면 TP2부터 읽기가 더 김 |
| MTP (스텝당 쿼리 여러 개) | 늘어남 | 같은 KV를 쿼리 여러 개가 씀 | 쿼리 2개면 계산이 2배 |
| 변환 없이 FP8로 행렬곱 | 줄어듦 | 계산이 약 2배 빨라짐 | H800 · B200에서 읽기가 더 김 |

- **시뮬레이터에서는:** bound를 종류마다 고정하지 않고, GPU당 q head 수 · 쿼리 수 · KV 저장 형식으로 매번 계산함

| **판정 — 흩어 읽기 효율이 시간에 드러나는 것은 GQA 방식뿐이고, 그 손실도 작음.** MLA 방식은 TP · FP8 행렬곱으로 계산이 줄 때만 드러남. 배치 · 문맥 길이로는 바뀌지 않음 |
|---|

---

## 4. 선택 단계 — 문맥에 비례하는 비용이 여기로 옮겨감

- **쟁점:** k개를 고르는 비용의 크기와, 시뮬레이터에 넣는 방법

### 4.1 구성 — 색인 점수는 일반 연산, top-k는 새 연산

- **색인 점수:** 색인 키를 전부 연속으로 읽어 색인 q와 곱함. 연속 읽기 + 작은 행렬곱이라 기존 roofline 식으로 계산됨. 시간은 요청 수 × 문맥 길이에 비례함
- **top-k:** 점수 N개 중 큰 것 k개의 위치를 고름 (예: 128K개 중 2,048개). 행렬곱이 아니라 roofline 식에 없는 연산임
- **GPU에서 일어나는 일** (radix 방식 · TensorRT-LLM · vLLM 기본 — [GVR 논문][gvr] §2.2 · [vLLM 코드][vl-topk])
  - 쿼리 1개의 점수 배열을 SM 1개가 맡음
  - 점수의 앞 16비트로 shared memory에 히스토그램을 만들고, 큰 쪽부터 칸 수를 더해 k번째 점수가 든 칸을 찾음. 그보다 큰 칸은 확정하고, 그 칸의 점수만 다음 단계로 넘김
  - 다음 11 · 11 · 10비트로 3번 반복함. 단계마다 앞 단계 결과를 기다려서, 점수 배열을 차례로 약 6번 읽음
- **느린 이유:** SM 1개가 단계별로 차례로 처리해서 HBM 대역폭을 약 8%만 씀 ([GVR V2 블로그][b29]). B200 · 후보 128K에서 76 µs로, 같은 문맥의 색인 키(128K × 132 B)를 읽는 시간(2.5 µs)의 30배임 ([GVR 논문][gvr] Table 6)
- **시뮬레이터 식:** 쿼리마다 약 14 µs + 0.47 ns × N (B200 실측에 맞춘 식). 쿼리마다 SM이 따로 돌아서, 쿼리가 SM 수(B200 148개)보다 적으면 쿼리 수가 늘어도 시간이 거의 같음 ([TensorRT-LLM 블로그][b15])

### 4.2 비중 — 문맥이 길수록 커지고, 요청이 적으면 top-k가 대부분

![decode 층 1개의 실측 latency — LongCat 논문](figures-claude/o04-select-share.png)

- **실측 (LongCat 논문):** attention은 문맥과 관계없이 약 0.10 ms이고, 선택 단계는 0.034 ms(4K) → 0.930 ms(1M)로 늘어남. 128K부터 attention보다 김 ([LongCat 논문][longcat] Table 1 · 배치 4 · 가속기 종류는 논문에 없음). LongCat은 이 문서의 4종류 밖의 모델이라 문맥에 따른 경향만 봄
- **선택 단계 안의 몫 (계산):** 실측은 색인 점수와 top-k를 나누지 않음. 4.1의 식으로 나누면, 요청이 적으면 top-k가 대부분이고 요청이 많으면 색인 키 읽기가 커짐

| 요청 수 | 색인 키 읽기 | top-k | 큰 쪽 |
|---|---|---|---|
| 1개 | 2.5 µs | 76 µs | top-k (약 30배) |
| 약 30개 | 약 76 µs | 약 76 µs | 비슷함 |
| 64개 | 약 160 µs | 약 76 µs | 색인 키 읽기 |

<sub>B200 · DSA · 문맥 128K · 색인 키 읽기 = 요청 수 × 128K × 132 B ÷ 6.9 TB/s · top-k = 쿼리 1개 실측 (쿼리가 많을 때의 실측은 없음)</sub>

| **판정 — 긴 문맥에서는 선택 단계가 attention보다 길고, top-k는 따로 식을 둬야 함.** 앞 층의 선택 결과를 다시 쓰면 새로 고르는 층이 21 ~ 50%로 줄어, 선택 단계 시간도 그만큼 줄어듦 ([DeepSeek-V4.1][v41] 21% · [GLM-5.2][glm-cfg] 27% · [LongCat][longcat] 50%) |
|---|

---

## 5. 커널 고정 시간 — 요청이 적으면 이것이 시간을 정함

- **쟁점:** 요청이 적으면 읽는 양은 아주 작은데, 커널 실행 · 결과 합치기 같은 고정 시간은 그대로 들어감. 그래서 읽은 양 ÷ 커널 시간으로 계산한 효율이 매우 낮게 나와, 흩어 읽기 문제처럼 보임

![쿼리 수에 따른 커널 시간 — 읽기 시간과 고정 시간](figures-claude/o05-small-batch.png)

- **원인 — 고정 시간:** 쿼리 수가 늘어도 회색(약 12 ~ 19 µs)은 거의 그대로이고, 파란색(읽기 시간 · 8 TB/s × 90%로 가정)만 늘어남 ([AMD aiter PR #6670][aiter]). 회색은 읽는 양과 관계없이 커널 1번마다 드는 시간임 (커널 실행 · 여러 SM의 결과 합치기 · 대기). 다른 종류도 쿼리 1개가 읽는 KV가 0.2 ~ 4 MB라 같음
- **sparse에서 더 중요한 이유:** dense는 문맥이 길면 읽는 양이 커져 고정 시간의 비중이 작아짐. sparse는 k개로 고정이라 문맥이 길어도 비중이 그대로임
- **줄이는 방법:** KV를 여러 SM이 나눠 읽기(split-KV), 복사 없애기, 작은 커널 합치기. 그래도 커널 1번에 약 12 ~ 19 µs가 남음

| **판정 — 요청이 적으면 "커널 수 × 고정 시간"이 시간을 정함.** HBM 효율 문제가 아니고, 모든 sparse 종류에 해당함 (공개 실측은 QSA) |
|---|

---

## 6. 정리 — 더해지는 비용보다 줄어드는 읽기가 훨씬 큼

- **더해지는 것:** 흩어 읽기 손실 · 행 처리 비용(변환) · 선택 단계 · 커널 고정 시간 · 저장할 때의 압축
- **그런데 흩어 읽기 손실은 작음:** 읽는 단위가 크고 커널 최적화로 숨김. MLA 방식은 시간에 드러나지도 않음
- **읽는 KV는 워낙 줄어듦:** 문맥 전체 → k개라, 문맥이 길수록 dense와의 차이가 벌어짐

| 구분 | 내용 | 크기 | 절 |
|---|---|---|---|
| **줄어드는 것** | 읽는 KV: 문맥 전체 → 고른 k개 | DSA 128K에서 64분의 1 | 1 |
| **더해지는 것** | 흩어 읽기 손실 | 512 B 단위에서 약 5%p. MLA 방식은 시간에 드러나지 않음 | 2 · 3 |
| | 행 1개 처리 비용 (FP8 → BF16 변환 등) | DSA는 dense의 약 1.5배 | 3 |
| | 선택 단계 (색인 키 읽기 · top-k) | 문맥에 비례함. 1M에서 attention 부분의 90% | 4 |
| | 커널 고정 시간 | 요청이 적을 때 커널마다 약 12 ~ 19 µs | 5 |
| | 저장할 때의 압축 (CSA KV · 색인 키, QSA 색인 키) | 스텝마다 새 토큰 1개분이라 문맥과 관계없음. 별도 커널이라 요청이 적을 때 고정 시간이 더해짐 | 1 |

| dense 대비 | 짧은 문맥 (수천 토큰) | 긴 문맥 (128K ~ 1M) |
|---|---|---|
| **요청이 많음** | 비슷하거나 dense가 빠름 (DSA 약 3K · QSA 약 3.5K부터 sparse가 빠름) | sparse가 크게 빠름 (약 8 ~ 24배, 추정) |
| **요청이 적음** | dense가 빠름 (커널 · top-k 고정 시간 때문) | sparse가 빠르지만 이득이 줄어듦 (QSA 요청 1개는 약 92K ~ 200K부터, 추정) |

| **판정 — 긴 문맥 · 많은 요청에서는 dense보다 크게 빠름.** 긴 문맥에서 남는 비용은 선택 단계이고, 요청이 적으면 커널 고정 시간 때문에 이득이 줄어듦 |
|---|

---

## 출처

| 출처 | 쓴 내용 |
|---|---|
| FlashMLA ([sparse 설계 문서][fm-sparse] · [dense 설계 문서][fm-dense]) | DSA 656 B 행 · 410 TFLOPS · dense 3,000 GB/s (90%) · 명령 9개 → 44개 |
| [FlashInfer (MLSys 2025)][flashinfer] | Hopper TMA의 한계 · 토큰 단위 흩어 읽기 decode 1% 이내 |
| [Walker 2024][walker] | A100 무작위 읽기 128 · 256 · 512 B · 읽는 범위(TLB)에 따른 차이 |
| [SGLang PR #51976][pr51976] · [AMD aiter PR #6670][aiter] · [SGLang PR #45196][pr45196] · [vLLM PR #68842][v68842] · [vLLM 블로그][vblog] | QSA 커널 실측 (B200 · MI355X) · 고정 시간 · split-KV · 커널 합치기 |
| [MSA][msa] · [LongCat][longcat] · [DeepSeek-V4.1][v41] · [GLM-5.2 config][glm-cfg] | MSA 1M 속도 · 선택 단계 실측 latency · 층 재사용 |
| [GVR 논문][gvr] · [GVR V2 블로그][b29] · [TensorRT-LLM 블로그][b15] · [vLLM top-k 코드][vl-topk] | top-k 동작 · B200 실측 시간 · HBM 약 8% · 쿼리 수와 시간 |

[fm-sparse]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md
[fm-dense]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250422-new-kernel-deep-dive.md
[walker]: https://arxiv.org/abs/2405.11425
[flashinfer]: https://arxiv.org/abs/2501.01005
[pr51976]: https://github.com/sgl-project/sglang/pull/51976
[aiter]: https://github.com/ROCm/aiter/pull/6670
[pr45196]: https://github.com/sgl-project/sglang/pull/45196
[v68842]: https://github.com/vllm-project/vllm/pull/68842
[vblog]: https://github.com/vllm-project/vllm-project.github.io/blob/main/_posts/2026-05-11-vllm-tops-artificial-analysis.md
[msa]: https://arxiv.org/abs/2606.13392
[longcat]: https://arxiv.org/abs/2608.01662
[v41]: https://arxiv.org/abs/2609.19969
[gvr]: https://arxiv.org/abs/2604.22312
[b29]: https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog29_GVR_V2_Self_Sampling_Exact_TopK_for_Sparse_Attention.html
[b15]: https://nvidia.github.io/TensorRT-LLM/blogs/tech_blog/blog15_Optimizing_DeepSeek_V32_on_NVIDIA_Blackwell_GPUs.html
[vl-topk]: https://github.com/vllm-project/vllm/blob/df833f56604230b808bd8059426af1d1c206e9d6/csrc/attention/dsa/topk/top_k_per_row.cu#L16-L33
[glm-cfg]: https://huggingface.co/zai-org/GLM-5.2/blob/main/config.json
