# Roofline 수식으로 보는 sparse · linear attention

시뮬레이터에 sparse · linear attention을 넣을 때 **더 자세히 모델링할 곳**과, 그것을 roofline 식 어디에 넣을지 큰 틀만 정리함

**한눈에**

- **Sparse:** 읽기량과 저장량을 따로 셈 · 흩어진 KV 읽기는 낮은 대역폭으로 · 토큰/블록 단위는 파라미터 b · top-k는 측정값
- **Linear:** 'state 읽기 + 쓰기' op 하나 · 저장은 요청당 고정 · prefill은 op 3개
- **새로 필요한 HW 값:** 최소 읽기 단위 g · 초당 처리 덩어리 수 R · 쓰기 대역폭 · 일반 연산기 피크 · 칩 안 메모리 크기

**기준:** decode 1스텝 · 층 1개 · 요청 1개 · GPU 1장 · H200 · 문맥 128K · DeepSeek MLA 차원(KV 1줄 656 B, FP8) · roofline 예측값. 가중치는 지금 시뮬레이터도 그대로 세므로 뺌

**이 문서에서 쓰는 말**

| 말 | 뜻 |
|---|---|
| decode / prefill | 토큰을 하나씩 만드는 단계 / 입력 전체를 한 번에 처리하는 단계 |
| HBM / SM | GPU 메모리 / GPU 안의 연산 묶음 (H200은 132개) |
| tensor core / 일반 연산기 | 행렬 곱 전용 연산기 / 원소마다 계산하는 연산기 (피크가 약 15분의 1) |
| KV cache · page | 지난 토큰의 key · value (토큰마다 1줄) · KV를 저장하는 묶음 (MLA 64토큰 ≈ 42 KB) |
| op · top-k | GPU에서 한 번에 실행되는 계산 단위 · 점수 중 큰 k개를 고르는 연산 |

| 이름 | 모델 | 구조 |
|---|---|---|
| **Full MLA** (기준) | DeepSeek-V3.1 | KV를 매 스텝 전부 읽음 |
| **DSA** | DeepSeek-V3.2 | 색인 키로 KV 2,048줄을 토큰 단위로 골라 읽음 |
| **QSA** | Qwen3.8-Flash-Next | 4토큰 블록 단위로 골라 읽음 |
| **CSA · HCA** | DeepSeek-V4-Flash | KV를 압축해 저장하고 골라 읽음 |
| **GDN · KDA** | Qwen3.6 · Qwen3.8 / Kimi K3.1 Pro | linear attention (요청마다 고정 크기 state) |

**기호**

| 기호 | 뜻 | 기호 | 뜻 |
|---|---|---|---|
| T | 문맥 길이 (토큰) | BW | HBM 대역폭 (4.8 TB/s) |
| r | KV 1줄 바이트 (656 B) | BW_흩어짐 | 흩어 읽을 때 실제로 나오는 대역폭 |
| r_I | 색인 키 1개 바이트 (132 B) | P | tensor core BF16 피크 (989 TFLOPS) |
| k | 고르는 토큰 수 (2,048) | P_FP8 · P_일반 | FP8 피크 1,979 · 일반 연산기 피크 67 TFLOPS |
| b | 고르는 단위의 토큰 수 (토큰 단위 = 1) | g | 최소 읽기 단위 (GPU 32 B) |
| c | 한 번에 이어 읽는 덩어리 크기 | R | 메모리가 초당 처리하는 덩어리 수 |
| B · F · M | 옮기는 바이트 · 계산량 · 저장량 | S · C | linear state 바이트 · prefill chunk 크기 |

---

## 1. Roofline — 기준 식

- **메모리 시간** = 옮기는 바이트(B) ÷ 메모리 대역폭(BW)
- **계산 시간** = 계산량(F) ÷ 연산기 피크(P)
- **op 시간** = 둘 중 긴 쪽 + 커널마다 붙는 고정 시간(t_고정)
- 아래 절은 모두 **B · BW · F · P 중 무엇이 바뀌는지**만 봄

---

## 2. Full attention — 기준

![Full](figures/s0-full.png)

- 그림: 위 = HBM에 저장된 데이터 · 아래 = SM의 계산 · 화살표 = 이번 스텝에 읽는 양
- 매 스텝 KV를 전부 읽음 → **읽기량 = 저장량 = T·r** (128K → 86 MB)
- 숫자 하나(T·r)로 시간(B)과 배치(메모리에 들어가는 요청 수)를 같이 셈 — 지금 시뮬레이터 방식

---

## 3. Sparse attention — 같은 틀에서 하나씩 얹기

### 3.1 저장량 ≠ 읽기량

![저장량 vs 읽기량](figures/s1-store.png)

- KV는 전부 저장하지만, 읽는 건 색인 키 + 고른 k줄뿐
- 그래서 둘을 따로 둠: **읽기량** `T·r_I + k·r` (Full의 23%) → roofline의 B · **저장량** `T·(r + r_I)` (Full의 120%) → 배치
- 계산량 F도 고른 k줄 기준으로 셈

### 3.2 연속 vs 흩어진 읽기

![연속 vs 흩어짐](figures/s2-scatter.png)

**어떤 연산인가** — 골라 읽기 커널 안의 gather

```text
고른 위치 k개 ─▶ 주소 계산 ─▶ 그 줄 656 B만 HBM → SM ─▶ 계산
```

- 색인 키는 이어서 읽고(연속), KV는 고른 줄만 656 B씩 따로 읽음(흩어짐)
- Full도 연속으로 봐도 됨: KV를 page(64토큰 ≈ 42 KB) 단위로 두어 page 안은 이어서 읽음

**왜 손해인가** — 덩어리마다 붙는 비용

![덩어리마다 붙는 비용](figures/s2b-chunk.png)

- 메모리는 이어진 덩어리마다 고정 비용이 붙음 (DRAM 행 열기 · 요청 처리, SSD는 IO 한 번)
- 덩어리가 작을수록 같은 데이터에 비용이 여러 번 붙음 → **가장 큰 손해**
- 최소 읽기 단위 g만큼 끝자락을 더 읽는 손해도 있지만, 덩어리가 g보다 훨씬 크면 작음

**어떻게 모델링하나** — 바이트를 둘로 나눠 흩어진 쪽만 낮은 대역폭으로

```text
메모리 시간 = 연속 바이트 ÷ BW  +  흩어진 바이트 ÷ BW_흩어짐
BW_흩어짐  = min( BW × c ÷ (c + g) ,  R × c )
```

| 값 | 뜻 | 어디서 |
|---|---|---|
| c | 덩어리 크기 (고르는 단위 토큰 수 × KV 1줄) | 모델 config |
| g | 최소 읽기 단위 | **HW 스펙** — GPU 32 B · CXL 64 B · SSD 4 KB |
| R | 초당 처리 덩어리 수 | **HW 스펙** — SSD는 IOPS, HBM · CXL은 마이크로벤치 한 번 |

- 앞 항 = 끝자락 손해, 뒤 항 = 덩어리마다 붙는 비용 (덩어리가 작으면 뒤 항이 정함)
- GPU · 656 B는 둘 다 작은 편 (끝자락 5%) → R만 마이크로벤치로 확인
- CXL · SSD처럼 덩어리 비용이 큰 메모리에서 차이가 커짐

### 3.3 토큰 단위 vs 블록 단위

![토큰 vs 블록](figures/s3b-block.png)

- **차이:** KV를 1줄씩 고르는지(DSA), b줄 묶음으로 고르는지(QSA, b = 4)
- **① 색인 키 수 T → T/b:** 색인 읽기 · top-k 후보가 b분의 1
- **② KV를 가져오는 모양:** 656 B씩 k번 → b·656 B씩 k/b번. 읽는 바이트는 같고 덩어리만 b배로 커짐
- **모델링:** 파라미터 b 하나 — 색인 바이트 `(T/b)·r_I`, 3.2의 덩어리 크기 `c = b·r`
- GPU에서는 ①의 이득이 크고, 덩어리 비용이 큰 CXL · SSD에서는 ②가 큼

### 3.4 top-k

![top-k](figures/s4b-topk.png)

- **어떤 연산:** 요청마다 점수 T개 중 큰 k개의 위치를 고름 (비교 · 선택). 색인 점수 → top-k → 골라 읽기가 차례로 돌아 시간을 더함
- **왜 roofline으로 안 되나:** 계산 · 바이트가 작아 식은 0.1 µs인데 실측 약 15 µs. 요청 하나(행 하나)는 SM 몇 개로만 처리돼서 요청이 적으면 지연이 시간을 정함
- **모델링:** 측정한 두 값으로

```text
t_top-k = max( 행 하나 지연 ,  행 수 × 후보 수 ÷ 처리량 )        행 수 = 요청 수
```

### 3.5 그 밖의 변형 (참고)

| 변형 | 식에서 바뀌는 곳 | 종류 |
|---|---|---|
| prefill · 추측 디코딩 | 같은 op를 새 토큰 수만큼 (prefill 색인 점수는 T²/2) | 파라미터 (새 토큰 수) |
| 고정 창으로 고름 | 색인 · top-k 항이 0 | 항의 유무 |
| 저장도 압축 (CSA 4→1 · HCA 128→1) | M = (T/m)·r_c, 색인 T → T/m | 파라미터 |
| 고르는 수 k (고정 · 문맥 비례) | 골라 읽기 항이 상수 또는 T에 비례 | 파라미터 |
| 여러 head · 층이 선택을 같이 씀 | 색인 · top-k op 수 ÷ 공유 수 | 파라미터 |
| head를 GPU 여러 장에 나눔 (TP) | GPU당 F ÷ TP, MLA KV는 GPU마다 그대로 | 파라미터 |
| KV를 host 메모리 · CXL에 둠 | 그쪽 바이트 ÷ 링크 대역폭 (흩어지면 3.2의 BW_흩어짐) | 새 항 |

---

## 4. Linear attention — 같은 틀에서 하나씩 바꾸기

- **출발점:** linear 층을 흔히 '짧은 창 attention'으로 대신 셈 → 이동량은 실제의 약 88분의 1, 저장량은 0으로 틀림 (KDA 층 기준)

### 4.1 state를 읽고 같은 크기로 다시 씀

![state 읽기 · 쓰기](figures/l1-state.png)

- KV cache 대신 요청마다 고정 크기 state 하나 (KDA 층 6.3 MB · GDN 층 3.1 MB, FP32)
- 스텝마다 state를 전부 읽고 전부 다시 씀 → 쓰기가 읽기만큼 큼

![Full KV vs linear state](figures/l1b-state.png)

**어떻게 모델링하나** — 새 op 'state 읽기 + 쓰기'

```text
t = max( S ÷ BW_읽기 + S ÷ BW_쓰기 ,  F ÷ P_일반 )        저장량 M = S (요청당 고정)
```

| 값 | 어디서 |
|---|---|
| S = H × d_k × d_v × 바이트 | 모델 config |
| BW_읽기 · BW_쓰기 | **HW 스펙** |

### 4.2 연산기 · 읽는 모양

![연산기 · 읽는 모양](figures/l2-shape.png)

- **연산기:** 원소마다 곱 · 더하기이고 토큰이 1개라 tensor core를 못 씀 → 일반 연산기
- **읽는 모양:** head마다 64 KB를 이어 읽음 → 흩어진 읽기 손해 없음 (BW 그대로)
- **그래도 메모리가 시간을 정함:** 1바이트당 계산 0.9회 < 일반 연산기 경계 14회

![원소별 계산 · 큰 덩어리](figures/l2b-shape.png)

**어떻게 모델링하나** — op의 연산기를 '일반'으로 지정만 (P → P_일반, **HW 스펙**)

### 4.3 prefill — chunk 방식, op 3개

![prefill](figures/l5-prefill.png)

- chunk(C토큰)씩 행렬 곱으로 계산. op 3개(준비 · 경계 state · 출력)가 차례로 돌고, op 사이 결과는 HBM을 거침
- chunk 경계마다 state를 HBM에 썼다 다시 읽음

![op마다 시간](figures/l5b-prefill.png)

**어떻게 모델링하나** — op마다 roofline을 더함

```text
t = Σ max( B_op ÷ BW ,  F_op ÷ P )        B_op = 활성값 + 중간값 + 경계 state
```

| 값 | 어디서 |
|---|---|
| P | **HW 스펙** — tensor core 피크 |
| C = chunk 크기 | 칩 안 메모리가 상한 (보통 64) |

- 8K · KDA: 메모리 671 µs > 계산 145 µs → 메모리가 정함. 바이트 대부분은 op 사이 중간값
- C를 키우면 경계 state 왕복은 줄고 계산은 늘어남

### 4.4 그 밖의 변형 (참고)

| 변형 | 식에서 바뀌는 곳 | 종류 |
|---|---|---|
| 모델별 차이 (Mamba2 · GLA · GDN · KDA 등) | S 크기 · 원소당 계산만 다름 | 파라미터 |
| state 정밀도 (FP32 · BF16) | BF16이면 이동 · 저장 절반 | 파라미터 |
| head를 GPU 여러 장에 나눔 (TP) | GPU당 S ÷ TP | 파라미터 |
| 짧은 합성곱 | conv state 작은 읽기 · 쓰기 | 바이트 추가 |
| prefix cache · 추측 디코딩 | 저장 += S × 저장 위치 수 · 쓰기 × (draft + 1) | 바이트 추가 |
| state를 칩 안에 둠 | 다 들어가면 HBM 대신 칩 안 대역폭으로 | HW 조건 |
| hybrid 모델 | linear 층 수 × t_linear + attention 층 수 × t_attention | 층별 합 |

---

## 정리 — roofline 식에 어떻게 들어가나

| 모델링할 곳 | 식에서 | 종류 | 값 |
|---|---|---|---|
| 저장량 ≠ 읽기량 | 읽기량은 B(roofline), 저장량은 M(배치) | 숫자 두 개 | config |
| 흩어진 읽기 | 연속 바이트 ÷ BW + 흩어진 바이트 ÷ BW_흩어짐 | 대역폭 둘 | HW (g · R) |
| 토큰 vs 블록 | b가 색인 키 수(T/b)와 덩어리 크기(b·r)를 바꿈 | 파라미터 | config |
| top-k | max(행 하나 지연, 처리량 항) | 새 항 | 측정 |
| sparse op 나누기 | 색인 점수 + top-k + 골라 읽기 (op마다 + t_고정) | op 구조 | config · 측정 |
| linear state | 읽기 S + 쓰기 S, M = S | 새 op | HW (읽기 · 쓰기 대역폭) |
| linear 연산기 | 일반 연산기 피크 | 연산기 지정 | HW (일반 연산기 피크) |
| linear prefill | op 3개 roofline의 합 | 별도 op | HW (tensor core 피크 · C) |

- **측정으로 채울 값 (순서):** top-k 두 값 → 흩어진 읽기 R → t_고정. 그 전에는 R 없이 앞 항(끝자락)만 씀

---

## 부록. 검토 — 이 표현이 맞나 (1차)

| 표현 | 맞다고 보는 이유 | 주의할 점 |
|---|---|---|
| 저장량 · 읽기량 분리 | 무엇을 저장하고 읽는지가 모델 구조로 정해짐 | M은 배치 크기를 바꿔 처리량에 간접 영향 · P/D 전송량에도 씀 |
| 계산량도 k줄로 | 골라 읽기는 고른 줄로만 계산 | 색인 점수는 T개 그대로 (FP8 피크) · MLA는 계산이 시간을 정해서 이걸 빼면 sparse 효과가 안 보임 |
| Full = 연속 읽기 | page(64토큰 ≈ 42 KB) 안은 이어져 있어 덩어리 비용이 거의 안 붙음 | page 크기가 작은 엔진이면 Full도 흩어진 쪽으로 일부 셈 |
| 흩어진 읽기 BW_흩어짐 | 덩어리마다 붙는 비용 · 끝자락을 HW 스펙 두 개로 나눔 | 골라 읽기는 계산이 읽기의 2배라 GPU에서는 대역폭이 절반 아래로 떨어져야 시간이 늘어남 |
| op를 나눠 더함 | 앞 op 결과를 기다려야 다음 op 시작 | 엔진이 op를 합치면 max 하나로 묶고 중간값 바이트를 뺌 |
| t_고정 | 요청이 적으면 op마다 수 µs가 roofline보다 큼 | 측정 · DSA는 층당 op 3개라 영향이 큼 |
| top-k 측정 식 | 비교 · 선택은 FLOP · 바이트로 시간이 안 나옴 | 15 µs는 후보 T/4 조건 → DSA(후보 T) · prefill은 다시 측정 |
| 계산 효율 | 실제 커널은 피크를 다 못 냄 | MLA는 계산이 시간을 정해서 흩어진 읽기보다 중요 → 골라 읽기 커널을 재서 비율 하나로 |
| linear 읽기 S + 쓰기 S | decode 커널이 state를 읽고 제자리에 다시 씀 | 엔진의 state 정밀도(FP32 · BF16) 확인 |
| linear prefill op 3개 | 공개 구현(fla)은 커널 여러 개가 HBM을 거쳐 이어짐 | chunk 안 작은 행렬 · gate 바이트는 뺌 · 커널 합침 여부 확인 |
| GPU 1장 기준 | head를 한 GPU가 전부 맡는 경우 | TP면 1바이트당 계산 ÷ TP, MLA KV는 GPU마다 그대로 |

<sub>그림 코드: [tools/make_roofline_figs.py](tools/make_roofline_figs.py) · [make_sparse_frames.py](tools/make_sparse_frames.py) · [make_linear_frames.py](tools/make_linear_frames.py)</sub>
