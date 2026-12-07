# Roofline으로 보는 sparse · linear attention 모델링

<sub>예제: H200 · decode 1스텝 · 층 1개 · 요청 1개 · 문맥 128K · Full MLA(기준) · DSA(토큰 단위) · QSA(4토큰 블록) · KDA(linear)</sub>

## 0. 기준 식과 가정

### op 시간은 옮기는 시간과 계산 시간 중 긴 쪽 — 아래 절은 이 식의 B · BW · P를 하나씩 고침

```text
t_op = max( B ÷ BW ,  F ÷ P ) + t_고정
```

![Full attention](figures/s0-full.png)

| 항 | 이름 | 뜻 | 대략 값 (H200) |
|---|---|---|---|
| B | 옮기는 바이트 | 이번 스텝에 HBM에서 읽고 쓰는 양 | Full은 KV 전부 |
| BW | 메모리 대역폭 | HBM이 1초에 옮기는 양 | 4.8 TB/s |
| F | 계산량 | 곱 · 덧셈 횟수 | — |
| P | 연산기 피크 | 연산기가 1초에 하는 계산 수 | tensor core(P_tensor) 약 1,000 TFLOPS |
| t_고정 | 시작 비용 | op를 띄울 때마다 붙는 시간 | 수 µs |

- **Full (기준):** 매 스텝 KV를 전부 읽음 → 읽기량과 저장량이 같아 숫자 하나로 시간과 배치(메모리에 들어가는 요청 수)를 같이 셈
- **고치는 곳:** 1 · 3절은 B, 2절은 BW(실효 BW), 4절은 roofline 대신 측정값, 5 · 6절은 B와 P. 절마다 "Full 식 → 바뀐 식"을 먼저 씀
- **예제 모델:** DSA는 색인 키로 KV k줄을 1줄씩, QSA는 4줄 블록으로 골라 읽음 · KDA는 KV 대신 요청마다 고정 크기 state를 씀

## 1. Sparse — 읽기량과 저장량

### B는 읽기량으로, 배치는 저장량으로 — Full의 숫자 하나를 둘로 나눔

```text
Full     B = T·r              M = T·r              F = KV T줄 계산
Sparse   B = T·r_I + k·r      M = T·(r + r_I)      F = 색인 점수 T개 + KV k줄 계산
         └ roofline 시간       └ 배치(요청 수)
```

![읽기량과 저장량](figures/s1-store.png)

| 항 | 이름 | 뜻 | 대략 값 |
|---|---|---|---|
| B | 읽기량 | 이번 스텝에 꺼내 오는 양 → roofline 시간 | sparse는 Full의 4분의 1 아래 |
| M | 저장량 | HBM에 쌓아 두는 양 → 배치 | sparse는 Full보다 조금 큼 |
| T · k | 문맥 길이 · 고르는 줄 수 | | 128K · 2,048 |
| r · r_I | KV 1줄 · 색인 키 1개 바이트 | | 656 B · 132 B |

- **왜 나누나:** 시간은 꺼내 오는 양이, 배치는 쌓아 두는 양이 정함 → sparse는 전부 쌓아 두고 일부만 꺼내 와서 두 값이 달라짐
- **F도 k줄로:** MLA는 계산이 시간을 정해서, F도 고른 줄 기준으로 줄여야 sparse 효과가 보임

## 2. Sparse — 흩어진 KV 읽기

### 흩어진 읽기는 실효 BW로 — 이어진 읽기와 나눠, 흩어진 쪽만 BW를 낮춰 셈

```text
Full     t_메모리 = B ÷ BW
Sparse   t_메모리 = B_이어짐 ÷ BW  +  B_흩어짐 ÷ BW_실효
         BW_실효 = BW × 효율        효율 = min( c ÷ (c + g) ,  R × c ÷ BW ,  1 )
```

![덩어리마다 붙는 비용](figures/s2b-chunk.png)

| 항 | 뜻 | 값은 어디서 |
|---|---|---|
| B_이어짐 | 이어 읽는 바이트 — 색인 키, Full KV(page 단위) | 모델 config |
| B_흩어짐 | 흩어 읽는 바이트 — 고른 KV | 모델 config |
| BW_실효 | 흩어 읽을 때 실제로 나오는 BW | BW × 효율 |
| c | 한 번에 이어 읽는 덩어리 크기 = 고르는 단위 토큰 수 × KV 1줄 | 모델 config |
| g | 최소 읽기 단위 → 덩어리 양 끝의 낭비 | HW 스펙 |
| R | 1초에 처리하는 덩어리 수 → 덩어리마다 붙는 비용 | HW 스펙 · 마이크로벤치 |

- **왜 낮추나:** 덩어리를 하나 읽을 때마다 준비 비용(DRAM 행 열기 · 요청 처리)이 붙고, g 단위로만 읽어 양 끝의 안 쓸 바이트도 가져옴 → 같은 바이트라도 잘게 나눌수록 오래 걸림
- **얼마나 낮추나:** 덩어리 크기 c가 정함. Full은 page(64토큰) 단위라 효율 ≈ 1(이어짐), 토큰 단위 sparse는 KV 1줄씩이라 낮아짐 · GPU HBM은 조금, SSD · CXL은 많이
- **처음엔 단순하게:** BW_이어짐 · BW_흩어짐(KV 1줄 크기로 잰 값) 숫자 두 개로 시작하고, 블록 크기 · 메모리 계층을 비교할 때 위 효율 식으로 바꿈

## 3. Sparse — 토큰 단위와 블록 단위

### 블록 크기 b를 파라미터로 — 색인 · top-k 항은 b분의 1, 2절 덩어리 c는 b배

```text
                     토큰 단위    →   블록 단위 (b토큰)
색인 B · F           T·r_I        →   (T ÷ b)·r_I        F도 ÷ b
top-k 후보 수        T            →   T ÷ b
골라 읽기 덩어리 c   r            →   b·r                2절 효율이 1에 가까워짐
```

![토큰 vs 블록](figures/s3b-block.png)

| 항 | 뜻 | 대략 값 |
|---|---|---|
| b | 고르는 단위 토큰 수 | DSA 1 · QSA 4 |
| c | 골라 읽는 덩어리 크기 = b × KV 1줄 | 656 B · 2.6 KB |
| k | 고르는 KV 줄 수 — b와 관계없이 그대로 | 2,048 |

- **어디서 차이가 큰가:** GPU HBM에서는 색인 · top-k가 줄어드는 쪽이 크고, KV를 HBM 밖(CXL · SSD · host)에 두면 덩어리가 커져 실효 BW가 오르는 쪽이 큼
- **page 단위로 옮기는 계층:** 토큰 단위는 page 하나를 가져와 1줄만 쓰는 셈 → 효율이 page 줄 수분의 1까지 떨어짐

## 4. Sparse — top-k

### top-k는 roofline 대신 측정한 바닥값으로 — 행 하나 지연과 처리량 중 큰 쪽

```text
roofline   t_top-k = max( B ÷ BW ,  F ÷ P )                      ← GPU 전체가 일한다고 봄
바꾼 식    t_top-k = max( t_행 ,  행 수 × 후보 수 ÷ 처리량 )         ← 측정한 두 값
층 전체    t = t_색인 + t_top-k + t_골라 읽기 + 3·t_고정             ← op 3개가 차례로 돎
```

![top-k가 쓰는 SM](figures/s4b-topk.png)

| 항 | 뜻 | 값은 어디서 |
|---|---|---|
| t_행 | 요청이 적을 때 행 하나를 끝내는 시간 | top-k 커널 측정 |
| 처리량 | SM이 다 찼을 때 1초에 처리하는 후보 수 | top-k 커널 측정 |
| 행 수 · 후보 수 | 요청 수 · T (블록이면 T ÷ b) | 배치 · 모델 config |

- **어떤 연산:** 색인 점수 T개 중 큰 k개의 위치를 고름. 곱셈 없이 비교 · 선택만 하고, 점수를 여러 번 훑으며 경계값을 좁혀 감
- **왜 roofline으로 안 되나:** 앞 단계에서 경계를 정해야 다음 단계를 해서 행 하나를 SM 1개 ~ 몇 개가 맡음(그림 칸 하나 = SM 1개) → 요청이 적으면 SM 대부분이 놀아 식으로 낸 값보다 훨씬 오래 걸림

## 5. Linear — decode의 state 읽기 · 쓰기

### B에 state 쓰기를 더하고 P는 일반 연산기 피크로 — 저장은 요청당 고정 S

```text
Full     t = max( T·r ÷ BW ,                   F ÷ P_tensor )      M = T·r
Linear   t = max( S ÷ BW_읽기 + S ÷ BW_쓰기 ,  F ÷ P_일반 )        M = S (요청당 고정)
```

![state 읽기 · 쓰기](figures/l1-state.png)

| 항 | 뜻 | 값은 어디서 |
|---|---|---|
| S | state 크기 = head 수 × d_k × d_v × 바이트 | 모델 config (KDA 층 약 6 MB) |
| BW_읽기 · BW_쓰기 | 읽기 · 쓰기 대역폭 (HBM은 같고, 쓰기가 느린 메모리면 따로) | HW 스펙 |
| P_일반 | 원소마다 계산하는 연산기 피크 (tensor core의 약 15분의 1) | HW 스펙 |

- **쓰기를 더하는 이유:** 매 스텝 state를 전부 읽고 같은 크기로 다시 씀 → Full은 새 1줄만 쓰지만 linear는 쓰기가 읽기만큼 큼
- **P를 낮추는 이유:** 토큰이 1개라 행렬 곱이 아니고 원소마다 곱 · 더하기 → tensor core를 못 씀. 그래도 1바이트당 계산이 적어 시간은 메모리가 정함
- **BW는 안 낮춤 · 배치:** head마다 큰 덩어리로 이어 읽어 실효 BW ≈ BW · state는 문맥 길이와 관계없이 S라 배치에는 요청당 고정 칸

## 6. Linear — prefill의 chunk op 3개

### op 3개를 따로 roofline해서 더함 — B에 op 사이 중간값 · 경계 state 왕복을 넣음

```text
op 1개    t = max( B ÷ BW ,  F ÷ P_tensor )
op 3개    t = Σ max( B_op ÷ BW ,  F_op ÷ P_tensor )        op = 준비 · 경계 state · 출력
          B_op = 활성값 + 중간값 왕복 + 경계 state 왕복
```

![prefill op 3개](figures/l5-prefill.png)

| 항 | 뜻 | 값은 어디서 |
|---|---|---|
| 활성값 | 입력 q · k · v 읽기, 출력 o 쓰기 | 모델 config |
| 중간값 왕복 | 앞 op가 쓴 w · u · 새 v를 다음 op가 다시 읽음 | 모델 config |
| 경계 state 왕복 | chunk 경계마다 state를 쓰고 다시 읽음 (T ÷ C개) | 모델 config · C |
| C | chunk 크기 — 칩 안 메모리가 상한 | HW 스펙 |

- **왜 나눠 더하나:** chunk 안을 행렬 곱(tensor core)으로 돌리려고 op를 3개로 나눔 → 앞 op 결과를 HBM에 썼다가 다음 op가 읽어서, 겹치지 않고 차례로 돎
- **크기:** 바이트의 절반 넘게가 op 사이 왕복이라 시간은 메모리가 정함 · C를 키우면 경계 state 왕복은 줄고 chunk 안 계산은 늘어남

## 부록. 수치

| 절 | 항목 | 값 |
|---|---|---|
| 0 | HBM 대역폭 BW | 4.8 TB/s |
| 0 | 피크: tensor core BF16 · FP8 · 일반 연산기 | 989 · 1,979 · 67 TFLOPS |
| 0 | MLA KV 1줄 r · 색인 키 1개 r_I · 고르는 줄 k | 656 B · 132 B · 2,048 |
| 0 | Full 128K: KV 크기 · 메모리 시간 · 계산 시간 | 86 MB · 17.9 µs · 36.9 µs |
| 1 | DSA 읽기량 · 저장량 (Full 대비) | 23% · 120% |
| 2 | 최소 읽기 단위 g | GPU 32 B · CXL 64 B · SSD 4 KB |
| 2 | 효율 (page 42 KB / 블록 2.6 KB / 토큰 656 B) — GPU HBM, 끝자락 기준 | 1.00 / 0.99 / 0.95 |
| 2 | 효율 (같은 덩어리) — SSD 예시 7 GB/s · IOPS 100만 | 0.91 / 0.38 / 0.09 |
| 3 | 고른 KV 읽기 시간, SSD 예시: 토큰 단위 → 블록 단위 (b = 4) | 2.0 ms → 0.5 ms |
| 4 | top-k 시간: roofline 식 · 실측 (후보 T/4 조건) | 0.1 µs · 약 15 µs |
| 5 | KDA 층 state S (FP32) · head 하나 | 6.3 MB · 64 KB |
| 5 | KDA decode 1바이트당 계산 · 일반 연산기 경계 | 0.85 · 14 |
| 6 | prefill 8K · KDA · C = 64: 메모리 시간 · 계산 시간 | 671 µs · 145 µs |
| 6 | 그중 op 사이 왕복(중간값 + 경계 state) 바이트 비중 | 약 60% |
