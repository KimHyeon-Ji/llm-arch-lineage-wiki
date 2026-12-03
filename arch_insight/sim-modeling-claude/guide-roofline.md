# Roofline 수식으로 보는 sparse · linear attention

시뮬레이터에 sparse · linear attention을 넣을 때 roofline 식에서 **바뀌는 곳만** 정리함

**한눈에**

- **Sparse:** 읽기량과 저장량을 따로 셈 · op 3개로 나눠 시간을 더함 · top-k만 측정으로 정하는 새 항
- **Linear:** 'state 읽기 + 쓰기' op 하나 · 저장은 요청당 고정 칸 · prefill은 op 3개
- **새로 필요한 HW 값:** 최소 읽기 단위 g · 쓰기 대역폭 · 일반 연산기 피크 · 칩 안 메모리 크기

**기준:** decode 1스텝 · 층 1개 · 요청 1개 · GPU 1장 · H200 · 문맥 128K · DeepSeek MLA 차원(KV 1줄 656 B, FP8) · roofline 예측값. 가중치는 지금 시뮬레이터도 그대로 세므로 뺌

**이 문서에서 쓰는 말**

| 말 | 뜻 |
|---|---|
| decode / prefill | 토큰을 하나씩 만드는 단계 / 입력 전체를 한 번에 처리하는 단계 |
| HBM / SM | GPU 메모리 / GPU 안의 연산 묶음 (H200은 132개) |
| tensor core / 일반 연산기 | 행렬 곱 전용 연산기 / 원소마다 계산하는 연산기 (피크가 약 15분의 1) |
| KV cache | 지난 토큰의 key · value를 저장해 둔 것 (토큰마다 1줄) |
| op · top-k | GPU에서 한 번에 실행되는 계산 단위 · 점수 중 큰 k개를 고르는 연산 |
| page · 선점 · P/D 전송 | KV 저장 묶음 (MLA 64토큰 ≈ 42 KB) · 메모리가 모자라 요청을 잠시 빼는 것 · prefill GPU → decode GPU로 KV를 넘기는 것 |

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
| N | 요청 수 | P | tensor core BF16 피크 (989 TFLOPS) |
| r | KV 1줄 바이트 (656 B) | P_FP8 · P_일반 | FP8 피크 1,979 · 일반 연산기 피크 67 TFLOPS |
| r_I | 색인 키 1개 바이트 (132 B) | g | 최소 읽기 단위 (GPU 32 B) |
| k | 고르는 토큰 수 (2,048) | B · F · M | 옮기는 바이트 · 계산량 · 저장량 |
| b | 고르는 단위의 토큰 수 (토큰 단위 = 1) | η · ε | 실제 대역폭 비율 · 실제 계산 비율 |
| H · H_I | head 수 (MLA 128 · 색인 64) | c | 한 번에 이어 읽는 덩어리 크기 |
| d_qk · d_v · d_I | 벡터 차원 (576 · 512 · 128) | S · C | linear state 바이트 · prefill chunk 크기 |

---

## 1. Roofline 수식

```text
t = max( B ÷ BW ,  F ÷ P ) + t_고정
```

![roofline](figures/r1-roofline.png)

- 메모리 시간과 계산 시간 중 **긴 쪽**이 op 시간
- 어느 쪽이 긴지는 1바이트당 계산 횟수가 경계(206회)보다 큰지로 정해짐
- **op가 작을 때:** 커널마다 붙는 고정 시간(t_고정)과, SM이 다 안 찰 때의 최소 지연(t_최소)이 더 커짐 → op 수만큼 t_고정을 더하고, 요청이 적은 op는 t_최소로 셈 (top-k, 3.4)

```text
t_op = max( B ÷ BW ,  F ÷ P ,  t_최소 ) + t_고정
```

---

## 2. Full attention — 기준 틀

![Full](figures/s0-full.png)

- **그림 읽는 법:** 위 = HBM에 저장된 데이터, 아래 = SM에서 하는 계산, 화살표 = 이번 스텝에 읽는 양
- **읽기 = 저장 = T·r:** 매 스텝 KV를 전부 읽음 (128K → 86 MB)
- **계산이 시간을 정함:** MLA는 head 128개가 KV를 같이 써서 계산 37 µs > 메모리 18 µs (GQA는 반대). head를 GPU 여러 장에 나누면(TP 8) 메모리 쪽이 정함
- **핵심:** 읽기량 = 저장량이라 숫자 하나(T·r)로 시간과 배치를 같이 셈 — 지금 시뮬레이터 방식
- 아래 그림은 모두 이 틀을 쓰고, 바뀐 곳만 노란색으로 칠함

---

## 3. Sparse attention — 같은 틀에서 하나씩 얹기

### 3.1 저장량 ≠ 읽기량

![저장량 vs 읽기량](figures/s1-store.png)

- **Full:** 읽기량 = 저장량이라 숫자 하나로 roofline과 배치 계산을 같이 함
- **Sparse:** KV는 전부 저장하지만, 읽는 건 고른 2,048줄 + 색인 키뿐 → 둘이 달라짐
- **그래서 둘을 따로 둠:** roofline에는 읽기량 `B = T·r_I + k·r` (Full의 23%), 배치 · 선점에는 저장량 `M = T·(r + r_I)` (Full의 120%)
- **계산량도 고른 줄만큼:** F도 k줄로 셈 — Full MLA는 계산이 시간을 정해서, 이걸 빼면 sparse 효과가 안 보임

### 3.2 연속 vs 흩어진 읽기

![연속 vs 흩어짐](figures/s2-scatter.png)

- **차이:** 색인 키는 이어서 읽고, KV는 고른 줄만 656 B씩 흩어서 읽음
- **결론:** GPU에서는 거의 영향 없음 (η 0.95). CXL · SSD처럼 최소 읽기 단위가 큰 메모리에서 중요해짐

**어떤 연산인가 — attention 커널 안의 gather**

```text
고른 위치 2,048개 ─▶ 주소 계산 ─▶ 그 줄 656 B만 HBM → SM ─▶ tensor core 계산
```

**왜 손해인가:** 메모리는 최소 단위 g로만 읽어 와서, 덩어리마다 끝자락을 같이 가져와 버림 (그 밖의 원인은 부록 A)

**어떻게 모델링하나 — 흩어진 분만 BW·η로**

![흩어진 읽기의 손해와 반영](figures/s2b-eta.png)

```text
η = c ÷ (c + g)        고른 KV 읽기 시간 = k·r ÷ (BW·η)
```

| 값 | 어디서 |
|---|---|
| c = 덩어리 크기 | 모델 config (고르는 단위 토큰 수 × KV 1줄 바이트) |
| g = 최소 읽기 단위 | **HW 값** — GPU 32 B · CXL 메모리 64 B · SSD 4 KB |

- 처음엔 숫자 하나(η)로 두고, 기기를 비교할 때 g로 계산 (656 B: GPU 0.95 · SSD 0.14)
- **결론:** 새 항이 아니라 계수 하나

### 3.3 블록 vs 토큰

![블록 vs 토큰](figures/s3-block.png)

- **차이:** 토큰 단위는 1줄씩, 블록 단위는 b토큰 묶음으로 고름 (QSA는 b = 4)

**어떤 연산인가**

```text
블록 대표 키 T/b개 ─▶ 블록 점수 ─▶ top-(k/b) 블록 ─▶ 블록마다 b줄을 이어 읽기
```

**무엇이 바뀌나 — b 하나가 세 곳을 같이 바꿈**

| 무엇 | 토큰 단위 | 블록 단위 |
|---|---|---|
| 색인 키 · top-k 후보 | T개 | T/b개 |
| 덩어리 크기 | r | b·r (η 좋아짐) |
| KV 읽기 바이트 | k·r | k·r (그대로) |

**어떻게 모델링하나 — 파라미터 b 하나**

![b가 바꾸는 곳](figures/s3b-block.png)

```text
t ≈ max( (T÷b)·r_I ÷ BW  +  k·r ÷ (BW·η(b·r)) ,  F ÷ P )
```

- b만 바꿔 돌리면 블록 크기별 HW 이득을 바로 비교할 수 있음
- GPU에서는 이득 대부분이 색인 쪽 (b = 4: 색인 읽기 4분의 1, η는 0.95 → 0.99)
- **결론:** 새 항 없음 — 파라미터 b

### 3.4 top-k

![top-k](figures/s4-topk.png)

- **op로 나눔:** 색인 점수 → top-k → 골라 읽기. 앞 결과를 기다려야 다음을 시작하므로 시간은 **더함**

**어떤 연산인가**

```text
요청마다 점수 T개 (= 행 1개) ─▶ 여러 번 훑으며 경계값을 좁힘 ─▶ 큰 값 k개의 위치
```

**왜 roofline으로 안 되나:** 비교 · 선택이라 FLOP ≈ 0, 바이트도 작음 → 식은 0.1 µs인데 실측 약 15 µs. 한 행은 SM 몇 개로만 처리돼서, 요청이 적으면 '행 하나 처리 지연'이 시간을 정함

**어떻게 모델링하나 — 측정한 두 값으로**

![top-k 시간을 정하는 것](figures/s4b-topk.png)

```text
t_top-k = max( 행 하나 지연 ,  행 수 × 후보 수 ÷ 처리량 )        행 수 = 새 토큰 수 × 요청 수
```

- 두 값은 top-k 커널을 행 수 · 후보 수를 바꿔 재서 얻음
- **결론:** max 밖에 더하는 새 항 (측정 식)

### 3.5 prefill — 새 토큰이 T개

![prefill](figures/s5-prefill.png)

- **차이:** 같은 op 3개를 새 토큰 T개에 대해 돌림 → 색인 점수가 T²로 커짐

| | decode | prefill |
|---|---|---|
| 색인 점수 | T개 | T × T/2개 |
| top-k 행 수 | 요청 수 | T × 요청 수 |
| 시간을 정하는 것 | 색인 읽기 · top-k 지연 | 계산 (색인 · 골라 읽기) |

**어떻게 모델링하나 — 파라미터 '새 토큰 수' 하나**

![새 토큰 수가 바꾸는 곳](figures/s5b-prefill.png)

```text
F_색인     = 2·H_I·d_I × 새 토큰 수 × 평균 앞 토큰 수
F_골라읽기 = 2·H·(d_qk + d_v) × 새 토큰 수 × k
```

- 새 토큰 수: decode 1 · prefill T · 추측 디코딩 draft + 1
- 128K: 색인 71 ms + 골라 읽기 75 ms = Full prefill의 21%. 문맥이 길수록 색인 비중이 커짐
- **결론:** 새 항 없음 — 같은 식에서 '새 토큰 수'만 바꿈

### 3.6 그 밖의 변형 (참고)

| 변형 | 식에서 바뀌는 곳 | 종류 |
|---|---|---|
| 고정 창으로 고름 | 색인 · top-k 항이 0 | 항의 유무 |
| 저장도 압축 (CSA 4→1 · HCA 128→1) | M = (T/m)·r_c, 색인 T → T/m | 파라미터 |
| 고르는 수 k (고정 · 문맥 비례) | 골라 읽기 항이 상수 또는 T에 비례 | 파라미터 |
| 여러 head · 층이 선택을 같이 씀 | 색인 · top-k op 수 ÷ 공유 수 | 파라미터 |
| head를 GPU 여러 장에 나눔 (TP) | GPU당 F ÷ TP, MLA KV는 GPU마다 그대로 | 파라미터 |
| KV를 host 메모리에 둠 | + B_miss ÷ BW_링크 (미리 가져오면 max 안으로) | 새 항 |

---

## 4. Linear attention — 같은 틀에서 하나씩 바꾸기

- **출발점:** linear 층을 흔히 '짧은 창 attention'으로 대신 셈 → 이동량은 실제의 약 88분의 1, 저장량은 0으로 틀림 (KDA 층 기준)

### 4.1 state를 읽고 같은 크기로 다시 씀

![state 읽기 · 쓰기](figures/l1-state.png)

- **차이:** KV cache 대신 요청마다 고정 크기 state 하나 (KDA 층 6.3 MB · GDN 층 3.1 MB, FP32)

**어떤 연산인가**

```text
state S 읽기 ─▶ 감쇠 곱 + 새 토큰의 key ⊗ value 더하기 ─▶ S 다시 쓰기
```

| | Full | Sparse (DSA) | Linear |
|---|---|---|---|
| 읽기 | T·r | T·r_I + k·r | S |
| 쓰기 | 새 1줄 | 새 1줄 + 색인 키 1개 | S 전부 |
| 저장 | T·r | T·(r + r_I) | S (요청당 고정) |

**어떻게 모델링하나 — 읽기 · 쓰기 대역폭**

![읽기 S + 쓰기 S](figures/l1b-state.png)

```text
t = max( S ÷ BW_읽기 + S ÷ BW_쓰기 ,  F ÷ P_일반 )
```

| 값 | 어디서 |
|---|---|
| S = H × d_k × d_v × 바이트 | 모델 config |
| BW_읽기 · BW_쓰기 | **HW 값** |

- 쓰기가 읽기만큼 커서 쓰기 대역폭이 바로 시간에 들어감
- **결론:** 새 op — 짧은 창 attention 대신 'state 읽기 + 쓰기', 저장은 요청당 고정 칸

### 4.2 연산기 · 읽는 모양

![연산기 · 읽는 모양](figures/l2-shape.png)

- **연산기:** 원소마다 곱 · 더하기(5 ~ 7회)이고 토큰이 1개라 tensor core를 못 씀 → 일반 연산기
- **그래도 메모리가 시간을 정함:** 1바이트당 계산 0.9회 < 일반 연산기 경계 14회
- **읽는 모양:** head마다 64 KB를 이어서 읽음 → η ≈ 1

**어떻게 모델링하나 — 연산기 지정만**

![원소별 계산 · 큰 덩어리](figures/l2b-shape.png)

```text
t = max( 2S ÷ (BW·η) ,  F ÷ P_일반 )        η ≈ 1
```

| 값 | 어디서 |
|---|---|
| P_일반 | **HW 값** — 일반 연산기 피크 |
| F ≈ 7·H·d_k·d_v | 모델 config |

- **결론:** 새 항 없음 — 연산기를 '일반'으로, η = 1

### 4.3 prefill — chunk 방식, op 3개

![prefill](figures/l5-prefill.png)

- **차이:** chunk(C토큰)씩 행렬 곱으로 계산. op 3개(준비 · 경계 state · 출력)가 차례로 돌고, op 사이 결과는 HBM을 거침

```text
① 준비 (w · u) ─▶ ② 경계 state 갱신 · 쓰기 (T÷C개) ─▶ ③ 경계 state 읽어 출력
```

**어떻게 모델링하나 — op마다 roofline을 더함**

![op마다 시간](figures/l5b-prefill.png)

```text
t = Σ max( B_op ÷ BW ,  F_op ÷ P_tensor )        B_op = 활성값 + 중간값 + 경계 state
```

| 값 | 어디서 |
|---|---|
| P_tensor | **HW 값** — tensor core 피크 |
| C = chunk 크기 | 칩 안 메모리가 상한 (보통 64) |

- 8K · KDA: 메모리 671 µs > 계산 145 µs → 메모리가 정함. 바이트 대부분은 op 사이 중간값
- C를 키우면 경계 state 왕복은 줄고 계산은 늘어남
- **결론:** decode와 다른 op 3개 — op 사이 중간값까지 바이트로 셈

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

| 항목 | 식에서 | 종류 | 값 |
|---|---|---|---|
| 저장량 ≠ 읽기량 | B(roofline)와 M(배치)을 따로 | 숫자 두 개 | config |
| sparse op 나누기 | t = t색인 + t top-k + t골라읽기 | op 구조 | config |
| op가 작을 때 | + t_고정 × op 수 · t_최소 | 항 | 측정 |
| top-k | max(행 하나 지연, 처리량 항) | 새 항 | 측정 |
| 흩어진 읽기 | BW → BW·η, η = c ÷ (c + g) | 계수 | HW (g) |
| 블록 vs 토큰 | b가 색인 · top-k 후보 · 덩어리를 바꿈 | 파라미터 | config |
| sparse prefill | 새 토큰 수 1 → T | 파라미터 | 스케줄러 |
| KV를 host 메모리에 | + B_miss ÷ BW_링크 | 새 항 | 측정 |
| linear state | 읽기 S + 쓰기 S, M = S | 새 op | HW (읽기 · 쓰기 대역폭) |
| linear 연산기 | 일반 연산기 피크 · η ≈ 1 | 연산기 지정 | HW (일반 연산기 피크) |
| linear prefill | op 3개 roofline의 합 | 별도 op | HW (tensor core 피크 · C) |

- **측정으로 채울 값 (순서):** top-k → 골라 읽기 계산 효율 ε → 흩어진 읽기 η → t_고정. 그 전에는 ε = 1, η = 식 값

---

## 부록 A. 흩어진 읽기에서 대역폭이 덜 나오는 이유

| 원인 | 덩어리가 작아지면 |
|---|---|
| 최소 단위 g (GPU 32 B) | 가져와서 버리는 끝자락 비율이 커짐 → 3.2 식에 넣음 |
| DRAM 행 열기 (약 1 KB 행) | 행을 여는 횟수가 늘어남 → η 숫자 하나로 담음 |
| 요청 미리 띄우기 | 동시에 띄워 둘 수 있는 양이 줄어듦 → η 숫자 하나로 담음 |

## 부록 B. 검토 — 이 표현이 맞나 (1차)

| 표현 | 맞다고 보는 이유 | 주의할 점 |
|---|---|---|
| 저장량 · 읽기량 분리 | 무엇을 저장하고 읽는지가 모델 구조로 정해짐 | M은 배치 크기를 바꿔 처리량에 간접 영향 · P/D 전송량에도 씀 |
| 계산량도 k줄로 | 골라 읽기는 고른 줄로만 계산 | 색인 점수는 T개 그대로 (FP8 피크) |
| op를 나눠 더함 | 앞 op 결과를 기다려야 다음 op 시작 | 엔진이 op를 합치면 max 하나로 묶고 중간값 바이트를 뺌 |
| t_고정 · t_최소 | 요청이 적으면 op마다 수 µs가 roofline보다 큼 | 측정 · DSA는 층당 op 3개라 영향이 큼 |
| η | 작은 덩어리의 대역폭 손해를 계수 하나로 | 골라 읽기는 계산이 읽기의 2배라 η < 0.5여야 시간이 늘어남 |
| top-k 측정 식 | 비교 · 선택은 FLOP · 바이트로 시간이 안 나옴 | 15 µs는 후보 T/4 조건 → DSA(후보 T) · prefill은 다시 측정 |
| ε (계산 효율) | 실제 커널은 피크를 다 못 냄 | MLA는 계산이 시간을 정해서 η보다 중요 |
| linear 읽기 S + 쓰기 S | decode 커널이 state를 읽고 제자리에 다시 씀 | 엔진의 state 정밀도(FP32 · BF16) 확인 |
| linear prefill op 3개 | 공개 구현(fla)은 커널 여러 개가 HBM을 거쳐 이어짐 | chunk 안 작은 행렬 · gate 바이트는 뺌 · 커널 합침 여부 확인 |
| GPU 1장 기준 | head를 한 GPU가 전부 맡는 경우 | TP면 1바이트당 계산 ÷ TP, MLA KV는 GPU마다 그대로 |

<sub>그림 코드: [tools/make_roofline_figs.py](tools/make_roofline_figs.py) · [make_sparse_frames.py](tools/make_sparse_frames.py) · [make_linear_frames.py](tools/make_linear_frames.py)</sub>
