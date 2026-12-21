# DSA 흩어진 KV 읽기의 GPU 효율 — 간결판

<sub>기준: FlashMLA FP8 sparse decode 커널 (DeepSeek-V3.2 DSA · H800 · 커밋 [`ba89a34`][fm]) · 비교: Full MLA (DeepSeek-V3.1 · FlashMLA dense decode 커널) · 상세판: [sparse-kv-read-report-claude.md](sparse-kv-read-report-claude.md) · 그림: [make_read_brief_figures.py](figures-claude/make_read_brief_figures.py) · 2026-12-21</sub>

| **요약** |
|---|
| ① **구조:** DSA는 색인 점수로 고른 2,048행만 읽음. 주소가 흩어지는 읽기는 이 KV 읽기 하나임 |
| ② **검증:** 흩어 읽기의 비용으로 예상한 4가지 중 실제 비용은 "스레드가 KV를 직접 옮기는 일" 하나이고, 계산과 겹쳐 숨음. HBM 사용률은 29% 이하로 낮지만, MLA 구조에 FP8 저장이 더해져 계산 시간이 읽기 시간보다 길어서 HBM이 쉬는 것임 |
| ③ **결론:** DSA가 빠른 이유는 행을 적게 읽어서임 (행 1개 비용은 dense의 약 1.5배). 문맥 약 3,000토큰부터 빠르고, 128K에서 커널만 약 44배 · 색인 키 읽기까지 넣으면 약 13배 (추정) |
| ④ **시뮬레이터:** 흩어 읽기 효율보다 계산 쪽 효율(변환 포함)이 커널 시간을 정함. 흩어 읽기 효율은 계수로 두고 max(계산, 읽기)가 숨기게 하면 됨 (5장) |

---

## 1. 비교 대상

| 항목 | Full MLA (dense) | DSA (sparse) |
|---|---|---|
| 읽는 KV | 지난 토큰 전부 (문맥 128K면 131,072행) | 색인 점수로 고른 2,048행 |
| KV 행 1개 | BF16 · 1,152 B | FP8 · 656 B |
| KV를 옮기는 방법 | TMA(복사 장치)가 타일째 복사 | 스레드가 주소를 계산해 읽고 FP8 → BF16 변환 |
| 공개 성능 (H800) | 640 ~ 660 TFLOPS · 읽기 3,000 GB/s | 410 TFLOPS (배치 128 · query 2개) |

- 같은 저장소(FlashMLA)의 두 커널이라 구현 수준의 차이가 섞이지 않음. 범위는 Hopper · decode

---

## 2. 구조 차이 — 흩어지는 읽기는 고른 KV 하나

![행렬로 본 attention 연산 — Full MLA와 DSA](figures-claude/s01-matrix.png)

- **차이:** Full MLA는 KV cache T행 전부를 연속으로 읽음(④). DSA는 색인 키로 점수를 매겨 2,048행을 고르고(② · ③) 그 행만 읽음
- **같은 부분:** attention 계산(⑤)은 같은 식이고, 점수 · 확률의 폭만 T열에서 2,048열로 줄어듦. 색인 키 읽기도 연속 읽기임

![스텝마다 읽는 캐시 양](figures-claude/s02-read-bytes.png)

- **읽는 양:** Full MLA 대비 문맥 4K 40%, 128K 12%. 요청 수가 늘어도 비율은 같음
- **흩어 읽기의 몫:** 문맥이 길수록 줄어듦 (4K 28% → 128K 0.9%). 긴 문맥에서는 읽는 양 대부분이 색인 키의 연속 읽기임

---

## 3. 가설 검증 — 행 1개를 읽는 비용

- **커널 시간 = 읽는 행 수 × 행 1개를 처리하는 비용.** 행 수는 64분의 1로 줄어듦(문맥 128K). 검증 대상은 흩어 읽기가 행 1개 비용을 얼마나 늘리는지임. 색인 키는 연속 읽기라 여기서는 빼고 4장에서 반영함
- **근거:** 기준 커널 코드 · 개발사 문서 · 다른 GPU의 공개 실측

![가설 4가지 — 검증 결과](figures-claude/s03-verdicts.png)

### 3.1 바이트 낭비 — 해당 없음

![흩어진 조각의 크기와 낭비](figures-claude/s04-sector.png)

- **HBM은 32 B 단위로 가져옴:** 필요한 바이트가 섹터(32 B)의 일부뿐이어도 32 B를 통째로 가져옴. 흩어진 조각이 32 B보다 작으면 섹터의 나머지를 버림
- **흩어진 조각 = KV 행 1개 = 656 B:** 토큰 1개의 KV는 메모리에 이어진 656 B 한 덩어리임. 고른 2,048행은 서로 떨어져 있지만, 행 안쪽은 이어져 있어 행을 통째로 읽음
- **그래서 버리는 양이 작음:** 656 B 조각은 섹터 21개(672 B)를 가져오고 마지막 섹터의 16 B만 버림 (2.4%). 가설이 예상한 큰 낭비는 4 B처럼 섹터보다 작은 조각일 때임 (32 B 중 28 B, 87.5%를 버림 — [CUDA 문서][cuda-bp] · [Spatter][spatter] 실측)

| **판정 — 해당 없음.** 낭비는 "흩어졌는가"가 아니라 "흩어진 조각 하나가 섹터(32 B)보다 큰가"로 정해짐. 기준 커널의 조각은 KV 행 1개(656 B)라 버리는 양이 2.4%임 |
|---|

### 3.2 주소 대기 — 구현으로 해소

- **순서:** 읽을 행의 번호(top-k 인덱스)도 HBM에 있음. 인덱스를 읽어야 KV 행 주소를 계산하고, 그다음에 KV 행을 읽을 수 있음. HBM을 두 번 차례로 다녀옴
- **블록 단위 반복:** 2,048행을 한 번에 읽지 않고 64행씩 32번 나눠 "인덱스 읽기 → KV 읽기 → 계산"을 반복함. 블록마다 두 번 기다리면 KV 읽기가 자주 끊길 것으로 예상됨 (같은 구조인 embedding 조회는 HBM 대역폭의 16.5%만 씀 — [Jain 외][jain] 실측)

![top-k 인덱스 대기 — 미리 읽어 겹침](figures-claude/s05-prefetch.png)

- **기준 커널:** 블록 n의 KV를 읽을 때 블록 n+1의 인덱스를 미리 읽어 둠 (코드 [L515–L520][s515]). 주소는 곱셈 · 나눗셈으로 바로 나옴 ([L538–L545][s538]). 버퍼 2개로 다음 블록 읽기와 현재 블록 계산도 겹침

| **판정 — 구현으로 해소.** 기다림이 생길 구조이지만, 인덱스를 한 블록 앞서 읽어 두어 인덱스 대기가 KV 읽기 뒤에 숨음 |
|---|

### 3.3 옮기는 방법 — 비용은 있으나 계산과 겹쳐 숨음

- **dense는 TMA로 읽음:** KV가 이어져 있어 복사 장치(TMA)를 씀. 스레드 1개가 명령 9개만 내면 TMA가 블록을 통째로 옮김 ([코드 L27–L49][dn27])
- **sparse는 TMA를 못 씀:** Hopper의 TMA는 간격이 일정한 사각 타일만 옮김. 흩어진 행은 스레드 128개가 행마다 주소를 계산해 직접 읽고 FP8 → BF16 변환까지 함. 명령이 44번으로 늘어남 ([코드 L576–L623][s576])

![KV를 옮기는 방법 — TMA와 스레드 직접 읽기](figures-claude/s06-copy.png)

- **그런데 속도 영향은 작음:** 읽기만 맡는 스레드가 따로 있어 계산과 겹쳐 돎. 이 커널은 계산 쪽이 시간을 정해서(3.4) 옮기는 일이 늘어도 드러나지 않음. 다른 커널에서도 토큰 단위 흩어 읽기의 decode 속도 차이는 1% 이내로 측정됨 ([FlashInfer][flashinfer])
- **참고:** 이 커널의 실제 병목은 읽기가 아니라 FP8 → BF16 변환이었음. 변환을 CTA 2개가 나눠 맡은 뒤 250 → 410 TFLOPS가 됨 ([설계 문서][fm-sparse-doc])

| **판정 — 비용은 있으나 작음.** 스레드가 직접 옮기는 일이 흩어 읽기의 실제 비용이지만, decode에서는 계산 시간 뒤에 숨음 |
|---|

### 3.4 HBM 대역폭 — 사용률 29% 이하, 계산 시간 뒤에 숨음

- **예상:** 흩어 읽으면 HBM이 최대 속도를 못 내서, 읽기가 느려지고 커널도 느려짐
- **보는 법:** 읽기와 계산은 동시에 진행되어, 행 1개 시간은 둘 중 긴 쪽이 정함. 짧은 쪽은 긴 쪽 뒤에 숨음
- **기준:** 스텝당 query 1개(MTP 없음). query가 많을수록 계산이 늘어 읽기가 더 숨으므로, 읽기에 가장 불리한 조건임

![행 1개를 처리하는 시간 — 계산과 읽기 중 긴 쪽이 속도를 정함](figures-claude/s07-hbm.png)

- **dense — 읽기가 긴 쪽:** 읽기 0.34 ns ≥ 계산 0.32 ns. HBM이 쉬지 않고 최대 속도로 읽어야 함 (실제 약 90%)
- **DSA — 계산이 긴 쪽:** 계산 0.68 ns(공개 성능 410 TFLOPS로 환산)가 읽기 0.20 ns의 3.5배. HBM은 29%만 일하고 나머지는 쉼
- **원인 ① MLA:** head 128개가 KV 행 1개를 같이 써서 행 1개에 계산이 많음. 그래서 dense도 계산 ≈ 읽기에서 출발함
- **원인 ② FP8 저장 · 변환:** 행이 656 B로 작아져 읽기가 짧아지고, FP8 → BF16 변환이 더해져 계산이 길어짐. BF16으로 저장하면 dense와 같아짐 (그림 셋째 줄)
- **2,048행만 고르는 것은 원인 아님:** 읽기와 계산이 같은 비율로 줄어듦. 그래서 계산 vs 읽기의 비율은 문맥 길이 · 배치 크기와 상관없음 (배치가 작아 SM이 덜 찰 때의 효율은 미확인)
- **그래서 흩어 읽기로 HBM이 느려져도 속도는 그대로:** HBM이 최대 속도의 29% 위면 읽기가 계산 뒤에 숨음. 무작위 읽기 실측(A100)은 65 ~ 84%임 ([Walker][walker])
- **공개 측정 조건(query 2개)에서는 더 숨음:** 410 TFLOPS는 query 2개(MTP)에서 잰 값임. 읽은 행 1개를 query 2개가 같이 써서 계산이 2배 → 계산이 읽기의 약 7배 · HBM 약 14%. query 1개의 실측은 없지만, 변환 비용이 0이어도 행렬곱만으로 계산이 읽기의 1.6배임

| **판정 — 병목 아님 (H800 직접 실측은 없음).** MLA에 FP8 저장이 더해져 계산 시간이 읽기 시간의 약 3.5배(query 1개) ~ 7배(query 2개)라, 흩어 읽기로 HBM이 느려져도 계산 시간 뒤에 숨음 |
|---|

| 결론이 바뀌는 조건 | 결과 |
|---|---|
| 행을 같이 쓰는 head가 적음 (tensor parallel로 78개 미만 · GQA · MHA 모델) | 읽기가 계산보다 길어짐 → 흩어 읽기 효율이 곧 속도 |
| 행렬곱을 FP8로 바로 함 (변환 없이) | 계산이 2배 빨라져 H800 · B200에서 읽기가 긴 쪽이 됨 (query 1개) → 흩어 읽기 효율이 곧 속도 |

<details>
<summary>계산 방법 — 행 1개 기준</summary>

**기준:** 요청 1개 · query 1개가 KV 행 1개(토큰 1개)를 처리하는 일. GPU 전체가 이 일만 한다고 보고, 행 1개에 걸리는 평균 시간을 계산과 읽기로 나눠 비교함. 커널 전체의 일 = 행 1개의 일 × (요청 수 × 읽는 행 수)라, 행 1개에서 본 비율이 커널 전체의 비율과 같음

| 항목 | 계산식 | Full MLA (dense) | DSA (sparse) |
|---|---|---|---|
| 행 1개의 크기 | 저장 형식 | BF16: 값 576개 × 2 B = 1,152 B | FP8 값 512 B + scale 16 B + RoPE 128 B = 656 B |
| 행 1개의 계산 | head 128개 × (QK 576 + PV 512) × 2 FLOP | 278,528 FLOP | 278,528 FLOP (같음) |
| 계산 시간 | 행 1개의 계산 ÷ GPU 계산 속도 | ÷ 865 TFLOPS = 0.32 ns | 행렬곱만: 0.32 ns · 실제(÷ 공개 성능 410 TFLOPS): 0.68 ns |
| 읽기 시간 | 행 크기 ÷ HBM 최대 속도 3,350 GB/s | 0.34 ns | 0.20 ns |
| HBM 사용률 | 읽기 시간 ÷ 행 1개에 실제 걸리는 시간 | 약 90% (공개 실측 3,000 GB/s) | 0.20 ÷ 0.68 = 29% |

- **× 2 FLOP:** 곱셈 1번과 덧셈 1번. head마다 QK는 576차원 내적, PV는 512차원 가중합을 1번씩 함
- **865 TFLOPS:** H800 BF16 행렬곱의 실용 최대 (throttling 뒤 · [dense 설계 문서][fm-dense-doc]). 이론 최대는 990 TFLOPS
- **0.68 ns:** 공개 성능 410 TFLOPS를 행 1개로 바꾼 값. 행렬곱(0.32 ns)을 뺀 0.36 ns가 FP8 → BF16 변환 · softmax 등 계산 쪽의 나머지 일임
- **query 수:** 410 TFLOPS의 측정 조건은 배치 128 · head 128 · query 2개 · top-k 2,048 ([설계 문서][fm-sparse-doc]). query 1개에서는 변환 비용을 나눠 쓸 query가 적어 성능이 410보다 낮을 가능성이 큼 → 계산이 더 길어져 결론은 그대로임. query 2개 그대로 보면 행 1개 계산 557,056 FLOP ÷ 410 TFLOPS = 1.36 ns, 읽기 0.20 ns → 약 7배 · HBM 14%
- **29%:** 행 1개에 0.68 ns가 걸리는 동안 HBM은 0.20 ns만 일하면 됨 (약 970 GB/s). KV 행을 모두 HBM에서 읽는다고 본 상한임
- **61%:** 변환이 빨라져 계산이 행렬곱 시간(0.32 ns)까지 줄어도 0.20 ÷ 0.32 = 61%
- **head 78개:** 행렬곱 시간이 읽기 시간 0.20 ns와 같아지는 head 수 (2 × head × 1,088 ÷ 865 TFLOPS = 0.20 ns)
- **GQA · MHA:** KV head 1개의 행 = K 128 + V 128 = 값 256개 × 2 B = 512 B (BF16 · head 차원 128). 계산 = 같이 쓰는 query head 수 × 256 × 2 FLOP → GQA(8개) 4,096 FLOP · MHA(1개) 512 FLOP. 읽기 0.15 ns ÷ 계산 0.0047 ns ≈ 32 · ÷ 0.0006 ns ≈ 260

</details>

---

## 4. 결론

![문맥 길이에 따른 attention 시간 — 약 3,000토큰부터 DSA가 빠름](figures-claude/s08-total.png)

| **결론** — DSA가 빠른 이유는 행 1개를 빨리 처리해서가 아니라 행을 적게 읽어서임. 행 1개 비용이 dense의 약 1.5배라, 문맥이 약 3,000토큰보다 길 때부터 빠름 |
|---|

- **짧은 문맥 (약 3,000토큰 이하) — dense가 빠름:** 읽는 행 수가 비슷한데, DSA는 행 1개 비용이 약 1.5배임. 같은 행렬곱에 FP8 → BF16 변환 등 계산 쪽 일이 더해져서임 (같은 조건에서 DSA 410 TFLOPS · dense 640 ~ 660 TFLOPS)
- **긴 문맥 — DSA가 빠름:** dense는 모든 토큰을 읽어 시간이 문맥에 비례해 늘고, DSA 커널은 2,048행만 읽어 시간이 고정됨. 128K에서 커널만 보면 약 44배 빠름
- **손익 분기 = 고른 행 2,048 × 행 1개 비용 약 1.5배 ≈ 3,000토큰:** 설계 문서의 "문맥 약 3,000에서 dense와 실행 시간이 비슷함"과 같음
- **색인 키 읽기까지 넣으면 128K에서 약 13배 (추정):** DSA도 행을 고르려면 색인 키(토큰당 132 B)를 모든 토큰에서 읽어야 함. 이 시간은 dense의 약 5%이고 문맥에 비례해 늘어, 128K에서는 DSA 시간의 약 70%를 차지함
- **흩어 읽기 효율과의 관계:** DSA 커널 시간은 계산이 정해서(3.4), 흩어 읽기로 HBM이 느려져도 위 그래프는 그대로임. 긴 문맥에서 더 중요한 것은 색인 키를 연속으로 읽는 대역폭임

<details>
<summary>계산 방법</summary>

- **조건:** 공개 측정 조건(배치 128 · head 128 · query 2개 · top-k 2,048). 이 조건에서는 dense도 계산이 시간을 정함
- **단위:** dense 커널이 KV 행 1개를 처리하는 시간 = 1 (요청 1개 · 층 1개 · decode 1스텝). 2 × 278,528 FLOP ÷ 650 TFLOPS = 0.86 ns
- **dense 커널:** 문맥 T행을 모두 읽음 → T
- **DSA 커널:** min(T, 2,048)행 × 행 1개 비용 1.46 (= 3,000 ÷ 2,048 · 설계 문서 값). 공개 성능의 비(640 ~ 660 ÷ 410 = 1.56 ~ 1.61)로 하면 손익 분기는 약 3,200 ~ 3,300토큰. 2,048 이하에서는 문맥 전체를 고른다고 봄
- **색인 키 읽기 (추정):** 행마다 132 B ÷ 3,000 GB/s = 0.044 ns → 0.051 × T. 연속 읽기라 dense와 같은 대역폭으로 읽는다고 봄 (FP8 계산은 적어 읽기가 시간을 정함)
- **제외:** top-k 고르기 시간
- **예:** 128K에서 dense 131,072 · DSA 커널 3,000 · 색인 키 6,724 → DSA 합계는 dense의 7.4% (약 13배 빠름)
- **query 1개일 때 (참고):** dense는 읽기가 시간을 정해(0.38 ns) 행 1개 비용의 배수가 약 1.8배로 커지고, 손익 분기는 약 3,600토큰으로 늦어짐. 색인 키는 dense의 11.5%라 128K에서 약 7배 (추정)

</details>

---

## 5. 시뮬레이터 모델링 시사점

| **시사점** — MLA + FP8 decode에서는 흩어 읽기 효율보다 계산 쪽 효율이 커널 시간을 정함. 흩어 읽기 효율은 계수로 두고 max(계산, 읽기)가 숨기게 하면 됨 |
|---|

| 구분 | 항목 | 시뮬레이터에서 | 근거 |
|---|---|---|---|
| 무시 | 섹터 낭비 | 읽는 바이트 = 고른 행 수 × 행 크기 | 3.1 · 2.4% |
| 무시 | 인덱스 대기 · 스레드 직접 복사 | 따로 두지 않음. 계산 쪽 효율에 포함됨 | 3.2 · 3.3 |
| 필수 | 계산 쪽 효율 | FLOPs ÷ 스펙 피크로는 DSA 시간이 실제의 절반 이하로 나옴. 커널별 효율 계수 = 공개 성능 ÷ 스펙 피크 (DSA 410 ÷ 989 ≈ 0.41 · dense 660 ÷ 989 ≈ 0.67) | 3.4 · 4 |
| 필수 | KV 행 형식 | 행 크기를 형식으로 정함: FP8 656 B (값 512 + scale 16 + RoPE 128) · BF16 1,152 B. 원소 수 × dtype이 아님 | 1 · 3.4 |
| 필수 | 고른 행 수 · 색인 점수 · top-k | 고른 행 = min(문맥, 2,048). 색인 점수 · top-k는 코드의 연산 그대로 op로 넣음 (색인 키는 연속 읽기 · 문맥에 비례) | 2 · 4 |
| 조건부 | 흩어 읽기 효율 | 흩어 읽는 바이트에만 적용하고 max(계산, 읽기)로 시간을 정함. 이 커널은 HBM이 29% 아래로 떨어지기 전까지 영향 없음 | 3.4 |
| 조건부 | head 수 · 스텝당 query 수 | GPU 1장의 head 수(tensor parallel 반영)와 query 수(MTP)를 입력값으로 둠. MLA는 head를 나눠도 GPU마다 KV 행을 통째로 읽어, 읽기는 그대로이고 계산만 줄어듦 | 3.4 |

### 보정에 필요한 실측 (H100 · H200)

| 확인할 것 | 방법 |
|---|---|
| query 1개(MTP 없음)일 때 DSA 커널 성능 (공개값은 query 2개) | FlashMLA sparse decode 테스트를 query 1개로 실행해 TFLOPS 측정 |
| 흩어 읽을 때 HBM이 낼 수 있는 최대 대역폭 (656 B 행) | 계산 없이 무작위 행만 읽는 커널로 GB/s 측정 |
| 커널의 실제 HBM 사용률 (환산값: query 1개 29% · query 2개 14%) | Nsight Compute `dram__throughput.avg.pct_of_peak_sustained_elapsed` |
| 흩어짐 자체의 손해 | top-k 인덱스를 무작위로 줄 때와 연속(0 ~ 2,047)으로 줄 때의 커널 시간 비교 |
| 색인 점수 · top-k의 실제 시간 (추정: dense의 5 ~ 11.5%) | 문맥 32K · 128K에서 decode 1스텝의 커널별 시간 측정 (Nsight Systems) |

---

## 출처

| 출처 | 쓴 내용 |
|---|---|
| FlashMLA [sparse 설계 문서][fm-sparse-doc] · [dense 설계 문서][fm-dense-doc] · [README][fm-readme] | 656 B 행 · 250 → 410 TFLOPS와 측정 조건(query 2개) · dense 3,000 GB/s · H800 스펙 · 판별식 · dense 약 3,000토큰 비교 |
| FlashMLA 코드 `ba89a34` ([sparse decode][sp] · [dense decode][dn]) | load 명령 · 인덱스 미리 읽기 · 주소 계산 · TMA 복사 |
| [FlashInfer (MLSys 2025)][flashinfer] | Hopper TMA의 한계 · decode 1% 이내 / prefill 약 10% |
| [Walker (2024)][walker] · [Jain 외 (MICRO 2024)][jain] · [Shuhai (FCCM 2020)][shuhai] · [Spatter][spatter] · [CUDA 문서][cuda-bp] | 흩어 읽을 때의 HBM 대역폭 실측 · 32 B 섹터 단위 |

[fm]: https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7
[fm-readme]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md
[fm-sparse-doc]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md
[fm-dense-doc]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250422-new-kernel-deep-dive.md
[sp]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh
[s515]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L515-L520
[s538]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L538-L547
[s576]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L576-L623
[dn]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh
[dn27]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L27-L49
[flashinfer]: https://arxiv.org/abs/2501.01005
[walker]: https://arxiv.org/abs/2405.11425
[jain]: https://arxiv.org/abs/2410.22249
[spatter]: https://arxiv.org/abs/1811.03743
[shuhai]: https://arxiv.org/abs/2005.04324
[cuda-bp]: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory
