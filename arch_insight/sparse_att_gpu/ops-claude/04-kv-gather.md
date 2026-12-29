# 고른 KV 읽기 — 행마다 복사 명령을 발행해야 해서 디바이스 차이가 가장 큼

<sub>[목록](README.md) · [1 투영](01-projection.md) · [2 색인 점수](02-index-score.md) · [3 top-k 선택](03-topk.md) · **4 고른 KV 읽기** · [5 attention 계산](05-attention.md)</sub>

<sub>기준: DSA (DeepSeek-V3.2) · decode 1스텝 · 층 1개 · 쿼리 1개 · 문맥 128K (고른 행 2,048개 × 656 B = 1.34 MB) · 2026-12-29</sub>

> **요약**
>
> - **KV cache에서 고른 2,048행만 흩어 읽어 칩으로 모아 옴**
>   - 옮기는 데이터는 작아서, 행마다 주소를 계산하고 복사 명령을 발행하는 일이 시간을 정하기 쉬움
> - **명령 발행 유닛 수 · 명령당 이동 행 수 · 최소 읽기 단위 · attention 계산과의 겹침이 시간을 정함**
> - **기본 동작에서는 GPU만 네 요소가 모두 유리함**
>   - GPU B200은 복사 장치가 흩어진 4행을 명령 1개로 옮김 ([부록: gather4](#부록-blackwell-gather4--흩어진-4행을-복사-장치가-명령-1개로-옮김))
>   - TPU · Ascend · Trainium2는 코어마다 유닛 1개가 행마다 차례로 명령을 발행함. TPU는 명령 시간이 데이터 이동의 약 250배임 (추정)
> - **공개 구현은 페이지째 읽기 · 명령 1개에 여러 행 옮기기 · 전용 유닛으로 차이를 줄임**
> - **시간은 루프라인 두 항(메모리 · 행렬곱)에 명령 발행 · 형식 변환 · 효율 · 고정 시간을 더해 셈 (4장)**
>   - GPU(H800)는 명령 발행 · 형식 변환이 행렬곱 뒤에 숨음. TPU · Ascend · Trainium2는 명령 발행이 가장 긴 항이라 꼭 넣어야 함
>   - 메모리 시간은 peak가 아니라 유효 대역폭으로 나눔. 최소 읽기 단위 · 이어 읽는 크기 · 동시 읽기 양이 정하고, sparse에서 GPU는 80%대, TPU · Ascend는 64% 이하임

## 1. 하는 일 — top-k 인덱스로 주소를 찾아, 흩어진 KV 행을 칩으로 옮김

![고른 KV 읽기 — 하는 일](../figures-claude/p4-op-gather.png)

- **고른 행 2,048개마다 1 ~ 4를 반복함**
  - top-k 인덱스는 몇 번째 토큰인지만 알려 줌. 그래서 명령 발행 유닛이 인덱스로 행 번호를 찾고, 주소를 계산하고, 복사 명령을 발행함 (1 ~ 3)
  - 복사 장치는 명령을 받아 메모리의 행을 칩 버퍼로 옮김 (4)
- **모인 행은 벡터 유닛이 FP8에서 BF16으로 바꿔 attention 계산에 넘김 (5)**
- **옮기는 데이터는 작아서(1.34 MB), 행마다 명령을 발행하는 일이 시간을 정하기 쉬움**
  - dense는 이어진 KV를 명령 1개로 여러 행씩 읽어서, 행마다 하는 일이 거의 없음

<details>
<summary>예: top-k 인덱스 165 하나를 따라가 보기</summary>

- **인덱스 165를 행 번호 58,085로 바꿈 (1)**
  - 165번째 토큰은 2번 페이지의 37번째 토큰임 (165 = 2 × 64 + 37)
  - 페이지 표에서 2번 페이지는 907번 자리라서, 행 번호는 907 × 64 + 37 = 58,085임
- **행 번호로 주소를 계산함 (2)**
  - 주소 = KV cache 시작 주소 + 58,085 × 656 B
- **이 주소의 656 B를 버퍼로 옮기는 복사 명령 1개를 발행함 (3)**
  - 나머지 2,047개도 똑같이 함. 페이지 크기는 서빙 시스템마다 다름 (vLLM · FlashMLA는 64토큰)

</details>

## 2. 처리 시간에 영향을 주는 요소와 디바이스별 차이

<sub>요소마다 개념 → 개념 그림 → 디바이스별 차이 순서 · A ~ D는 1장 그림의 빨간 글자와 같음 · 디바이스 비교는 기본 동작 기준 (하드웨어 기능을 그대로 써서, 고른 행마다 복사 명령을 발행) · 공개 구현이 줄인 방법은 3장</sub>

### A. 명령 발행 유닛 수

> dense는 이어진 KV를 명령 1개로 여러 행씩 읽을 수 있지만, sparse는 고른 행이 메모리에 흩어져 있어 행마다 주소를 계산하고 복사 명령을 발행해야 함
>
> 이 일(1장 그림의 1 ~ 3)을 맡는 실행 단위가 명령 발행 유닛임 (GPU 스레드 · TPU 스칼라 코어 · Ascend 스칼라 유닛 · Trainium GpSimd)

![명령 발행 유닛 수](../figures-claude/p4a-issuers.png)

- **명령 발행 유닛이 많을수록 명령을 나눠 발행해서 빨리 끝남**
  - 유닛 1개는 명령을 1개씩 차례로 발행함. 행렬 · 벡터 유닛은 수가 많아도 복사 명령을 발행하지 않음

#### 디바이스별 — GPU는 SM 32개가 나눠 발행하고, 다른 디바이스는 유닛 1개가 차례로 발행함

![명령 발행 유닛 수 — 디바이스별](../figures-claude/p4a-devices.png)

- **GPU는 SM 32개가 인덱스 64개씩 맡고, SM 안에서도 스레드 32개가 나눠 주소를 계산함**
- **TPU는 스칼라 코어 1개가 2,048행의 명령을 차례로 발행함**
  - 행 1개에 약 50 ns라서, 모두 발행하려면 약 100 µs가 걸림 (추정)
- **Ascend 910C도 코어마다 스칼라 유닛 1개가 차례로 발행함**
  - Huawei 커널 문서도 흩어 읽기로 이동 시간이 늘어난다고 적음
- **Trainium2는 GpSimd가 명령을 만들고 top-k 선택도 맡아서, 바쁘면 병목이 될 수 있음 (AWS 문서)**

### B. 명령당 이동 행 수

> 흩어진 여러 행을 명령 1개로 옮기는 하드웨어 기능이 없으면, 행마다 따로 복사 명령을 발행해야 함
>
> 명령 1개를 발행하는 시간은 옮기는 행 수와 상관없이 거의 같음 (주소와 크기를 적어 넘김)

![명령당 이동 행 수](../figures-claude/p4b-rows.png)

- **명령당 이동 행 수가 많을수록 명령 수가 줄어 빨리 끝남**
  - 1행씩 옮기면 명령을 행 수만큼 차례로 발행하고, 복사 장치는 다음 명령이 올 때까지 기다림. 옮기는 데이터 양은 같음

#### 디바이스별 — GPU B200은 명령 1개로 흩어진 4행을, TPU · Ascend는 1행을 옮김

![명령당 이동 행 수 — 디바이스별](../figures-claude/p4b-devices.png)

<sub>맨 아래 회색 칸 = 공개 구현의 대응 (3장)</sub>

- **GPU B200은 복사 장치(TMA)가 명령 1개로 흩어진 4행을 옮기고, 명령을 발행한 스레드는 기다리지 않음**
  - Hopper(H800)에는 이 기능이 없어서 스레드가 직접 16 B씩 읽음. 두 방식의 차이는 [부록](#부록-blackwell-gather4--흩어진-4행을-복사-장치가-명령-1개로-옮김)에 있음
- **TPU · Ascend는 명령 1개가 1행만 옮겨서, 명령도 2,048개임**
- **Trainium2는 전송 1번마다 준비와 동기화에 약 1.3 µs가 들어서, 한 번에 많이 옮겨야 함**

### C. 최소 읽기 단위

> 메모리는 정해진 크기(최소 읽기 단위)씩만 데이터를 내줌
>
> 이어서 읽으면 단위가 다음 행으로 채워져 버리는 부분이 없지만, 흩어 읽으면 행이 걸친 단위를 통째로 읽고 행 밖 부분은 버림

![최소 읽기 단위](../figures-claude/p4c-read-unit.png)

- **최소 읽기 단위가 클수록 버리는 부분이 늘어, 같은 행을 읽는 데 오래 걸림**
  - 단위가 행보다 충분히 작으면 거의 필요한 만큼만 읽음

#### 디바이스별 — GPU는 거의 더 읽지 않고, TPU · Ascend는 1.6 ~ 2.3배를 읽음

![최소 읽기 단위 — 디바이스별](../figures-claude/p4c-devices.png)

<sub>맨 아래 회색 칸 = 공개 구현의 대응 (3장)</sub>

- **GPU B200은 32 B 단위라서, 행 1개를 672 B로 읽음 (2%만 더 읽음)**
- **TPU · Ascend는 512 B 단위라서, 행 1개가 단위 2 ~ 3개에 걸침**
- **Trainium2는 버퍼 줄마다 2 KiB 이상을 옮기길 권장하는데, 행 1개는 그 1/3임**
- **SSD는 4 KiB 단위라서, 행 1개를 읽어도 6.2배를 읽음**
  - Groq LPU는 SRAM에서 320 B 단위로 읽음

### D. attention 계산과의 겹침

> attention 계산은 KV 행이 칩에 와야 시작할 수 있음
>
> 그래서 KV를 타일(행 묶음)로 나눠, 다음 타일을 읽는 동안 지금 타일을 계산함. 이렇게 하려면 버퍼가 2개 이상 있어야 함

![읽기와 계산 겹치기](../figures-claude/p2b-overlap.png)

- **겹치면 읽기와 계산 중 긴 쪽 시간만 걸림**
  - 읽기가 계산보다 짧으면 읽기 시간이 드러나지 않음. 길면 그 차이만큼 attention 계산이 기다림

#### 디바이스별 — GPU는 읽기가 숨고, TPU는 겹쳐도 드러남

![attention 계산과의 겹침 — 디바이스별](../figures-claude/p4d-devices.png)

- **GPU B200은 버퍼 2개로 다음 타일 읽기와 지금 타일 계산을 겹침**
  - Ascend · Trainium2의 공개 커널도 버퍼를 여러 개 둬서 겹침
- **TPU는 명령 발행(약 100 µs)이 attention 계산(약 0.25 µs)보다 훨씬 길어서, 겹쳐도 숨지 않음**
- **HBM 밖 메모리는 왕복이 길어서 미리 읽어야 함**
  - 왕복은 PCIe 1 ~ 1.6 µs, SSD 약 32 µs임. 토큰 단위로 CPU 메모리에서 읽는 기존 시스템은 실행 시간의 92 ~ 97%를 전송에 썼음
- **Groq LPU는 읽기와 계산 일정을 컴파일 때 정함**
  - DSA는 고르는 행 수(2,048)가 스텝마다 같아서, 이 방식으로도 돌 수 있음

### 정리 — 기본 동작에서는 GPU만 네 요소가 모두 유리함

![고른 KV 읽기 — 요소별 디바이스 정리](../figures-claude/p4-devices.png)

- **GPU B200은 네 요소가 모두 유리해서, 읽기가 attention 계산 뒤에 숨음**
- **TPU · Ascend · Trainium2는 코어마다 유닛 1개가 행마다 차례로 명령을 발행함**
  - TPU는 명령 시간(약 100 µs)이 같은 양의 데이터 이동(약 0.4 µs)의 약 250배임 (추정)
- **Groq LPU는 컴파일러가 정한 명령으로 SRAM에서 읽고, HBM 밖 메모리는 느린 연결이 먼저 문제임**

<details>
<summary>네 요소로 시간을 어림하는 식</summary>

- 명령 시간 = 고른 행 수 ÷ 명령당 이동 행 수 × 명령 1개 시간 ÷ 명령 발행 유닛 수 (A, B)
- 데이터 이동 시간 = 1.34 MB × 더 읽는 비율 ÷ 메모리 속도 (C)
- 둘 중 긴 쪽이 attention 계산보다 길면, 그 차이만큼 전체 시간이 늘어남 (D)

</details>

## 3. 비효율을 줄이는 방법 — 명령 1개가 옮기는 양을 키우거나, 명령 만드는 일을 다른 유닛에 맡김

| 디바이스 · 구현 | 하는 일 | 줄이는 요소 | 공개된 효과 · 대가 |
|---|---|---|---|
| TPU · sglang-jax (기본) | 고른 토큰이 든 페이지를 통째로 읽음 (최대 512페이지 · 근사) | A · B | 명령이 페이지 수로 줄어듦. 대신 128K에서는 최대 약 32K토큰을 읽음 |
| TPU · sglang-jax 옵션 | 페이지 점수로 고른 페이지만 읽음 → [3. top-k 선택](03-topk.md) | A · B · C | decode 1토큰: dense 46.2 → 17.1 ms (110K · 128페이지) |
| TPU · tpu-inference (DeepSeek-V4) | SparseCore가 고른 행을 모아 HBM의 이어진 버퍼에 쓰고, TensorCore는 그 버퍼를 이어서 읽음 | A · B · C | 시간은 공개 안 됨. 대신 HBM에 한 번 더 씀 |
| Ascend · vllm-ascend | 두 행의 주소 차이를 간격으로 줘서, 명령 1개로 2행을 옮김 | B | 명령이 절반으로 줄어듦 |
| Ascend 950 · FlashMLA | 주소와 명령 값을 벡터 유닛이 계산함 | A | 스칼라 유닛이 막히지 않음. 다만 벡터 코어마다 진행 중인 명령이 16개까지라서, 한 번에 32행만 옮김 |
| Ascend · vllm-ascend (KV를 CPU 메모리에 둘 때) | NPU 쪽 캐시에 없는 행만 CPU 메모리에서 가져오고, attention 계산과 한 커널에서 겹침 | D | 공개된 단독 수치 없음 |
| Trainium · AWS NKI | 고른 행 전체를 간접 복사 명령 1개로 옮김. 페이지 표는 칩 안에서 찾고, 버퍼 2개로 다음 토큰 읽기와 겹침 | B · D | 읽기 시작 97 → 38.6 µs. 명령 정보는 여전히 행마다 GpSimd가 만듦 |
| HBM 밖 · MSA2 | 16토큰 블록(4 KiB)을 골라 SSD 페이지 1개를 꽉 채워 읽고, 2층 앞을 미리 읽고, HBM을 캐시로 함께 씀 | C · D | KV를 모두 HBM에 둔 경우의 99.3% 처리량 |

<sub>sglang-jax 수치는 GLM-5.2 (W8A8) · TPU Ironwood · 64토큰 페이지 · 기본 설정의 512페이지 한도는 긴 문맥에서 거의 다 참 · AWS 수치는 커널 주석의 값 (시험 크기 · 하드웨어 표기 없음)</sub>

- **공개 구현은 행마다 명령을 따로 발행하지 않는 대신 대가가 있음**
  - 페이지째로 읽으면 읽는 양이 늘고, 결과가 토큰 단위 top-k와 조금 다름. SparseCore로 모으면 HBM에 한 번 더 씀
- **다음 세대 하드웨어는 골라 읽는 기능을 더함**
  - Ascend 950은 최소 읽기 단위를 512 B에서 128 B로 줄이고, 스레드가 주소를 만드는 방식(SIMT)을 더함
  - Trainium3는 계산 명령이 칩 안 버퍼에서 직접 골라 읽음. 다만 KV가 칩 안에 들어갈 때(1만 ~ 2만 토큰)만 쓰고, 128K는 여전히 GpSimd가 명령을 만듦
- **블록을 고르는 sparse 종류(MSA)는 블록 1개를 명령 1개로 옮김**

## 4. 시간 계산 — 루프라인 두 항에 명령 발행 · 형식 변환 · 효율 · 고정 시간을 더함

<sub>시뮬레이터에서 이 연산의 시간을 셀 때 · 쿼리 1개 · 층 1개 · 문맥 128K · 2장 정리의 어림식에 계산 쪽과 고정 시간을 더한 식</sub>

```text
읽기 시간      = max( 고른 KV 바이트 ÷ 유효 대역폭 ,  명령 수 × 명령 1개 시간 ÷ 명령 발행 유닛 수 )
유효 대역폭    = min( peak × 흩어 읽기 효율 × 쓸모 있는 비율 ,  동시에 나가 있는 바이트 ÷ 왕복 시간 )
형식 변환 시간 = 바꿀 값의 수 ÷ 벡터 유닛 속도
행렬곱 시간    = 계산량 ÷ (행렬 유닛 최대치 × 계산 효율)
전체 시간      = max( 읽기 , 형식 변환 , 행렬곱 ) + 고정 시간        ← 겹칠 때 (D) · 안 겹치면 더함
```

<sub>쓸모 있는 비율 = 고른 KV ÷ 실제로 읽는 바이트 (C) · 계산 효율 = 식에 없는 일(softmax, 동기화) 때문에 최대치보다 덜 내는 비율 · 고정 시간 = 커널 시작, 인덱스를 먼저 읽는 왕복처럼 겹칠 상대가 없는 일</sub>

### 루프라인에 더하는 항 — GPU는 행렬곱 뒤에 숨고, 다른 디바이스는 명령 발행을 꼭 넣어야 함

![H800 — 메모리 시간은 유효 대역폭으로 늘려도 짧고, 실측은 루프라인 값의 2.4배](../figures-claude/p4e-time-h800.png)

- **GPU는 명령 발행 · 형식 변환이 행렬곱 뒤에 숨어서, 계산 효율과 고정 시간만 넣으면 됨 (H800 기준)**
  - 명령은 많은 스레드가 나눠 발행함. 형식 변환은 행렬곱과 다른 유닛에서 돌고 더 짧음 (행 1개에 25 cycle, 행렬곱 34 cycle)
  - 실측은 루프라인 값의 2.4배임. 계산 효율 41%와 고정 시간(전체의 약 12%, 추정)으로 맞춤
- **TPU · Ascend · Trainium2는 기본 동작에서 명령 발행이 가장 긴 항이라 꼭 넣어야 함 (Ascend · Trainium2는 추정)**
  - 루프라인만 쓰면 TPU 시간을 수백 배 짧게 셈. 명령 발행은 약 100 µs, 루프라인 값은 0.3 ~ 0.4 µs임 (추정)
  - 명령 1개에 여러 행을 옮기는 공개 구현(3장)에서는 이 항이 줄어듦

### 메모리 시간 — peak가 아니라 유효 대역폭으로 나눔. sparse에서는 디바이스마다 다른 요소로 줄어듦

| 유효 대역폭을 낮추는 요소 | 어떻게 낮추나 | 식에서 |
|---|---|---|
| 최소 읽기 단위 (C) | 행 밖까지 읽고 버림 | 쓸모 있는 비율 |
| 이어 읽는 크기 (행 1개 = 656 B) | 흩어진 조각마다 HBM이 DRAM row를 새로 열어야 하고, 복사 장치도 조각마다 처리 비용을 씀 | 흩어 읽기 효율 |
| 동시에 나가 있는 읽기 양 | 대역폭 × 왕복 시간만큼 늘 나가 있지 않으면 대역폭이 다 차지 않음 | 동시에 나가 있는 바이트 ÷ 왕복 시간 |

<sub>DRAM row = HBM이 데이터를 꺼내기 전에 여는 내부 단위 (KV 행과 다름) · 왕복 시간 = 읽기 요청을 보내고 데이터가 올 때까지의 시간</sub>

- **명령당 이동 행 수는 주로 명령 발행 시간으로 들어가고, 유효 대역폭에는 동시 읽기 양으로 들어감**
  - 명령 발행 속도는 대역폭과 별개의 상한임 (명령 발행 유닛 수 × 명령당 이동 행 수 × 행 크기 ÷ 명령 1개 시간). 그래서 식에서 max로 따로 둠
  - 동시에 나가 있는 바이트는 진행 중인 명령 수 × 명령당 이동 행 수 × 행 크기임. Ascend 950은 벡터 코어마다 진행 중인 명령이 16개까지라, 한 번에 32행만 나가 있음
  - 메모리가 보는 읽기 모양은 바꾸지 않음. gather4로 4행을 명령 1개로 옮겨도 행은 흩어져 있어서, 최소 읽기 단위와 이어 읽는 크기는 그대로임 ([부록](#부록-blackwell-gather4--흩어진-4행을-복사-장치가-명령-1개로-옮김))

| 디바이스 | sparse에서 줄이는 요소 | 유효 대역폭 (peak 대비) |
|---|---|---|
| GPU | 행(656 B)마다 따로 흩어 읽음. 32 B 단위라 버리는 부분은 2%뿐 | 80%대 (추정) |
| TPU · Ascend | 512 B 단위라 행 1개에 2 ~ 3단위를 읽고, 행 밖은 버림 | 43 ~ 64% 이하 |
| Trainium2 | 버퍼 줄마다 권장(2 KiB 이상)보다 작게 옮겨서 전송 효율이 낮음 | 낮음 (공개 수치 없음) |

<sub>표의 값은 동시 읽기가 충분하다고 본 값임 · 배치가 작거나 진행 중인 명령이 적으면 더 낮아짐 · 비교: dense 이어 읽기는 약 90% (H800 FlashMLA dense decode 3,000 GB/s) · GPU 80%대는 A100 무작위 읽기 실측(128 ~ 512 B씩 65 ~ 84%)을 옮긴 값 · TPU · Ascend는 흩어 읽기 실측이 없어, 쓸모 있는 비율만 반영한 상한임</sub>

- **GPU는 메모리 시간이 행렬곱보다 짧아서, 효율을 낮게 잡아도 결과가 거의 안 바뀜**
  - H800은 효율을 절반으로 잡아도 메모리 시간(0.82 µs)이 실측(1.39 µs)보다 짧음
- **TPU · Ascend는 더 읽는 만큼 메모리 시간이 행렬곱과 비슷하거나 김 (최대치 기준)**
  - 명령 발행을 줄인 구현(3장)에서는 메모리 시간이 전체 시간을 정할 수 있음

<details>
<summary>디바이스별 항 시간과 근거 수치</summary>

| 디바이스 | 메모리 시간 | 행렬곱 시간 | 명령 발행 시간 | 시간을 정하는 항 | HBM 사용률 |
|---|---|---|---|---|---|
| GPU H800 | 0.41 µs | 0.58 µs (실측 1.39 µs) | 숨음 | 계산 | 약 29% |
| GPU B200 | 0.17 µs | 0.25 µs | 숨음 | 계산 | 공개 설정 없음 |
| TPU Ironwood | 0.28 ~ 0.43 µs | 0.25 µs | 약 100 µs (추정) | 명령 발행 | 1% 미만 (추정) |
| Ascend 910C | 0.66 ~ 0.98 µs | 0.73 µs | 공개 안 됨 | 명령 발행 (추정) | 공개 자료 없음 |
| Trainium2 | 0.46 µs 이상 | 0.86 µs | 공개 안 됨 | 명령 발행 (추정) | 공개 자료 없음 |

<sub>쿼리 1개 · 층 1개 · 최대치 기준 · 메모리 시간 = 실제로 읽는 바이트 ÷ 최대 대역폭 (GPU 1.38 MB · TPU · Ascend 2.1 ~ 3.1 MB · Trainium2 1.34 MB) · 행렬곱 시간 = 570 MFLOP ÷ BF16 최대치 · B200은 최대 700 TFLOPS(최대치의 31%)로 공개됐지만 시험 설정이 없어 사용률로 바꾸지 않음</sub>

- 루프라인만 보면 GPU · Trainium2는 계산이, TPU는 메모리가 먼저 꽉 차고, Ascend는 경계임
  - KV 1 B당 계산은 425 FLOP임. 디바이스 비율(BF16 계산 ÷ 대역폭)은 B200 281 · TPU 313 · Ascend 244 · Trainium2 230이고, TPU · Ascend는 512 B 단위로 더 읽어 1 B당 계산이 181 ~ 272 FLOP으로 내려감
- H800 형식 변환은 SM 2개가 나눠 맡기 전에 행 1개에 50 cycle로 행렬곱(34 cycle)보다 길어서 250 TFLOPS였고, 25 cycle로 줄인 뒤 410 TFLOPS가 됨
- H800 계산 효율과 고정 시간은 top-k 2,048(410 TFLOPS)과 32,768(460 TFLOPS)의 두 점으로 정함. 고정 시간은 top-k 2,048 시간의 약 12%임 (추정)
- 동시 읽기 한도: A100은 약 628 KB가 늘 나가 있어야 대역폭이 다 참 (계산값). 대역폭이 클수록 더 많이 필요함
- TPU · Ascend · Trainium2는 계산 효율과 고정 시간의 실측이 공개되지 않음

</details>

## 부록. Blackwell gather4 — 흩어진 4행을 복사 장치가 명령 1개로 옮김

> **gather4는 HBM을 빠르게 하는 기능이 아니라, 흩어 읽기에 묶이던 스레드와 레지스터를 풀어 주는 기능임**
>
> - 복사 장치가 흩어진 4행을 명령 1개로 읽어서, 읽기 · 변환 · 계산이 동시에 돎 (요소 B · D)
> - 흩어진 위치와 읽는 양은 그대로라서, HBM이 하는 일은 같음

### 옮기는 방법 — Hopper는 스레드가, Blackwell은 복사 장치가 흩어진 행을 모음

![HBM에서 shared memory로 옮기는 세 가지 방법 — 스레드 · TMA 타일 복사 · TMA gather4](../figures-claude/k03-copy-three-ways.png)

<sub>shared memory = GPU의 버퍼 · 레지스터 = 스레드마다 따로 쓰는 가장 빠른 저장 공간 · 변환 = FP8 → BF16 형식 변환</sub>

- **Hopper(H800)의 복사 장치는 명령 1개로 이어진 타일만 옮겨서, 흩어진 행은 스레드가 직접 읽음**
  - 스레드 4개가 행 1개를 16 B씩 나눠 읽고, 값이 올 때까지 레지스터를 비워 둠
  - decode에서는 이렇게 읽어도 거의 느려지지 않음. 흩어 읽기와 이어 읽기의 차이가 1% 이내임 (FlashInfer 실측)
- **Blackwell(B200)은 복사 장치에 gather4가 더해져, 흩어진 4행을 명령 1개로 옮김**
  - B200은 HBM이 더 빨라서, 스레드가 HBM을 다 쓰려면 같은 시간에 더 많이 옮겨야 함
  - FlashMLA · cuDNN · FlashInfer의 B200용 DSA 커널이 모두 씀

### 동작 — 스레드는 행 번호만 적어 보내고, 나머지는 복사 장치가 맡음

![gather4 — 행 번호 4개를 받아 흩어진 4행을 명령 1개로 옮김](../figures-claude/k05-gather4.png)

<sub>barrier = 앞 단계가 끝났음을 다음 단계에 알려 주는 표시</sub>

- **주소 계산 · 읽기 요청 · 도착 확인을 모두 복사 장치가 맡음**
  - 명령을 발행한 스레드는 기다리지 않고 다음 명령으로 넘어감
- **값은 레지스터를 거치지 않고 shared memory에 바로 놓임**

### 달라지는 것 — 읽기와 변환이 나뉘어, 세 단계가 동시에 돎

![읽기와 변환이 나뉘어, 겹쳐 도는 단계가 2개에서 3개로 늘어남](../figures-claude/k06-gather4-overlap.png)

<sub>그림의 블록 = 이 폴더의 타일 (KV 64행)</sub>

- **스레드 방식은 같은 스레드가 읽고 변환해서, 타일마다 읽기와 변환 시간을 더한 만큼 걸림**
- **gather4는 복사 장치가 읽어서, 타일마다 세 단계 중 가장 긴 쪽만 걸림**
  - 대신 변환 전 값을 둘 shared memory가 더 듦

| 타일 1개(KV 64행)를 옮길 때 | 스레드 방식 | gather4 |
|---|---|---|
| 스레드가 주소를 계산하는 횟수 | 256번 | 행 번호만 64번 |
| 읽기 명령 | 88번 | 50번 |
| 읽기를 맡는 스레드 | 128개 (변환도 함께 맡음) | 34개 |
| 변환 전 값을 두는 곳 | 레지스터 (스레드마다 35 ~ 63개) | shared memory 64 KB |

<sub>FlashMLA B200 커널 · SM 1개 · 스레드 방식 `fd249aa` (2025-09) · gather4 `ba89a34` (2026-09) · 읽기 명령은 warp 1개가 내는 명령을 1번으로 셈</sub>

### 그대로인 것 — HBM이 하는 일은 같음

- **4행은 여전히 HBM의 서로 다른 네 곳에 있어서, HBM 효율은 같다고 봄**
  - 구조를 보고 판단한 것이고, 공개 실측은 없음. 요청에서 도착까지의 왕복 시간도 줄지 않음
- **gather4만의 효과는 공개된 수치가 없음**
  - FlashMLA의 B200 성능은 1년 사이 2배가 됐지만, 변환 명령과 행렬곱 방식도 함께 바뀜
- **시간을 어림할 때는 HBM 효율을 그대로 두고, 타일마다 읽기 · 변환 · 계산 중 가장 긴 쪽을 씀**

## 출처

| 출처 | 쓴 내용 |
|---|---|
| GPU: [FlashMLA sparse 설계 문서][fm-sparse] · [FlashMLA B200 decode 커널][fm-b200] · [vLLM 위치 변환][vl-idx] · [CUDA Best Practices Guide][cuda-bp] | SM 32개 · 4행 모아 읽기 · 버퍼 2개 · H800 방식 · 페이지 표 · 32 B 단위 |
| GPU gather4 (부록): [PTX ISA][ptx] · [CUDA 비동기 복사][cudatma] · [FlashMLA 첫 B200 커널][fm-b200-old] · [cuDNN PR #2750][cudnn2750] · [FlashInfer PR #6536][fi6536] · [FlashInfer 논문][flashinfer] · FlashMLA README [이전][readme-old] · [이후][readme-now] | gather4와 TMA의 정의 · 스레드 방식과의 명령 수 비교 · B200용 DSA 커널의 gather4 사용 · 흩어 읽기와 이어 읽기 1% 이내 · B200 성능 2배 |
| TPU: [Pallas TPU 하드웨어][pallas-hw] · [Ragged Paged Attention 논문][rpa] · [sglang-jax attention backend][sgjax] · [sglang-jax 페이지 선택][sgjax-be] · [sglang-jax 페이지째 attention][sgjax-mla] · [Muse Spark on TPU v7][muse] · [tpu-inference SparseCore 모아 읽기][tpuinf-gather] | 512 B 단위 · 행 1개의 스칼라 일 약 50 ns · 페이지째 읽기 · 페이지 점수 옵션 · SparseCore 모아 읽기 |
| Ascend: [CANN 데이터 이동][cann-move] · [vllm-ascend SFA 커널][sfa] · [SFA 벡터 커널 (2행 복사)][sfa-vec22] · [FlashMLA Ascend 설계 글][fmla-asc] · [겹치기 커널][overlap] · [Huawei 950 발표][a950] | 512 B 단위 · 행마다 복사 · 명령 1개에 2행 · 벡터 유닛 주소 계산 · 명령 16개 한도 · CPU 메모리 겹치기 · 950 개선점 |
| Trainium: [DMA 명령 생성][trn-dge] · [DMA 대역폭 가이드][trn-dma] · [DSA decode 커널 코드][trn-dsa] · [tensor indirection][trn-ind] · [페이지 표 찾기][trn-pri] · [DSA prefill 커널][trn-cte] | 흩어 읽기 명령은 GpSimd만 만듦 · 전송마다 약 1.3 µs · 2 KiB 권장 · 간접 명령 1개 · 97 → 38.6 µs · 칩 안 직접 골라 읽기 |
| Groq: [Hot Chips 34 발표][hc34] · [ISC 2020 발표][groq20] | Gather 명령 · 320 B 단위 |
| HBM 밖: [EMOGI][emogi] · [Grace Hopper 측정][gh] · [MFlashKV][mfkv] · [MSA2][msa2] · [InfiniGen][infinigen] | 왕복 시간 · SSD 32 µs · 4 KiB 블록 · 99.3% · 전송 비중 |
| 시간 계산 (4장): FlashMLA README [이후][readme-now] · [FlashMLA sparse 설계 문서][fm-sparse] · [Walker][walker] · [Jain 외 (MICRO 2024)][jain] · 이 폴더의 [HBM 대역폭 기초](../sparse-kv-hbm-bandwidth-basics-claude.md) · [FlashMLA 설계 문서 풀어 읽기](../flashmla-sparse-deep-dive-study-claude.md) | dense 3,000 GB/s · sparse 410 · 700 TFLOPS · 변환 50 → 25 cycle과 250 → 410 TFLOPS · top-k 32,768에서 460 TFLOPS · A100 흩어 읽기 65 ~ 84% · A100 왕복 시간 · 80%대 추정 · 고정 시간 12% 추정 |

[fm-sparse]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md
[fm-b200]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm100/decode/sparse/head64/kernel.cuh#L567-L720
[vl-idx]: https://github.com/vllm-project/vllm/blob/df833f56604230b808bd8059426af1d1c206e9d6/vllm/v1/attention/backends/mla/sparse_utils.py#L553-L576
[cuda-bp]: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory
[fm-b200-old]: https://github.com/deepseek-ai/FlashMLA/blob/fd249aacce56327affecd16f89e035b12691974f/csrc/sm100/decode/sparse_fp8/splitkv_mla.cu#L183-L258
[ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensor-tiled-scatter4-gather4-modes
[cudatma]: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html
[cudnn2750]: https://github.com/NVIDIA/cudnn-frontend/pull/2750
[fi6536]: https://github.com/flashinfer-ai/flashinfer/pull/6536
[flashinfer]: https://arxiv.org/abs/2501.01005
[readme-old]: https://github.com/deepseek-ai/FlashMLA/blob/fd249aacce56327affecd16f89e035b12691974f/README.md?plain=1#L36
[readme-now]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md?plain=1#L36
[pallas-hw]: https://docs.jax.dev/en/latest/pallas/tpu/hardware.html
[rpa]: https://arxiv.org/html/2604.15464
[sgjax]: https://github.com/sgl-project/sglang-jax/blob/main/docs/features/attention_backend.md
[sgjax-be]: https://github.com/sgl-project/sglang-jax/blob/b3e3e16b2d3f0281a9e23f547cd4382f4a166eb6/python/sgl_jax/srt/layers/attention/dsa_sparse_backend.py#L53-L57
[sgjax-mla]: https://github.com/sgl-project/sglang-jax/blob/b3e3e16b2d3f0281a9e23f547cd4382f4a166eb6/python/sgl_jax/srt/kernels/dsa/sparse_mla.py#L112-L134
[muse]: https://pytorch.org/blog/optimizing-muse-spark-open-on-tpu-v7-with-sglang-torchtpu/
[tpuinf-gather]: https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/experimental/deepseek_v4/core_attention/csa_gather.py
[cann-move]: https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/82RC1/opdevg/Ascendcopdevg/atlas_ascendc_10_0010.html
[sfa]: https://github.com/vllm-project/vllm-ascend/blob/main/csrc/attention/sparse_flash_attention_vllm/README.md
[sfa-vec22]: https://github.com/vllm-project/vllm-ascend/blob/main/csrc/attention/sparse_flash_attention_vllm/op_kernel/arch22/sparse_flash_attention_vllm_service_vector_mla.h#L936-L944
[fmla-asc]: https://github.com/deepseek-ai/FlashMLA/blob/main/docs/20260930-ascend-prefill-deep-dive-zh.md
[overlap]: https://github.com/vllm-project/vllm-ascend/blob/main/csrc/attention/fused_sparse_attention_overlap/README.md
[a950]: https://www.huawei.com/en/news/2025/9/hc-xu-keynote-speech
[trn-dge]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/deep-dives/nki-dge.html
[trn-dma]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/deep-dives/nki-dma-bandwidth-guide.html
[trn-dsa]: https://github.com/aws-neuron/nki-library/blob/2.34/src/nkilib_src/nkilib/experimental/deepseek_v32/mla_decode_attention/mla_decode_attention.py
[trn-ind]: https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/deep-dives/nki-tensor-indirection.html
[trn-pri]: https://github.com/aws-neuron/nki-library/blob/2.34/src/nkilib_src/nkilib/experimental/deepseek_v32/mla_decode_attention/prior_index.py
[trn-cte]: https://github.com/aws-neuron/nki-library/blob/2.34/src/nkilib_src/nkilib/experimental/mla/deepseek/mla_sparse_attention_cte.py
[hc34]: https://hc34.hotchips.org/assets/program/conference/day2/Machine%20Learning/HotChips34%20-%20Groq%20-%20Abts%20-%20final.pdf
[groq20]: https://mlhardware.github.io/2020/groq.pdf
[emogi]: https://ar5iv.labs.arxiv.org/html/2006.06890
[gh]: https://arxiv.org/html/2408.11556v1
[mfkv]: https://arxiv.org/html/2612.09588
[msa2]: https://arxiv.org/abs/2612.07395
[infinigen]: https://arxiv.org/html/2406.19707
[walker]: https://arxiv.org/abs/2405.11425
[jain]: https://arxiv.org/abs/2410.22249
