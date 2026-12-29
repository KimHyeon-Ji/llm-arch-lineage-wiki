# Sparse attention 커널이 흩어 읽기 비용을 숨기는 방법

<sub>기준: FlashMLA FP8 sparse decode 커널 (DSA · H800 · 커밋 [`ba89a34`][fm]) · 4절은 같은 저장소의 B200 커널 · 근거: 커널 코드 · 설계 문서 · 공개 실측 (직접 GPU 실측 없음) · 그림: [make_hiding_figures.py](figures-claude/make_hiding_figures.py) 외 · 2026-12-29</sub>

| **핵심 — 흩어 읽기에는 비용이 따르지만, 커널이 읽기와 계산을 동시에 돌려서 대부분 드러나지 않음.** 드러나는 것은 쿼리가 적을 때의 고정 시간과, 고른 KV를 따로 모은 뒤 읽는 구현뿐임 |
|---|

| 흩어 읽기 때문에 생기는 비용 | 커널이 하는 일 |
|---|---|
| 인덱스를 먼저 읽어야 KV 주소를 앎 (1절) | 다음 블록의 인덱스를 미리 읽어 둠 |
| 행마다 따로 요청해서 읽기 요청이 모자라기 쉬움 (2절) | 블록의 행을 기다리지 않고 한꺼번에 요청함 |
| 흩어진 행은 스레드가 직접 옮겨야 함 (3절) | 읽기를 맡는 스레드를 따로 두고 계산과 동시에 돌림 |
| 옮기는 동안 스레드와 레지스터가 묶임 (4절) | Blackwell은 스레드 대신 복사 장치가 흩어진 행을 모음 (TMA gather4) |
| 쿼리가 적으면 고정 시간이 남고, 모은 뒤 읽으면 KV를 여러 번 옮김 (5절) | 숨기지 못함 |

GPU는 메모리를 32 B 단위(섹터)로 가져오지만, 흩어 읽는 단위가 그보다 훨씬 커서 버리는 양은 작음. 단위의 뜻과 알고리즘별 크기는 [부록](#부록-흩어-읽는-단위는-섹터보다-훨씬-큼)에 있음

---

## 0. 기본 구조 — 읽기와 계산을 동시에 돌림

![읽기와 계산을 겹치는 구조](figures-claude/f04-producer-consumer.png)

- **커널은 고른 KV를 64행씩 나눠 처리함**
  - 행 1개는 토큰 1개의 KV임. 본문에서 블록은 이 64행 묶음을 뜻함 (QSA · MSA가 고르는 토큰 블록과 다름)
- **블록 1개에 걸리는 시간은 읽기와 계산 중 긴 쪽으로 정해짐**
  - 1 ~ 4절의 비용은 모두 읽기 쪽 일을 늘림. 그래도 읽기가 계산보다 짧으면 시간에 드러나지 않음
  - DSA는 계산 시간이 읽기 시간의 약 3.5배라서 여유가 큼 (공개 성능으로 환산한 값)

<details>
<summary>이 문서에서 쓰는 말</summary>

| 용어 | 뜻 |
|---|---|
| 쿼리 | decode 1스텝에서 사용자 요청마다 새로 계산하는 토큰 1개 |
| 인덱스 | top-k로 고른 행의 번호 |
| SM | GPU 안의 연산 묶음 (H800 132개 · B200 148개) |
| 스레드 · warp | 스레드 32개가 warp 1개로 함께 움직임. 기준 커널은 SM마다 스레드 384개를 돌림 |
| shared memory | SM 안의 작은 메모리. HBM에서 가져온 KV를 계산하기 전에 여기 둠 |
| 레지스터 | 스레드마다 따로 쓰는 가장 빠른 저장 공간 |
| 복사 장치 (TMA) | HBM의 데이터를 shared memory로 옮기는 장치. Hopper부터 있음 |
| 변환 | FP8로 저장한 KV를 행렬곱에 쓰는 BF16으로 바꾸는 일 |
| barrier | 앞 단계가 끝났음을 다음 단계에 알려 주는 표시 |

</details>

---

## 1. 주소 대기 — 다음 블록의 인덱스를 미리 읽어 둠

![top-k 인덱스 대기 — 다음 블록 인덱스를 미리 읽어 겹침](figures-claude/s05-prefetch.png)

- **KV를 읽으려면 HBM을 차례로 두 번 다녀와야 함**
  - 어떤 행을 읽을지 적은 인덱스도 HBM에 있어서, 인덱스가 와야 KV 주소를 계산할 수 있음
- **커널은 블록 n의 KV를 읽는 동안 블록 n+1의 인덱스를 미리 읽음** ([코드][s515])
  - 주소는 인덱스로 바로 계산하므로, 주소 표를 또 읽으러 가지 않음 ([코드][s538])

| **판정 — 인덱스를 기다리는 시간은 KV 읽기 뒤에 숨음.** B200의 MSA 커널도 인덱스를 미리 읽음 |
|---|

---

## 2. 읽기 요청량 — 블록의 행을 한꺼번에 요청함

![행을 한꺼번에 요청하면 HBM이 쉬지 않음](figures-claude/k07-in-flight.png)

- **행을 하나씩 기다리며 읽으면 HBM이 대부분 쉼**
  - 읽기 요청을 보내고 데이터를 받기까지 걸리는 시간(수백 ns)이, HBM이 행 1개를 보내는 시간보다 훨씬 김
  - sparse는 행마다 따로 요청해야 해서, 이어진 KV를 크게 묶어 요청하는 dense보다 요청이 모자라기 쉬움
- **커널은 블록의 행을 기다리지 않고 모두 요청함**
  - 인덱스를 미리 읽어 두었기 때문에(1절) 블록의 주소를 이미 다 알고 있음
  - 공개된 DSA · CSA · MSA 커널은 모두 HBM이 쉬지 않을 만큼 많이 요청함

<details>
<summary>필요한 요청량 · 공개 실측</summary>

![SM마다 미리 보내 두는 읽기 양 — 공개 커널은 모두 필요량보다 많음](figures-claude/k01-buffer-need.png)

- 요청이 모자라면 대역폭을 다 쓰지 못함. 흩어진 행을 읽는 embedding 조회는 A100에서 HBM 대역폭의 16.5%만 썼고, 스레드 수를 조정하고 행을 미리 요청하자 35%로 늘어남 ([Jain 외][jain])
- 요청이 충분하면 스펙에 가까워짐. QSA 커널은 B200에서 HBM 대역폭의 약 85%로 읽음 (쿼리 64개 · 256개의 [공개 실측][pr51976]에서 고정 시간을 빼고 계산한 값)

</details>

| **판정 — 흩어 읽어도 읽기 요청이 모자라지 않음.** 쿼리가 적어서 읽을 KV 자체가 적은 경우는 5절에서 다룸 |
|---|

---

## 3. KV를 옮기는 방법 — 읽기를 맡는 스레드를 따로 둠

![HBM에서 shared memory로 옮기는 세 가지 방법 — 스레드 · TMA 타일 복사 · TMA gather4](figures-claude/k03-copy-three-ways.png)

- **Hopper에서는 흩어진 행을 스레드가 직접 옮겨야 함**
  - dense는 KV가 이어져 있어서 복사 장치(TMA)가 큰 타일을 통째로 옮김
  - Hopper의 복사 장치는 명령 1개로 규칙적으로 놓인 타일만 옮길 수 있음. 위치가 제각각인 행은 스레드가 주소를 계산해 읽으므로 명령이 늘어남
- **커널은 읽기를 맡는 스레드를 따로 두고 계산과 동시에 돌림**
  - 기준 커널은 스레드의 3분의 1이 KV 읽기와 FP8 → BF16 변환을 맡음 ([코드][s456])
  - 읽기가 병목인 일반 decode에서도, 토큰마다 흩어 읽을 때와 이어 읽을 때의 속도 차이가 1% 이내임 ([FlashInfer][flashinfer])

| **판정 — Hopper의 decode에서는 스레드가 직접 옮겨도 거의 느려지지 않음** |
|---|

---

## 4. Blackwell의 gather4 — 흩어진 행을 스레드 대신 복사 장치가 모음

- **스레드가 옮기는 방법이 늘 통하는 것은 아님**
  - Hopper의 prefill에서는 스레드로 흩어 읽는 쪽이 복사 장치로 읽는 dense보다 약 10% 느림 ([FlashInfer][flashinfer])
  - B200은 HBM이 더 빨라서, HBM을 다 쓰려면 스레드가 같은 시간에 더 많이 옮겨야 함
- **Blackwell은 이 일을 복사 장치에 넘김**
  - 복사 장치에 gather4 기능이 더해져, 명령 1개로 흩어진 4행을 옮김 (3절 그림의 오른쪽)
  - FlashMLA · [cuDNN][cudnn2750] · [FlashInfer][fi6536]의 B200용 DSA 커널이 모두 이 기능을 씀

### 4.1 기존 방식의 비효율 — 읽는 동안 스레드와 레지스터가 묶임

![스레드가 흩어진 행을 직접 읽을 때 — 행 1개에 스레드 4개가 묶임](figures-claude/k04-thread-read-cost.png)

- **같은 주소를 여러 번 계산함**
  - 스레드 1개는 한 번에 16 B만 읽음. 그래서 스레드 4개가 행 1개를 나눠 맡고, 같은 행의 주소를 각자 계산함
- **레지스터가 묶임**
  - 스레드는 값이 올 때까지 받을 레지스터를 비워 둬야 함. HBM이 빠를수록 미리 요청할 양이 늘어서, 묶이는 레지스터도 늘어남
- **변환이 읽기를 기다림**
  - 같은 스레드가 읽기와 변환을 함께 맡아서, 값이 와야 변환을 시작함. 변환은 H800에서 행렬곱보다 오래 걸리는 단계라, 읽기까지 기다리면 더 길어짐 ([설계 문서][fm-sparse-doc])

### 4.2 gather4의 동작 — 스레드는 행 번호만 적어 보냄

![gather4 — 행 번호 4개를 받아 흩어진 4행을 명령 1개로 옮김](figures-claude/k05-gather4.png)

- **스레드에 남는 일은 행 번호를 적어 보내는 것뿐임** ([코드][bw583])
- **주소 계산부터 도착 확인까지는 모두 복사 장치가 맡음** ([gather4][ptx] · [TMA][cudatma])

### 4.3 최적화된 것 — 읽기와 변환이 나뉘어 세 단계가 동시에 돎

| | 스레드가 직접 읽음 | gather4 |
|---|---|---|
| 주소 계산 | 스레드 4개가 같은 주소를 각자 계산함 | 복사 장치가 행 번호로 계산함 |
| 값을 기다리는 곳 | 스레드의 레지스터 | shared memory |
| 변환을 맡은 스레드가 하는 일 | 읽기와 변환 | 변환만 |
| 동시에 도는 단계 | 2개 (읽기 + 변환 · 계산) | 3개 (읽기 · 변환 · 계산) |

![읽기와 변환이 나뉘어, 겹쳐 도는 단계가 2개에서 3개로 늘어남](figures-claude/k06-gather4-overlap.png)

- **읽기는 가장 긴 단계가 아니면 시간에 드러나지 않음**
  - 스레드가 직접 읽을 때는 읽기가 짧아도 변환 시간에 더해졌음
- **대신 shared memory를 더 씀**
  - 변환하기 전의 값을 둘 자리가 따로 필요함

<details>
<summary>명령 수 · 코드 위치 (FlashMLA B200 커널 · DSA 형식 · SM 1개)</summary>

| KV 64행을 옮길 때 | 스레드 방식 (`fd249aa` · 2025-09) | gather4 (`ba89a34` · 2026-09) |
|---|---|---|
| 스레드가 주소를 계산하는 횟수 | 256번 | 행 번호만 64번 |
| 읽기 명령 | 88번 | 50번 (gather4 48번 · scale 2번) |
| 읽기를 맡는 스레드 | 128개 (변환도 함께 맡음) | 34개 (gather4 명령 2개 · 행 번호와 scale 32개) |
| 변환하기 전의 값을 두는 곳 | 레지스터 (스레드마다 35 ~ 63개) | shared memory 64 KB |
| 코드 | [읽기와 변환][bwold] | [값][bwissue] · [위치 정보(RoPE)][bwrope] · [행 번호][bwrow] · [변환][bwcvt] |

- 위 그림은 단순화한 것임. 스레드 방식에서도 warp마다 도착 시점이 달라서 읽기와 변환이 조금은 겹침
- 읽기 명령은 warp 1개가 내는 명령을 1번으로 셈
- 스레드가 읽는 방법에는 비동기 복사(cp.async)도 있음. 값이 shared memory로 바로 가서 레지스터는 덜 묶이지만, 스레드가 16 B마다 주소를 정해 요청하는 것은 같음
- B200에서 비동기 복사는 한 번에 보내 둔 양이 8 KiB를 넘으면 왕복 시간이 거의 2배로 늘어남. 복사 장치는 스레드 1 ~ 4개만 명령을 내도 128 KiB까지 처리량이 계속 늘어남 ([SemiAnalysis][semi])
- Hopper에서 행마다 복사 장치 명령을 따로 낼 수도 있지만, 명령이 행 수만큼 필요함. FlashMLA와 FlashInfer는 스레드가 읽는 쪽을 택함
- 스레드마다 묶이는 레지스터 수는, HBM이 쉬지 않게 하는 데 필요한 요청량(2절)을 스레드 128개로 나눠 계산한 값임

</details>

### 4.4 그대로 남는 것 — HBM이 하는 일은 같음

- **흩어진 위치와 읽는 양은 바뀌지 않음**
  - 4행은 여전히 HBM의 서로 다른 네 곳에 있어서 HBM 효율은 같다고 봄 (구조를 보고 판단한 것이고 공개 실측은 없음)
  - 왕복 시간도 줄지 않아서, 인덱스를 미리 읽고(1절) 한꺼번에 요청하는(2절) 방법은 계속 필요함
- **gather4만의 효과는 공개된 수치가 없음**
  - FlashMLA의 B200 성능은 1년 사이 2배가 됐지만, 변환 명령과 행렬곱 방식도 함께 바뀜 ([이전][readme-old] · [이후][readme-now])

| **판정 — gather4는 HBM을 빠르게 하는 기능이 아니라, 흩어 읽기에 묶이던 스레드와 레지스터를 풀어 주는 기능임.** 시뮬레이터에서는 HBM 효율을 올리지 않고, 블록 시간을 읽기 · 변환 · 계산 중 가장 긴 쪽으로 둠 |
|---|

---

## 5. 숨기지 못하는 것 — 고정 시간과, 모은 뒤 읽는 구현

### 5.1 쿼리가 적을 때 — 여러 SM이 나눠 읽어도 고정 시간은 남음

![쿼리가 적을 때 — 쿼리 1개의 KV를 여러 SM이 나눠 읽음 (split-KV)](figures-claude/k02-split-kv.png)

- **쿼리 1개를 SM 1개가 맡으면 HBM을 다 쓰지 못함**
  - SM 1개가 보낼 수 있는 읽기 요청에는 한계가 있고, 나머지 SM은 쉼
- **커널은 쿼리 1개의 KV를 여러 SM에 나눠 맡김** ([AMD 커널][aiter])
  - 읽기 요청은 충분해지지만, 커널을 실행하고 결과를 합치는 고정 시간은 남음
  - 쿼리가 적을 때 효율이 낮게 보이는 원인은 흩어 읽기가 아니라 이 고정 시간임

### 5.2 모은 뒤 읽는 구현 — 비용을 숨기지 않고 늘림

- **고른 KV를 새 버퍼에 이어 붙인 뒤 dense 커널로 읽는 구현이 있음**
  - 흩어 읽기를 피하려는 방법이지만, KV가 HBM을 세 번 거침 (읽기 · 쓰기 · 다시 읽기)
  - SGLang이 Blackwell에서 QSA를 돌리는 기본 경로가 이 방식임. 직접 읽는 커널을 쓸 때보다 decode 1스텝이 13% 길어짐 (B300 · 쿼리 256개 · [PR #51976][pr51976])
- **흩어진 행을 직접 읽는 커널로 바꾸면 없어지는 비용임**

| **판정 — 남는 비용은 흩어 읽기 자체가 아니라 고정 시간과 구현 방식에서 옴.** 시뮬레이터에서는 커널 수 · 커널마다 드는 고정 시간 · 복사 여부를 입력값으로 둠 |
|---|

---

## 부록. 흩어 읽는 단위는 섹터보다 훨씬 큼

| **핵심 — 흩어 읽는 단위(비연속 읽기 단위)는 알고리즘이 고른 것 1개가 메모리에 이어져 있는 크기임.** 토큰을 고르는 DSA · CSA는 토큰(압축 엔트리) 1개, 블록을 고르는 QSA · MSA · MSA2는 블록 1개이고, KV cache 페이지가 아님. FP8 · FP4로 줄인 크기로 계산해도 가장 작은 단위가 288 B로 섹터(32 B)의 9배임 |
|---|

### 단위의 뜻 — 고른 것 1개를 이어서 읽음

![흩어 읽는 단위 — 고른 것 1개가 메모리에 이어져 있는 크기](figures-claude/k08-read-unit.png)

- **섹터는 GPU가 HBM에서 가져오는 가장 작은 크기임** ([용어][nsight] · [접근 단위][cudabp])
  - 4 B만 필요해도 32 B를 가져옴. 그래서 작은 값을 여기저기서 읽으면 가져온 양을 대부분 버림
- **sparse attention은 고른 행이나 블록 1개를 처음부터 끝까지 이어서 읽음**
  - 가운데 섹터는 모두 쓰고 양 끝에서만 일부를 버림. 그래서 이어진 크기가 클수록 버리는 비율이 작아짐

단위라고 부르는 것이 여러 가지라서 아래 표로 구분함

| 이름 | 뜻 | 흩어 읽는 단위와의 관계 |
|---|---|---|
| **고르는 단위** | 알고리즘이 top-k로 고르는 것 1개 (토큰 · 압축 엔트리 · 블록) | 이것 1개가 이어져 있는 크기가 흩어 읽는 단위임 |
| **KV cache 페이지** | 서빙 엔진이 KV 자리를 나눠 주는 단위 (예: 64토큰) | 다름. 페이지 안에서 고른 행만 읽음 (MSA의 공개 커널은 예외로, 블록 1개가 페이지 1개임) |
| **본문의 블록** | 커널이 한 번에 처리하는 64행 | 다름. 64행은 서로 흩어져 있음 |
| **읽기 명령 1개** | 스레드 1개가 한 번에 읽는 16 B | 다름. 이웃한 스레드의 요청이 합쳐져 섹터를 채움 ([NVIDIA 문서][cudabp]) |
| **HBM row** | HBM이 한 번에 여는 줄 (약 1 KB · HBM page라고도 함) | 다름. 버리는 양이 아니라 읽는 속도에 영향을 줌 |

### 단위의 크기 — 정밀도를 낮춰도 섹터 9개 이상임

![알고리즘별 흩어 읽는 단위 1개의 크기 — 가장 작은 CSA도 섹터 9개](figures-claude/k09-unit-sizes.png)

| 알고리즘 (모델) | 흩어 읽는 단위 1개 | FP8 | FP4 | 버리는 비율 |
|---|---|---|---|---|
| **DSA** (DeepSeek-V3.2) | 토큰 1개의 KV | 656 B (섹터 20.5개) | — | 2.4% |
| **CSA** (DeepSeek-V4.1) | 압축 엔트리 1개의 KV (토큰 4개를 합친 것) | 528 B (16.5개) | 288 B (9개) | FP8 2.9% · FP4 0% |
| **QSA** (Qwen3.8) | 4토큰 블록의 K 또는 V | 1 KiB (32개) | 512 B (16개) | 0% |
| **MSA2** (MiniMax-M4) | 16토큰 블록 (K와 V가 같은 값) | 4 KiB (128개) | — | 0% |
| **MSA** (MiniMax-M3) | 128토큰 블록의 K 또는 V | 16 KiB (512개) | 8 KiB (256개) | 0% |

<sub>QSA와 MSA는 KV head 1개 기준 · 버리는 비율 = 가져온 섹터에서 쓰지 않는 바이트의 비율 · — = 공개된 형식 없음</sub>

- **정밀도를 낮춰도 단위가 큰 이유는 한 번에 이어지는 값이 많기 때문임**
  - DSA · CSA는 모든 head가 같은 행을 함께 써서, 토큰 1개에 값이 512개 이상 이어져 있음
  - QSA · MSA · MSA2는 토큰 1개의 값은 더 적지만, 토큰 4 ~ 128개를 붙여서 읽음
- **head마다 토큰을 1개씩 따로 고르면 단위가 작아질 수 있음**
  - 값 128개를 FP4로 읽으면 64 B로 섹터 2개임. 위의 알고리즘 중에 이렇게 읽는 것은 없음

### 남는 손해 — 섹터보다 커도 이어 읽기만큼 빠르지는 않음

- **흩어진 단위마다 HBM에서 새 row를 열어야 함**
  - 단위가 클수록 row를 한 번 열어 많이 읽으므로 손해가 작아짐
  - A100에서 무작위로 읽으면 256 B 단위는 스펙 대역폭의 74%, 512 B 단위는 84%가 나옴 ([Walker][walker])
- **미리 가져오기 힌트 때문에 필요 없는 섹터도 읽을 수 있음**
  - 기준 커널은 읽기 명령에 256 B까지 L2 캐시로 미리 가져오라는 힌트를 붙임 ([코드][hint]). GPU가 힌트를 그대로 따르면 DSA는 필요한 양보다 27%를 더 가져옴 (계산값 · 실측 없음)
  - DSA는 계산이 더 길어서 시간에는 드러나지 않음. B200의 gather4 명령에는 이런 힌트가 없음

<details>
<summary>크기 계산 · 출처</summary>

| 알고리즘 | 계산 | 출처 |
|---|---|---|
| DSA | FP8 값 512 B + scale 16 B + 위치 정보(RoPE · BF16) 128 B = 656 B | [FlashMLA README][fmt-dsa] |
| CSA | FP8: 값 512 B + scale 16 B = 528 B · FP4: 값 256 B + scale 32 B = 288 B | [FlashMLA README][fmt-csa] |
| QSA | 4토큰 × 256차원 = FP8 1 KiB · FP4 512 B | [SGLang 커널][fmt-qsa] · [KV 저장 코드][fmt-qsa-pool] |
| MSA2 | 16토큰 × 256차원 = FP8 4 KiB (SSD 페이지 1개에 맞춘 크기) | [MSA2 논문][msa2] 3.3.1절 |
| MSA | 128토큰 × 128차원 = FP8 16 KiB · FP4 8 KiB | [MSA 커널 README][fmt-msa] |

- DSA의 행은 섹터 20.5개라 늘 섹터 21개(672 B)에 걸치고 16 B를 버림. CSA의 FP8 행은 17개(544 B)에 걸치고 16 B를 버림
- QSA와 MSA의 FP4 scale은 값과 따로 저장함. 블록 1개에 64 B와 1 KiB라 섹터를 꽉 채움
- QSA는 GPU 1개가 KV head 1개를 맡는 배치 기준임. KV head가 더 많아도 나란히 저장하고 함께 고르므로 단위가 작아지지 않음
- BF16으로 저장하면 단위가 더 커짐 (QSA 2 KiB · MSA 32 KiB)
- DSA를 위치 정보까지 FP8로 저장하는 형식(FlashInfer)은 576 B로 섹터 18개임 ([PR #6536][fi6536])
- 블록 단위로 고르는 다른 알고리즘도 큼. [NSA][nsa]는 64토큰, [MoBA][moba]는 512토큰 이상을 한 블록으로 고름
- 27%는 행 1개가 걸치는 256 B · 128 B 조각을 통째로 가져온다고 보고 계산한 값임 (`python make_hiding_figures.py nums`)

</details>

---

<details>
<summary>출처</summary>

| 출처 | 쓴 곳 |
|---|---|
| FlashMLA `ba89a34` — [H800 커널][sp] · [B200 커널][bw583] · [설계 문서][fm-sparse-doc] | 0 ~ 4절 · 부록 |
| FlashMLA `fd249aa` — [첫 B200 커널][bwold] | 4절의 스레드 방식 |
| [PTX ISA][ptx] · [CUDA 프로그래밍 가이드][cudatma] | gather4와 TMA의 정의 |
| [SemiAnalysis B200 실측][semi] | 스레드가 요청하는 복사와 TMA의 비교 |
| [FlashInfer (MLSys 2025)][flashinfer] · [Jain 외 (MICRO 2024)][jain] | 흩어 읽기의 decode · prefill 실측, embedding 조회 실측 |
| [AMD aiter PR #6670][aiter] · [SGLang PR #51976][pr51976] | split-KV · 고정 시간 · 모은 뒤 읽는 구현 |
| [Nsight Compute 문서][nsight] · [CUDA Best Practices][cudabp] · [Walker 2024][walker] | 섹터의 정의 · 요청 합치기 · 무작위 읽기 실측 |
| B200 커널 코드 — [CSA][csa-buf] · [MSA][msa-buf] | 2절의 SM마다 요청하는 양 |

</details>

[fm]: https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7
[fm-sparse-doc]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md
[sp]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh
[s456]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L455-L463
[s515]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L515-L520
[s538]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L538-L547
[hint]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L584
[bw583]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm100/decode/sparse/head64/kernel.cuh#L583-L590
[bwissue]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm100/decode/sparse/head64/kernel.cuh#L568-L597
[bwrope]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm100/decode/sparse/head64/kernel.cuh#L598-L636
[bwrow]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm100/decode/sparse/head64/kernel.cuh#L637-L756
[bwcvt]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm100/decode/sparse/head64/kernel.cuh#L760-L797
[bwold]: https://github.com/deepseek-ai/FlashMLA/blob/fd249aacce56327affecd16f89e035b12691974f/csrc/sm100/decode/sparse_fp8/splitkv_mla.cu#L183-L258
[readme-old]: https://github.com/deepseek-ai/FlashMLA/blob/fd249aacce56327affecd16f89e035b12691974f/README.md?plain=1#L36
[readme-now]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md?plain=1#L36
[fmt-dsa]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md?plain=1#L131-L134
[fmt-csa]: https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md?plain=1#L146-L149
[fmt-qsa]: https://github.com/sgl-project/sglang/blob/9aa213f253d3f42eff25e8ec9580fda03e8fe3a1/python/sglang/kernels/ops/attention/qsa_fp4_sparse_decode.py#L203-L205
[fmt-qsa-pool]: https://github.com/sgl-project/sglang/blob/9aa213f253d3f42eff25e8ec9580fda03e8fe3a1/python/sglang/srt/mem_cache/qsa_kv_pool.py#L78-L79
[fmt-msa]: https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/inference/msa_v1/attention/decode/q8kv4/README.md?plain=1#L52-L64
[csa-buf]: https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L48-L49
[msa-buf]: https://github.com/MiniMax-AI/MSA/blob/0fb4f84eba9a36a244f8952d6d89dbc33085c121/inference/msa_v1/attention/decode/q8kv4/csrc/include/sm100/common/sm100_fmha_q8kv4_traits.hpp#L50-L56
[msa2]: https://arxiv.org/abs/2612.07395
[nsa]: https://arxiv.org/abs/2502.11089
[moba]: https://arxiv.org/abs/2502.13189
[ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensor-tiled-scatter4-gather4-modes
[cudatma]: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html
[nsight]: https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html
[cudabp]: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory
[semi]: https://newsletter.semianalysis.com/p/dissecting-nvidia-blackwell-tensor
[cudnn2750]: https://github.com/NVIDIA/cudnn-frontend/pull/2750
[fi6536]: https://github.com/flashinfer-ai/flashinfer/pull/6536
[flashinfer]: https://arxiv.org/abs/2501.01005
[jain]: https://arxiv.org/abs/2410.22249
[walker]: https://arxiv.org/abs/2405.11425
[aiter]: https://github.com/ROCm/aiter/pull/6670
[pr51976]: https://github.com/sgl-project/sglang/pull/51976
