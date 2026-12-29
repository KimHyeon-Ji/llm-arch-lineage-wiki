# Sparse attention 커널이 흩어 읽기 비용을 숨기는 방법

<sub>기준: FlashMLA FP8 sparse decode 커널 (DSA · H800 · 커밋 [`ba89a34`][fm]) · 4절: 같은 저장소의 B200 커널 · 다른 커널: CSA · MSA (B200) · QSA (B200 · MI355X) · 근거: 커널 코드 · 설계 문서 · 공개 실측 (직접 GPU 실측 없음) · 그림: [make_hiding_figures.py](figures-claude/make_hiding_figures.py) 외 · 2026-12-29</sub>

| **핵심 — 흩어 읽기 때문에 생기는 비용은 있지만, 모두 "읽기와 계산을 동시에 돌리는" 커널 구조 위에서 숨겨짐.** Blackwell에서는 흩어진 행을 모으는 일도 스레드 대신 복사 장치(gather4)가 맡음. 숨기지 못하는 것은 요청이 적을 때의 고정 시간과, 고른 KV를 모은 뒤 읽는 구현뿐임 |
|---|

| 흩어 읽기 때문에 생기는 비용 | 커널이 숨기는 방법 | 결과 |
|---|---|---|
| **주소 대기** (1절) | 다음 블록의 인덱스를 미리 읽어 둠 | KV 읽기 뒤에 숨음 |
| **동시 요청량** (2절) | 블록의 행을 한꺼번에 요청하고, 버퍼를 필요량보다 크게 잡음 | 공개 커널 모두 필요량의 1.1 ~ 4배 |
| **KV를 옮기는 방법** (3절) | 읽기 전담 warpgroup이 계산과 동시에 돎 | decode 속도 차이 1% 이내 |
| **읽기에 묶이는 스레드** (4절) | Blackwell은 복사 장치가 흩어진 행을 4개씩 모음 (gather4) | 스레드는 변환만 하고, 읽기 · 변환 · 계산이 동시에 돎 |
| **숨기지 못하는 것** (5절) | 요청이 적으면 split-KV로 SM을 채우지만 고정 시간이 남음. 모은 뒤 읽는 구현은 비용을 오히려 늘림 | 커널 1번에 약 12 ~ 19 µs · 1스텝 +13% |

---

## 0. 기본 구조 — 읽기와 계산을 나눠 동시에 돌림

![읽기와 계산을 겹치는 구조](figures-claude/f04-producer-consumer.png)

- **블록 단위로 나눠 처리:** 고른 KV 2,048행을 64행씩 블록 32개로 나눔. 읽기 담당 warp가 다음 블록을 버퍼에 채우는 동안, 계산 담당 warp는 이미 채워진 버퍼를 계산함 (버퍼 2개를 번갈아 씀)
- **블록 1개의 시간 = 읽기와 계산 중 긴 쪽:** 짧은 쪽은 긴 쪽 뒤에 숨음
- **1 ~ 3절의 비용은 모두 읽기 쪽 일이 늘어나는 것임:** 그래서 읽기 쪽이 계산보다 짧으면 드러나지 않음. DSA는 계산이 읽기의 약 3.5배임

<details>
<summary>용어 · 기준 커널의 실제 구성</summary>

| 용어 | 뜻 |
|---|---|
| SM | GPU 안의 연산 묶음 (H800 132개 · B200 148개). 커널은 SM마다 CTA를 올려 돌림 |
| CTA | SM 1개에서 함께 도는 스레드 묶음. 기준 커널은 CTA 1개 = 스레드 384개 |
| warp · warpgroup | 스레드 32개 = warp, warp 4개(스레드 128개) = warpgroup. 같은 일을 맡는 단위 |
| shared memory | SM 안의 작은 메모리. HBM에서 가져온 KV를 계산 전에 여기 둠 |
| HBM 왕복 시간 | 읽기 요청을 보내고 데이터가 돌아올 때까지의 시간. 수백 ns (A100 약 331 ns) |
| 레지스터 | 스레드마다 따로 쓰는 가장 빠른 저장 공간. 1개 = 4 B |
| TMA | Hopper부터 있는 복사 장치. 명령 몇 개로 큰 타일을 HBM → shared memory로 옮김 |
| barrier | 앞 단계가 끝났는지 세어, 다음 단계가 시작해도 되는지 알려 주는 표시 |

![커널 구성 — CTA 2개가 한 쌍, CTA마다 warpgroup 3개](figures-claude/f06-cta-roles.png)

- **역할 분담:** CTA마다 warpgroup 1개(WG2)가 인덱스 읽기 · KV 읽기 · FP8 → BF16 변환을 맡고, 2개(WG0 · WG1)가 계산을 맡음 ([config.h][cfg] · [코드 L455–L463][s456])
- **CTA 2개가 한 쌍:** head 128개를 64개씩 나눠 맡고, 블록의 64행을 32행씩 나눠 읽어 변환한 뒤 서로 건넴

</details>

---

## 1. 주소 대기 — 다음 블록의 인덱스를 미리 읽어 둠

- **비용:** 읽을 KV의 번호(top-k 인덱스)도 HBM에 있음. 블록마다 "인덱스 읽기 → 주소 계산 → KV 읽기"로 HBM을 두 번 차례로 다녀와서, 그대로 두면 KV 읽기가 블록마다 끊김

![top-k 인덱스 대기 — 다음 블록 인덱스를 미리 읽어 겹침](figures-claude/s05-prefetch.png)

- **숨기는 방법:** 블록 n의 KV를 읽는 동안 블록 n+1의 인덱스를 미리 읽어 둠 ([코드 L515–L520][s515]). 주소는 인덱스에서 곱셈 · 나눗셈으로 바로 나와, 주소 표를 따로 읽지 않음 ([코드 L538–L545][s538])
- **안 하면:** 같은 구조인 embedding 조회는 HBM 대역폭의 16.5%만 썼고, 인덱스를 미리 읽자 35%가 됨 (A100 · [Jain 외][jain])

| **판정 — 인덱스 대기가 KV 읽기 뒤에 숨음.** MSA 커널도 인덱스를 미리 읽음 |
|---|

---

## 2. 동시 요청량 — 블록의 행을 한꺼번에 요청해 HBM을 쉬지 않게 함

- **비용:** 요청 1개가 HBM을 다녀오는 데 수백 ns가 걸려서, 그동안 보내 둔 요청이 적으면 HBM이 쉼. sparse는 행마다 따로 요청하고 주소를 알아야 보낼 수 있어서, 요청이 모자랄 수 있음

![대역폭 = 나가 있는 요청의 양 ÷ 왕복 시간](figures-claude/h05-in-flight.png)

- **원리:** 대역폭 = 보내 둔 요청량 ÷ 왕복 시간. HBM을 스펙만큼 쓰려면 SM마다 늘 보내 둬야 하는 양이 있음 (H800 8 ~ 15 KB · B200 18 ~ 32 KB)
- **숨기는 방법:** 1절 덕분에 블록의 주소를 미리 다 알아서, 블록의 행을 기다리지 않고 연달아 요청함. 버퍼도 필요량보다 크게 잡음

![SM마다 미리 보내 두는 읽기 양 — 공개 커널은 모두 필요량보다 많음](figures-claude/k01-buffer-need.png)

| **판정 — 요청이 모자라지 않음.** 공개 커널은 모두 SM마다 필요량의 1.1 ~ 4배를 보내 둠. 쿼리가 많으면 실제 효율도 같은 크기의 무작위 읽기 실험에 가까움 (QSA 커널 85% · 실험 84%) |
|---|

---

## 3. KV를 옮기는 방법 — 읽기 전담 warpgroup이 계산과 동시에 돎

- **비용:** dense는 복사 장치(TMA)가 이어진 타일을 명령 9개로 통째로 옮김 ([코드 L27–L49][dn27]). Hopper의 TMA는 간격이 일정한 사각 타일만 옮겨서, 흩어진 행은 스레드 128개가 행마다 주소를 계산해 직접 읽고 FP8 → BF16 변환까지 함. 명령이 44번으로 늘어남 ([코드 L576–L623][s576])

![KV를 옮기는 방법 — dense는 복사 장치(TMA), sparse는 스레드가 직접](figures-claude/s06-copy.png)

- **숨기는 방법:** 늘어난 일을 읽기 전담 warpgroup이 맡고, 계산 warpgroup 2개와 동시에 돎 (0절 구조). 계산 쪽이 긴 DSA에서는 늘어난 명령이 드러나지 않음
- **다음 세대:** Blackwell의 TMA에는 흩어진 행을 모으는 기능(gather4)이 더해져, 스레드가 읽지 않아도 됨 (4절)
- **결과:** 다른 커널(FlashInfer)에서도 토큰 단위로 흩어 읽을 때 decode 속도 차이가 1% 이내임 ([FlashInfer][flashinfer])

| **판정 — 늘어난 명령은 계산 뒤에 숨음.** 참고로 기준 커널의 실제 병목은 읽기가 아니라 FP8 → BF16 변환(계산 쪽)이었고, 변환을 CTA 2개가 나눠 맡아 250 → 410 TFLOPS가 됨 ([설계 문서][fm-sparse-doc]) |
|---|

---

## 4. Blackwell의 gather4 — 흩어진 행을 스레드 대신 복사 장치가 모음

- **요점:** Hopper까지는 흩어진 KV 행을 스레드가 직접 읽음. Blackwell은 복사 장치(TMA)에 흩어진 행을 모으는 기능(gather4)을 더해, 읽는 일을 스레드에서 떼어 냄

### 4.1 기본 개념 — KV 행을 옮기는 세 가지 방법

- **옮기는 단위:** KV 행은 토큰 1개의 KV임. DSA는 656 B이고, FP8 값 512 B · 변환에 쓰는 scale 16 B · 위치 정보(RoPE) 128 B로 이루어짐. 커널은 블록마다 고른 64행을 HBM에서 shared memory로 옮긴 뒤 계산함
- **행 1개를 옮기는 순서:** 주소 계산 → 읽기 요청 → 도착 대기 → shared memory에 놓기. 이 일을 누가 맡는지에 따라 방법이 세 가지임

![HBM에서 shared memory로 옮기는 세 가지 방법 — 스레드 · TMA 타일 복사 · TMA gather4](figures-claude/k03-copy-three-ways.png)

- **스레드가 직접 읽음:** 스레드마다 주소를 따로 정하므로 흩어진 행도 읽음. 대신 모든 단계를 스레드가 맡고, 값은 스레드의 레지스터를 거침
- **TMA 타일 복사:** 스레드 1개가 명령을 내면 나머지는 복사 장치가 처리함. 명령 1개가 이어진 타일 1개를 옮기므로, 흩어진 행을 묶어 옮기지는 못함
- **TMA gather4:** 명령 1개에 행 번호 4개를 적으면, 복사 장치가 흩어진 4행을 모아 shared memory에 나란히 놓음 ([PTX 문서][ptx])

### 4.2 기존 방식의 비효율 — 흩어진 행을 읽는 동안 스레드와 레지스터가 묶임

- **대상:** Hopper 커널과 FlashMLA의 첫 B200 커널은 스레드가 직접 읽음 ([코드][bwold]). 이 비용은 Hopper decode에서는 계산 뒤에 숨지만(3절), HBM이 더 빠른 B200에서는 드러나기 쉬움

![스레드가 흩어진 행을 직접 읽을 때 — 행 1개에 스레드 4개가 묶임](figures-claude/k04-thread-read-cost.png)

- **주소 계산이 겹침:** 스레드는 한 번에 16 B씩 읽음. 그래서 스레드 4개가 행 1개를 나눠 맡고, 같은 행의 주소를 네 번 계산함
- **레지스터가 묶임:** 읽기를 요청하면 값이 올 때까지(수백 ns) 받을 레지스터를 비워 둬야 함. HBM이 빠를수록 미리 요청할 양이 늘어서, 스레드 1개에 묶이는 레지스터가 H800 16 ~ 30개에서 B200 35 ~ 63개로 늘어남 (2절의 필요량으로 계산한 값)
- **변환이 읽기를 기다림:** 같은 스레드가 읽기와 FP8 → BF16 변환을 함께 맡아서, 값이 와야 변환을 시작함. 변환이 병목이던 커널(3절)에서는 이 기다림이 블록 시간에 더해짐
- **B200 실측:** 스레드가 요청하는 복사는 보내 둔 양이 8 KiB를 넘으면 왕복 시간이 약 600 ns에서 거의 2배로 늘어남. 요청하는 스레드가 많아져 warp가 멈추기 때문임 ([SemiAnalysis][semi]). B200에 필요한 양(18 ~ 32 KB)은 이 구간에 들어감
- **H100 실측:** prefill에서 스레드로 흩어 읽으면, TMA로 읽는 dense보다 약 10% 느림 ([FlashInfer][flashinfer])

### 4.3 gather4의 동작 — 행 번호 4개로 흩어진 4행을 모음

![gather4 — 행 번호 4개를 받아 흩어진 4행을 명령 1개로 옮김](figures-claude/k05-gather4.png)

- **스레드가 하는 일:** top-k 인덱스를 행 번호로 바꾸고, 4개씩 묶어 명령을 냄. 명령을 낸 스레드는 도착을 기다리지 않고 다음 명령으로 넘어감 ([코드][bw583])
- **복사 장치가 하는 일:** 행 번호로 주소를 계산해 4행을 읽고, 값을 shared memory에 바로 놓음. 블록이 다 도착하면 barrier가 변환 스레드에 알림
- **빈 자리:** 고른 토큰이 64개보다 적으면 남는 자리의 행 번호를 −1로 적음. 복사 장치가 그 행을 0으로 채우므로, 커널은 늘 같은 크기의 블록을 처리함

### 4.4 최적화된 것 — 읽기와 변환이 나뉘어, 읽기 · 변환 · 계산이 동시에 돎

| 기존 방식의 비효율 | gather4에서 바뀐 점 | KV 64행(블록 1개)을 옮길 때 |
|---|---|---|
| 스레드 4개가 같은 행의 주소를 각자 계산함 | 복사 장치가 행 번호로 주소를 계산함 | 스레드의 주소 계산 256번 → 행 번호 계산 64번 |
| 스레드마다 16 B씩 나눠 요청함 | 명령 1개가 흩어진 4행을 요청함 | 읽기 명령 88번 → 50번 · 이 중 gather4 48번을 스레드 2개가 냄 |
| 값이 올 때까지 레지스터가 묶임 | 값이 shared memory로 바로 감 | KV 값을 기다리는 레지스터가 없어짐 · 대신 shared memory 64 KB를 더 씀 |
| 같은 스레드가 읽기와 변환을 함께 맡음 | 읽기는 복사 장치가, 변환은 스레드가 맡음 | 동시에 도는 단계 2개 → 3개 |

![읽기와 변환이 나뉘어, 겹쳐 도는 단계가 2개에서 3개로 늘어남](figures-claude/k06-gather4-overlap.png)

- **블록 1개의 시간:** "읽기 + 변환"과 계산 중 긴 쪽에서, 읽기 · 변환 · 계산 중 가장 긴 쪽으로 바뀜. 읽기가 가장 길지 않으면 읽기 시간은 드러나지 않음
- **명령 수보다 스레드의 역할이 크게 바뀜:** 명령 수는 88번에서 50번으로 줄어드는 정도임. 읽기까지 맡던 스레드 128개는 이제 변환만 맡음

<details>
<summary>세는 방법 · 코드 위치 (FlashMLA B200 커널 · DSA 형식 · CTA 1개)</summary>

| | 스레드 방식 (`fd249aa` · 2025-09) | gather4 (`ba89a34` · 2026-09) |
|---|---|---|
| 스레드 역할 | 읽기와 변환 128개 · softmax 128개 · 행렬곱 명령 1개 | gather4 명령 2개 · 행 번호와 scale 32개 · 변환 128개 · softmax 128개 · 행렬곱 명령 1개 ([코드][bwroles]) |
| 읽기 명령 | 88번 = 8행마다 11번 (값 8 · RoPE 2 · scale 1) | 50번 = gather4 48번 (값 16 · RoPE 32) + scale 2번 |
| 코드 | [읽기와 변환][bwold] | [값 읽기][bwissue] · [RoPE 읽기][bwrope] · [행 번호][bwrow] · [변환][bwcvt] |

- **위 그림은 단순화한 것임:** 스레드 방식에서도 warp마다 도착 시점이 달라, 읽기와 변환이 조금은 겹침
- **3절의 44번과 88번:** Hopper 커널은 CTA 2개가 64행을 32행씩 나눠 읽음. CTA 1개의 44번을 64행으로 세면 88번임
- **비동기 복사(cp.async):** 스레드가 읽는 또 다른 방법임. 값이 shared memory로 바로 가서 레지스터는 덜 묶이지만, 스레드가 16 B마다 주소를 정해 요청하는 것은 같음. FlashInfer와 FlashMLA의 Hopper prefill 커널이 이 방법을 씀 ([코드][h-prefill])
- **RoPE 명령이 값보다 많은 이유:** RoPE 128 B는 변환이 필요 없어 계산용 버퍼에 바로 놓음. 이 버퍼의 모양에 맞춰 64 B씩 두 번에 나눠 옮김. KV를 모두 FP8로 저장하는 V4.1 형식은 RoPE를 따로 읽지 않아 gather4가 16번임
- **묶이는 레지스터:** 2절의 필요량(SM마다 H800 8 ~ 15 KB · B200 18 ~ 32 KB) ÷ 스레드 128개 ÷ 4 B
- **shared memory 64 KB:** 변환 전 값 512 B × 64행 × 버퍼 2개 ([코드][bwraw]). 커널 한도 227 KB의 28%임
- **Hopper에서 행마다 TMA 명령을 따로 내는 방법:** 가능하지만 64행의 값을 옮기는 데 명령이 64번 필요함 (gather4는 16번). FlashMLA와 FlashInfer의 Hopper 커널은 스레드가 읽는 쪽을 택함
- **최신 FlashMLA (`98cea92` · 2026-12):** B200에서 1,024 TFLOPS이고 gather4를 계속 씀 ([README][readme-main]). KV 형식이 V4.1용으로 바뀌어, 위 수치와 같은 조건은 아님

</details>

### 4.5 효과와 그대로 남는 것

- **효과:** FlashMLA의 B200 sparse decode가 350 TFLOPS([2025-09][readme-old])에서 700 TFLOPS([2026-09][readme-now])가 됨. 다만 앞의 값은 최적화 전 커널이고 [변환 명령][cvt] · 인덱스 미리 읽기 · 행렬곱 방식도 함께 바뀌어서, gather4만의 몫은 공개 수치로 나눌 수 없음
- **HBM 효율은 같다고 봄:** 4행은 여전히 HBM의 서로 다른 네 곳에 있고, 읽는 양도 같음 (구조에서 본 판단이며 공개 실측은 없음)
- **HBM 왕복 시간은 줄지 않음:** B200 실측에서 TMA의 왕복은 스레드가 요청하는 복사보다 오히려 긺. 대신 스레드 1 ~ 4개만으로 보내 둔 양을 128 KiB까지 늘려도 처리량이 계속 오름 ([SemiAnalysis][semi]). 인덱스를 미리 읽고(1절) 블록을 한꺼번에 요청하는(2절) 방법은 그대로 필요함
- **쓰는 곳:** FlashMLA의 DSA · CSA 커널뿐 아니라 cuDNN · FlashInfer의 B200용 DSA 커널도 gather4로 KV를 모음 ([cuDNN PR #2750][cudnn2750] · [FlashInfer PR #6536][fi6536])

| **판정 — gather4는 HBM을 빠르게 하는 기능이 아니라, 흩어 읽기에 묶이던 스레드와 레지스터를 풀어 주는 기능임.** 시뮬레이터에서는 HBM 효율을 올리지 않고, 블록 시간을 읽기 · 변환 · 계산 중 가장 긴 쪽으로 둠 |
|---|

---

## 5. 숨기지 못하는 것 — 요청이 적을 때의 고정 시간과, 모은 뒤 읽는 구현

### 5.1 요청이 적을 때 — split-KV로 SM을 채우지만 고정 시간은 남음

![요청이 적을 때 — 쿼리 1개의 KV를 여러 SM이 나눠 읽음 (split-KV)](figures-claude/k02-split-kv.png)

- **비용:** 쿼리 1개가 읽는 KV는 2 ~ 4 MB라, SM 1개로 읽으면 요청이 모자라고 나머지 SM은 쉼
- **숨기는 방법:** 쿼리 1개의 KV를 조각으로 나눠 여러 SM이 동시에 읽고(split-KV), 끝에 합치는 커널이 결과를 모음. split 수는 쿼리 수에 맞춰 정함 (MI355X 쿼리 1개 → 17개 · [AMD aiter PR #6670][aiter])
- **남는 것:** 커널 실행 · 합치기의 고정 시간이 커널 1번에 약 12 ~ 19 µs임. 요청이 적을 때 효율이 낮게 보이는 원인은 이것이고, 흩어 읽기 손실이 아님

### 5.2 모은 뒤 읽는 구현 — 숨기지 않고 비용을 늘림

- **구현:** 고른 KV를 새 버퍼에 이어 붙인 뒤 dense 커널로 읽음 (SGLang B200 기본 경로). 흩어 읽기를 피하려는 방법이지만, 고른 KV가 HBM을 3번 거침 (읽기 · 쓰기 · 다시 읽기)
- **결과:** decode 1스텝이 13% 늘어남. 흩어 읽기 손실(1스텝의 1.3%)의 약 10배임 (QSA · B200 · 요청 256개 · 문맥 32K · [SGLang PR #51976][pr51976])
- **해결:** 직접 읽는 커널로 바꾸면 없어짐. MI355X 배치 1에서 89.6 → 16.6 µs (5.4배 · [SGLang PR #45196][pr45196])

| **판정 — 구현으로 숨기지 못하는 것은 고정 시간과 구현 경로임.** 시뮬레이터에서는 흩어 읽기 손실 대신 커널 수 · 커널마다 고정 시간 · 복사 여부를 입력값으로 둠 |
|---|

---

## 출처

| 출처 | 쓴 내용 |
|---|---|
| FlashMLA 코드 `ba89a34` ([sparse decode][sp] · [config.h][cfg] · [dense decode][dn] · [Blackwell][bw583]) | 블록 64행 · 인덱스 미리 읽기 · 주소 계산 · warpgroup 역할 · 명령 9개 / 44번 · gather4 |
| FlashMLA B200 커널의 변화: `fd249aa` ([코드][bwold] · [README][readme-old]) · `ba89a34` ([README][readme-now]) · `98cea92` ([README][readme-main]) | 스레드가 읽던 방식의 명령 수 · 350 → 700 → 1,024 TFLOPS |
| [PTX ISA — gather4][ptx] · [CUDA 프로그래밍 가이드 — TMA][cudatma] | gather4의 정의와 지원 GPU (Blackwell부터) · 주소 계산을 복사 장치가 맡음 |
| [SemiAnalysis B200 실측][semi] | 스레드가 요청하는 복사와 TMA의 왕복 시간 |
| [cuDNN PR #2750][cudnn2750] · [FlashInfer PR #6536][fi6536] | gather4를 쓰는 다른 커널 |
| FlashMLA [sparse 설계 문서][fm-sparse-doc] | 변환 병목 · 250 → 410 TFLOPS |
| [FlashInfer (MLSys 2025)][flashinfer] | Hopper TMA의 한계 · 토큰 단위 흩어 읽기 decode 1% 이내 · prefill 약 10% |
| [Jain 외 (MICRO 2024)][jain] | A100 왕복 466 cycle(약 331 ns) · embedding 조회 16.5% → 35% |
| [AMD aiter PR #6670][aiter] · [SGLang PR #51976][pr51976] · [SGLang PR #45196][pr45196] | split 수 · 고정 시간 · 모은 뒤 읽는 구현 +13% · 직접 읽기 5.4배 |
| CSA · MSA 커널 코드 (B200) | SM마다 요청량: CSA 최대 128행 · MSA 9 KiB × 8단 |

[fm]: https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7
[fm-sparse-doc]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md
[sp]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh
[cfg]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/config.h#L20-L34
[s456]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L455-L463
[s515]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L515-L520
[s538]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L538-L547
[s576]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L576-L623
[dn]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh
[dn27]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L27-L49
[bw583]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm100/decode/sparse/head64/kernel.cuh#L583-L590
[bwissue]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm100/decode/sparse/head64/kernel.cuh#L568-L597
[bwrope]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm100/decode/sparse/head64/kernel.cuh#L598-L636
[bwrow]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm100/decode/sparse/head64/kernel.cuh#L637-L756
[bwcvt]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm100/decode/sparse/head64/kernel.cuh#L760-L797
[bwroles]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm100/decode/sparse/head64/config.h#L72
[bwraw]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm100/decode/sparse/head64/config.h#L198
[cvt]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm100/helpers.h#L37-L68
[bwold]: https://github.com/deepseek-ai/FlashMLA/blob/fd249aacce56327affecd16f89e035b12691974f/csrc/sm100/decode/sparse_fp8/splitkv_mla.cu#L183-L258
[h-prefill]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/prefill/sparse/phase1.cuh#L495-L513
[readme-old]: https://github.com/deepseek-ai/FlashMLA/blob/fd249aacce56327affecd16f89e035b12691974f/README.md?plain=1#L36
[readme-now]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md?plain=1#L36
[readme-main]: https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md?plain=1#L67
[ptx]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#tensor-tiled-scatter4-gather4-modes
[cudatma]: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html
[semi]: https://newsletter.semianalysis.com/p/dissecting-nvidia-blackwell-tensor
[cudnn2750]: https://github.com/NVIDIA/cudnn-frontend/pull/2750
[fi6536]: https://github.com/flashinfer-ai/flashinfer/pull/6536
[flashinfer]: https://arxiv.org/abs/2501.01005
[jain]: https://arxiv.org/abs/2410.22249
[aiter]: https://github.com/ROCm/aiter/pull/6670
[pr51976]: https://github.com/sgl-project/sglang/pull/51976
[pr45196]: https://github.com/sgl-project/sglang/pull/45196
