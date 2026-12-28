# Sparse attention 커널이 흩어 읽기 비용을 숨기는 방법

<sub>기준: FlashMLA FP8 sparse decode 커널 (DSA · H800 · 커밋 [`ba89a34`][fm]) · 다른 커널: CSA · MSA (B200) · QSA (B200 · MI355X) · 근거: 커널 코드 · 설계 문서 · 공개 실측 (직접 GPU 실측 없음) · 그림: [make_hiding_figures.py](figures-claude/make_hiding_figures.py) 외 · 2026-12-21</sub>

| **핵심 — 흩어 읽기 때문에 생기는 비용은 있지만, 모두 "읽기와 계산을 동시에 돌리는" 커널 구조 위에서 숨겨짐.** 숨기지 못하는 것은 요청이 적을 때의 고정 시간과, 고른 KV를 모은 뒤 읽는 구현뿐임 |
|---|

| 흩어 읽기 때문에 생기는 비용 | 커널이 숨기는 방법 | 결과 |
|---|---|---|
| **주소 대기** (1절) | 다음 블록의 인덱스를 미리 읽어 둠 | KV 읽기 뒤에 숨음 |
| **동시 요청량** (2절) | 블록의 행을 한꺼번에 요청하고, 버퍼를 필요량보다 크게 잡음 | 공개 커널 모두 필요량의 1.1 ~ 4배 |
| **KV를 옮기는 방법** (3절) | 읽기 전담 warpgroup이 계산과 동시에 돎. Blackwell은 흩어진 행을 모으는 TMA(gather4) | decode 속도 차이 1% 이내 |
| **숨기지 못하는 것** (4절) | 요청이 적으면 split-KV로 SM을 채우지만 고정 시간이 남음. 모은 뒤 읽는 구현은 비용을 오히려 늘림 | 커널 1번에 약 12 ~ 19 µs · 1스텝 +13% |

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
| TMA | Hopper부터 있는 복사 장치. 명령 몇 개로 큰 타일을 HBM → shared memory로 옮김 |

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
- **다음 세대:** Blackwell의 TMA는 행 번호 4개를 받아 흩어진 행을 한 번에 모으는 기능(gather4)이 있음. Blackwell용 FlashMLA sparse 커널 · CSA 커널은 스레드 대신 TMA로 모음 ([코드][bw583])
- **결과:** 다른 커널(FlashInfer)에서도 토큰 단위로 흩어 읽을 때 decode 속도 차이가 1% 이내임 ([FlashInfer][flashinfer])

| **판정 — 늘어난 명령은 계산 뒤에 숨음.** 참고로 기준 커널의 실제 병목은 읽기가 아니라 FP8 → BF16 변환(계산 쪽)이었고, 변환을 CTA 2개가 나눠 맡아 250 → 410 TFLOPS가 됨 ([설계 문서][fm-sparse-doc]) |
|---|

---

## 4. 숨기지 못하는 것 — 요청이 적을 때의 고정 시간과, 모은 뒤 읽는 구현

### 4.1 요청이 적을 때 — split-KV로 SM을 채우지만 고정 시간은 남음

![요청이 적을 때 — 쿼리 1개의 KV를 여러 SM이 나눠 읽음 (split-KV)](figures-claude/k02-split-kv.png)

- **비용:** 쿼리 1개가 읽는 KV는 2 ~ 4 MB라, SM 1개로 읽으면 요청이 모자라고 나머지 SM은 쉼
- **숨기는 방법:** 쿼리 1개의 KV를 조각으로 나눠 여러 SM이 동시에 읽고(split-KV), 끝에 합치는 커널이 결과를 모음. split 수는 쿼리 수에 맞춰 정함 (MI355X 쿼리 1개 → 17개 · [AMD aiter PR #6670][aiter])
- **남는 것:** 커널 실행 · 합치기의 고정 시간이 커널 1번에 약 12 ~ 19 µs임. 요청이 적을 때 효율이 낮게 보이는 원인은 이것이고, 흩어 읽기 손실이 아님

### 4.2 모은 뒤 읽는 구현 — 숨기지 않고 비용을 늘림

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
| FlashMLA [sparse 설계 문서][fm-sparse-doc] | 변환 병목 · 250 → 410 TFLOPS |
| [FlashInfer (MLSys 2025)][flashinfer] | Hopper TMA의 한계 · 토큰 단위 흩어 읽기 decode 1% 이내 |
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
[flashinfer]: https://arxiv.org/abs/2501.01005
[jain]: https://arxiv.org/abs/2410.22249
[aiter]: https://github.com/ROCm/aiter/pull/6670
[pr51976]: https://github.com/sgl-project/sglang/pull/51976
[pr45196]: https://github.com/sgl-project/sglang/pull/45196
