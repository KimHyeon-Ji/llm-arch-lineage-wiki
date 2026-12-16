# GPU는 메모리를 어떻게 읽나 — 흩어진 KV 읽기를 이해하기 위한 기초

<sub>공부 자료 (기초편) · 다음에 읽을 문서: [sparse-kv-gpu-study-claude.md](sparse-kv-gpu-study-claude.md) · 기준: Hopper GPU(H800) · FlashMLA sparse decode 커널(DeepSeek-V3.2 DSA) · 그림: [figures-claude/make_basics_figures.py](figures-claude/make_basics_figures.py) · 2026-12-16</sub>

| **요약** |
|---|
| ① GPU의 계산은 SM 안에서만 함. HBM에 있는 KV를 SM 안으로 가져오는 일이 "읽기"이고, warp(스레드 32개)가 주소를 계산해 load 명령을 내는 것이 기본 동작임 |
| ② load 1번은 오래 걸리지만, warp 수백 개가 요청을 겹쳐 내서 기다림을 숨김. 그래서 읽기 속도는 보통 HBM 대역폭이 정함 |
| ③ 결론: 흩어진 KV 행은 1개를 읽는 비용이 dense보다 조금 비쌈. 그러나 잘 짠 커널에서는 그 손해가 작고 계산 시간 뒤에 숨음. 읽는 행 수가 훨씬 적어서, 문맥이 약 3,000토큰보다 길면 sparse가 더 빠름 |

### 이 문서 읽는 법

- **순서:** 1장(구조) → 2장(메모리 읽기) → 3장(계산까지 가는 길) → 4장(dense와 sparse) → 5장(결론).
- **각 절:** 그림 1장과 바로 아래 설명으로 이뤄짐.
- **급하면:** 5장을 먼저 읽고, 모르는 말이 나오면 아래 표와 해당 절로 돌아옴.
- **범위:** 흩어진 KV 읽기를 이해하는 데 필요한 것만 담음. GPU 일반 지식 전체가 아님.
- **표시:** 공개 자료의 숫자로 직접 계산한 값은 "계산값", 근거가 약한 해석은 "(추정)"으로 표시함.

### 이 문서에서 쓰는 말

| 말 | 뜻 |
|---|---|
| HBM (global memory) | GPU의 큰 메모리. KV cache와 모델 가중치가 있음. SM에서 가장 멂 |
| L2 캐시 | 방금 읽은 데이터를 잠깐 남겨 두는 곳. 모든 SM이 같이 씀 (H800은 50 MB) |
| SM | GPU의 계산 단위. H800에 132개. 계산은 SM 안에서만 함 |
| 레지스터 | 스레드마다 따로 가진 값. 주소와 계산 중인 숫자를 둠 |
| shared memory | SM 안의 작업 공간. CTA 안의 스레드가 같이 씀 |
| CUDA core · Tensor Core | 일반 연산을 하는 유닛 · 행렬곱만 하는 유닛 |
| 커널 | GPU에서 도는 함수 1개 (예: attention 1번 계산) |
| CTA (thread block) | 커널을 나눠 맡는 스레드 묶음. SM 1개에서 돎 |
| warp · lane | 같은 명령을 함께 실행하는 스레드 32개 묶음 · 그 안의 스레드 1개 |
| load 명령 | 주소를 주고 메모리의 값을 가져오는 명령 |
| 주소 | 메모리에서 앞에서부터 몇 번째 바이트인지 |
| page · block table | KV cache를 나눈 묶음(토큰 64개) · 요청의 n번째 묶음이 어느 page인지 적은 표 |
| 인덱스 | sparse attention이 고른 토큰의 위치 번호 (page 번호 × 64 + page 안 위치) |
| 섹터 | 메모리가 데이터를 내주는 최소 단위, 32 B |
| 지연 · 대역폭 | 요청 1개가 다녀오는 시간 · 1초에 가져올 수 있는 양 |
| TMA | Hopper의 복사 장치. 명령 1개로 규칙적인 사각 타일을 통째 복사 |
| dense · sparse | 지난 토큰을 전부 읽는 attention · 고른 토큰(2,048개)만 읽는 attention |

---

## 0. 질문

![이 문서의 질문](figures-claude/b01-question.png)

- **decode:** 모델이 토큰을 하나 만들 때마다 attention이 지난 토큰들의 KV 행을 HBM에서 읽어 옴.
- **dense:** 지난 토큰의 행을 전부 읽음. 행들이 이어져 있어 한 덩어리로 옮김.
- **sparse (DSA):** indexer가 고른 2,048개 행만 읽음. 고른 행은 메모리 곳곳에 흩어져 있음.
- **읽기 시간 = 읽는 행 수 × 행 1개를 읽는 비용:** 읽는 행 수는 sparse가 확실히 적음. 남는 질문은 "흩어진 행 1개를 읽는 비용이 얼마나 비싸지나"임.
- **이 문서의 길:** 그 비용을 따지려면 GPU가 메모리를 읽는 방식을 알아야 함. 1~3장에서 그 방식을 보고, 4~5장에서 질문에 답함.

---

## 1. GPU의 구조 — 어디에 무엇이 있고, 누가 일하나

### 1.1 장소: 데이터가 있는 곳과 계산하는 곳

![GPU 안의 장소](figures-claude/b02-places.png)

- **HBM:** GPU의 큰 메모리임. KV cache와 모델 가중치가 여기에 있음. 크지만 SM에서 가장 멀어서, 읽어 오는 데 오래 걸림.
- **L2 캐시:** 방금 읽은 데이터를 잠깐 남겨 두는 곳임. 같은 데이터를 곧 다시 읽으면 HBM까지 가지 않아도 됨. SM 안에도 더 작은 캐시(L1)가 있음.
- **SM:** 실제로 계산하는 곳임. H800에는 132개가 있고, 서로 독립적으로 일함.
- **SM 안의 저장 공간 두 가지:** 레지스터는 스레드마다 따로 가진 값임. shared memory는 여러 스레드가 같이 쓰는 작업대임.
- **SM 안의 일꾼 두 가지:** CUDA core는 주소 계산 · load 명령 · 변환 같은 일반 연산을 함. Tensor Core는 행렬곱만 아주 빠르게 함.
- **핵심:** 계산은 SM 안에서만 함. 그래서 HBM에 있는 KV를 SM 안(레지스터나 shared memory)으로 가져와야 하고, 이 일이 "읽기"임.

※ 출처: [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)(L2 50 MB) · [FlashMLA dense 설계 문서](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250422-new-kernel-deep-dive.md)(H800: SM 132개 · 3.35 TB/s)

### 1.2 일하는 단위: 커널 → CTA → warp → 스레드

![일하는 단위](figures-claude/b03-units.png)

- **커널:** GPU에서 도는 함수 1개임. "attention을 계산하라" 같은 일 하나가 커널 1개임.
- **CTA (thread block):** 커널의 일을 나눠 맡는 스레드 묶음임. CTA 1개는 SM 1개에 올라가서 끝날 때까지 그 SM에서 돎. FlashMLA sparse 커널은 SM 1개에 CTA를 1개만 올림.
- **warp:** 스레드 32개 묶음임. 32개가 같은 명령을 같은 순간에 실행함. FlashMLA sparse 커널의 CTA는 warp 12개(스레드 384개)임.
- **스레드 (lane):** 가장 작은 단위임. 스레드마다 자기 번호와 자기 레지스터를 가짐. warp 안의 스레드를 lane이라고도 부름.
- **warpgroup:** warp 4개 묶음임. 그림에서 CTA 안의 막대 4개가 warpgroup 1개임. 이 커널은 warpgroup 2개가 계산을, 1개가 읽기를 맡음.
- **핵심:** GPU는 명령을 warp 단위로 실행함. 그래서 메모리 읽기도 "warp의 명령 1번"을 단위로 셈.

### 1.3 순서: 커널 1번이 도는 과정

![커널 1번이 도는 순서](figures-claude/b04-run-order.png)

- **① 요청:** CPU가 GPU에 "이 커널을 돌려라"고 요청함. 이때 입력이 HBM의 어디에 있는지(KV 시작 주소, 인덱스 목록의 주소)를 같이 넘김.
- **② 배치:** GPU가 CTA를 빈 SM에 올림. CTA가 SM보다 많으면 남은 CTA는 차례를 기다림.
- **③ 실행:** SM 안에서 warp들이 명령을 차례로 실행함. 한 warp가 메모리를 기다리면 SM은 다른 warp를 대신 실행함.
- **④ 끝:** CTA는 결과를 HBM에 쓰고 끝남. 빈 SM에는 다음 CTA가 올라감.
- **모든 CTA는 같은 코드를 실행함:** 다른 것은 "내가 몇 번째 CTA인가"뿐임. CTA는 이 번호로 자기가 맡을 요청 · head · 토큰을 정함.
- **이 문서가 보는 곳:** ③ 안의 load, 곧 SM이 HBM에서 데이터를 가져오는 순간임.

※ 더 볼 것: [Modal GPU Glossary](https://modal.com/gpu-glossary)(Streaming Multiprocessor · Warp · Thread Block 항목) · [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/)

| **핵심** — 데이터는 HBM에 있고 계산은 SM 안에서 함. 커널은 CTA로 나뉘어 SM에 올라가고, 명령은 warp(스레드 32개) 단위로 실행됨 |
|---|

---

## 2. 메모리 읽기의 기본 동작

### 2.1 warp의 명령 1개: 명령은 같고 주소는 다름

![warp의 명령 1개](figures-claude/b05-warp-instruction.png)

- **명령은 하나, 주소는 32개:** warp의 스레드 32개는 같은 명령을 실행함. 하지만 스레드마다 "내 번호"가 달라서, 계산되는 주소가 서로 다름.
- **load 명령:** "이 주소의 값을 가져와라"는 명령임. warp가 load 명령을 1번 내면 주소 32개가 한꺼번에 나감.
- **그림의 예:** 스레드마다 4 B씩, 주소를 붙여서 냄. 32개가 합쳐서 이어진 128 B를 읽음.
- **주소 배치는 프로그램이 정함:** 주소를 붙여 낼 수도 있고(연속 읽기), 스레드마다 전혀 다른 곳을 가리킬 수도 있음(흩어 읽기). 하드웨어는 둘 다 받아 줌.
- **한 번에 읽는 양:** FlashMLA sparse 커널은 스레드마다 16 B씩 읽는 load 명령을 씀. warp 명령 1번이면 32 × 16 = 512 B임.

### 2.2 주소: 시작 + 번호 × 크기

![주소 계산](figures-claude/b06-address.png)

- **주소:** 메모리는 바이트가 한 줄로 늘어선 것임. 주소는 "앞에서부터 몇 번째 바이트인가"임.
- **행의 주소:** 같은 크기의 행이 줄지어 있으면 "시작 주소 + 행 번호 × 행 크기"로 구함. KV 행은 656 B이므로 행 3은 "KV 시작 + 3 × 656 B"에 있음.
- **page:** KV cache는 행 64개를 page 1개로 묶어 둠. page 1개는 64 × 656 = 41,984 B임.
- **번호 하나로 page와 행을 같이 나타냄:** 인덱스 4,163 = 65 × 64 + 3이므로 page 65의 행 3임. 64로 나눈 몫이 page 번호이고, 나머지가 page 안 위치임.
- **주소 계산은 빠름:** 곱셈 · 덧셈 몇 번이고, CUDA core가 레지스터에서 함. 메모리를 읽지 않아도 됨.
- **핵심:** 번호만 알면 주소는 바로 나옴. 문제는 그 번호(인덱스)를 어디서 얻느냐임(4.1절).

### 2.3 주소 매핑: page와 block table

![주소 매핑](figures-claude/b07-block-table.png)

- **page로 나누는 이유:** 요청마다 문맥 길이가 다르고 계속 늘어남. 그래서 KV 버퍼를 page 단위로 잘라 두고, 필요할 때마다 하나씩 빌려 줌.
- **결과:** 한 요청의 page가 메모리 곳곳에 놓임. 그림에서 요청 A의 0번째 묶음은 page 7에, 1번째 묶음은 page 2에 있음.
- **block table:** "요청의 n번째 묶음 → page 번호"를 적어 둔 표임.
- **주소 매핑:** "몇 번째 토큰"을 "실제 메모리 위치"로 바꾸는 일임. 표에서 page 번호를 읽고, 2.2절의 계산을 하면 끝남.
- **dense 커널:** 블록(64토큰)마다 block table에서 page 번호 1개를 읽음. page 안은 연속이라, 주소 1개면 64행을 다 가리킴.
- **sparse 커널 (FlashMLA):** 인덱스가 처음부터 "page 번호 × 64 + page 안 위치"로 주어짐. 표를 찾는 일은 커널을 부르기 전에 끝나 있고, 커널 안에서는 곱셈 · 덧셈만 함.

※ 출처: [PagedAttention (vLLM)](https://arxiv.org/abs/2309.06180) §4.1–4.3(page · block table) · [FlashMLA README](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md)(인덱스 형식)

### 2.4 load 명령 1번의 일생

![load 명령 1번의 일생](figures-claude/b08-load-lifecycle.png)

- **① 주소 계산:** CUDA core가 레지스터에서 주소를 계산함.
- **② load 명령:** warp가 주소 32개를 냄.
- **③ 캐시 확인:** 요청은 먼저 캐시(L1, 그다음 L2)를 봄. 데이터가 있으면 거기서 바로 돌려줌.
- **④ HBM:** 캐시에 없으면 HBM에서 꺼내 옴. 가장 오래 걸리는 구간임.
- **⑤ · ⑥ 도착:** 데이터는 L2에 남겨지고, 값이 스레드의 레지스터에 들어옴.
- **warp가 멈추는 때:** load를 낸 직후가 아니라, 그 값이 필요한 명령에 이르렀을 때 멈춤. 그 전까지는 다른 load를 더 낼 수 있음.
- **KV 읽기는 대부분 HBM까지 감:** KV 행은 step마다 한 번씩만 읽고, 그 사이에 다른 데이터가 L2(50 MB)를 채움. 그래서 KV 행이 캐시에 남아 있기 어려움.
- **핵심:** load 1번은 계산 명령보다 훨씬 오래 걸림. 이 기다림을 어떻게 메우느냐가 읽기 성능을 정함.

※ 출처: [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)(warp가 메모리 결과를 기다리며 멈춘 상태를 Long Scoreboard라고 부름)

### 2.5 기다림 숨기기: 지연과 대역폭

![기다림은 겹쳐서 숨김](figures-claude/b09-latency-bandwidth.png)

- **지연:** 요청 1개가 HBM까지 다녀오는 데 걸리는 시간임.
- **대역폭:** 1초에 가져올 수 있는 데이터 양임. H800의 HBM은 3.35 TB/s임.
- **하나씩 요청하면:** 대부분의 시간을 기다리며 보냄. 대역폭을 거의 쓰지 못함.
- **겹쳐서 요청하면:** 기다리는 동안 다음 요청을 계속 냄. 첫 데이터가 도착한 뒤로는 데이터가 끊임없이 들어옴.
- **GPU는 겹쳐 내는 것이 기본임:** SM은 기다리는 warp 대신 다른 warp를 실행함. FlashMLA sparse 커널은 SM마다 읽기 담당 warp가 4개라서, SM 132개가 모두 일하면 warp 528개가 동시에 요청을 냄.
- **핵심:** 요청이 충분히 겹치면 지연은 가려지고 대역폭이 한계가 됨. 그래서 읽기 효율은 "HBM 대역폭의 몇 %를 실제로 쓰나"로 말함. 연속 읽기를 하는 dense 커널은 약 90%를 씀(3,000 GB/s ÷ 3.35 TB/s).

### 2.6 섹터: 메모리는 32 B 단위로 내줌

![warp의 load 명령 1번이 섹터 몇 개가 되나](figures-claude/f02-warp-sector.png)

- **섹터:** 메모리는 데이터를 32 B 단위로 내줌. 4 B만 필요해도 그 4 B가 든 32 B를 통째로 가져옴.
- **① 주소가 이어져 있으면:** 가져온 바이트를 전부 씀. 낭비가 없음.
- **② 4 B씩 32곳에 흩어지면:** 섹터 32개(1,024 B)를 가져와 128 B만 씀. 같은 양을 얻는 데 8배를 가져옴. "흩어 읽기는 비효율적"이라는 말은 주로 이 경우를 가리킴.
- **③ FlashMLA sparse:** 토큰은 흩어져 있어도, 토큰 하나에서는 64 B를 이어서 읽음. 그래서 ②처럼 나빠지지 않음.
- **핵심:** 낭비를 정하는 것은 "흩어졌나"가 아니라 "한 곳에서 이어 읽는 양이 섹터(32 B)보다 충분히 큰가"임. KV 행은 656 B라서 충분히 큼.

※ 출처: [CUDA Best Practices Guide — Coalesced Access to Global Memory](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory)

| **핵심** — 읽기 = 주소 계산 + load 명령 + 기다림. 기다림은 요청을 겹쳐 내서 숨기고, 그러면 HBM 대역폭이 한계가 됨. 바이트 낭비는 한 곳에서 이어 읽는 양이 32 B보다 충분히 크면 작음 |
|---|

---

## 3. 읽은 데이터가 계산까지 가는 길

### 3.1 shared memory에 모으는 방법 3가지

![global memory → shared memory로 옮기는 방법 3가지](figures-claude/f03-copy-methods.png)

- **모으는 이유:** Tensor Core의 행렬곱은 입력이 shared memory에 가지런히 놓여 있어야 함. 그래서 읽어 온 KV 행을 먼저 shared memory에 모음.
- **① 스레드 load:** 스레드가 주소를 계산해 값을 레지스터로 읽고, shared memory에 씀. 값이 레지스터를 거치므로 중간에 가공(FP8 → BF16 변환)을 할 수 있음.
- **② LDGSTS (cp.async):** 스레드가 주소를 지정하면, 레지스터를 거치지 않고 shared memory로 바로 복사함.
- **③ TMA:** 스레드 1개가 명령 1개를 내면, 하드웨어가 주소를 만들고 사각 타일을 통째로 복사함. 스레드는 그동안 다른 일을 함. 스레드의 일이 가장 적음.
- **Hopper TMA의 한계:** 간격이 일정한 타일만 옮김. 흩어진 행은 옮기지 못함.
- **그래서:** 연속인 dense KV는 ③으로 읽음. 흩어진 sparse KV는 ① 또는 ②로 읽음(FlashMLA sparse는 ①, FlashInfer는 ②).
- **핵심:** sparse 읽기의 손해는 여기서 생김. 하드웨어가 통째로 옮기던 일을 스레드가 직접 해야 함.

※ 출처: [Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)(TMA) · [FlashInfer (MLSys 2025)](https://arxiv.org/abs/2501.01005) §3.2.1 · Appendix B

### 3.2 읽기와 계산을 겹치기

![읽기와 계산을 겹치는 구조](figures-claude/f04-producer-consumer.png)

- **역할 나누기:** CTA 안의 warp를 읽기 담당과 계산 담당으로 나눔.
- **버퍼 2개:** shared memory에 버퍼를 2개 둠. 읽기 담당이 버퍼 B를 채우는 동안, 계산 담당은 이미 찬 버퍼 A로 행렬곱을 함.
- **결과:** 읽기와 계산이 동시에 진행됨. 블록 1개에 드는 시간은 "읽기 + 계산"이 아니라 "둘 중 긴 쪽"이 됨.
- **핵심:** 읽기가 계산보다 짧으면 읽기 시간은 겉으로 드러나지 않음. 그래서 실제 질문은 "흩어 읽기가 느린가"가 아니라 "읽기가 계산보다 길어지는가"임(5.3절).

※ 출처: [FlashAttention-3](https://arxiv.org/abs/2407.08608) §3.1

| **핵심** — 읽어 온 KV 행은 shared memory에 모은 뒤 행렬곱에 씀. 연속이면 TMA가 통째로 옮기고, 흩어져 있으면 스레드가 직접 읽음. 읽기와 계산은 겹쳐 돌아서 긴 쪽이 속도를 정함 |
|---|

---

## 4. attention에 대입 — dense 읽기와 sparse 읽기

### 4.1 흩어 읽기의 특징: 인덱스를 읽어야 주소가 나옴

![인덱스를 읽어야 행의 주소가 나옴](figures-claude/b10-index-then-row.png)

- **주소의 출처가 다름:** dense는 "시작 + 번호 × 크기"라서 읽기 전에 주소를 다 앎. sparse는 어느 행을 읽을지가 인덱스 목록에 적혀 있고, 그 목록도 HBM에 있음.
- **HBM을 두 번 다녀옴:** ① 인덱스를 load → ② 주소 계산 → ③ 행을 load → ④ shared memory에 씀. ①과 ③이 각각 HBM까지 다녀오는 기다림임.
- **그대로 하면:** 인덱스가 도착해야 행 읽기를 시작할 수 있음. 블록마다 기다림이 두 번 이어져서, 2.5절의 "겹쳐 내기"가 끊김.
- **해결 — 인덱스 미리 읽기:** 블록 n의 행을 읽는 동안 블록 n+1의 인덱스를 미리 읽어 레지스터에 둠. 다음 행 읽기를 시작할 때는 인덱스가 이미 와 있음.
- **추가로 읽는 양은 작음:** 인덱스는 4 B이고 행은 656 B임. 인덱스 읽기는 행 읽기의 0.6%임(계산값).
- **핵심:** "인덱스 → 주소 → 행"의 의존 관계는 미리 읽기로 숨길 수 있음.

### 4.2 같은 틀로 본 dense와 sparse

![같은 틀로 본 KV 읽기](figures-claude/b11-dense-vs-sparse-steps.png)

- **같은 5단계:** dense도 sparse도 "읽을 곳 알아내기 → 주소 계산 → HBM에서 가져오기 → 가공 → shared memory"를 거침.
- **① · ② 읽을 곳과 주소:** dense는 page 번호 1개와 주소 1개면 64행을 다 가리킴. sparse는 행마다 인덱스와 주소가 따로 필요함.
- **③ 가져오기:** dense는 TMA 명령 9개를 내면 하드웨어가 복사함. sparse는 CTA 1개가 warp load 명령을 44번 냄(warp 4개 × 11번). 스레드 128개가 16 B씩 직접 읽음.
- **④ 가공:** 이 차이는 흩어 읽기 때문이 아님. DeepSeek-V3.2가 KV를 FP8로 저장해서 생긴 일임. 다만 읽기 담당 스레드가 변환까지 맡음.
- **⑤ 결과는 같음:** 두 경우 모두 shared memory에 BF16 64행이 놓이고, Tensor Core가 행렬곱을 함. sparse는 CTA 2개가 32행씩 만들어 서로 건네줌.
- **핵심:** 흩어 읽기에서 달라지는 것은 "누가 옮기나"임. 읽는 바이트 자체는 행 안에서 연속이라 낭비가 거의 없음.

※ 커널 안의 자세한 동작(warp · lane 배치, CTA 2개의 교환, 코드 줄 번호)은 [sparse-kv-gpu-study-claude.md](sparse-kv-gpu-study-claude.md) 2장에 있음.

| **핵심** — sparse 읽기는 dense와 같은 단계를 거치되, 행마다 인덱스와 주소가 필요하고 스레드가 직접 읽음. 인덱스 기다림은 미리 읽기로 숨김 |
|---|

---

## 5. 결론 — GPU에서 sparse attention의 KV 읽기는 비효율적인가

### 5.1 한 줄 답

| **답** — 행 1개를 읽는 비용은 dense보다 조금 비쌈. 그러나 잘 짠 커널에서는 그 손해가 작고 계산 뒤에 숨음. 읽는 행 수가 크게 줄어서, 긴 문맥에서는 sparse가 훨씬 빠름 |
|---|

- **"비효율"을 둘로 나눠 봐야 함:** (가) 행 1개를 읽는 비용, (나) 읽는 행의 수. 읽기 시간은 둘의 곱임(0장).
- **(가)는 sparse가 손해임:** 흩어진 행은 TMA로 한 번에 옮기지 못해 스레드가 직접 읽음. 다만 공개 자료에서 확인된 손해는 작음(5.2절).
- **(나)는 sparse가 크게 이득임:** 문맥이 128K여도 2,048개만 읽음. dense의 64분의 1임.
- **합치면:** FlashMLA 기준으로 문맥이 약 3,000토큰보다 길면 sparse attention 커널이 더 빠름(5.4절).

### 5.2 걱정 4가지와 실제 크기

![흩어 읽기의 걱정 4가지와 실제 크기](figures-claude/b12-worries.png)

- **① 바이트 낭비 — 작음:** 656 B 행은 섹터 21개(672 B)에 걸침. 낭비는 16 B, 2.4%임(page 시작이 32 B 경계에 맞는다는 가정).
- **② 주소를 찾는 기다림 — 숨음:** 다음 블록의 인덱스를 미리 읽고, 버퍼 2개로 읽기와 계산을 겹침(4.1절 · 3.2절).
- **③ 한 번에 못 옮김 — decode에서는 작음:** FlashInfer가 토큰 1개 단위로 흩어 읽는 경우를 dense와 비교해 잼. decode는 1% 이내로 같고, prefill은 약 10% 느림. prefill의 손해는 주소 계산에 레지스터를 써서, 한 번에 처리하는 KV 양을 줄여야 하기 때문임.
- **④ HBM 대역폭 — 확인되지 않음:** 흩어 읽을 때 HBM 대역폭의 몇 %를 실제로 쓰는지는 공개된 측정값이 없음. H800 추정으로는 약 70% 아래로 떨어지면 읽기가 병목이 됨(5.3절). 직접 재야 하는 값임.

※ 출처: [FlashMLA sparse 코드 (ba89a34)](https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse) · [FlashInfer](https://arxiv.org/abs/2501.01005) Appendix B · 계산 근거는 [sparse-kv-gpu-study-claude.md](sparse-kv-gpu-study-claude.md) 부록

### 5.3 크게 비효율적이지 않은 이유

![토큰 1개를 처리할 때 SM 1개가 쓰는 시간](figures-claude/f10-cycles-per-token.png)

- **이유 1 — 행 안은 연속임:** "흩어졌다"는 것은 행과 행 사이의 이야기임. 행 하나(656 B)는 통째로 이어져 있어서 섹터 낭비가 작음(2.6절).
- **이유 2 — GPU는 원래 겹쳐서 읽음:** 기다림은 warp 수백 개가 요청을 겹쳐 내서 숨김. 흩어 읽기에만 있는 인덱스 기다림도 미리 읽기로 숨김(2.5절 · 4.1절).
- **이유 3 — dense도 캐시 덕을 보지 않음:** dense든 sparse든 KV 행은 step마다 HBM에서 새로 가져옴. 흩어졌다고 해서 잃는 캐시 이득이 없음(2.4절).
- **이유 4 — 읽기가 계산 뒤에 숨음:** 그림은 SM 1개가 토큰 1개에 쓰는 시간임. 행렬곱 34 cycle, 변환 25 cycle, HBM 읽기 약 24 cycle임(읽기는 대역폭을 100% 쓴다는 가정의 계산값). 셋은 겹쳐 돌므로 가장 긴 행렬곱이 속도를 정함.
- **여유:** 읽기 효율이 약 70%로 떨어져야 읽기(24 ÷ 0.7 ≈ 34 cycle)가 행렬곱과 같아짐. 연속 읽기의 실제 효율이 약 90%이므로, 흩어 읽기가 그보다 20%포인트 넘게 나빠져야 병목이 됨.
- **이 여유는 MLA의 성질에서 나옴:** MLA decode는 head 128개가 KV 행 하나를 같이 씀. 그래서 읽은 1 B당 해야 할 계산이 많고, 읽기보다 계산이 오래 걸림.
- **실제로 먼저 막힌 곳:** FlashMLA sparse 커널에서 병목은 읽기가 아니라 FP8 → BF16 변환(50 cycle)이었음. CTA 2개가 변환을 나눠 맡아 25 cycle로 줄인 뒤에야 행렬곱이 가장 긴 일이 됨.
- **그러면 손해는 어디에 있나:** 스레드(CUDA core)가 주소 계산과 load 명령을 직접 내는 데 있음. 바이트 낭비나 기다림이 아니라 명령 수와 레지스터 사용이 늘어남.

※ 출처: [FlashMLA Hopper FP8 sparse 설계 문서](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md)(34 · 50 cycle) · 읽기 24 cycle과 70%는 계산값(H800, SM 132개가 HBM 대역폭을 고르게 나눠 쓴다는 가정)

### 5.4 dense와 비교

![dense와 비교](figures-claude/b13-total-cost.png)

| 항목 | dense | sparse (DSA) |
|---|---|---|
| 읽는 행 수 | 문맥 전체 (128K면 131,072개) | 2,048개로 고정 |
| 행의 위치 | 연속 (page 안에서 이어짐) | 흩어짐 |
| 옮기는 방법 | TMA — 하드웨어가 통째로 복사 | 스레드가 주소를 계산해 행마다 load |
| 블록(64토큰)을 준비하는 명령 (CTA 1개) | TMA 명령 9개 | warp load 명령 44번 + 변환 |
| 섹터 낭비 | 없음 | 2.4% |
| 가공 | 없음 (BF16으로 저장) | FP8 → BF16 변환 |
| 토큰 1개를 처리하는 시간 | 1 | 약 1.5 |
| attention 커널 시간 | 문맥 길이에 비례 | 문맥 길이와 무관 |
| 추가로 드는 일 | 없음 | indexer가 문맥 전체를 훑어 2,048개를 고름 |

- **토큰 1개당은 sparse가 약 1.5배 비쌈:** DeepSeek 문서에 따르면 sparse 2,048토큰의 실행 시간이 dense 약 3,000토큰과 같음(H800 · 배치 128).
- **1.5배의 내용:** 흩어 읽기만의 값이 아님. FP8 변환(dense 커널은 BF16이라 변환이 없음)과 커널 시작 · 마무리의 고정 비용(top-k 2,048에서 시간의 약 12%, 추정)이 함께 들어 있음. 공개 수치로는 흩어 읽기의 몫만 따로 떼어 낼 수 없음.
- **읽는 토큰 수는 64분의 1:** 문맥 128K에서 dense는 131,072개, sparse는 2,048개를 읽음.
- **합치면:** 문맥 128K에서 sparse attention 커널이 약 44배 빠름(계산값: 131,072 ÷ 3,000).
- **손익이 바뀌는 지점:** 문맥이 약 3,000토큰보다 짧으면 dense 커널이 더 빠름.
- **빠진 비용:** 이 비교는 attention 커널만 봄. sparse는 토큰을 고르는 indexer가 문맥 전체를 훑으므로, 그 시간이 따로 듦.

※ 출처: [FlashMLA Hopper FP8 sparse 설계 문서](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md)(sparse 2,048 ≈ dense 3,000) · 고정 비용 12%는 [flashmla-sparse-deep-dive-study-claude.md](flashmla-sparse-deep-dive-study-claude.md) 2.6절의 추정

### 5.5 비효율이 드러나는 경우

| 경우 | 비효율이 드러나는 이유 | KV 읽기에 해당하나 |
|---|---|---|
| 한 곳에서 읽는 양이 작을 때 (4 B씩 32곳 등) | 섹터 32 B 중 일부만 써서 최대 8배를 가져옴 | 해당 없음. KV 행은 수백 B임 |
| 단순하게 구현할 때 | 고른 행을 `gather()`로 새 텐서에 복사한 뒤 일반 attention을 돌리면 읽기 → 쓰기 → 다시 읽기가 됨 | 전용 커널을 쓰면 해당 없음 |
| 계산 쪽 레지스터가 빠듯할 때 (prefill) | 주소 계산에 레지스터를 써서, 한 번에 처리하는 KV 양을 줄여야 함 | FlashInfer prefill에서 약 10% |
| 배치가 작을 때 | 겹쳐 낼 요청이 적어서 지연이 드러날 수 있음 | 공개 수치 없음. 실측 대상 |
| KV 1 B당 계산이 적은 모델 | 읽기가 병목이라, 읽기 효율이 곧바로 속도에 드러남 | FlashInfer decode에서는 1% 이내였음 |

- **주의할 수치:** Intel 논문([2603.13430](https://arxiv.org/abs/2603.13430))은 H200에서 HBM 사용률이 sparse 7.3%, dense 36%라고 보고함. 이 수치는 위 표의 "단순하게 구현할 때"에 해당함. FlashMLA 같은 전용 커널의 효율로 쓰지 않음.
- **다음 세대 GPU:** Blackwell의 TMA는 행 번호 4개를 받아 4행을 한 번에 모으는 기능(gather4)이 있음. "스레드가 직접 읽는" 손해도 줄어드는 방향임.

### 5.6 한 장 정리

| 질문 | 답 |
|---|---|
| GPU에서 흩어진 KV 읽기는 비효율적인가 | 행 1개당 비용은 dense보다 비쌈. 그러나 잘 짠 커널에서 확인된 손해는 작음 (섹터 낭비 2.4%, decode 속도 차이 1% 이내) |
| 왜 크게 비효율적이지 않은가 | 행 하나가 656 B로 크고 그 안은 연속임. 기다림은 겹쳐 내기와 인덱스 미리 읽기로 숨김. 읽기는 계산과 겹쳐 돌아서 계산 뒤에 숨음 |
| 그러면 손해는 어디서 생기나 | TMA를 못 써서 스레드가 주소 계산과 load를 직접 함. 명령과 레지스터를 더 씀 |
| FlashMLA에서 실제 병목은 무엇인가 | 읽기가 아니라 FP8 → BF16 변환이었음. 변환을 나눠 맡은 뒤에는 행렬곱임 |
| dense와 비교하면 어떤가 | 토큰 1개당 약 1.5배 비싸지만(변환 · 고정 비용 포함) 읽는 토큰이 64분의 1임. 문맥 약 3,000토큰부터 sparse가 빠르고, 128K에서는 약 44배 빠름 |
| 아직 모르는 것은 무엇인가 | 흩어 읽을 때 실제로 쓰는 HBM 대역폭임. 약 70% 아래면 읽기가 병목이 됨(H800 추정). 실측으로 확인할 값임 |

---

## 다음에 읽을 것

| 더 알고 싶은 것 | 볼 곳 |
|---|---|
| warp 1개가 토큰 8개를 읽는 배치, lane 분담, load 명령의 힌트 | [sparse-kv-gpu-study-claude.md](sparse-kv-gpu-study-claude.md) 2.3절 |
| CTA 2개가 변환을 나눠 맡는 방법(crossover) | 같은 문서 2.4절 · [flashmla-sparse-deep-dive-study-claude.md](flashmla-sparse-deep-dive-study-claude.md) 2.4 ~ 2.5절 |
| 34 · 50 · 24 cycle과 70% 문턱의 계산 | [sparse-kv-gpu-study-claude.md](sparse-kv-gpu-study-claude.md) 3.1절 · 부록 |
| 실제 HBM 효율을 재는 방법 | 같은 문서 6장 |
| FP8 · BF16 숫자 형식, KV cache 크기 | [flashmla-sparse-deep-dive-study-claude.md](flashmla-sparse-deep-dive-study-claude.md) 1.3절 · 2.1절 |

## 참고 — 출처

| 출처 | 이 문서에서 쓴 내용 |
|---|---|
| [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) | L2 50 MB · TMA(스레드 1개가 명령을 내고 하드웨어가 복사) · cluster |
| [CUDA Best Practices Guide — Coalesced Access](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory) | warp의 요청이 32 B 단위로 묶임 |
| [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) | 메모리 결과를 기다리는 warp 상태 |
| [PagedAttention](https://arxiv.org/abs/2309.06180) §4.1–4.3 | page · block table |
| [FlashAttention-3](https://arxiv.org/abs/2407.08608) §3.1 | 읽기 담당 · 계산 담당 나누기, 버퍼 번갈아 쓰기 |
| [FlashInfer (MLSys 2025)](https://arxiv.org/abs/2501.01005) §3.2.1 · Appendix B | LDGSTS · TMA의 고정 간격 한계 · decode 1% 이내 / prefill 약 10% |
| [FlashMLA Hopper FP8 sparse 설계 문서](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md) | 656 B 행 · 34 / 50 cycle · sparse 2,048 ≈ dense 3,000 |
| [FlashMLA dense 설계 문서](https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250422-new-kernel-deep-dive.md) | H800 스펙 · TMA 타일 9개 · 3,000 GB/s |
| [FlashMLA README · 코드 (ba89a34)](https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7) | 인덱스 형식 · warp 구성 · load 명령 · 인덱스 미리 읽기 |
