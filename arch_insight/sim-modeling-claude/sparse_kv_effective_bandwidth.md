# 흩어진 KV 읽기의 유효 대역폭을 어떻게 계산할까?

Decode 한 스텝, 요청 하나, 레이어 하나에서 이미 선택된 KV를 읽는 시간을 구한다. 기존 식의 `read_efficiency`를 예측하려면 두 가지를 알면 된다. **선택한 KV 1 B를 얻기 위해 HBM에서 몇 B를 옮기는가? 그 바이트를 옮기는 동안 GPU가 HBM을 얼마나 바쁘게 유지하는가?** 첫 질문은 warp의 주소와 캐시에서, 두 번째는 동시에 진행되는 요청 수와 DRAM의 처리 순서에서 답을 얻는다. [기존 roofline 문서 4장](attention_roofline_model.md) · [NVIDIA의 유효 대역폭 정의](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#effective-bandwidth-calculation)

## 1. 같은 바이트를 세 가지 위치에서 센다

GPU의 SM(연산 코어 묶음)은 32개 스레드를 한 warp로 실행한다. 메모리 명령이 나오면 각 스레드(lane)가 낸 주소를 하드웨어가 모아 정렬된 작은 구간인 섹터로 요청한다. 필요한 데이터가 GPU 내부 캐시(L1·L2)에 있으면 거기서 돌아오고, L2에서도 찾지 못한 데이터는 메모리 컨트롤러를 통해 HBM에서 가져온다. 이 경로의 어느 위치에서 세느냐에 따라 같은 읽기에도 다음 세 값이 생긴다. [CUDA의 global memory 접근 설명](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory)

| 기호 | 무엇을 세나 | 어떻게 얻나 |
|---|---|---|
| $U$ | 연산이 소비할 선택 KV의 유용한 바이트. 한 번 읽어 여러 query head가 공유하는 KV는 한 번 센다 | 유효한 선택 토큰 수 $k$ × 실제로 필요한 토큰당 바이트 $r$ |
| $B_{\rm sec}$ | warp load가 첫 캐시 계층에 요청한 섹터 바이트의 합. 서로 다른 명령이 같은 섹터를 요청하면 각각 센다 | lane별 주소와 load 폭으로 계산하거나 L1/TEX load sector로 확인 |
| $B_{\rm H}$ | 대상 읽기가 L2 아래의 device memory에서 가져온 바이트. 인덱스 등 보조 읽기를 포함할지는 시간 측정 범위와 맞춘다 | 캐시를 통과한 요청 트레이스 또는 격리한 커널의 DRAM read 카운터 |

읽기 구간 시간 $T_g$에 대해 다음은 정의에서 바로 나오는 등식이다. $BW_{\rm ref}$는 기존 시뮬레이터가 분모에 쓰는 기준 대역폭이다.

$$
BW_{\rm eff}=\frac{U}{T_g}
=\underbrace{\frac{U}{B_{\rm H}}}_{\text{useful bytes / HBM bytes}}
 \underbrace{\frac{B_{\rm H}}{T_g}}_{\text{achieved HBM read bandwidth}},
\qquad
\texttt{read\_efficiency}=\frac{BW_{\rm eff}}{BW_{\rm ref}}.
$$

예를 들어 측정 시간이 두 배가 되었다면, $B_{\rm H}$도 두 배가 되었는지부터 본다. 바이트가 같다면 sector 낭비로 시간을 설명할 수 없고, 요청 발행·지연·bank 경합을 살펴야 한다. 반대로 L2 재사용이 많으면 $U/B_{\rm H}$와 HBM 기준 효율이 1을 넘을 수 있다. 전부 캐시 hit여서 $B_{\rm H}=0$이면 분해식 대신 $U/T_g$와 캐시 시간 항을 쓴다. [Nsight Compute의 L1·L2·device memory 표](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#memory-tables)

## 2. 무작위로 고른 토큰이 어떤 주소열을 만드는가

**토큰 번호 → 캐시 슬롯 → lane별 바이트 주소** 순서로 구한다. 예를 들어 한 배열에 토큰 행을 연속 배치하고 KV page 하나에 $P$개 토큰을 넣었다면, 논리 토큰 $i$의 필드 $x$ 주소는 다음과 같다. $A_0$는 버퍼 시작 주소, $S_p,S_t$는 page와 토큰 사이의 바이트 stride, $o_x$는 행 안 바이트 오프셋이다.

$$
A(i,x)=A_0+
  \mathrm{block\_table}[\lfloor i/P\rfloor]\,S_p
  +(i\bmod P)\,S_t+o_x.
$$

여기서 캐시 블록 번호는 할당된 **KV 버퍼 안의 슬롯**이다. HBM의 채널·bank·row는 뒤에서 별도로 결정된다. K와 V가 다른 배열에 있거나 head·feature·token 축 순서가 다르면 배열별 실제 stride로 위 식을 바꾼다. FlashMLA의 V3.2 sparse decode는 이미 블록 번호와 슬롯을 합친 인덱스를 입력받는다. 이 구현의 의존 경로는 '인덱스 load → KV load'다. 논리 토큰을 입력받아 커널 안에서 page를 조회하는 구현에만 중간 lookup을 추가한다. [PagedAttention 논문 §3–4](https://arxiv.org/abs/2309.06180) · [FlashMLA V3.2 FP8 형식과 인덱스 규약, 고정 리비전](https://github.com/deepseek-ai/FlashMLA/blob/1408756a88e52a25196b759eaf8db89d2b51b5a1/README.md)

**'얼마나 흩어졌는가'를 수치화하는 첫 예**로 서로 다른 KV page 수를 계산할 수 있다. $T$개 토큰을 $P$개씩 채운 page $T/P$개에서 $k$개 토큰을 균등·비복원 추출한다. 특정 page를 한 번도 고르지 않을 확률을 1에서 빼고 page 수를 곱하면 된다.

$$
E[N_{\rm page}]
=\frac{T}{P}\left(1-\frac{\binom{T-P}{k}}{\binom{T}{k}}\right).
$$

서로 겹치지 않는 정렬된 $b$토큰 블록을 고르면 조합식 안의 $(T,P,k)$를 $(T/b,P/b,k/b)$로 바꾼다. page 수 $T/P$는 같다. 예를 들어 $T=131{,}072$, $P=64$, $k=2{,}048$이면 토큰 단위는 평균 **1,301 page**, 4토큰 블록 단위는 **456 page**에 닿는다. 이 수가 나타내는 것은 한 번 이상 방문한 page 수다. HBM은 요청한 주소가 속한 전송 단위만 읽으므로 page 수에 page 크기를 곱하면 읽기량을 크게 과대평가한다.

| 통제해서 비교할 접근 패턴 | 같게 유지하는 것 | 바뀌는 동작 |
|---|---|---|
| 같은 토큰 집합, 무작위 순서 ↔ 캐시 슬롯 순 정렬 | $U$, 고유 주소와 page 수 | 가까운 주소를 읽는 시간 간격, 캐시 재사용, 컨트롤러 큐에서 함께 보이는 요청 |
| 정렬된 연속 구간 ↔ 고정 stride ↔ 균등 무작위 | $k$, 행 폭, load 코드 | 채널·bank 분산과 row의 지역성. 규칙적인 stride도 특정 채널에 몰릴 수 있다 |
| 토큰 $k$개 ↔ $b$토큰 블록 $k/b$개 | $U$, 토큰당 포맷 | 인덱스 수, 독립적으로 고른 구간 수, 인접 행의 경계 섹터 공유 기회 |
| 같은 인덱스를 다음 스텝에 재사용 ↔ 새 인덱스 추출 | 한 스텝의 $k$, 주소 분포 | 스텝 간 L2 hit와 HBM 읽기량 |

실제 top-k가 최근 토큰이나 특정 구간에 몰리면 균등 추출식 대신 실제 인덱스로 고유 page 수, 연속 슬롯 길이 분포, 같은 섹터를 다시 읽을 때까지의 거리를 센다. 정렬 실험은 입력 인덱스를 미리 만들어 순서 효과만 비교한다. 정렬을 서비스 경로에 넣을 때는 정렬 비용도 별도 op가 된다. [Spatter의 CUDA gather 벤치마크와 trace 기반 접근 패턴](https://arxiv.org/abs/1811.03743)

## 3. Warp에서 HBM까지 실제로 몇 바이트가 내려가는가

### 3.1 Warp의 한 load 명령에서 섹터 세기

일반적인 NVIDIA global load(CC 6.0 이상)의 coalescing 모델에서 섹터 폭은 $g=32$ B다. 명령 $j$의 활성 lane $\ell$이 시작 주소 $a_{j\ell}$에서 $w_{j\ell}$ B를 읽는다. **그 명령 안에서** 한 번이라도 닿은 섹터 번호의 합집합을 만든다. [CUDA Best Practices Guide의 coalescing 및 stride 예제](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory)

$$
\mathcal S_j=\bigcup_{\ell\ {\rm active}}
\left\{\left\lfloor x/g\right\rfloor:
a_{j\ell}\le x<a_{j\ell}+w_{j\ell},\ x\in\mathbb Z\right\},
\qquad
B_{\rm sec}=g\sum_j |\mathcal S_j|.
$$

| 32개 lane이 각각 4 B를 읽는 한 명령 | 유용한 바이트 | 요청 섹터 | $U/B_{\rm sec}$ |
|---|---:|---:|---:|
| 32 B 경계에서 시작해 이웃한 값 32개 | 128 B | 4개 = 128 B | 100% |
| lane마다 서로 다른 섹터의 값 하나 | 128 B | 32개 = 1,024 B | 12.5% |

**warp 하나가 무작위 토큰 하나의 연속 feature들을 나눠 읽으면** 토큰 간 순서는 무작위여도 각 명령은 첫 번째 경우처럼 합쳐질 수 있다. 반대로 lane마다 다른 토큰의 같은 feature를 맡으면 두 번째 경우가 된다. 벡터 load, 마스크된 tail, 명령 간 재요청까지 반영하려면 컴파일된 load 폭과 lane 배치를 사용한다. 비동기 복사나 TMA를 쓰는 커널은 해당 복사 명령의 tile 요청과 대응 카운터에서 시작한다.

실제 예로 FlashMLA의 Hopper용 V3.2 커널은 CTA(thread block) 두 개가 양자화된 KV를 절반씩 맡아 128-bit load로 읽는다. 각 CTA가 역양자화한 값을 distributed shared memory로 교환해 두 CTA에서 모두 쓴다. 이 커널의 트레이스를 만들 때 query head마다 656 B씩 HBM 요청을 생성하면 공유되는 KV를 여러 번 세게 된다. [DeepSeek의 Hopper FP8 sparse 커널 설계](https://github.com/deepseek-ai/FlashMLA/blob/1408756a88e52a25196b759eaf8db89d2b51b5a1/docs/20250929-hopper-fp8-sparse-deep-dive.md)

### 3.2 행 단위 빠른 근사와 656 B 예

연속한 $c$ B 구간 하나가 시작 섹터에서 $\delta=A\bmod g$만큼 떨어져 있으면, 고유하게 닿는 섹터 바이트는 정확히 $g\lceil(\delta+c)/g\rceil$다. 이는 구간의 footprint다. 명령이 여러 번 접근하면 $B_{\rm sec}$는 더 클 수 있고, 이웃한 구간끼리 같은 섹터를 재사용하면 HBM 읽기는 줄 수 있다.

DeepSeek V3.2 FP8 MLA의 행은 latent 512 B, scale 16 B, RoPE 128 B를 합한 **656 B**다. page 시작이 32 B 정렬이고 $S_t=656$ B라면 행 시작 오프셋은 0과 16 B를 번갈아 갖는다. 어느 쪽이든 **21섹터 = 672 B**에 걸친다. 서로 경계를 공유하지 않는 행을 고립시켜 읽으면 섹터 충전율은 $656/672=97.62\%$다. 4개 행을 32 B 경계에서 이어 읽으면 $2{,}624=82\times32$ B라서 끝단 낭비도 사라진다. **이 배치에서 1행과 4행의 속도가 두 배 차이 난다면 끝단 16 B만으로는 설명되지 않는다.** [vLLM의 DeepSeek V3.2 KV layout](https://vllm.ai/blog/2025-09-29-deepseek-v3-2) · [이 폴더 예제의 형식·차원](../dataflow-claude/models/dsa-v32/algo.yaml)

### 3.3 캐시를 통과한 섹터만 HBM 읽기로 바꾸기

읽기 전용이고 캐시 miss 하나가 $g$ B의 device read 하나를 만드는 단순 모델에서는 $B_{\rm H,KV}\approx gN_{\rm L2\ miss\to device}$다. 예측할 때는 시간순 섹터 트레이스를 캐시에 통과시킨다. 예컨대 $C$개 섹터를 담는 완전 연관 LRU 캐시에서는 같은 섹터를 다시 읽기 전 접근한 **서로 다른** 섹터 수가 $C$보다 작아야 hit다. 처음 본 섹터는 cold miss다. L1을 거치는 경로라면 L1 miss만 L2에 보낸다. 실제 GPU의 set 충돌, 캐시 정책, 진행 중인 miss 병합, 전송 단위 차이 때문에 이 근사는 GPU별로 검증해야 한다. [Nsight Compute의 sector hit, sector misses to device 및 device memory 정의](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#memory-tables)

인덱스가 int32 하나/토큰이면 $k=2{,}048$개가 **8 KiB의 논리 입력**이다. 실제 $B_{\rm H}$에는 그중 HBM에서 가져온 양만 더한다. 반면 인덱스가 L2에 있어도 그 값이 돌아와야 KV 주소를 만들 수 있다. 그래서 **메타데이터 바이트**와 **주소 의존 지연**은 별도 항이다. 같은 원리로 KV를 여러 head가 다시 읽으면 첫 캐시의 요청량은 늘어도 HBM 읽기량은 캐시 상태에 따라 그대로일 수 있다.

## 4. 같은 HBM 바이트를 왜 다른 속도로 읽는가

### 4.1 응답을 기다리는 동안 몇 개를 더 요청할 수 있는가

메모리 수준 병렬성(MLP)은 응답을 기다리는 독립 요청이 동시에 몇 개 있는지를 뜻한다. **동일한 관측 경계**에서 요청당 평균 반환량 $q$ [B/요청], 왕복 지연 $L$ [s], 평균 진행 중 요청 수 $M$ [요청]를 잡는다. 정상 상태에서 Little의 법칙 $M=\lambda L$이므로, 처리량은 $\lambda q=Mq/L$ [B/s]다. 예측에는 실측한 $M$ 대신 커널과 하드웨어가 유지할 수 있는 상한 $M_{\rm cap}$을 넣는다. [Volkov, *Understanding Latency Hiding on GPUs*](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-143.html)

$$
BW_{\rm H,pred}\ \lesssim\
\min\left(\beta_{\rm bus},\ \frac{M_{\rm cap}q}{L},\ \beta_{\rm DRAM\ schedule}\right),
\qquad
M_{\rm needed}=\frac{\beta_{\rm target}L}{q}.
$$

- $\beta_{\rm bus}$는 긴 연속 읽기에서 얻은 지속 가능 HBM read B/s다. $q$는 선택한 회계 단위에 맞춘다. 섹터를 세면 $M$도 진행 중인 섹터 수여야 한다. warp 명령 수에 HBM 섹터 크기를 곧장 곱하면 단위가 어긋난다.
- $M_{\rm cap}$의 첫 근사는 $\min(M_{\rm hw},\,W_{\rm active}d\,s_m,\,N_{\rm req})$다. $W_{\rm active}$는 GPU 전체에서 이 읽기를 발행할 수 있는 활성 warp 수, $d$는 warp당 동시에 독립적으로 발행 가능한 load 수, $s_m$은 load당 새로 생기는 HBM 요청 수, $N_{\rm req}$는 이번 구간의 총 요청 수다. $M_{\rm hw}$는 큐·miss 추적 자원이 허용하는 유효 상한이다. 높은 occupancy만으로 $d$가 커지지는 않는다.
- 인덱스에서 다음 인덱스를 읽는 단일 의존 체인(pointer chase)은 한 체인에서 한 번에 다음 load 하나만 발행할 수 있다. 일반적인 top-k 인덱스 배열에서는 서로 다른 토큰의 주소를 독립적으로 준비할 수 있다. 같은 무작위 주소 집합에서도 후자는 여러 warp·load를 겹쳐 훨씬 큰 $M$을 얻는다.
- 낮은 부하에서 얻은 $L_0$로 계산한 $M_{\rm cap}q/L_0$는 낙관적 상한이다. 부하가 높으면 큐 대기로 $L$도 증가한다. 정밀화할 때는 독립 체인 수별 지연 $L(M)$을 측정한다. 같은 실행의 $T_g$로 $M$과 $L$을 함께 역산하면 기존 시간을 되풀이할 뿐, 새 패턴을 예측할 수 없다.

### 4.2 채널·bank·row가 처리할 수 있는 요청 수

L2를 빠져나온 주소를 메모리 컨트롤러가 채널·pseudo-channel·bank group·bank·row·column에 배치한다. 한 bank에서 행을 열면 row buffer에 놓이고, 이후 READ 명령은 그중 요청한 열의 burst를 보낸다. **행을 여는 내부 동작과 HBM 버스로 옮기는 바이트는 서로 다른 자원**이다. [Rixner 외, *Memory Access Scheduling*, §2–3](https://www.cs.rice.edu/CS/Architecture/docs/rixner-isca00.pdf) · [Ramulator의 HBM3 계층과 타이밍 제약](https://github.com/CMU-SAFARI/ramulator2/blob/main/python/ramulator/dram/hbm3.py)

| 요청을 처리할 때 해당 bank 상태 | 명령 | 첫 데이터까지의 단순 지연 기여 |
|---|---|---|
| 원하는 row가 열려 있음 (hit) | READ | $L_{\rm col}$ |
| 닫혀 있음 (closed) | ACT → READ | $t_{\rm RCD}+L_{\rm col}$ |
| 다른 row가 열려 있음 (conflict) | PRE → ACT → READ | $t_{\rm RP}+t_{\rm RCD}+L_{\rm col}$ |

$L_{\rm col}$은 READ부터 첫 데이터까지의 지연이다. 명령이 즉시 가능하고 큐가 비었다는 가정에서, 세 상태의 확률 합을 1로 두면 평균은 $L_{\rm col}+(p_{\rm closed}+p_{\rm conflict})t_{\rm RCD}+p_{\rm conflict}t_{\rm RP}$다. 실제로는 PRE가 가능할 때까지의 대기, 큐·버스 대기, 캐시와 온칩 왕복도 있다. 또 다른 bank는 이 시간에 다른 요청을 처리한다. 따라서 이 평균을 모든 요청 수에 곱해 전체 gather 시간을 구하면 bank 병렬성을 잃는다.

처리량을 구할 때는 **가장 바쁜 자원의 시간**을 잡는다. 긴 읽기 구간에 대해 다음은 DRAM 스케줄 시간의 하한 근사다.

$$
T_{\rm sched}\ \gtrsim\ \max\left(
 \max_c \frac{B_c}{\beta_c},\
 \max_b (N_{\rm ACT,b}-1)_+\,t_{\rm RC},\
 \max_d \frac{N_{\rm ACT,d}}{R_{\rm ACT,d}}
\right).
$$

- 채널 또는 독립 데이터 경로 $c$에 $B_c$ B가 몰리면 그 경로의 대역폭 $\beta_c$로 나눈 시간이 필요하다. 동일 용량의 8개 경로에서 한 경로에 바이트의 절반이 몰리면, 다른 경로가 아무리 빨라도 전체 사용률은 균등 분산 때의 25% 이하다.
- 같은 bank $b$에서 연속 ACT 사이에는 최소 행 주기 $t_{\rm RC}$가 필요하다. $(z)_+=\max(z,0)$이다. ACT 수는 **컨트롤러가 처리하는 순서**에서 센다. 예컨대 열린 row를 유지하고 재정렬 없이 같은 bank의 $R$개 row를 독립·균등 추출하면 초기 요청 후 $p_{\rm hit}=1/R$이다. 큐에서 열린 row 요청을 먼저 처리하면 같은 주소열에서도 hit율이 달라진다.
- 제약을 공유하는 영역 $d$마다 ACT 발행률 $R_{\rm ACT,d}$ [ACT/s]도 제한된다. 해당 타이밍을 적용하는 영역에서 장기 상한은 예컨대 $\min(1/t_{\rm RRD},4/t_{\rm FAW})$다. 실제 HBM 설정에서는 bank group별 간격, READ 간 $t_{\rm CCD}$, burst 점유, refresh도 적용한다. 위 식은 포화 원인을 찾는 용도다. 시뮬레이터에서 직접 얻은 $T_{\rm sched}$가 있으면 $\beta_{\rm DRAM\ schedule}=B_{\rm H}/T_{\rm sched}$로 쓴다. [Ramulator 2.0 논문](https://arxiv.org/abs/2308.11030) · [HBM3의 bank 및 pseudo-channel별 제약](https://github.com/CMU-SAFARI/ramulator2/blob/main/python/ramulator/dram/hbm3.py)

대상 GPU의 물리 주소 매핑과 컨트롤러 정책을 모르면 KV 슬롯 번호만으로 row hit율을 특정할 수 없다. 이때는 같은 동시성에서 충분히 큰 working set으로 stride·순서별 처리량을 측정해 범위를 제시한다. 더 자세한 분석에는 **L2 miss 이후 주소와 도착 순서·시각**을 DRAM 시뮬레이터에 주고, 가능한 주소 매핑·큐 깊이·row 정책을 바꿔 민감도를 본다. Ramulator의 HBM3 설정은 검토할 수 있는 모델이며 일부 타이밍은 추정값으로 표시돼 있다. 저동시성 커널의 trace를 무한 발행 가능한 요청열로 재생하면 이 단계에서 병렬성을 과대평가한다.

## 5. 2,048개 토큰으로 손계산하기

V3.2의 $r=656$ B를 사용하면 $U=2{,}048\times656=1{,}343{,}488$ B다. 아래는 **가정값으로 계산한 정상 상태 예시**다. 섹터당 $q=32$ B, 해당 요청의 왕복 $L=320$ ns, 지속 읽기 기준 $\beta_{\rm bus}=BW_{\rm ref}=2.0$ TB/s(십진)로 둔다. 인덱스는 준비돼 있고 노출된 의존 지연은 없으며, KV는 cold이고 중복 fetch와 채널·ACT 병목도 없다고 가정한다. 1행은 이웃 행과 섹터를 공유하지 않는 경우, 4행은 정렬된 블록의 82섹터를 한 번씩만 읽는 경우다.

| 바꾸는 조건 | $B_{\rm H}$ | $M_{\rm cap}$ (섹터) | 예측 HBM 대역폭 | $B_{\rm H}/BW_{\rm H,pred}$ | 유용 대역폭 $U/T$ | 기준 대비 효율 |
|---|---:|---:|---:|---:|---:|---:|
| 1행씩 선택 | 1,376,256 B | 5,000 | 0.50 TB/s | 2.753 µs | 0.488 TB/s | 24.4% |
| 4행씩 선택, 같은 동시성 | 1,343,488 B | 5,000 | 0.50 TB/s | 2.687 µs | 0.500 TB/s | 25.0% |
| 1행씩 선택, 독립 요청 증가 | 1,376,256 B | 20,000 | 2.00 TB/s | 0.688 µs | 1.952 TB/s | 97.6% |

첫 줄에서 $5{,}000\times32\ {\rm B}/320\ {\rm ns}=0.50$ TB/s다. 두 번째 줄은 바이트 낭비만 줄여 시간이 약 2.4% 감소한다. 세 번째 줄은 같은 바이트를 읽으면서 동시성만 늘려 시간을 4분의 1로 줄인다. 이 예의 포화점 $M_{\rm needed}=20{,}000$은 GPU 전체에서 진행 중인 섹터 수다. 실제 한 요청의 짧은 decode에는 이만큼 일을 동시에 발행할 warp가 부족할 수 있다. 표의 시간은 스트림이 채워진 상태의 전송분이므로 실제 한 스텝에서는 다음 절의 의존 경로와 발행 시간도 비교한다.

## 6. 기존 roofline에 넣는 식

처음 구현할 때는 cold KV에 대해 $\widehat T_{\rm H}=\max(B_{\rm H}/\beta_{\rm bus},\,(B_{\rm H}/q)L/M_{\rm cap})$만으로 시작할 수 있다. 첫 항은 바이트를 전송하는 최소 시간이고, 둘째 항은 전체 요청 $B_{\rm H}/q$개를 동시에 $M_{\rm cap}$개씩 처리하는 시간이다. 큰 stride에서만 지나치게 빠르게 예측하면 4.2절의 채널·ACT 제약을 보탠다.

시뮬레이터에는 시간을 먼저 계산하고 마지막에 효율로 환산하는 편이 간단하다. 아래는 한 gather 내부에서 여러 요청의 처리가 겹치는 경우의 하한형 roofline이다. 각 항은 같은 작업 전체를 각 자원의 제약만으로 처리할 때 필요한 시간이다.

$$
\widehat T_g=\max\left(
 T_{\rm dep},\
 \frac{N_{\rm inst}}{I_{\rm issue}},\
 \frac{B_{\rm L2}}{\beta_{\rm L2}},\
 \frac{B_{\rm H}}{\widehat{BW}_{\rm H}}
\right),\qquad
\widehat{\texttt{read\_efficiency}}=\frac{U}{BW_{\rm ref}\widehat T_g}.
$$

$T_{\rm dep}$는 한 결과가 나오기까지 직렬로 연결된 load의 가장 긴 경로다. 예를 들어 인덱스 응답 후에 첫 KV load를 낼 수 있으면 그 경로의 두 지연은 더한다. $N_{\rm inst}/I_{\rm issue}$는 주소 계산·load 명령 수와 해당 명령 혼합의 지속 발행률로 구한다. $B_{\rm L2}/\beta_{\rm L2}$는 L2가 받은 바이트와 같은 경계의 지속 처리량이다. 마지막 항은 4장의 HBM 모델이다. HBM 요청이 0이면 이 항의 시간도 0이다. 작은 $k$에서 첫 응답·마지막 응답 사이의 꼬리가 크거나 커널에 barrier로 분리된 단계가 있으면 단계별로 위 식을 적용해 더한다. 정상 상태 항만으로는 정확한 단일 요청 지연을 보장하기 어렵다.

기존 호출부의 '선택한 KV 읽기량'에 $U$를 넣으면 다음처럼 연결된다. 연속 읽기·쓰기와 gather가 차례로 처리된다는 가정은 기존 문서와 같다. 쓰기와 읽기를 파이프라인하는 구현은 공유 버스에서 겹치는 시간을 별도로 검증한다.

~~~python
# U > 0일 때. 선택한 KV가 없으면 gather 시간은 0으로 처리한다.
read_efficiency = useful_kv_bytes / (bandwidth * gather_time)
memory_time = sequential_read_bytes / bandwidth + gather_time + write_bytes / bandwidth
latency = max(flops / peak_flops, memory_time)
~~~

$\texttt{bandwidth}$에 HBM 피크를 넣는 기존 설정이면 $\texttt{read\_efficiency}$의 분모에도 그 피크를 쓴다. 연속 읽기 실측값을 기준으로 표시한 효율을 피크에 곱하면 기준이 달라진다. $B_{\rm H}$는 별도의 트래픽 통계로 기록한다. 이미 sector 낭비가 들어간 $\widehat T_g$에 $B_{\rm H}/U$를 또 곱하면 같은 손해가 두 번 들어간다. 종전 가이드의 덩어리 크기 $c$와 처리율 $R$은 각각 3장의 **정렬과 lane 배치**, 4장의 **발행률·동시성·DRAM 제약**으로 구체화된다. [기존 가이드 2장](guide-roofline.md)

## 7. 대상 GPU에서 무엇을 측정할까

먼저 다음 세 실험으로 $B_{\rm H}$, $L$, 지속 대역폭을 독립적으로 얻고, row 동작은 이 세 가지로 설명되지 않는 차이가 있을 때 세분화한다. 각 실험은 같은 KV 포맷·load 경로를 사용한다. [Spatter의 GPU 실험 설계](https://arxiv.org/abs/1811.03743) · [GPU 병렬성과 지연의 측정 사례](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2016/EECS-2016-143.html)

| 실험 | 통제 변수와 관측량 | 모델에서 정하는 값 |
|---|---|---|
| ① 연속 읽기와 실제 gather의 바이트 비교 | 동일한 $k,r$, launch 형상, 인덱스 포맷에서 연속·stride·무작위·블록을 실행한다. 큰 버퍼의 새 주소와 같은 주소 반복을 각각 측정한다 | 연속 대형 읽기의 $\beta_{\rm bus}$, L2에 머무는 반복 읽기의 $\beta_{\rm L2}$, 패턴별 $B_{\rm sec}/U$, $B_{\rm H}/U$ |
| ② 독립 요청 수 변화 | 먼저 큰 working set의 단일 무작위 의존 체인으로 $L_0$를 잰다. 이어 같은 접근 폭·주소 분포로 독립 체인 수, warp당 독립 load, CTA 수를 바꾼다. KV gather에서도 같은 sweep을 한다 | 저부하에서 $Mq/L$에 비례하는 구간, 포화 시작점, 해당 커널이 유지 가능한 $M_{\rm cap}$의 범위. 포화 대역폭 하나만으로 큐 깊이와 지연을 동시에 식별할 수는 없다 |
| ③ 실제 선택 인덱스 재생 | 동일한 선택 집합의 원래 순서·셔플·슬롯 정렬, page 배치 순열을 비교한다. 블록 크기는 유용 바이트를 고정해 바꾼다. 요청 1개와 여러 요청의 동시 실행은 별도 결과로 기록한다 | 섹터 수와 동시성을 통제한 뒤 남는 순서·stride·working set 효과. 채널 매핑·row 정책의 후보별 예측 범위와 비교 |

**계측 방법.** gather-only 커널에서 선택한 모든 바이트를 실제로 소비하고 작은 checksum을 남긴다. 쓰기와 인덱스 트래픽을 별도로 기록한다. CUDA event로 profiler 밖에서 워밍업 후 여러 번 시간을 재고 중앙값과 범위를 남긴다. cold 반복은 L2보다 큰 버퍼에서 반복마다 다른 영역을 사용하고 실제 DRAM read로 확인한다. warm 반복은 서비스와 같은 선행 커널로 캐시를 준비한다. GPU 모델·클록·dtype·버퍼 정렬·page 크기·CTA/warp 수·독립 load 수·캐시 조건을 결과와 함께 보관한다. Nsight의 기본 replay는 pass 사이 캐시를 비우므로 warm 실험은 같은 priming을 재실행하는 application replay와 cache control 설정을 맞춘다. [Nsight Compute의 cache control](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#cache-control)

**카운터 해석.** Nsight Compute의 Memory Workload Analysis에서 global load의 L1/TEX sectors/request와 총 sectors, L2 read sectors와 Sector Misses to Device, DRAM read bytes(`dram__bytes_read.sum` 등)를 차례로 본다. 카운터 이름·지원 경로는 대상 GPU에서 `ncu --query-metrics`로 확인한다. 총 DRAM bytes는 커널 전체 값이므로 gather에 인덱스·다른 텐서가 섞이면 이를 포함해 모델링하거나 격리한 실험과 대조한다. L2 sector 수가 비슷한데 DRAM 바이트가 달라지면 캐시 재사용부터 확인한다. DRAM 바이트까지 비슷한데 독립 load를 늘리자 속도가 오르면 MLP 제한의 증거다. 낮은 HBM GB/s 하나만으로 row conflict와 MLP 부족을 구분하기는 어렵다. [Nsight Compute Memory Tables](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#memory-tables) · [NVIDIA의 DRAM 바이트 카운터 설명](https://forums.developer.nvidia.com/t/how-to-compute-dram-bytes-read-sum-dram-bytes-read-sum/307220/2)

**검증 기준.** 보정에 쓴 패턴과 다른 인덱스 trace·$k$·블록 크기·동시성 조합을 남겨 둔다. 이 조합에서 $B_{\rm H}$와 $T_g$ 각각의 상대오차 $|\widehat x-x|/x$를 구하고, 관측값이 0인 경우에는 절대오차를 써서 기존 블록 크기별 효율표와 비교한다. 바이트부터 틀리면 layout·캐시·메타데이터를 고치고, 바이트가 맞는데 시간이 틀리면 발행률·MLP·채널 분산을 본다. 같은 KV 읽기량을 더 많은 GPU 가상 메모리 page에 분산했을 때 큰 차이가 남으면 주소 변환 캐시(TLB)와 page walk도 후보가 된다. KV page 수와 GPU 가상 메모리 page 수는 각각의 주소 단위로 센다. 마지막으로 실제 attention 커널의 시간을 확인해 gather와 QK·AV 계산이 얼마나 겹치는지 검증한다. [GPU 주소 변환과 TLB 경합 연구](https://arxiv.org/abs/1708.04911)
