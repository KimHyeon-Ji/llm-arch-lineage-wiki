# Sparse attention 흩어진 KV 읽기 — 모델링 방안과 decode latency 영향 분석

<sub>기준: decode 1스텝 · H200 스펙(HBM 4.8 TB/s · BF16 989 TFLOPS · FP8 1,979 TFLOPS) · 2026-12 기준 sparse 모델 4종</sub>

| **요약** |
|---|
| ① Sparse는 고른 KV만 행 단위로 흩어 읽음. roofline에는 `흩어진 읽기 바이트 ÷ (대역폭 × 효율)` 한 항으로 반영하고, 효율은 실측 표로 정함 |
| ② 유효 대역폭 모델링은 서빙 수준부터 GPU cycle 시뮬레이터까지 6단계로 나뉨. GPU HBM은 효율 표(필요 시 분석식)로 충분하고, HBM 내부(채널 · bank · row) 모델링은 메모리 구조 변경이나 HBF · PIM 연구에만 필요함 |
| ③ 흩어진 KV 읽기는 decode 1스텝의 0.5 ~ 2.4%(배치 128), 배치 2,048에서도 2 ~ 11% 수준임. 대배치 · 긴 문맥에서는 선택 비용(색인 점수 · top-k)이 더 큼 |

| 이름 | 모델 | 구조 |
|---|---|---|
| Full MLA (기준선) | DeepSeek-V3.1 | 매 스텝 전체 KV를 연속으로 읽음 |
| DSA | DeepSeek-V3.2 | 61층 모두 token sparse (top-k 2,048행) |
| CSA + HCA | DeepSeek-V4-Flash | 압축 KV 위 sparse 선택(CSA 21층) + 고압축 전체 읽기(HCA 20층) |
| KDA + DSA | Kimi K3.1 Pro | linear(KDA 69층) + token sparse(DSA 24층) |
| GDN + QSA | Qwen3.8-Flash-Next | linear(GDN 36층) + 4토큰 블록 sparse(QSA 12층) |

---

## 1. Sparse attention 모델링 요소 — 흩어진 KV 읽기

### 1.1 Full 대비 차이점

| 요소 | Full | Sparse | roofline 반영 |
|---|---|---|---|
| 읽기량 | 전체 KV | 고른 KV (top-k) | `read_bytes` 변경 |
| 저장량 | 전체 KV | 전체 KV | `storage_bytes` 유지 |
| 선택 비용 | 없음 | 색인 점수(색인 키 전체 읽기) + top-k | op 추가 |
| **읽는 방식** | **page(수십 KB) 단위 연속 읽기** | **고른 위치마다 1행(수백 B)씩 흩어 읽기** | **`read_efficiency`** |

- 읽기량 · 저장량 · 선택 비용은 입력값만 바꾸면 기존 roofline에 반영됨.
- 새로 다룰 요소는 읽는 방식임. 같은 바이트라도 흩어 읽으면 더 오래 걸림.
- 고르는 단위가 클수록 연속 읽기에 가까움: 토큰 1행(DSA 656 B) → 블록(QSA 4행 8 KB) → page.

### 1.2 별도 모델링 필요성

- **덩어리별 부가 비용:** 덩어리마다 요청 처리와 DRAM row 열기가 따로 발생함.
- **주소 의존 대기:** 선택 위치(인덱스)를 읽어야 KV 주소가 정해짐. 이 대기는 바이트 수와 무관함.
- **기본 roofline의 한계:** `bytes ÷ bandwidth`는 모든 바이트를 최대 대역폭으로 읽는다고 가정함. 그 결과 흩어진 읽기 시간을 과소 추정함.

### 1.3 roofline 표현 범위

```python
read_efficiency = efficiency_by_chunk[chunk_bytes]      # 덩어리 크기별 실측값 (연속 읽기 = 1)

memory_time = seq_read_bytes / bandwidth \
            + gather_bytes / (bandwidth * read_efficiency) \
            + write_bytes / bandwidth
latency     = max(flops / peak_flops, memory_time)
```

| 손해 요인 | 효율 계수 하나로 표현 | 보완 단계 (2장) |
|---|---|---|
| 덩어리 크기 (1행 · 블록 · page) | 가능 — 효율 표의 기준 | 1 |
| 최소 읽기 단위(32 B 섹터) 끝단 낭비 | 가능 — 효율에 포함 | 1 |
| 동시 요청 수 (배치 · SM 수) | 측정 조건에서만 유효 | 2 |
| 인덱스 → KV 주소 대기 | 불가 | 2 (지연 항 추가) |
| HBM 채널 · bank · row 쏠림 | 불가 | 3 · 4 |
| 캐시 재사용 (스텝 · head 간) | 불가 | top-k trace + 캐시 모델, 또는 5 |

- 한 op 안의 연속 읽기와 흩어진 읽기를 나누고, 흩어진 쪽에만 효율을 적용함.

| **핵심** — 흩어진 KV 읽기는 roofline에 한 항(`gather_bytes ÷ (bandwidth × read_efficiency)`)으로 반영됨. 관건은 효율 값을 어느 깊이에서 정하느냐임 |
|---|

---

## 2. 흩어진 KV 읽기 유효 대역폭 — 모델링 방안 검토

### 2.1 손해 발생 위치

| 손해 | 발생 위치 | 커지는 조건 | GPU HBM + DSA |
|---|---|---|---|
| 읽기 단위 낭비 | 섹터(32 B) · flash page(4 KB) · PIM row | 고른 단위가 읽기 단위보다 작을 때 | 작음 — 656 B 행을 섹터 21개(672 B)로 읽어 낭비 2.4% |
| 동시성 부족 | SM의 미처리 요청 칸(MSHR) · warp 수 | 동시 요청이 적을 때 (작은 배치) | 있음 — 배치 · SM 수에 따라 변함 |
| 주소 대기 | 인덱스 읽기 → KV 주소 계산 | 인덱스와 KV를 순서대로 읽을 때 | 있음 — 작은 배치에서 드러남 |
| 장치 내 쏠림 · row 전환 | HBM 채널 · bank · row / flash plane | 주소가 일부 단위에 몰릴 때 | 미확인 — 주소 매핑 비공개 |
| 캐시 재사용 | L2 | 스텝 · head 간 같은 KV를 다시 고를 때 | 작음 — top-k 절반 이상이 매 스텝 바뀜 |

- **GPU HBM:** 바이트 낭비는 작음. 손해는 주로 동시성 · 대기 · 쏠림에서 발생하며, 실측 효율이나 분석식으로 반영 가능함.
- **읽기 단위가 큰 메모리 (HBF · PIM · SSD offload):** 바이트 낭비와 쏠림이 주된 손해임.

### 2.2 모델링 단계

| 단계 | 모델링 대상 | 추가로 잡히는 손해 | 입력값 확보 | 도구 · 사례 |
|---|---|---|---|---|
| **0. 서빙 수준** | op 시간 = 바이트 ÷ 대역폭, 또는 실측 op 시간 표 | 없음 (실측 표는 해당 GPU · 커널 값) | HW 스펙 · 커널 profile | LLMServingSim · Vidur · ASTRA-sim 2.0 |
| **1. roofline + 효율 표** | 덩어리 크기별 실측 효율 | 바이트 낭비, 측정 조건의 평균 손해 | STREAM(기준) · Spatter · 자체 gather 측정 | Instruction Roofline (warp load당 32 B transaction 1 · 4 · 32개로 패턴별 상한) · NeuSight (tile 단위 roofline + 학습 효율) |
| **2. 분석 모델** | 동시 요청 상한 · 요청 지연 · MSHR 부족 시 묶음 처리 · 대기열 | 배치 · SM 수에 따른 변화, 주소 대기 | pointer chase(지연) · 동시성 sweep · Nsight 카운터 | MWP-CWP (ISCA 2009) · MDM (MICRO 2020) |
| **3. 장치 단위 부하** | 채널 · bank · plane별 부하, 최대 부하 단위의 처리 시간 | 쏠림, 큰 읽기 단위의 낭비 | 장치 구조 · 주소 매핑 · top-k trace | SparseHBF · SPLASH (HBF) |
| **4. DRAM cycle 시뮬레이터** | DRAM 명령(ACT · PRE · READ) timing · row hit · 대기열 정책 | row 전환, timing 제약 | L2 miss 주소 trace + 시각 | Ramulator 2.0 / 2.1 · DRAMsim3 · OpenHBF |
| **5. GPU cycle 시뮬레이터** | SM · 캐시 · NoC · DRAM 전체 | 캐시 재사용, 커널 내부 겹침 | 커널 명령 trace (NVBit) | Accel-Sim (+ HBF-Sim · SlipStream) · SST + Balar · ASTRA-sim 3.0 |

```python
# 단계 1: 덩어리 크기별 효율 표
gather_time = gather_bytes / (bandwidth * efficiency[chunk_bytes])

# 단계 2: 동시성 · 지연 — 진행 중인 요청이 부족하면 대역폭을 다 쓰지 못함 (Little의 법칙)
achieved_bw = min(bandwidth, in_flight_requests * request_bytes / latency)
gather_time = hbm_bytes / achieved_bw + index_to_address_latency

# 단계 3: 장치 단위 부하 — 가장 바쁜 채널 · bank · plane이 끝나야 읽기가 끝남
gather_time = max(reads_per_unit) * unit_read_time
```

- 단계가 내려갈수록 반영되는 손해는 늘지만, 입력(주소 매핑 · trace) 확보가 어렵고 실행이 느려짐.
- 서빙 시뮬레이터(단계 0)는 HBM을 대역폭 숫자로만 다룸. 접근 패턴은 단계 1부터 반영됨.

### 2.3 최근 sparse attention 모델링 사례

| 연구 | 대상 | 단계 | 유효 대역폭 산정 · 결과 |
|---|---|---|---|
| Intel, *Dynamic Sparse Attention: Access Patterns* (2026-03) | DSA, H200 | 실측 + 2 | L2 miss 1회 = 200 ns(같은 page는 1회)로 지연 추정. 실측 HBM 대역폭 사용률 sparse 7.3% vs dense 36%. top-k 절반 이상이 매 스텝 교체 |
| SparseHBF (PKU, 2026-12) | V4-Flash · Qwen3.8 등 4종, HBM + HBF | 3 (trace 기반) | 요청 바이트 ÷ GPU당 읽기 처리 시간. 최대 plane 부하가 평균의 4.7 ~ 10.9배, 색인 키 읽기는 peak의 10 ~ 41% |
| SPLASH (2026) | sparse attention, HBM + HBF | 3 · 4 + 서빙 | 대역폭 = plane 수 × page ÷ 읽기 시간, 시간 = 최대 부하 plane의 라운드 수. OpenHBF + Vidur + B200 커널 profile. plane을 고려하지 않은 선택은 처리량 최대 4.5배 저하 |
| AVSG (Huawei, 2026-09) | DSA 계열 KV offload (host → NPU) | 실측 | 전송량 ÷ 시간. 코어별 전송 배정 개선으로 유효 대역폭 최대 34배 |
| STARC (2025) | sparse attention, HBM-PIM | PIM 시뮬레이션 | PIM row가 토큰보다 커서 고른 토큰만 읽기 어려움 → 유사 KV를 같은 row에 모아 latency 19 ~ 31% 감소 |

- **GPU HBM sparse KV 읽기를 cycle 수준으로 모델링한 서빙 시뮬레이터는 확인되지 않음 (2026-12 기준).** GPU 사례는 실측 또는 단계 2 수준의 지연 보정임.
- **정밀 모델(단계 3 · 4)은 읽기 단위가 큰 메모리 연구에서 쓰임.** HBF(4 KB page) · PIM(row)은 읽기 단위가 고른 행보다 커서, 낭비와 쏠림을 반영하지 않으면 오차가 큼.

### 2.4 목적별 필요 단계

| 목적 | 필요 단계 | 근거 |
|---|---|---|
| GPU HBM 서빙 latency · 처리량 | **1** (효율 표) | 흩어진 읽기 비중이 작고(3장), 행이 섹터보다 커서 낭비도 작음 |
| 배치 · GPU 수 변화 분석 | **2** | 동시성 손해가 배치에 따라 변함. 배치별 효율 표로 대체 가능 |
| HBM 구조 변경 (채널 수 · 주소 매핑 · PIM) | **3 · 4** | 쏠림 · row 전환은 장치 구조가 있어야 보임 |
| 읽기 단위가 큰 메모리 (HBF · SSD · CXL offload) | **3 이상** | 읽기 단위 낭비와 단위별 쏠림이 주된 손해 |
| 캐시 정책 (L2 일부를 KV용으로 예약 등) | **top-k trace + 캐시 모델** (또는 5) | 스텝 간 재사용은 실제 top-k trace로만 산정 가능 |

| **핵심** — GPU HBM의 sparse KV 읽기는 단계 1(필요 시 2)로 충분함. HBM 내부(채널 · bank · row) 모델링은 메모리 구조 변경 연구나 HBF · PIM처럼 읽기 단위가 큰 메모리에 필요하며, 이때는 top-k 주소 trace를 DRAM 시뮬레이터(Ramulator 등)에 입력함 |
|---|

---

## 3. 흩어진 KV 읽기의 decode latency 비중 분석

### 3.1 분석 조건

| 이름 | 흩어진 읽기 층 | 덩어리 1개 | 선택 수 (요청 1개 · 층 1개) |
|---|---|---|---|
| DSA | 61층 모두 | 토큰 1행 656 B (FP8) | 2,048행 |
| CSA + HCA | CSA 21층 (HCA 20층 · 창 2층은 연속 읽기) | 압축 엔트리 1행 584 B | 512엔트리 (원본 2,048토큰) |
| KDA + DSA | DSA 24층 (KDA 69층은 state) | 토큰 1행 1,152 B (BF16) | 2,048행 |
| GDN + QSA | QSA 12층 (GDN 36층은 state) | 4토큰 블록 8 KB | 512블록 (2,048토큰) |

```python
# op(커널)마다 roofline → 모델 전체(모든 층 + MoE + LM head) 합 = decode 1스텝 latency
op_latency   = max(read_write_bytes / hbm_bw, flops / peak_flops)
step_latency = sum(op_latency for op in all_ops)
gather_share = (gather_bytes / hbm_bw) / step_latency          # 흩어진 KV 읽기 비중 (효율 1)
```

- **ISL/OSL:** 출력 구간(문맥 ISL → ISL + OSL)의 평균. 문맥이 top-k보다 짧으면 전체를 읽음.
- **배치:** 모델 1벌에 동시에 올린 요청 수. 여러 GPU에 고르게 나눠도 비중은 같음.
- **범위:** 커널 실행 지연 · 동기화 · 커널 간 겹침 제외. 모델별 층 · op의 바이트 · FLOP 식으로 계산함.

| 배치별 필요 H200 수 (32K/4K, 가중치 + 보관량) | 배치 8 | 배치 128 | 배치 2,048 |
|---|---:|---:|---:|
| Full MLA | 5 | 7 | 27 |
| DSA | 5 | 7 | 31 |
| CSA + HCA | 2 | 2 | 4 |
| KDA + DSA | 12 | 13 | 35 |
| GDN + QSA | 2 | 3 | 18 |

### 3.2 모델별 decode 1스텝 구성

![decode 1스텝 구성 — 32K/4K](figures/kvr-1-breakdown.png)

- **배치 128:** 흩어진 KV 읽기 0.5 ~ 2.4%. sparse 4종 모두 가중치 읽기 · 계산이 85 ~ 96%를 차지함.
- **배치 2,048:** 흩어진 KV 읽기 2 ~ 11%. DSA · CSA + HCA는 선택 비용(색인 키 전체 읽기 + top-k)이 이보다 3 ~ 4배 큼 (DSA 34% vs 9%).
- **Full MLA 대비:** Full MLA의 attention(KV 전체 읽기)은 36%(배치 128) · 88%(배치 2,048). DSA는 attention이 3% · 19%로 줄고(흩어진 읽기 1.4% · 9.3%), 스텝 latency는 Full MLA의 0.70배 · 0.27배임. KV 읽기량 감소 효과는 크고, 흩어진 읽기의 몫은 작음.

### 3.3 ISL/OSL · 배치별 비중

![배치별 흩어진 KV 읽기 비중](figures/kvr-2-share.png)

| 흩어진 KV 읽기 비중 (%) | ISL/OSL | 배치 1 | 8 | 32 | 128 | 512 | 2,048 |
|---|---|---:|---:|---:|---:|---:|---:|
| DSA | 1K / 1K | 0.2 | 0.3 | 0.4 | 1.2 | 4.0 | 11.1 |
| | 1K / 8K | 0.2 | 0.4 | 0.6 | 1.5 | 5.0 | 12.8 |
| | 8K / 1K | 0.2 | 0.4 | 0.6 | 1.5 | 5.1 | 12.5 |
| | 32K / 4K | 0.2 | 0.4 | 0.6 | 1.4 | 4.4 | 9.3 |
| | 128K / 4K | 0.2 | 0.4 | 0.5 | 1.3 | 3.1 | 4.8 |
| CSA + HCA | 1K / 1K | 0.0 | 0.1 | 0.2 | 0.4 | 1.4 | 3.9 |
| | 1K / 8K | 0.1 | 0.1 | 0.2 | 0.5 | 1.8 | 4.8 |
| | 8K / 1K | 0.1 | 0.2 | 0.2 | 0.5 | 1.8 | 4.9 |
| | 32K / 4K | 0.1 | 0.2 | 0.2 | 0.5 | 1.7 | 4.2 |
| | 128K / 4K | 0.1 | 0.1 | 0.2 | 0.5 | 1.4 | 2.7 |
| KDA + DSA | 1K / 1K | 0.0 | 0.1 | 0.2 | 0.4 | 1.0 | 1.9 |
| | 1K / 8K | 0.0 | 0.1 | 0.2 | 0.5 | 1.3 | 2.4 |
| | 8K / 1K | 0.0 | 0.1 | 0.2 | 0.5 | 1.3 | 2.5 |
| | 32K / 4K | 0.0 | 0.1 | 0.2 | 0.5 | 1.3 | 2.4 |
| | 128K / 4K | 0.0 | 0.1 | 0.2 | 0.5 | 1.2 | 2.1 |
| GDN + QSA | 1K / 1K | 0.3 | 0.7 | 0.9 | 1.8 | 4.8 | 8.8 |
| | 1K / 8K | 0.4 | 0.8 | 1.2 | 2.3 | 6.1 | 11.0 |
| | 8K / 1K | 0.4 | 0.9 | 1.2 | 2.4 | 6.3 | 11.3 |
| | 32K / 4K | 0.4 | 0.9 | 1.2 | 2.4 | 6.1 | 10.8 |
| | 128K / 4K | 0.4 | 0.9 | 1.2 | 2.3 | 5.6 | 9.2 |

- **배치 영향이 큼:** 가중치 읽기는 요청끼리 공유되지만, 흩어진 KV 읽기는 요청 수에 비례함. 배치 128 이하에서는 전 모델 2.5% 미만.
- **ISL/OSL 영향은 작음:** top-k 개수가 고정이라 문맥 길이와 무관하게 흩어진 읽기량이 같음. 128K에서는 색인 키 읽기가 문맥에 비례해 늘어 비중이 오히려 줄어듦 (DSA 배치 2,048: 32K 9.3% → 128K 4.8%).
- **hybrid 모델은 낮음:** KDA + DSA는 93층 중 sparse 층이 24층이고, 나머지 시간은 state 갱신이 차지함.

### 3.4 읽기 효율 저하 시 latency 영향

![읽기 효율 저하 시 스텝 latency 증가 — 32K/4K](figures/kvr-3-impact.png)

- **배치 128:** 효율 0.25(연속 읽기의 4분의 1 속도)에서도 스텝 latency 증가는 1.4 ~ 7%.
- **배치 2,048:** 효율 0.5에서 1 ~ 11%, 0.25에서 7 ~ 32% 증가. 효율 값의 정밀도가 의미를 갖는 구간임.
- **DSA는 영향이 늦게 나타남:** head 128개가 KV 1행을 공유해 attention이 계산 병목(H200 BF16)임. 효율 0.5까지는 읽기 시간이 계산 시간에 가려짐 (+1.4%).
- **GDN + QSA는 최악 가정:** QSA는 8 KB 블록 단위로 읽어, 실제 효율은 1에 가까울 것으로 추정됨.

| **핵심** — 흩어진 KV 읽기는 decode 1스텝의 수 % 수준이므로 효율 표 하나로 충분함. 정밀 모델은 배치 수백 이상에서만 차이를 냄. 대배치 · 긴 문맥에서는 선택 비용(색인 점수 · top-k) 모델링이 latency에 더 중요함 |
|---|

---

### 참고

| 출처 | 관련 항목 |
|---|---|
| [LLMServingSim](https://arxiv.org/abs/2408.05499) · [LLMServingSim 2.0](https://arxiv.org/abs/2602.23036) · [Vidur](https://arxiv.org/abs/2405.05465) · [ASTRA-sim 2.0](https://arxiv.org/abs/2303.14006) | 2.2 단계 0 |
| [Instruction Roofline (PMBS 2019)](https://www.dcs.warwick.ac.uk/pmbs/pmbs19/PMBS19/abstracts/paper2.html) · [NeuSight (ASPLOS 2025)](https://arxiv.org/abs/2407.13853) · [Spatter](https://arxiv.org/abs/1811.03743) | 2.2 단계 1 |
| [MWP-CWP (ISCA 2009)](https://dblp.org/rec/conf/isca/HongK09) · [MDM (MICRO 2020)](https://microarch.org/micro53/papers/738300b009.pdf) | 2.2 단계 2 |
| [Ramulator 2.0](https://arxiv.org/abs/2308.11030) · [Ramulator 2.1](https://arxiv.org/abs/2606.13844) · [DRAMsim3](https://github.com/umd-memsys/DRAMsim3) | 2.2 단계 4 |
| [Accel-Sim](https://engineering.purdue.edu/tgrogers/papers/khairy.isca2020.pdf) · [HBF-Sim](https://arxiv.org/abs/2609.29246) · [SlipStream](https://arxiv.org/abs/2611.14776) · [Balar (SST GPU)](https://www.osti.gov/biblio/1560919) · [ASTRA-sim 3.0](https://arxiv.org/abs/2606.10440) | 2.2 단계 5 |
| [Dynamic Sparse Attention: Access Patterns (Intel)](https://arxiv.org/abs/2603.13430) · [SparseHBF](https://arxiv.org/abs/2612.15728) · [SPLASH](https://arxiv.org/abs/2609.23816) · [AVSG](https://arxiv.org/abs/2609.37538) · [STARC](https://arxiv.org/abs/2505.05772) | 2.3 사례 |
| [FlashMLA (DeepSeek)](https://github.com/deepseek-ai/FlashMLA) | 3.4 sparse decode 커널 |

수치 · 그림: tools/make_kvread_report.py (`python tools/make_kvread_report.py`, torch 불필요)
