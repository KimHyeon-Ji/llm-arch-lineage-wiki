# Sparse / Linear Attention — Roofline 모델링

> **목표:** 기존 Python Roofline Simulator의 계산은 그대로 두고, Attention 방식에 따라 입력값만 바꾼다.
>
> **범위:** Decode 1 step, 1 request, 1 layer. QKV projection, softmax, sparse 토큰 선택 비용(색인 점수 · top-k)은 생략한다.

## 1. 기본 Roofline

```python
Bytes   = read_bytes + write_bytes
latency = max(FLOPs / peak_flops, Bytes / bandwidth)
```

- `read_bytes` · `write_bytes`: 이번 스텝에 HBM에서 읽는 양 · 쓰는 양. latency를 정한다.
- `storage_bytes`: 스텝이 끝나도 HBM에 남겨 두는 양. latency가 아니라 메모리 용량(올릴 수 있는 요청 수) 계산에 쓴다.
- `FLOPs` · `peak_flops` · `bandwidth`: 연산량 · 연산기 피크 · HBM 대역폭.

## 2. Attention별 입력값

| 입력값 | Full | Sparse | Linear |
|---|---|---|---|
| `read_bytes` | 전체 KV | 선택한 KV | State |
| `write_bytes` | 새 KV 1개 | 새 KV 1개 | 갱신한 State |
| `storage_bytes` | 전체 KV | 전체 KV | State |
| `FLOPs` | 전체 KV와 QK · AV | 선택한 KV와 QK · AV | State 갱신 + 출력 |

- **Sparse:** 읽기량 · 연산량은 선택한 만큼 줄지만, 다음 스텝에 다른 KV를 고를 수 있어 전체 KV를 계속 보관한다. 예를 들어 4,096개 중 512개를 고르면 읽기 · 연산은 12.5%로 줄고 저장은 그대로다.
- **Linear:** KV 대신 고정 크기 State를 매 스텝 읽고 다시 쓴다 (5장).

## 3. 커널은 KV를 어떻게 읽나 — sequential vs random

vLLM은 KV를 page 단위로 저장한다. page 하나에 토큰 16~64개의 KV가 모여 있고, page끼리는 HBM 여기저기에 흩어져 있다. 커널은 block table로 page 주소를 찾아 KV를 shared memory로 가져온 뒤 계산한다.

| Attention (커널 예) | 커널이 읽는 방식 | 한 번에 이어 읽는 크기 | 접근 패턴 |
|---|---|---|---|
| Full (FlashAttention · FlashMLA) | 요청의 page를 차례로 page 단위로 읽음 | page 1개 (수~수십 KB) | sequential에 가까움 |
| Token-level sparse (DSA · FlashMLA sparse) | top-k 위치마다 page와 칸을 계산해 토큰 1행씩 모아 읽음 (gather) | 토큰 1행 (수백 B) | random |
| Block-level sparse (NSA · MoBA) | 고른 블록만 블록 단위로 읽음 | 블록 1개 | 블록이 크면 sequential에 가까움 |
| Linear (GDN · KDA 갱신 커널) | head마다 State를 읽고 같은 자리에 다시 씀 | head별 State (수십 KB) | sequential |

- **Full:** page 사이는 건너뛰지만 page가 커서 손해가 거의 없다 → `read_efficiency` ≈ 1.
- **Token-level sparse:** page 전체가 아니라 고른 행만 읽는다. 행이 GPU 최소 읽기 단위(32 B)보다 훨씬 커서 버리는 바이트는 적지만, 작은 덩어리를 여기저기서 읽어 DRAM 행을 자주 새로 열기 때문에 효율이 떨어진다 → 4.1.

## 4. Sparse에서 더 볼 점

### 4.1 흩어진 KV 읽기 — `read_efficiency`

- 선택한 KV 주소가 흩어져 있으면 연속 읽기보다 대역폭을 덜 쓴다. 이를 효율 하나로 근사한다 (1.0 = 기준, 0.5 = 절반). 쓰기에는 적용하지 않는다.
- 효율은 한 번에 이어 읽는 크기(3장 표)가 정한다. 토큰 하나씩 흩어지면 낮고, 여러 토큰이 이어져 있으면 1에 가깝다. 값은 실측(선택 읽기 대역폭 ÷ 연속 읽기 대역폭)으로 정한다.
- 반영하는 방법은 대역폭을 낮추거나 바이트를 늘리는 두 가지이고, 계산되는 latency는 같다.

```python
# 방법 1: 대역폭을 낮춤 — 흩어진 읽기에만 유효 대역폭 적용
memory_time = read_bytes / (bandwidth * read_efficiency) + write_bytes / bandwidth

# 방법 2: 바이트를 늘림 — 기존 roofline 함수 그대로, 시간 계산용 환산 바이트
Bytes       = read_bytes / read_efficiency + write_bytes
memory_time = Bytes / bandwidth
```

| | 방법 1: 대역폭 낮춤 | 방법 2: 바이트 늘림 |
|---|---|---|
| 장점 | `read_bytes`가 실제 읽기량 그대로 | 기존 roofline 함수를 고치지 않음 |
| 주의 | roofline 함수에 읽기 · 쓰기 대역폭을 나눠 넣어야 함 | `Bytes`는 시간 계산용이라 트래픽 통계에는 `read_bytes`를 따로 씀 |
| 실제 동작에 가까운 손해 | 덩어리마다 붙는 준비 시간 (DRAM 행 열기 · 요청 처리) | 안 쓰는 바이트까지 같이 가져옴 (최소 읽기 단위) |

- 한 op 안에 이어 읽는 데이터와 흩어 읽는 데이터가 섞이면 `read_bytes`를 둘로 나눠 흩어진 쪽에만 효율을 적용한다.

### 4.2 Token-level vs Block-level

- **세 가지 단위를 구분한다.** 여기서 token · block은 알고리즘이 고르는 단위다. KV를 저장하는 단위(page)와 메모리가 읽는 최소 단위는 따로 있다.
- **Token-level도 page 전체를 읽지는 않는다.** GPU HBM에서는 고른 행만 읽고, 행 끝을 최소 읽기 단위에 맞추느라 버리는 몫은 작다. 다만 KV를 page 단위로 옮기는 곳(host · SSD로 내린 KV)에서는 토큰 1개를 위해 page 전체를 가져와 대부분 버린다.
- **모델링:** 블록 크기 하나로 읽는 토큰 수와 `read_efficiency`를 같이 바꾼다. Token-level은 블록 크기가 1인 경우다.

| 단위 | 누가 정하나 | 예 | 입력값에서 |
|---|---|---|---|
| 고르는 단위 (token · block) | sparse 알고리즘 | DSA 토큰 1개 · NSA 블록 64토큰 | `read_tokens` |
| 저장 단위 (page) | serving 엔진 | vLLM page 16~64토큰 | page 안은 연속 → 블록이 page와 맞으면 효율이 오름 |
| 최소 읽기 단위 | 메모리 HW | GPU 32 B · SSD 4 KB | `read_efficiency` (행 끝 자투리) |

```python
# Token-level — 필요한 토큰만 읽지만 흩어짐
read_tokens     = selected_tokens
read_efficiency = token_efficiency

# Block-level — 고른 블록 전체를 읽지만 블록 안은 이어짐
read_tokens     = selected_blocks * block_size
read_efficiency = block_efficiency            # block_size가 클수록 1에 가까움

# 공통 — latency는 4.1의 두 방법 중 하나로 계산
read_bytes = read_tokens * kv_bytes_per_token
FLOPs      = read_tokens * attn_flops_per_token
```

| 바꿔 볼 값 | 예시 | 바뀌는 것 |
|---|---|---|
| `block_size` | 1 (= Token-level) · 4 · 64 | 클수록 효율은 오르지만, 필요 없는 토큰도 늘어남 |
| `selected_blocks` | 고정 개수 · 문맥 길이에 비례 | `read_bytes` · `FLOPs` |
| `block_efficiency` | 블록 크기별 실측값 | 읽기 시간 |

- **예:** 필요한 16개가 블록 4개(8개씩)에 흩어지면 32개를 읽으므로, 효율이 토큰 방식의 2배를 넘어야 이득이다.

## 5. Linear Attention — KV Cache 대신 State

- **State 갱신:** 새 토큰의 K와 V를 외적해 고정 크기 State에 더한다. 모델에 따라 감쇠 · gate를 곱한다.
- **출력:** Query와 갱신한 State를 곱해 출력을 만든다.
- **메모리 접근:** State를 한 번 읽고, 칩 안에서 갱신 · 출력 계산을 한 뒤 한 번 다시 쓴다.

```python
read_bytes    = state_bytes                   # State 한 벌 읽기
write_bytes   = state_bytes                   # 갱신한 State 한 벌 쓰기
storage_bytes = state_bytes                   # 요청마다 고정
FLOPs         = update_FLOPs + readout_FLOPs  # 갱신 + 출력

latency = max(FLOPs / peak_flops, (read_bytes + write_bytes) / bandwidth)
```

- State 크기(head 수 × K 차원 × V 차원 × 원소 바이트, 보통 FP32)는 문맥 길이와 무관하다. Full은 새 KV 1개만 쓰지만 Linear는 쓰기가 읽기만큼 크다.
- State 갱신은 행렬-벡터 연산이라 tensor core를 쓰기 어려워 `peak_flops`는 일반 연산기(CUDA core) 피크가 맞다. 다만 바이트당 연산이 적어 latency는 메모리가 정한다.

## 6. 더 모델링해 볼 것 — KV 압축 저장 (CSA · HCA)

DeepSeek-V4는 토큰 여러 개를 학습된 가중합으로 엔트리 1개에 압축해 저장한다. 압축 전 최근 토큰(창 128개)은 원본으로 따로 둔다.

```python
# CSA — 토큰 4개 → 엔트리 1개, 그중 top-k(512)개를 골라 읽음 (압축 + sparse)
storage_bytes = (num_tokens / 4)   * entry_bytes + window * kv_bytes_per_token
read_bytes    = top_k              * entry_bytes + window * kv_bytes_per_token

# HCA — 토큰 128개 → 엔트리 1개, 엔트리를 전부 읽음 (압축만)
storage_bytes = (num_tokens / 128) * entry_bytes + window * kv_bytes_per_token
read_bytes    = (num_tokens / 128) * entry_bytes + window * kv_bytes_per_token
```

- **Sparse와 차이:** top-k sparse는 저장량이 그대로지만, 압축은 `storage_bytes` 자체를 압축률만큼 줄인다.
- **쓰기:** 압축 엔트리는 압축률만큼의 토큰마다 1개 생기므로 스텝당 `write_bytes`는 엔트리 1/압축률개 + 창 1줄이다.
- **층 섞기:** V4-Flash는 CSA 21층 + HCA 20층 + 창만 쓰는 층 2개를 섞으므로, 층 종류별로 계산해 층 수만큼 더한다.

---

참고: [Roofline](https://doi.org/10.1145/1498765.1498785) · [NVIDIA Effective Bandwidth](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#effective-bandwidth-calculation) · [PagedAttention (vLLM)](https://arxiv.org/abs/2309.06180) · [FlashMLA](https://github.com/deepseek-ai/FlashMLA) · [Native Sparse Attention](https://arxiv.org/abs/2502.11089) · [Linear Transformers](https://proceedings.mlr.press/v119/katharopoulos20a.html)
