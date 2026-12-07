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
- **Linear:** KV 대신 고정 크기 State를 매 스텝 읽고 다시 쓴다 (4장).

## 3. Sparse에서 더 볼 점

### 3.1 흩어진 KV 읽기 — `read_efficiency`

- 선택한 KV 주소가 흩어져 있으면 연속 읽기보다 대역폭을 덜 쓴다. 이를 효율 하나로 근사한다 (1.0 = 기준, 0.5 = 절반). 쓰기에는 적용하지 않는다.
- 효율은 한 번에 이어 읽는 크기가 정한다. 토큰 하나씩 흩어지면 낮고, 여러 토큰이 이어져 있으면(블록, paged KV의 page) 1에 가깝다. 값은 실측(선택 읽기 대역폭 ÷ 연속 읽기 대역폭)으로 정한다.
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

### 3.2 Token-level vs Block-level

- **모델링:** 블록 크기 하나로 읽는 토큰 수와 `read_efficiency`를 같이 바꾼다. Token-level은 블록 크기가 1인 경우다.

| | Token-level | Block-level |
|---|---|---|
| 고르는 단위 | 토큰 1개 | 연속된 토큰 묶음 |
| 읽는 토큰 | 필요한 토큰만 | 고른 블록 전체 (필요 없는 토큰 포함) |
| `read_efficiency` | 낮음 (흩어짐) | 높음 (블록 안은 연속) |

```python
# Token-level — 필요한 토큰만 읽지만 흩어짐
read_tokens     = selected_tokens
read_efficiency = token_efficiency

# Block-level — 고른 블록 전체를 읽지만 블록 안은 이어짐
read_tokens     = selected_blocks * block_size
read_efficiency = block_efficiency            # block_size가 클수록 1에 가까움

# 공통 — latency는 3.1의 두 방법 중 하나로 계산
read_bytes = read_tokens * kv_bytes_per_token
FLOPs      = read_tokens * attn_flops_per_token
```

| 바꿔 볼 값 | 예시 | 바뀌는 것 |
|---|---|---|
| `block_size` | 1 (= Token-level) · 4 · 64 | 클수록 효율은 오르지만, 필요 없는 토큰도 늘어남 |
| `selected_blocks` | 고정 개수 · 문맥 길이에 비례 | `read_bytes` · `FLOPs` |
| `block_efficiency` | 블록 크기별 실측값 | 읽기 시간 |

- **예:** 필요한 16개가 블록 4개(8개씩)에 흩어지면 32개를 읽으므로, 효율이 토큰 방식의 2배를 넘어야 이득이다.

## 4. Linear Attention — KV Cache 대신 State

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

## 5. 더 모델링해 볼 것

| 항목 | 왜 필요한가 | 바꿀 곳 |
|---|---|---|
| 선택 비용 (색인 점수 · top-k) | 문맥이 길면 색인 키 읽기가 선택한 KV 읽기보다 커짐 · top-k는 roofline 값보다 훨씬 오래 걸림 | 색인 점수 latency(roofline) + top-k latency(실측)를 더함 |
| op 시작 비용 | 요청이 적으면 op마다 붙는 수 µs가 roofline 시간보다 큼 | op마다 고정 시간을 더함 |
| Linear prefill (chunk 방식) | op 3개로 나뉘고, op 사이 중간값과 chunk 경계 State가 HBM을 오감 | op마다 roofline을 더하고 왕복을 `read_bytes` · `write_bytes`에 넣음 · `peak_flops`는 tensor core |
| KV를 HBM 밖에 둠 (CXL · SSD · host) | 대역폭이 낮고 최소 읽기 단위가 커서 흩어진 읽기 손해가 커짐 | 그 메모리의 `bandwidth` · `read_efficiency` → Block-level 이점이 커짐 |
| KV 압축 저장 | 토큰 여러 개를 KV 하나로 압축해 저장 | `storage_bytes` · `read_bytes`를 압축률만큼 줄임 |
| Hybrid 모델 | Linear 층과 Full · Sparse 층이 섞임 | 층 종류별 latency · `storage_bytes`를 층 수만큼 더함 |
| 여러 GPU로 나눔 (TP) | head를 GPU 여러 장이 나눠 맡음 | GPU당 `FLOPs` · `read_bytes` ÷ GPU 수 (MLA처럼 head가 같이 쓰는 KV는 그대로) |
| 커널 실측 보정 | 실제 커널은 피크를 다 못 내고, 캐시 재사용 · 읽기 · 쓰기 겹침이 있음 | `peak_flops` · `bandwidth` · `read_efficiency`를 실측값으로 |

- **먼저 할 것:** 선택 비용과 op 시작 비용. 두 항이 빠지면 sparse가 실제보다 빠르게 나온다.

---

참고: [Roofline](https://doi.org/10.1145/1498765.1498785) · [NVIDIA Effective Bandwidth](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#effective-bandwidth-calculation) · [Native Sparse Attention](https://arxiv.org/abs/2502.11089) · [Linear Transformers](https://proceedings.mlr.press/v119/katharopoulos20a.html)
