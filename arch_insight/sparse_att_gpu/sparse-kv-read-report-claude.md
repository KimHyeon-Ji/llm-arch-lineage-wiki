# DSA의 흩어진 KV 읽기는 GPU에서 비효율적인가

<sub>기준: FlashMLA FP8 sparse decode 커널 (DeepSeek-V3.2 DSA · Hopper H800 · 공개 커밋 [`ba89a34`][fm]) · 비교: Full MLA (DeepSeek-V3.1 · FlashMLA dense decode 커널) · 그림: [make_report_figures.py](figures-claude/make_report_figures.py) · 2026-12-17</sub>

| **요약** |
|---|
| ① **차이:** DSA는 KV를 전부 읽는 대신 색인 점수로 고른 2,048행만 읽음. 주소가 흩어지는 읽기는 이 "고른 KV 읽기" 하나뿐임 |
| ② **검증:** 흩어 읽기가 비효율적일 것이라는 가설 4가지 중 3가지는 손해가 없거나 작음(코드 · 실측). HBM 대역폭 가설만 직접 잰 값이 없어 미확정임(80%대로 추정) |
| ③ **결론:** 행 1개를 처리하는 비용은 dense의 약 1.5배지만, 읽는 행이 64분의 1이라 문맥 128K에서 attention 커널이 약 44배 빠름 (색인 점수 · top-k 시간은 별도) |

---

## 1. 비교 기준 — 실제 커널 2개

| 항목 | Full MLA (dense) | DSA (sparse) |
|---|---|---|
| 모델 | DeepSeek-V3.1 | DeepSeek-V3.2 |
| 읽는 KV | 지난 토큰 전부 (문맥 128K면 131,072행) | 색인 점수로 고른 2,048행 |
| attention 커널 | FlashMLA dense decode | **FlashMLA FP8 sparse decode — 이 보고서의 기준** |
| KV 저장 형식 | BF16 · 1행 1,152 B | FP8 · 1행 656 B |
| KV를 옮기는 방법 | TMA가 타일을 통째로 복사 | 스레드가 주소를 계산해 load + FP8 → BF16 변환 |
| 공개 성능 (H800) | 640 ~ 660 TFLOPS · 읽기 3,000 GB/s | 410 TFLOPS (배치 128 · top-k 2,048) |

- **기준으로 삼는 이유:** DSA를 실제로 서비스하는 커널이고, 설계 문서와 코드가 공개되어 가설을 코드로 확인할 수 있음. 같은 저장소의 dense 커널과 비교하므로 구현 수준의 차이가 섞이지 않음.
- **범위:** Hopper(H800) · decode만 다룸. 두 커널은 KV 형식이 달라서, 차이에는 "흩어 읽기"와 "FP8 변환"이 함께 들어 있음.

<details>
<summary>기준 커널의 KV 읽기 경로 (그림 · 코드 근거)</summary>

![기준 커널의 KV 읽기 경로](figures-claude/r05-kernel-path.png)

| 항목 | 기준 커널의 값 | 근거 |
|---|---|---|
| 읽는 행 수 | 요청마다 2,048행 (64행 블록 32개) | 설계 문서 · [config.h L33][cfg] |
| 행 크기 | 656 B = FP8 512 B + scale 16 B + RoPE(BF16) 128 B | 설계 문서 · README |
| 인덱스 형식 | page 번호 × page 크기 + page 안 위치. 커널 안에서 block table을 읽지 않음 | README · [코드 L538–L545][s538] |
| 스레드 구성 | CTA 1개 = 스레드 384개 = warpgroup 3개 (읽기 · 변환 1개, 계산 2개) | [config.h L31][cfg] · [코드 L455–L463][s456] |
| head 분담 | CTA 2개가 한 쌍, head 64개씩. KV는 32행씩 읽어 변환한 뒤 서로 건넴 | [config.h L20–L21][cfg] · [코드 L460][s456] |
| 읽기 명령 | 스레드마다 16 B load. warp 명령 1번 = 토큰 8개 × 64 B. 행 전체는 명령 11번 | [코드 L576–L598][s576] · [L600–L623][s601] |
| KV 버퍼 | shared memory에 2개 (각 64행) | [config.h L34][cfg] |

</details>

---

## 2. 연산 비교 — 무엇이 달라지나

### 2.1 행렬로 본 attention 연산

![행렬로 본 attention 연산 — Full MLA와 DSA](figures-claude/r06-matrix-compare.png)

- **공통:** 새 토큰의 쿼리 q를 지난 토큰의 KV와 곱해 토큰마다 점수를 내고, softmax로 비율을 만든 뒤, 그 비율대로 KV를 섞어 출력을 만듦.
- **Full MLA:** KV cache T행을 전부 읽어 곱함. 점수 · 확률도 T열임.
- **DSA:** 작은 색인 키로 토큰마다 점수를 매겨 2,048행을 고르고(② · ③), 그 행만 읽음(④). ⑤의 식은 같고 열 수만 2,048임.
- **그림의 칸 수는 줄여 그렸음:** 실제로는 64행 중 1행꼴로 읽음(문맥 128K).

<details>
<summary>단계별 요약 그림 · 텐서 연산 순서표 (16개 연산)</summary>

![attention 연산 흐름 — Full MLA와 DSA](figures-claude/r01-flow-compare.png)

| # | 단계 | 연산 | Full MLA | DSA | 비교 |
|---|---|---|---|---|---|
| 1 | ① | 입력 투영 (행렬곱) | x [7,168] → q latent [1,536] · KV latent [576] | 같음 | 같음 |
| 2 | ① | KV 정규화 · RoPE | KV latent [576] → 새 KV 행 [576] | 같음 | 같음 |
| 3 | ① | KV cache 쓰기 | 새 행 1개를 끝에 붙임 (BF16 1,152 B) | 새 행 1개를 붙임 (FP8 656 B) | 저장 형식만 다름 |
| 4 | ① | q 업투영 (행렬곱) | q latent [1,536] → q [128 × 192] | 같음 | 같음 |
| 5 | ① | q 흡수 (행렬곱) | q [128 × 192] → q [128 × 576] | 같음 | 같음 |
| 6 | ② | 색인 투영 (행렬곱) | 없음 | 색인 q [64 × 128] · 색인 키 1행 [128] · head 가중치 [64] | **DSA 추가** |
| 7 | ② | 색인 점수 (행렬곱) | 없음 | 색인 q [64 × 128] × 색인 키 [T × 128] → [64 × T] | **DSA 추가** · 색인 키 T행을 연속으로 읽음 |
| 8 | ② | ReLU · head 가중합 | 없음 | [64 × T] → 토큰별 점수 [T] | **DSA 추가** |
| 9 | ③ | top-k (비교 · 선택) | 없음 | 점수 [T] → 선택 위치 [2,048] | **DSA 추가** |
| 10 | ④ | **KV 읽기** | KV cache [T × 576] 전부 · 연속 | 선택 위치로 [2,048 × 576]만 · 흩어짐 | **읽는 방식이 바뀜** |
| 11 | ④ | FP8 → BF16 변환 | 없음 (BF16으로 저장) | 값 [2,048 × 512]를 BF16으로 바꿈 | DSA 추가 (FP8 저장 때문) |
| 12 | ⑤ | QK 점수 (행렬곱) | q [128 × 576] × KV [T × 576] → [128 × T] | q × 고른 KV [2,048 × 576] → [128 × 2,048] | 같은 연산 · 행 수만 다름 |
| 13 | ⑤ | softmax | [128 × T] → 확률 | [128 × 2,048] → 확률 | 같은 연산 · 행 수만 다름 |
| 14 | ⑤ | PV (행렬곱) | 확률 [128 × T] × KV 앞 512 [T × 512] → [128 × 512] | 확률 [128 × 2,048] × 고른 KV 앞 512 → [128 × 512] | 같은 연산 · 행 수만 다름 |
| 15 | ⑥ | W_UV 풀기 (행렬곱) | [128 × 512] → [128 × 128] | 같음 | 같음 |
| 16 | ⑥ | 출력 투영 (행렬곱) | [128 × 128] → y [7,168] | 같음 | 같음 |

<sub>※ 층 1개 · decode 1스텝 · 요청 1개. [행 수 × 폭]. 16개 중 DSA가 5개를 더하고(색인 4개 · 변환 1개) 1개(KV 읽기)의 방식을 바꿈. 출처: dataflow-claude의 [Full MLA](../dataflow-claude/models/mla-v31/algo.yaml) · [DSA](../dataflow-claude/models/dsa-v32/algo.yaml) 연산 정의.</sub>

</details>

### 2.2 달라진 메모리 읽기

![attention이 스텝마다 HBM에서 읽는 캐시 데이터](figures-claude/r02-read-bytes.png)

- **읽는 양은 약 8분의 1임:** Full MLA의 KV 읽기를 100%로 두면, DSA는 색인 키 11%와 고른 KV 0.9%를 읽음.
- **색인 키는 연속 읽기임:** 지난 토큰 전부를 순서대로 읽으므로 Full MLA의 KV 읽기와 같은 방식임. 실제 색인 커널도 TMA로 읽음([DeepGEMM][dg204]).
- **흩어지는 읽기는 하나임:** 고른 KV(0.9%)뿐임. 3장부터는 이 읽기만 따짐.

| **핵심** — DSA는 색인 점수 · top-k를 더하고 KV 읽기를 "전부 · 연속"에서 "2,048행 · 흩어짐"으로 바꾼 구조임. 메모리 읽기의 성격이 달라지는 곳은 고른 KV 읽기 한 곳임 |
|---|

---

## 3. 검증할 가설 — 흩어지면 행 1개를 읽는 비용이 늘어나는가

- **읽기 시간 = 읽는 행 수 × 행 1개를 읽는 비용.** 행 수는 64분의 1로 확실히 줄어듦. 따질 것은 흩어졌을 때 행 1개의 비용이 얼마나 늘어나는가임.

![흩어 읽기가 비효율적일 것이라는 가설 4가지](figures-claude/r03-hypotheses.png)

- **네 가지 모두 다른 프로그램에서는 실측된 문제임.** 질문은 기준 커널에서도 나타나는가임.
- **근거 표시:** 코드(기준 커널에서 직접 확인) · 문서(개발사 공개 수치) · 계산값 · 실측(다른 GPU · 다른 커널의 공개 측정) · 추정(다른 조건의 측정을 옮겨 적용).

---

## 4. 가설 검증

### 4.1 가설 1 · 바이트 낭비 — 성립하지 않음

![warp의 load 명령 1번이 섹터 몇 개가 되나](figures-claude/f02-warp-sector.png)

| 구분 | 내용 | 근거 |
|---|---|---|
| 예상 | 메모리는 32 B 단위(섹터)로 내줌. 4 B씩 32곳을 읽으면 필요한 양의 8배를 가져옴 | [CUDA 문서][cuda-bp] · [Spatter][spatter] 실측 |
| 확인 | KV 행은 이어진 656 B임. warp 명령 1번이 토큰마다 연속 64 B를 읽고, 명령 11번으로 행 전체를 읽음 | 코드 [L463][s456] · [L576–L623][s576] |
| 결과 | 행이 걸치는 섹터는 21개(672 B) → 낭비 2.4% | 계산값 |
| 남은 확인 | L2 힌트(256 B)가 이웃 행의 바이트까지 가져오는지 | 실측 필요 |

| **판정 — 성립하지 않음.** 낭비를 정하는 것은 "흩어졌나"가 아니라 "한 곳에서 이어 읽는 양이 32 B보다 충분히 큰가"임. KV 행은 656 B라 낭비가 2.4%임 |
|---|

<details>
<summary>코드</summary>

```cpp
// csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh (ba89a34) · 오른쪽 L 번호는 줄 번호
int my_token_idx_base = warp_idx*8 + lane_idx%8;                                  // L463  lane 8개마다 토큰 1개
fp8* gK_nope = gK_base + (lane_idx/8)*16;                                         // L576  토큰 안의 16 B 조각
for (int dim_idx = 0; dim_idx < HEAD_DIM_NOPE/64; dim_idx += 1) {                 // L583  8번 반복 = FP8 512 B
    fp8x16 cur_fp8x16 = load_128b_from_gmem<fp8x16, L1CacheHint::EVICT_LAST, L2PrefetchHint::B256>(gK_nope + dim_idx*64);   // L584
```

- warp 1개(lane 32개)가 토큰 8개를 맡고, 토큰 1개를 lane 4개가 16 B씩 나눠 읽음. FP8 8번 + scale 1번 + RoPE 2번 = 명령 11번.
- 656 = 32 × 20 + 16이라 행은 섹터 21개에 걸침. page 시작이 32 B 경계에 맞지 않는 최악의 경우에도 22개(낭비 6.8%)임.

</details>

### 4.2 가설 2 · 주소 대기 — 구현으로 해소됨

![인덱스를 읽어야 행의 주소가 나옴](figures-claude/b10-index-then-row.png)

| 구분 | 내용 | 근거 |
|---|---|---|
| 예상 | 인덱스를 읽어야 행의 주소가 나옴 → HBM을 두 번 차례로 다녀옴. 같은 구조인 PyTorch embedding 조회는 HBM 대역폭의 16.5%만 씀 | [Jain 외 (MICRO 2024)][jain] 실측 |
| 확인 | 블록 n을 처리할 때 블록 n+1의 인덱스를 미리 읽어 둠. 주소는 계산만으로 나옴 (block table을 읽지 않음) | 코드 [L515–L520][s515] · [L538–L545][s538] · README |
| 확인 | KV 버퍼 2개를 번갈아 써서, 다음 블록을 읽는 동안 현재 블록을 계산함 | [config.h L34][cfg] · 코드 [L486][s486] |
| 남은 확인 | 남아 있는 메모리 대기 시간 (공개 수치 없음) | 실측 필요 |

| **판정 — 구현으로 해소됨.** 인덱스를 한 블록 앞서 읽고 읽기와 계산을 겹쳐서, 인덱스 대기가 행 읽기를 끊지 않음 |
|---|

<details>
<summary>코드</summary>

```cpp
// Get prefetched token index                                                     // L515
token_index = nxt_token_indexs[round];                                            // L518  한 블록 전에 읽어 둔 값을 씀
nxt_token_indexs[round] = __ldg(gIndices + (block_idx+1)*TOPK_BLOCK_SIZE + idx_in_cluster*(TOPK_BLOCK_SIZE/2) + my_token_idx);   // L520  다음 블록 것을 지금 읽음
int block_index = token_index == -1 ? 0 : (int)((uint32_t)token_index/(uint32_t)page_block_size);   // L538
int rel_idx_in_block = (uint32_t)token_index % (uint32_t)page_block_size;                           // L539
gK_base = k_ptr + block_index*k_block_stride + rel_idx_in_block*k_row_stride;                       // L545  주소는 계산만으로 나옴
```

- README: "Since the index of the page block has already been encoded into `indices_in_kvcache`, the kernel does not require the `block_table` parameter."
- 다른 커널의 효과: embedding 조회에 미리 읽기를 넣자 HBM 대역폭이 329.5 → 약 700 GB/s가 됨(Jain 외 Table IV · VIII).

</details>

### 4.3 가설 3 · 옮기는 방법 — 성립하지만 decode 영향은 작음

![같은 틀로 본 KV 읽기 — dense와 sparse](figures-claude/b11-dense-vs-sparse-steps.png)

| 구분 | 내용 | 근거 |
|---|---|---|
| 예상 | Hopper의 TMA는 간격이 일정한 타일만 옮김 → 흩어진 행은 스레드가 직접 옮겨야 하고 레지스터를 더 씀 | [FlashInfer][flashinfer] §3.2.1 |
| 확인 | 블록(64토큰)마다 dense는 TMA 명령 9개, sparse는 warp load 명령 44번 + 주소 계산임. 읽기 전담 warpgroup이 맡고, 그동안 계산 담당은 행렬곱을 함 | 코드 [sparse L455–L463][s456] · [L576–L623][s576] · [dense L27–L49][dn27] |
| 결과 | 토큰 단위로 흩어 읽는 attention의 속도 차이는 decode 1% 이내 · prefill 약 10%임 | FlashInfer Appendix B 실측 (다른 커널) |
| 결과 | 기준 커널의 실제 병목은 읽기가 아니라 FP8 → BF16 변환이었음. 변환을 CTA 2개가 나눠 맡은 뒤 250 → 410 TFLOPS가 됨 | [FlashMLA 설계 문서][fm-sparse-doc] |
| 남은 확인 | 기준 커널에서 이 손해만의 크기 (토큰당 1.5배에는 변환 · 고정 비용이 섞여 있음) | 실측 필요 |

| **판정 — 성립하지만 decode 영향은 작음.** 스레드의 일(명령 · 레지스터)은 실제로 늘어남. 그러나 그 일은 행렬곱과 겹쳐 돌아서 decode 속도 차이는 1% 이내로 측정됨. 흩어 읽기의 실제 비용은 이 부분임 |
|---|

- **다음 세대 GPU:** Blackwell의 TMA에는 행 번호 4개를 받아 한 번에 모으는 기능(gather4)이 있고, FlashMLA의 Blackwell 커널이 이를 씀([코드][bw583]).

### 4.4 가설 4 · HBM 대역폭 — 미확정 (실측 필요)

![흩어 읽을 때 HBM 대역폭을 얼마나 쓰나 — 공개 측정값](figures-claude/b14-hbm-bandwidth.png)

| 구분 | 내용 | 근거 |
|---|---|---|
| 예상 | 단순 구현의 실측이 낮음: gather() 후 attention 7.3%(H200) · embedding 조회 16.5%(A100) | [Levy (Intel, 2026)][levy] · [Jain 외][jain] 실측 |
| 문턱 | 읽기 효율이 약 70% 아래로 떨어져야 읽기가 행렬곱보다 느려짐 (H800 · H200은 약 49%) | 계산값 (설계 문서의 cycle 수) |
| 추정 | 무작위 위치를 512 B씩 읽으면 84%임(A100) → KV 행 656 B에 대입하면 81 ~ 87% | [Walker (2024)][walker] 실측 → 추정 |
| 해석 | 낮은 값(7 ~ 35%)은 요청을 덜 겹쳐 낸 구현에서 나옴. HBM의 한계가 아님 (가설 2의 문제) | Jain 외: 미리 읽기로 16.5% → 약 35% |
| 남은 확인 | 기준 커널의 HBM 대역폭 사용률. 특히 "행 656 B가 한 덩어리로 읽히는가" | 공개 자료 없음 · 실측 필요 |

| **판정 — 미확정.** 직접 잰 값이 없음. 비슷한 읽기의 실측으로는 80%대로 추정되어 문턱(약 70%)보다 높지만, 전제가 확인되지 않아 실측이 필요함 |
|---|

<details>
<summary>문턱 70%의 계산 · 추정의 전제</summary>

![토큰 1개를 처리할 때 SM 1개가 쓰는 시간](figures-claude/f10-cycles-per-token.png)

- SM 1개가 토큰 1개에 쓰는 시간: 행렬곱 34 cycle · 변환 25 cycle · HBM 읽기 약 24 cycle(대역폭 100% 가정). 세 일은 겹쳐 돌아서 가장 긴 일이 속도를 정함.
- 읽기 효율이 약 70%가 되면 읽기(24 ÷ 0.7 ≈ 34 cycle)가 행렬곱과 같아짐. head 128개가 KV 행 하나를 같이 써서 생기는 여유임.

| 전제 | 기준 커널에서는 | 확인 상태 |
|---|---|---|
| 요청이 충분히 겹침 | CTA가 블록마다 load 명령 44번을 연달아 내고, 버퍼 2개로 다음 블록을 미리 읽음 | 코드로 확인. 배치가 작으면 달라질 수 있음 |
| 행 656 B가 한 덩어리로 읽힘 | 명령 1번은 행마다 64 B만 읽고, 명령 11번을 연달아 냄 | 추정. 틀리면 문턱 아래로 내려갈 수 있음 |
| 읽는 영역이 TLB가 덮는 범위 안에 있음 | A100은 64 GB까지 덮음 | H100 · H800의 범위는 공개되지 않음 |
| GPU가 달라도 비율이 비슷함 | 측정은 A100(HBM2e), 대상은 H800(HBM3) | 추정. 그래서 81 ~ 87%로 넓게 잡음 |

</details>

### 4.5 검증 결과 종합

![가설 4가지의 검증 결과](figures-claude/r04-verdicts.png)

- **세 가설의 손해가 작은 이유는 같음:** KV 행이 656 B로 크고 그 안이 연속임. 그리고 읽기가 계산과 겹쳐 돎.
- **손해가 실제로 있는 곳은 가설 3임:** TMA 대신 스레드가 주소 계산과 load를 직접 함. 바이트 낭비나 기다림은 문제가 아님.

| **핵심** — 기준 커널에서 흩어 읽기의 손해는 "스레드가 직접 옮기는 일"에 있고 decode에서는 계산 뒤에 숨음. HBM 대역폭만 실측으로 확인할 대상으로 남음 |
|---|

---

## 5. 결론

| **답** — 흩어진 KV 읽기는 행 1개당 비용이 dense보다 조금 비싸지만, 확인된 손해는 작고 계산 시간 뒤에 숨음. 읽는 행 수가 64분의 1로 줄어서 긴 문맥에서는 DSA의 attention 커널이 훨씬 빠름 |
|---|

![dense와 비교](figures-claude/b13-total-cost.png)

| 항목 | Full MLA (dense) | DSA (sparse) |
|---|---|---|
| 읽는 행 수 | 문맥 전체 (128K면 131,072행) | 2,048행으로 고정 |
| 토큰 1개를 처리하는 시간 | 1 | 약 1.5 (변환 · 고정 비용 포함) |
| attention 커널 시간 | 문맥 길이에 비례 | 문맥 길이와 무관 |
| 추가로 드는 일 | 없음 | 색인 점수 · top-k가 문맥 전체를 훑음 |

- **손익:** 문맥이 약 3,000토큰보다 길면 DSA가 빠르고, 128K에서는 약 44배 빠름(131,072 ÷ 3,000). 설계 문서의 "sparse 2,048토큰 ≈ dense 약 3,000토큰"에서 나온 값임.
- **빠진 비용:** 색인 점수 · top-k 시간은 별도임. 색인 키 읽기는 Full MLA KV 읽기의 11%이고 연속 읽기임.

### 남은 확인 — 실측 계획

| 확인할 것 | 방법 (Nsight Compute) | 관련 가설 |
|---|---|---|
| HBM 대역폭 사용률이 문턱 70%를 넘는가 | `dram__throughput.avg.pct_of_peak_sustained_elapsed` | 4 |
| 실제로 읽은 바이트가 이론값과 같은가 | `dram__bytes_read.sum` ↔ 2,048 × 656 B × 배치 | 1 |
| 메모리 대기가 얼마나 남는가 | stall 이유 중 Long Scoreboard 비율 | 2 |
| 흩어짐 자체가 만드는 손해 | 인덱스를 무작위로 줄 때와 연속(0 ~ 2,047)으로 줄 때의 시간 비교 · 배치 1과 128 | 3 · 4 |

- **준비:** H100 또는 H200 · FlashMLA `ba89a34` 커밋 · GPU 성능 카운터 권한. 절차는 [sparse-kv-gpu-study-claude.md](sparse-kv-gpu-study-claude.md) 6장.

<details>
<summary>비효율이 드러나는 조건 (기준 커널 밖)</summary>

| 조건 | 비효율이 드러나는 이유 | 기준 커널에 해당하나 |
|---|---|---|
| 한 곳에서 읽는 양이 작을 때 (4 B씩 32곳 등) | 섹터 32 B 중 일부만 써서 최대 8배를 가져옴 | 해당 없음. KV 행은 656 B임 |
| KV를 page 단위로 가져올 때 | 고른 토큰은 page를 일부만 채움 (가져온 page의 평균 35%만 쓰인다는 분석) | 해당 없음. 행 단위로 읽음 |
| 단순하게 구현할 때 | gather()로 새 텐서에 복사한 뒤 일반 attention을 돌리면 읽기 → 쓰기 → 다시 읽기가 됨 | 해당 없음. 전용 커널임 |
| 요청을 겹쳐 내지 않을 때 | 인덱스 → 행의 기다림이 그대로 드러남 | 해당 없음. 인덱스를 미리 읽음 |
| 계산 쪽 레지스터가 빠듯할 때 (prefill) | 주소 계산에 레지스터를 써서 한 번에 처리하는 KV 양을 줄여야 함 | decode는 해당 없음. FlashInfer prefill에서 약 10% |
| 배치가 작을 때 | 일하는 SM이 적어 겹쳐 낼 요청이 줄어듦 | 공개 수치 없음. 실측 대상 |
| KV 1 B당 계산이 적은 모델 | 읽기가 병목이라 읽기 효율이 곧바로 속도에 드러남 | MLA는 head 128개가 행을 같이 써서 해당이 적음 |

<sub>※ Levy (2026)의 7.3%는 "단순하게 구현할 때"의 값임. 전용 커널의 효율로 쓰지 않음.</sub>

</details>

---

## 출처

| 출처 | 이 보고서에서 쓴 내용 |
|---|---|
| [FlashMLA sparse 설계 문서 (2025-09)][fm-sparse-doc] · [README][fm-readme] | 656 B 행 형식 · 행렬곱 34 / 변환 50 cycle · 250 → 410 TFLOPS · dense 약 3,000토큰 비교 · 인덱스 형식 |
| [FlashMLA dense 설계 문서 (2025-04)][fm-dense-doc] | TMA 복사 9개 · 3,000 GB/s · H800 스펙 |
| FlashMLA 코드 `ba89a34`: [sparse decode][sp] · [config.h][cfg] · [dense decode][dn] · [Blackwell][bw583] | load 명령 11번 · 인덱스 미리 읽기 · 주소 계산 · 버퍼 2개 · TMA 복사 · gather4 |
| [DeepGEMM 색인 점수 커널][dg204] | 색인 키를 TMA로 연속 읽음 |
| [FlashInfer (MLSys 2025)][flashinfer] §3.2.1 · Appendix B | Hopper TMA의 한계 · decode 1% 이내 / prefill 약 10% |
| [Walker (2024)][walker] §2.1 | A100에서 무작위 위치를 256 B · 512 B씩 읽을 때의 대역폭 |
| [Jain 외 (MICRO 2024)][jain] | embedding 조회의 HBM 대역폭 (16.5% → 약 35%)과 원인 |
| [Levy (Intel, 2026)][levy] | 단순 구현 DSA의 HBM 대역폭 사용률 7.3% · page 평균 35% 사용 |
| [CUDA Best Practices Guide][cuda-bp] · [Spatter][spatter] | 32 B 단위 요청 · 띄워 읽을 때의 대역폭 감소 |
| dataflow-claude ([Full MLA](../dataflow-claude/models/mla-v31/algo.yaml) · [DSA](../dataflow-claude/models/dsa-v32/algo.yaml)) | 텐서 연산 순서 · 차원 |

<details>
<summary>계산값</summary>

| 값 | 계산 | 종류 |
|---|---|---|
| Full MLA KV 읽기 151 MB | 131,072행 × 1,152 B | 계산값 |
| 색인 키 17.3 MB · 11% | 131,072행 × 132 B · ÷ 151 MB | 계산값 |
| 고른 KV 1.34 MB · 0.9% | 2,048행 × 656 B · ÷ 151 MB (KV 형식을 같게 두면 1.6%) | 계산값 |
| 읽는 양 약 8분의 1 | (17.3 + 1.34) ÷ 151 = 12% | 계산값 |
| 섹터 21개 · 낭비 2.4% | 656 = 32 × 20 + 16 → 21개(672 B) · 16 ÷ 672 | 계산값 (page 시작 32 B 정렬 가정) |
| warp load 명령 44번 | warp 4개 × (FP8 8번 + scale 1번 + RoPE 2번) | 코드 |
| 행렬곱 34 cycle | 64 head × (576 + 512) × 2 ÷ 4,096 FLOP/cycle | 문서 |
| 변환 50 → 25 cycle | (1/64 + 1/64 + 1/16 + 1/256) × 512 · CTA 2개가 나눠 맡아 절반 | 문서 · 계산값 |
| 읽기 24 cycle | 328 B(행의 절반, CTA 1개 몫) ÷ 13.9 B/cycle (= 3.35 TB/s ÷ 132 ÷ 1.83 GHz) | 계산값 |
| 문턱 약 70% · H200 약 49% | 24 ÷ 34 · (24 × 3.35 ÷ 4.8) ÷ 34 | 계산값 |
| 무작위 읽기 74% · 84% | 1,400 · 1,600 GB/s ÷ 약 1,900 GB/s | 실측 (Walker, A100) |
| KV 행 656 B에서 81 ~ 87% | Walker의 두 값을 "시간 = 고정 비용 + 바이트 ÷ 속도"에 맞추면 고정 비용 ≈ 87 B → 656 B에서 약 87%. H800은 대역폭이 1.64배라 고정 비용 ≈ 143 B → 약 81% | 추정 |
| 토큰 1개당 약 1.5배 · 128K에서 약 44배 | 3,000 ÷ 2,048 · 131,072 ÷ 3,000 | 문서 값으로 계산 |

</details>

<details>
<summary>용어</summary>

| 말 | 뜻 |
|---|---|
| Full MLA · DSA | 지난 토큰의 KV를 전부 읽는 attention (DeepSeek-V3.1) · 색인 점수로 고른 2,048개의 KV만 읽는 attention (DeepSeek-V3.2) |
| KV 행 | 토큰 1개의 KV 데이터(값 576개). 메모리에서 이어진 한 덩어리 (BF16 1,152 B · FP8 656 B) |
| 색인 키 · 인덱스 | 토큰을 고르려고 따로 저장하는 작은 키(토큰당 132 B) · top-k가 고른 토큰의 위치 번호 |
| HBM · SM | GPU의 큰 메모리(KV cache가 있는 곳) · GPU의 계산 단위(H800에 132개) |
| CTA · warp · lane | SM 1개에서 도는 스레드 묶음 · 같은 명령을 함께 실행하는 스레드 32개 · 그 안의 스레드 1개 |
| 섹터 · load 명령 | 메모리가 데이터를 내주는 최소 단위 32 B · 주소를 주고 메모리의 값을 가져오는 명령 |
| TMA | Hopper GPU의 복사 장치. 명령 1개로 간격이 일정한 사각 타일을 통째로 옮김 |
| HBM 대역폭 사용률 | HBM이 낼 수 있는 최대 속도 중 실제로 쓴 비율 |

<sub>※ 그림과 함께 한 설명은 [sparse-kv-gpu-basics-claude.md](sparse-kv-gpu-basics-claude.md) 1 ~ 3장.</sub>

</details>

[fm]: https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7
[fm-readme]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/README.md
[fm-sparse-doc]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250929-hopper-fp8-sparse-deep-dive.md
[fm-dense-doc]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/docs/20250422-new-kernel-deep-dive.md
[sp]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh
[cfg]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/config.h#L20-L34
[s456]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L455-L463
[s486]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L486
[s515]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L515-L520
[s538]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L538-L547
[s576]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L576-L598
[s601]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/sparse/splitkv_mla.cuh#L600-L623
[dn]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh
[dn27]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L27-L49
[bw583]: https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/csrc/kernels/sm100/decode/sparse/head64/kernel.cuh#L583-L590
[dg204]: https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_paged_mqa_logits.cuh#L204-L208
[flashinfer]: https://arxiv.org/abs/2501.01005
[walker]: https://arxiv.org/abs/2405.11425
[jain]: https://arxiv.org/abs/2410.22249
[levy]: https://arxiv.org/abs/2603.13430
[spatter]: https://arxiv.org/abs/1811.03743
[cuda-bp]: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#coalesced-access-to-global-memory
