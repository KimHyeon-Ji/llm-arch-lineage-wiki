# Sparse · Linear attention 시뮬레이터 모델링 — LLMServingSim 기준

LLMServingSim의 attention 비용(roofline + 오버헤드)을 sparse · linear attention에 맞게 나누는 방법 정리.

**문서: [attention_roofline_model.md](attention_roofline_model.md) — Python roofline 식으로 보는 sparse · linear attention (그림 없음, 기본본)**

- 그림이 있는 이전 판: [guide-roofline.md](guide-roofline.md) (그림 7장, prefill op 3개 · 부록 수치 포함)
- 기준 시뮬레이터: `~/vLLMsim/LLMServingSim` `rebuttal-minimax-eagle3` 브랜치 (2026-12-02 확인)
- 기준 수치: [dataflow-claude](../dataflow-claude/README.md)의 yaml 장부 (커널별 HBM 읽기 · 쓰기)

## 파일

| 파일 | 내용 |
|---|---|
| [attention_roofline_model.md](attention_roofline_model.md) | 본문 — 기본 roofline → attention별 입력값 표 → 커널의 KV 읽기(sequential vs random) → Sparse(흩어진 읽기 · token vs block) → Linear(State 읽기 · 쓰기) → KV 압축 저장(CSA · HCA) |
| [guide-roofline.md](guide-roofline.md) | 그림이 있는 이전 판 |
| [sparse-kv-read-report-claude.md](sparse-kv-read-report-claude.md) | 보고서 — 흩어진 KV 읽기: roofline 표현 · 유효 대역폭 모델링 깊이(6단계 · 최근 사례) · 모델 4종 decode 1스텝 중 비중 (그림 kvr-1 ~ 3, 수치 [tools/make_kvread_report.py](tools/make_kvread_report.py)) |
| [figures/](figures/) | s0 · s1 · s2b · s3b · s4b (0 ~ 4절), l1 · l5 (5 · 6절) |
| [tools/make_roofline_figs.py](tools/make_roofline_figs.py) | 두 그림 스크립트가 같이 쓰는 색 · 그리기 도구(CropFig 등) · 수치 함수 + 본문 수치 출력 |
| [tools/make_sparse_frames.py](tools/make_sparse_frames.py) | s0 · s1 · s2b · s3b · s4b 그림 (같은 틀 도구 `frame` · `data_card` · `op_card` · `tag`) |
| [tools/make_linear_frames.py](tools/make_linear_frames.py) | l1 · l5 그림 + prefill op별 수치 (`print`) |
| [tools/sim_terms.py](tools/sim_terms.py) | dataflow 장부에서 모델 차원 · 층 1개 이동량 · DSA op 목록을 읽음 |

## 그림 다시 만들기

dataflow-claude 도구가 torch를 import하므로 torch 있는 venv를 씀.

```
<op-extraction-project>/llm-arch-tracer/.venv/Scripts/python.exe tools/make_sparse_frames.py        # s0 · s1 · s2b · s3b · s4b
<op-extraction-project>/llm-arch-tracer/.venv/Scripts/python.exe tools/make_linear_frames.py        # l1 · l5
<op-extraction-project>/llm-arch-tracer/.venv/Scripts/python.exe tools/make_roofline_figs.py        # 본문 수치
```

- 이름을 붙이면 그 그림만 만듦 (예: `make_sparse_frames.py s2b s4b`)
