# Sparse · Linear attention 시뮬레이터 모델링 — LLMServingSim 기준

LLMServingSim의 attention 비용(roofline + 오버헤드)을 sparse · linear attention에 맞게 나누는 방법 정리.

**문서: [guide-roofline.md](guide-roofline.md) — roofline 수식으로 보는 sparse · linear attention (그림 13장)**

- 한눈에 · 쓰는 말 · 기호 → roofline(글로만) → Full → Sparse(저장량 ≠ 읽기량 · 연속 vs 흩어진 읽기 · 토큰 vs 블록 · top-k) → Linear(state 읽기 · 쓰기 · 연산기 · prefill op 3개) → 정리 → 부록(검토표)
- 절마다 같은 틀의 그림(위 HBM · 아래 SM · 화살표 = 읽는 양) + 핵심만 담은 칸 그림. 식 · 설명은 본문 글로
- 기준 시뮬레이터: `~/vLLMsim/LLMServingSim` `rebuttal-minimax-eagle3` 브랜치 (2026-12-02 확인)
- 기준 수치: [dataflow-claude](../dataflow-claude/README.md)의 yaml 장부 (커널별 HBM 읽기 · 쓰기)

## 파일

| 파일 | 내용 |
|---|---|
| [guide-roofline.md](guide-roofline.md) | 본문 |
| [figures/](figures/) | s0 ~ s4b (sparse), l1 ~ l5b (linear) — 'b'가 붙은 것은 칸 그림 |
| [tools/make_roofline_figs.py](tools/make_roofline_figs.py) | 두 그림 스크립트가 같이 쓰는 색 · 그리기 도구(CropFig 등) · 수치 함수 + 본문 수치 출력 |
| [tools/make_sparse_frames.py](tools/make_sparse_frames.py) | s0 · s1 · s2 · s2b · s3b · s4 · s4b 그림 (같은 틀 도구 `frame` · `data_card` · `op_card` · `tag`) |
| [tools/make_linear_frames.py](tools/make_linear_frames.py) | l1 · l1b · l2 · l2b · l5 · l5b 그림 |
| [tools/sim_terms.py](tools/sim_terms.py) | dataflow 장부에서 모델 차원 · 층 1개 이동량 · DSA op 목록을 읽음 |

## 그림 다시 만들기

dataflow-claude 도구가 torch를 import하므로 torch 있는 venv를 씀.

```
<op-extraction-project>/llm-arch-tracer/.venv/Scripts/python.exe tools/make_sparse_frames.py        # s0 ~ s4b
<op-extraction-project>/llm-arch-tracer/.venv/Scripts/python.exe tools/make_linear_frames.py        # l1 ~ l5b
<op-extraction-project>/llm-arch-tracer/.venv/Scripts/python.exe tools/make_roofline_figs.py        # 본문 수치
```

- 이름을 붙이면 그 그림만 만듦 (예: `make_sparse_frames.py s2 s4b`)
