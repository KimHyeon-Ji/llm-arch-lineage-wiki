# Sparse · Linear attention 시뮬레이터 모델링 — LLMServingSim 기준

LLMServingSim의 attention 비용(roofline + 오버헤드)을 sparse · linear attention에 맞게 나누는 방법 정리.

**문서: [guide-roofline.md](guide-roofline.md) — roofline 수식으로 보는 sparse · linear attention (그림 17장)**

- 한눈에 · 쓰는 말 · 기호 → roofline 식(+ op마다 고정 시간) → Full → Sparse(저장량 · 읽기량 · 계산량 · 연속 vs 흩어진 읽기 · 블록 vs 토큰 · top-k · prefill) → Linear(state 읽기 · 쓰기 · 연산기 · 읽는 모양 · prefill op 3개) → 정리 → 부록(흩어진 읽기 손해 원인 · 검토표)
- 절마다 같은 틀의 그림(왼쪽 실제 연산 ↔ 오른쪽 roofline 식, 바뀐 곳은 노란색) + 칸 그림(무엇이 바뀌고 식에 어떻게 넣나, HW 값)
- 기준 시뮬레이터: `~/vLLMsim/LLMServingSim` `rebuttal-minimax-eagle3` 브랜치 (2026-12-02 확인)
- 기준 수치: [dataflow-claude](../dataflow-claude/README.md)의 yaml 장부 (커널별 HBM 읽기 · 쓰기)

## 파일

| 파일 | 내용 |
|---|---|
| [guide-roofline.md](guide-roofline.md) | 본문 |
| [figures/](figures/) | r1 (roofline), s0 ~ s5b (sparse), l1 ~ l5b (linear) — 'b'가 붙은 것은 칸 그림 |
| [tools/make_roofline_figs.py](tools/make_roofline_figs.py) | r1 그림 + 세 스크립트가 같이 쓰는 색 · 그리기 도구 · 수치 함수 (decode · prefill) |
| [tools/make_sparse_frames.py](tools/make_sparse_frames.py) | s0 ~ s5b 그림 (같은 틀 도구 `frame` · `formula` · `data_card` · `op_card` · `hw_box`) |
| [tools/make_linear_frames.py](tools/make_linear_frames.py) | l1 · l1b · l2 · l2b · l5 · l5b 그림 |
| [tools/sim_terms.py](tools/sim_terms.py) | dataflow 장부에서 모델 차원 · 층 1개 이동량 · DSA op 목록을 읽음 |

## 그림 다시 만들기

dataflow-claude 도구가 torch를 import하므로 torch 있는 venv를 씀.

```
<op-extraction-project>/llm-arch-tracer/.venv/Scripts/python.exe tools/make_roofline_figs.py        # r1
<op-extraction-project>/llm-arch-tracer/.venv/Scripts/python.exe tools/make_sparse_frames.py        # s0 ~ s5b
<op-extraction-project>/llm-arch-tracer/.venv/Scripts/python.exe tools/make_linear_frames.py        # l1 ~ l5b
<op-extraction-project>/llm-arch-tracer/.venv/Scripts/python.exe tools/make_roofline_figs.py print  # 본문 수치
```

- 이름을 붙이면 그 그림만 만듦 (예: `make_sparse_frames.py s2 s4`)
