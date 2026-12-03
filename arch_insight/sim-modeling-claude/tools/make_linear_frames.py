"""linear attention을 roofline 식에 넣는 과정 — sparse와 같은 틀(왼쪽 실제 연산 · 오른쪽 roofline 식).

  <venv python> tools/make_linear_frames.py [l0 l1 ...]   → figures/l*.svg · *.png

l0-now        지금 시뮬레이터: linear 층을 '짧은 창 attention'으로 대신 셈 → state가 빠짐
l1-state      state S를 읽고 S를 씀 — B = 2S, M = S, 문맥 T가 식에서 사라짐
l2-shape      읽는 모양 · 연산기 — 큰 덩어리라 η ≈ 1, 일반 연산기라 계산 피크가 다름
l3-knobs      종류별 손잡이 — state 모양 · 갱신 규칙 · 감쇠 · 합성곱
l4-others     그 밖의 요소 — SM 채움 · op 수 · snapshot · 섞인 배치
l5-prefill    prefill — chunk 단위 행렬 곱, decode와 다른 식
l6-final      완성된 식 + hybrid 모델 전체
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import make_sparse_frames as sf   # noqa: E402

rf, df, st, mr = sf.rf, sf.df, sf.st, sf.mr
INK, MU = sf.INK, sf.MU
READ_C, PINK, TEAL, DONE_C, MISS_C = sf.READ_C, sf.PINK, sf.TEAL, sf.DONE_C, sf.MISS_C
WRITE_C, CMP_C = rf.WRITE_C, rf.CMP_C
arrow, kb, tag = sf.arrow, sf.kb, sf.tag
frame, formula, data_card, op_card = sf.frame, sf.formula, sf.data_card, sf.op_card
HL_S = sf.HL_S
BW, PV, P16 = rf.BW, rf.PV, rf.P16
GREEN, GREEN_L = mr.GREEN, "#d4f0e3"


# ------------------------------------------------------------------ 수치
def kda():
    d = st.D("kda-k3", 1, 131072)
    S = d["state_b"] * d["n_h"] * d["d_k"] * d["d_v"]
    o = st.ops_layer("kda-k3", 1, 131072)
    conv = o["conv_r"]
    F = 7 * d["n_h"] * d["d_k"] * d["d_v"]
    win = 128 * 2 * (512 + 64)                 # 지금 근사: MLA latent BF16 128줄 (Kimi-K3 config)
    return dict(S=S, conv=conv, F=F, H=d["n_h"], dk=d["d_k"], dv=d["d_v"], win=win,
                tm=(2 * S + 2 * conv) / BW, tc=F / PV, head=d["d_k"] * d["d_v"] * d["state_b"])


def prefill(T=8192, C=64):
    k = kda()
    F = T * k["H"] * st.chunk_flops_per_token_head(k["dk"], k["dv"], C)
    hb = 2 * (T / C) * k["H"] * k["dk"] * k["dv"] * 2          # chunk 경계 state, BF16, 쓰기 + 읽기
    return dict(T=T, C=C, F=F, hb=hb, tc=F / P16, tm=hb / BW)


# ------------------------------------------------------------------ 왼쪽: linear 층 decode
def linear_left(f, hl_op=None, hl_state=False, write_x=1):
    data_card(f, 70, 168, 240, "conv state · (K−1)줄", PINK, 3, sel=(0, 1, 2), light="#fde7f0", dark="#f3a9c6")
    data_card(f, 340, 168, 640, "state S · 요청마다 고정 크기", GREEN, 16, sel=tuple(range(16)), light=GREEN_L, dark="#7fd1ad")
    if hl_state:
        f.raw(f'<rect x="334" y="162" width="652" height="108" rx="12" fill="none" stroke="{HL_S}" stroke-width="2.4"/>')
    boxes = [(70, 310, "짧은 합성곱", "일반 연산기", GREEN), (340, 760, "state 갱신", "일반 연산기 FP32", GREEN),
             (800, 990, "gate · 출력", "일반 연산기", GREEN)]
    for i, (x0, x1, t, u, c) in enumerate(boxes):
        op_card(f, x0, x1, t, u, c, hl=(hl_op == t))
        if i < len(boxes) - 1:
            df.dash_arrow(f, x1 + 6, 482, boxes[i + 1][0] - 4)
    arrow(f, 160, 266, 160, 428, READ_C, 3)
    arrow(f, 220, 428, 220, 268, WRITE_C, 3)
    arrow(f, 480, 266, 480, 428, READ_C, 12)
    arrow(f, 640, 428, 640, 268, WRITE_C, 12 * write_x)


# ------------------------------------------------------------------ l0 지금 시뮬레이터
def l0():
    k = kda()
    actual = 2 * k["S"] + 2 * k["conv"]
    f = frame("l0-now", "Linear 기준 — 지금 시뮬레이터는 linear 층을 '짧은 창 attention'으로 대신 셈",
              "KDA + DSA의 KDA 층 · Kimi-K3 설정 = MLA 모양 attention이 최근 128줄만 읽음 · 요청 1개 · decode 1스텝")
    data_card(f, 70, 168, 240, "conv state", "#c9ccd6", 3, sel=(), light="#eef0f4")
    f.raw('<rect x="64" y="162" width="252" height="108" rx="12" fill="none" stroke="#b42318" stroke-width="2" stroke-dasharray="6 4"/>')
    data_card(f, 340, 168, 640, "KV 창 · 최근 128줄 (state 대신)", mr.BLUE, 16, sel=tuple(range(16)))
    op_card(f, 340, 760, "attention (창 128줄)", "tensor core BF16", TEAL)
    arrow(f, 550, 266, 550, 428, READ_C, 4)
    tag(f, 572, 352, f"읽기 128·r = {kb(k['win'])}", READ_C)
    tag(f, 190, 300, "state · conv state = 안 셈", MISS_C, "middle", 13)
    formula(f, "t = max(  128·r ÷ BW ,  F ÷ P  )",
            [("읽기 B = 창 128줄 × r", READ_C, False),
             ("state 읽기 · 쓰기 = 0  (빠짐)", MISS_C, True),
             (f"실제 이동 {kb(actual)}의 1/{actual / k['win']:.0f}만 셈", MU, False)],
            ("저장량 M = 0  (linear 층)", "메모리 모델의 요청당 고정 칸이 0 → 배치를 실제보다 크게 잡음"),
            "지금: state가 시간에도, 저장량에도 안 들어감",
            "이 틀을 그대로 두고, linear 층이 실제로 하는 일로 하나씩 바꿔 감")
    mr.save(f)


# ------------------------------------------------------------------ l1 state 읽기 + 쓰기
def l1():
    k = kda()
    f = frame("l1-state", "Linear ① state S를 읽고 같은 크기로 다시 씀 — B = 2S, M = S, 문맥 T가 식에서 사라짐",
              f"KDA 층 · S = head {k['H']} × {k['dk']} × {k['dv']} × 4 B = {kb(k['S'])} · 요청 1개 · decode 1스텝")
    linear_left(f)
    tag(f, 498, 352, "읽기 S", READ_C)
    tag(f, 658, 352, "쓰기 S", WRITE_C)
    tag(f, 190, 352, "conv (작음)", MU, "middle", 13)
    formula(f, "t = max(  2S ÷ BW ,  F ÷ P_일반  )",
            [("이동 B = 읽기 S + 쓰기 S = 2S", READ_C, True),
             ("계산 F ≈ 7·H·d_k·d_v  (원소마다 곱 · 더하기)", CMP_C, False),
             (f"예측: 메모리 {k['tm'] * 1e6:.1f} µs · 계산 {k['tc'] * 1e6:.2f} µs", MU, False)],
            (f"저장량 M = S (+ conv)  = {kb(k['S'] + k['conv'])}", "문맥 T와 무관 · 메모리 모델의 '요청당 고정' 칸"),
            "T가 사라지고, 쓰기가 읽기만큼 생김",
            "KV는 1줄만 새로 쓰지만 state는 전부 다시 씀 — 저장량 S, 스텝 이동 2S (config만으로 계산)")
    mr.save(f)


# ------------------------------------------------------------------ l2 읽는 모양 · 연산기
def l2():
    k = kda()
    f = frame("l2-shape", "Linear ② 읽는 모양 · 연산기 — 큰 덩어리라 η ≈ 1, 대신 tensor core가 아닌 일반 연산기",
              f"head 1개 state = {k['dk']} × {k['dv']} × 4 B = {k['head'] // 1024} KB를 이어서 읽음 · 원소 하나에 계산 약 7회 · 이동 8 B")
    linear_left(f, hl_op="state 갱신", hl_state=True)
    tag(f, 660, 300, f"head마다 {k['head'] // 1024} KB 덩어리", READ_C)
    formula(f, "t = max(  2S ÷ (BW·η) ,  F ÷ P_일반  )",
            [("η ≈ 1  (덩어리가 커서 흩어진 읽기 문제 없음)", READ_C, True),
             (f"P_일반 = {PV / 1e12:.0f} TFLOPS  (tensor core BF16의 {PV / P16:.0%})", CMP_C, True),
             (f"1바이트당 계산 {k['F'] / (2 * k['S']):.1f}회 → 메모리 항이 정함", MU, False)],
            ("저장량 M = S  (그대로)", "읽는 모양 · 연산기는 저장량과 무관"),
            "새 항 없음 — η ≈ 1, 피크만 일반 연산기 값으로",
            "sparse의 '흩어진 읽기'와 반대 — state는 크게 이어서 읽어 η 걱정이 적고, 계산도 시간을 거의 안 정함")
    mr.save(f)


# ------------------------------------------------------------------ l3 종류별 손잡이
def l3():
    f = frame("l3-knobs", "Linear ③ 종류별 손잡이 — RetNet · Mamba2 · GLA · GDN · KDA는 같은 op에 값만 다름",
              "모두 'state를 줄이고(감쇠) 새 값을 더하는(갱신)' 같은 틀 · 번호 = 오른쪽 식의 손잡이")
    linear_left(f, hl_state=True)
    df.marker(f, 960, 176, 1, MISS_C)
    df.marker(f, 740, 440, 2, MISS_C)
    df.marker(f, 980, 440, 3, MISS_C)
    df.marker(f, 290, 176, 4, MISS_C)
    formula(f, "t = max(  2·S ÷ BW ,  c·H·d_k·d_v ÷ P_일반  )",
            [("① S = H × d_k × d_v × 바이트  (모양 · 정밀도)", READ_C, True),
             ("② c ≈ 5 더하기형 · 7 delta형  (갱신 규칙)", CMP_C, True),
             ("③ 감쇠를 채널마다 → 감쇠 투영 가중치 추가", INK, True),
             ("④ 합성곱 있으면 + conv state (K−1)줄", INK, True)],
            ("저장량 M = S (+ conv)  — ①이 정함", "FP32 → BF16이면 저장 · 이동 모두 절반"),
            "op는 하나 — 종류는 손잡이 값으로",
            "decode에서는 어느 종류든 2S ÷ BW가 시간을 정함 → 종류 차이는 주로 ① S 크기로 드러남")
    mr.save(f)


# ------------------------------------------------------------------ l4 그 밖의 요소
def l4():
    k = kda()
    f = frame("l4-others", "Linear ④ 그 밖의 요소 — SM 채움 · op 수 · snapshot, 그리고 섞인 배치는 오히려 쉬움",
              "번호 = 오른쪽 식의 줄 · 요청 B개")
    linear_left(f)
    df.marker(f, 150, 426, 1, MISS_C)
    df.marker(f, 330, 482, 2, MISS_C)
    df.marker(f, 680, 300, 3, MISS_C)
    tag(f, 166, 432, f"행 = 요청 × head {k['H']}", MISS_C, "start", 12.5)
    formula(f, "t = max( B·2S ÷ BW_eff , B·F ÷ P_일반 ) + n_op·t고정",
            [(f"① SM 채움: 행 = 요청 × head ({k['H']}) → 요청 1개도 꽤 참", INK, True),
             ("② op 수: 합성곱 · state 갱신 · gate → n_op · t고정", INK, True),
             ("③ snapshot: 추측 디코딩이면 쓰기 × (draft + 1)", INK, True),
             ("④ 섞인 배치: T가 없어 요청마다 같음 → 그냥 × B", INK, False)],
            ("저장량 M = S + conv  (+ S × snapshot 수)", "prefix cache · 추측 디코딩에서 위치마다 state를 따로 저장"),
            "③만 바이트 추가 · ① 계수 · ② 고정 비용",
            "sparse와 달리 행이 넉넉하고(head 수만큼) 문맥 길이와 무관 → 요청이 적을 때의 오차가 작은 편")
    mr.save(f)


# ------------------------------------------------------------------ l5 prefill
def l5():
    p = prefill()
    f = frame("l5-prefill", "Linear ⑤ prefill — 토큰을 chunk(64개)씩 묶어 행렬 곱으로 계산, decode와 다른 식",
              f"KDA 층 · prompt {p['T'] // 1024}K · 요청 1개 · S_h = chunk 경계 state 1개 (BF16 가정, S의 절반) · 시간 = 예측")
    data_card(f, 70, 168, 450, "q · k · v · 감쇠 · T토큰", mr.BLUE, 12, sel=tuple(range(12)))
    data_card(f, 550, 168, 430, "chunk 경계 state · T÷C개", GREEN, 8, sel=tuple(range(8)), light=GREEN_L, dark="#7fd1ad")
    op_card(f, 200, 760, "chunk scan · C토큰씩", "tensor core BF16", TEAL, hl=True)
    op_card(f, 800, 990, "출력", "일반 연산기", GREEN)
    df.dash_arrow(f, 766, 482, 796)
    arrow(f, 300, 266, 300, 428, READ_C, 8)
    arrow(f, 680, 428, 680, 268, WRITE_C, 8)
    arrow(f, 740, 266, 740, 428, READ_C, 8)
    tag(f, 318, 352, "활성값 (T에 비례)", READ_C)
    tag(f, 600, 300, "쓰기 · 읽기", MU, "end", 13)
    formula(f, "t = max(  B_prefill ÷ BW ,  T·H·f_chunk ÷ P_BF16  )",
            [("계산: chunk 안은 행렬 곱 → tensor core 피크", CMP_C, True),
             ("f_chunk ≈ 6·d_k·d_v + C·(6d_k + 4d_v) + ⅔C²  (delta형)", MU, False),
             ("바이트: 활성값 + chunk 경계 state (T÷C)·S_h × 2", READ_C, True),
             (f"{p['T'] // 1024}K: 계산 {p['tc'] * 1e6:.0f} µs · chunk state 왕복 {p['tm'] * 1e6:.0f} µs", MU, False)],
            ("저장량 M = S  (마지막 state만 남김)", "chunk 경계 state는 prefill 중에만 쓰고 버림"),
            "prefill은 따로 — T에 비례 · tensor core",
            "decode(2S ÷ BW, 일반 연산기)와 prefill(T에 비례, tensor core)은 식이 달라 op를 따로 둠")
    mr.save(f)


# ------------------------------------------------------------------ l6 완성
def l6():
    f = frame("l6-final", "Linear 완성 — 같은 틀에서 ① ~ ⑤를 얹은 식과 hybrid 모델 전체",
              "decode 1스텝 · 요청 B개 · hybrid = linear 층 L_lin개 + attention 층 L_attn개")
    linear_left(f)
    formula(f, "t_step = L_lin · t_linear + L_attn · t_attn",
            [("t_linear = max( B·(2S + conv) ÷ BW_eff , B·c·H·d_k·d_v ÷ P_일반 )", READ_C, False),
             ("+ n_op · t고정 · 추측 디코딩이면 쓰기 × (draft + 1)", INK, False),
             ("prefill: max( 활성값 + (T÷C)·2·S_h ÷ BW , T·H·f_chunk ÷ P )", CMP_C, False),
             ("t_attn = sparse 식 (3.6) 또는 Full 식", MU, False)],
            ("M = L_lin·(S + conv) + L_attn·T·(토큰당 KV)", "요청당 고정 + 토큰에 비례 — 메모리 모델의 두 칸"),
            "config: S · c · conv · 층 수 / 측정: BW_eff · t고정 · prefill 효율",
            "지금 근사(짧은 창 attention, 저장 0)를 'state 갱신 op 하나 + 요청당 고정 칸'으로 바꾸는 것이 핵심")
    mr.save(f)


ALL = (l0, l1, l2, l3, l4, l5, l6)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "print":
        print(kda(), prefill())
    else:
        only = sys.argv[1:]
        for g in ALL:
            if not only or g.__name__ in only:
                g()
