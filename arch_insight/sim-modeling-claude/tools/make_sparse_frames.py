"""sparse attention을 roofline 식에 넣는 과정 — 같은 틀(왼쪽 실제 연산 · 오른쪽 roofline 식)로 이어 그림.

  <venv python> tools/make_sparse_frames.py [s0 s1 ...]   → figures/s*.svg · *.png

s0-full       기준: Full — 저장 = 읽기 = T·r
s1-store      저장량과 읽기량 구분 — roofline에는 읽기량만, 저장량은 메모리 모델로
s2-scatter    연속 vs 흩어진 읽기 — 흩어진 분만 BW·η로 나눔
s3-block      블록 vs 토큰 — b가 색인 바이트 · 덩어리 크기를 바꿈
s4-topk       top-k — max 밖에 더하는 새 항 (op를 나눠 더함)
s5-others     그 밖의 요소 — 중간값 · split · SM 채움 · 커널 수
s6-final      완성된 식
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import make_roofline_figs as rf   # noqa: E402

df, st, mr, ms = rf.df, rf.st, rf.mr, rf.ms
W, INK, MU = rf.W, rf.INK, rf.MU
READ_C, KV_L, PINK, TEAL = rf.READ_C, rf.KV_L, rf.PINK, rf.TEAL
HBM_BG, SM_BG, DONE_C, MISS_C = rf.HBM_BG, rf.SM_BG, rf.DONE_C, rf.MISS_C
arrow, kb = rf.arrow, rf.kb
HL, HL_S = "#fff4d1", "#f2c14e"           # 이번 절에서 바뀐 곳
H = 640
SEL_TOK = (2, 7, 11, 14)
SEL_BLK = (8, 9, 10, 11)


# ------------------------------------------------------------------ 그리기 조각
def tag(f, x, y, text, color, anchor="start", size=14):
    """화살표 옆 숫자 라벨 — 흰 바탕 둥근 칸."""
    w = mr.text_w(text, size) + 18
    x0 = x if anchor == "start" else x - w if anchor == "end" else x - w / 2
    f.rect(x0, y - size - 4, w, size + 12, "#ffffff", "#dfe2ec", 8, 1)
    f.text(x0 + w / 2, y + 1, text, size, "middle", 800, color)


def data_card(f, x, y, w, title, color, cells, sel=(), blocks=0, light="#d6e6f8", dark=READ_C):
    """HBM 데이터 카드 — 왼쪽 색 막대 + 제목 + 칸 줄."""
    f.rect(x, y, w, 96, "#ffffff", color, 10, 1.8)
    f.rect(x, y, 8, 96, color, "none", 4)
    f.text(x + 22, y + 28, title, 14.5, weight=800)
    cw = (w - 40) / cells
    for i in range(cells):
        f.rect(x + 22 + i * cw, y + 44, cw - 4, 34, dark if i in sel else light, "none", 3)
    if blocks:
        per = cells // blocks
        for bi in range(blocks):
            bx = x + 19 + bi * per * cw
            f.raw(f'<rect x="{bx:.1f}" y="{y + 40}" width="{per * cw + 2:.1f}" height="42" rx="5" fill="none" '
                  f'stroke="#8a90a2" stroke-width="1.4"/>')


def op_card(f, x0, x1, title, unit, ucol, hl=False, dashed=False):
    y, h = 432, 100
    fill, stroke = (HL, HL_S) if hl else ("#ffffff", "#b8c7e0")
    if dashed:
        f.raw(f'<rect x="{x0}" y="{y}" width="{x1 - x0}" height="{h}" rx="12" fill="{fill}" stroke="{stroke}" '
              f'stroke-width="1.8" stroke-dasharray="6 4"/>')
    else:
        f.rect(x0, y, x1 - x0, h, fill, stroke, 12, 2 if hl else 1.6)
    f.text((x0 + x1) / 2, y + 40, title, 17, "middle", 800)
    pw = mr.text_w(unit, 12.5) + 20
    f.rect((x0 + x1) / 2 - pw / 2, y + 58, pw, 24, ucol, "none", 12)
    f.text((x0 + x1) / 2, y + 75, unit, 12.5, "middle", 800, "#ffffff")


def frame(name, title, sub):
    f = mr.Fig(name, W, H)
    mr.title(f, title, sub)
    f.rect(40, 116, 970, 176, HBM_BG, "none", 12)
    f.text(60, 144, "HBM", 16, weight=800)
    f.text(108, 144, "저장", 13, color=MU)
    f.rect(40, 404, 970, 150, SM_BG, "none", 12)
    f.text(60, 426, "SM", 16, weight=800)
    f.text(96, 426, "계산", 13, color=MU)
    return f


def sparse_left(f, mode, hl_op=None):
    blk = mode == "block"
    data_card(f, 70, 168, 270, "색인 키 · " + ("T ÷ b개" if blk else "T개"), mr.ORANGE, 4 if blk else 12,
              sel=tuple(range(12)), light="#fde3d6", dark="#f6b08f")
    data_card(f, 370, 168, 610, "KV cache · T줄", mr.BLUE, 16, sel=SEL_BLK if blk else SEL_TOK, blocks=4 if blk else 0)
    boxes = [(70, 300, "색인 점수", "tensor core FP8", TEAL), (336, 536, "top-k", "비교 · 선택", PINK),
             (572, 800, "골라 읽기", "tensor core BF16", TEAL)]
    if mode in ("others", "final"):
        boxes.append((836, 990, "합치기", "split일 때", mr.GREEN))
    for i, (x0, x1, t, u, c) in enumerate(boxes):
        op_card(f, x0, x1, t, u, c, hl=(hl_op == t), dashed=(t == "합치기"))
        if i < len(boxes) - 1:
            df.dash_arrow(f, x1 + 6, 482, boxes[i + 1][0] - 4)
    arrow(f, 185, 266, 185, 428, READ_C, 4 if blk else 9)
    if blk:
        arrow(f, 690, 266, 690, 428, READ_C, 6)
    else:
        for i in SEL_TOK:
            x = 392 + i * (570 / 16) + 15
            arrow(f, x, 266, 690 + (x - 690) * 0.45, 428, READ_C, 2.4)


def formula(f, main, rows, store, answer, take):
    """오른쪽 roofline 카드. rows = [(텍스트, 색, 강조)]."""
    x0, x1 = 1040, 1720
    f.rect(x0, 116, x1 - x0, 300, "#ffffff", "#dfe2ec", 14, 1.6)
    pw = mr.text_w("roofline 식", 13) + 22
    f.rect(x0 + 20, 134, pw, 26, DONE_C, "none", 13)
    f.text(x0 + 20 + pw / 2, 152, "roofline 식", 13, "middle", 800, "#ffffff")
    f.text((x0 + x1) / 2, 204, main, 21, "middle", 800)
    y = 252
    for t, c, hl in rows:
        if hl:
            f.rect(x0 + 18, y - 24, x1 - x0 - 36, 38, HL, HL_S, 8, 1.4)
        f.raw(f'<circle cx="{x0 + 38}" cy="{y - 5}" r="5" fill="{c}"/>')
        f.text(x0 + 54, y + 1, t, 16, weight=700, color=INK)
        y += 44
    # 저장량 카드
    f.rect(x0, 432, x1 - x0, 82, "#ffffff", mr.GREEN, 12, 1.8)
    f.rect(x0, 432, 8, 82, mr.GREEN, "none", 4)
    f.text(x0 + 24, 466, store[0], 17, weight=800, color=mr.GREEN)
    f.text(x0 + 24, 494, store[1], 13.5, weight=600, color=MU)
    # 답
    f.rect(x0, 528, x1 - x0, 52, DONE_C, "none", 26)
    f.text((x0 + x1) / 2, 561, answer, 16, "middle", 800, "#ffffff")
    mr.takeaway(f, 618, take)


# ------------------------------------------------------------------ s0 Full
def s0():
    fu = rf.full_terms()
    f = frame("s0-full", "기준 — Full attention: 저장한 KV를 전부 읽음 → 저장량 = 읽기량",
              f"층 1개 · 요청 1개 · decode 1스텝 · r = KV 1줄 {fu['r']} B · T = 문맥 · 숫자 = 128K")
    data_card(f, 70, 168, 910, "KV cache · T줄", mr.BLUE, 24, sel=tuple(range(24)))
    op_card(f, 330, 710, "attention", "tensor core BF16", TEAL)
    arrow(f, 520, 266, 520, 428, READ_C, 14)
    tag(f, 548, 356, f"읽기 T·r = {kb(fu['M'])}", READ_C)
    formula(f, "t = max(  T·r ÷ BW ,  F ÷ P  )",
            [("읽기 B = T·r  (KV 전부)", READ_C, False),
             ("계산 F = 2·H·(d_qk + d_v)·T", rf.CMP_C, False),
             (f"128K 예측: 메모리 {fu['tm'] * 1e6:.0f} µs · 계산 {fu['tc'] * 1e6:.0f} µs", MU, False)],
            ("저장량 M = T·r  (= 읽기 B)", "배치 크기 · 선점 계산에 씀"),
            "지금 시뮬레이터 = 이 식",
            "이 틀을 그대로 두고 sparse에서 바뀌는 곳만 노란색으로 이어 감")
    mr.save(f)


# ------------------------------------------------------------------ s1 저장량 vs 읽기량
def s1():
    fu, ds = rf.full_terms(), rf.dsa_terms()
    f = frame("s1-store", "Sparse ① 저장량 ≠ 읽기량 — roofline에는 읽기량만, 저장량은 배치 잡을 때만",
              f"DSA · r_I = 색인 키 1개 {ds['ri']} B · k = 고르는 수 {ds['k']:,} · 숫자 = 128K")
    sparse_left(f, "store")
    f.raw(f'<rect x="60" y="158" width="930" height="116" rx="14" fill="none" stroke="{mr.GREEN}" stroke-width="2.6" stroke-dasharray="8 5"/>')
    tag(f, 986, 150, "저장 = 색인 키 전부 + KV 전부", mr.GREEN, "end", 13)
    tag(f, 204, 352, "T·r_I", READ_C)
    tag(f, 860, 352, "k·r", READ_C)
    formula(f, "t ≈ max(  B ÷ BW ,  F ÷ P  )",
            [("읽기 B = T·r_I + k·r", READ_C, True),
             ("= 색인 키 전부 + 고른 KV k줄", MU, False),
             (f"128K: B = Full의 {ds['B'] / fu['M']:.0%},  M = Full의 {ds['M'] / fu['M']:.0%}", MU, False)],
            ("저장량 M = T·(r + r_I)", "메모리 모델로만 → 배치 크기 · 선점 (roofline에는 안 들어감)"),
            "새 항 없음 — B 자리에 읽기량, 저장량은 따로",
            "Full은 B = M(숫자 하나), sparse는 B와 M을 따로 계산 — 둘 다 config만으로 가능")
    mr.save(f)


# ------------------------------------------------------------------ s2 연속 vs 흩어짐
def s2():
    f = frame("s2-scatter", "Sparse ② 연속 vs 흩어진 읽기 — 새 항이 아니라, 흩어진 분만 실효 대역폭 BW·η로 나눔",
              "c = 한 번에 이어서 읽는 크기 · η(c) = 그 크기로 읽을 때 나오는 대역폭 비율 (측정)")
    sparse_left(f, "scatter")
    f.raw(f'<rect x="364" y="162" width="622" height="108" rx="12" fill="none" stroke="{HL_S}" stroke-width="2.4"/>')
    tag(f, 204, 352, "연속 — 처음부터 끝까지", READ_C)
    tag(f, 752, 352, "흩어짐 — 656 B씩 k번", MISS_C)
    formula(f, "t ≈ max(  B연속 ÷ BW  +  B흩어짐 ÷ (BW·η) ,  F ÷ P  )",
            [("흩어진 분 = k·r ÷ (BW · η(c))", READ_C, True),
             ("연속 분 = T·r_I ÷ BW  (그대로)", READ_C, False),
             ("c: Full page 42 KB → η ≈ 1 · DSA 656 B → η < 1", MU, False)],
            ("저장량 M = T·(r + r_I)  (그대로)", "읽는 모양은 저장량과 무관"),
            "새 항 없음 — 메모리 항을 나눠 흩어진 분만 η로",
            "필요한 것은 η(c) 표 하나 — 같은 바이트를 덩어리 크기만 바꿔 읽는 마이크로벤치로 측정")
    mr.save(f)


# ------------------------------------------------------------------ s3 블록 vs 토큰
def s3():
    f = frame("s3-block", "Sparse ③ 블록 vs 토큰 — b가 색인 바이트를 줄이고 덩어리를 키움 (KV 바이트는 그대로)",
              "b = 고르는 단위의 토큰 수 (토큰 단위 b = 1 · 그림은 b = 4) · 읽는 예산 k토큰은 같다고 가정")
    sparse_left(f, "block")
    tag(f, 204, 352, "(T ÷ b)·r_I", READ_C)
    tag(f, 710, 352, "k·r · 덩어리 b·r", READ_C)
    formula(f, "t ≈ max( (T÷b)·r_I ÷ BW + k·r ÷ (BW·η(b·r)) , F ÷ P )",
            [("색인: T·r_I → (T ÷ b)·r_I", READ_C, True),
             ("덩어리: r → b·r  (η가 좋아짐)", READ_C, True),
             ("KV 바이트 k·r는 그대로 (예산 고정)", MU, False)],
            ("저장량 M = T·r + (T ÷ b)·r_I", "색인 키 저장도 b분의 1"),
            "새 항 없음 — 파라미터 b가 바이트와 η를 같이 바꿈",
            "b = 1 토큰 단위(DSA) · b = 4 QSA · b = page 크기에 전부 고르면 Full — 같은 식에서 b만 바꿔 비교")
    mr.save(f)


# ------------------------------------------------------------------ s4 top-k
def s4():
    ds = rf.dsa_terms()
    f = frame("s4-topk", "Sparse ④ top-k — 바이트 · FLOP로 안 잡혀서 max 밖에 더하는 새 항",
              "op로 나누면 시간 = op마다의 식을 더함 (앞 op가 끝나야 다음 op 시작) · 숫자 = 128K · 요청 1개")
    sparse_left(f, "topk", hl_op="top-k")
    tag(f, 436, 580, "행 수 = 요청 수 · 계산량 ≈ 0", MISS_C, "middle", 13)
    formula(f, "t = t색인 + t top-k + t골라읽기",
            [("t색인 = max( T·r_I ÷ BW , F색인 ÷ P_FP8 )", READ_C, False),
             ("t top-k = max( 행 지연 , 행 수 × T ÷ 처리량 )", MISS_C, True),
             ("t골라읽기 = max( k·r ÷ (BW·η) , F ÷ P )", READ_C, False),
             (f"top-k 예측 {ds['t2'] * 1e6:.1f} µs vs 측정 15 µs (예전 V4 경로, 층당)", MU, False)],
            ("저장량 M = T·(r + r_I)  (그대로)", "top-k는 저장량과 무관"),
            "새 항 있음 — top-k는 측정으로 정하는 식",
            "요청이 적으면 행이 적어 SM 대부분이 놂 → '행 하나를 끝까지 처리하는 지연'이 시간을 정함")
    mr.save(f)


# ------------------------------------------------------------------ s5 그 밖의 요소
def s5():
    d, ref, _ = df.dsa_layer()
    f = frame("s5-others", "Sparse ⑤ 그 밖의 요소 — 바이트를 더하거나, 계수를 곱하거나, op를 하나 더 더함",
              "번호 = 오른쪽 식의 줄 · 숫자 = 128K · 요청 1개")
    sparse_left(f, "others")
    for x in (318, 554):
        df.marker(f, x, 458, 1, MISS_C)
    df.marker(f, 913, 420, 2, MISS_C)
    df.marker(f, 70, 578, 3, MISS_C)
    f.text(94, 584, "일하는 SM 수 = 행 수에 따라", 14, weight=700, color=MISS_C)
    df.marker(f, 420, 578, 4, MISS_C)
    f.text(444, 584, "op 4개 → 시작 비용 4번", 14, weight=700, color=MISS_C)
    formula(f, "t = Σ op마다 max( B ÷ BW_eff , F ÷ P )",
            [("① 중간값(점수 · 위치) → 각 op의 B에 더함", INK, True),
             (f"② split 부분합 → + 2·B부분 ÷ BW ({kb(d['split_w'])}씩)", INK, True),
             ("③ SM 채움 → BW_eff = BW · min(1, 행 수 ÷ 필요 행 수)", INK, True),
             ("④ op 수 → + n_op · t고정", INK, True)],
            ("저장량 M = T·(r + r_I)  (그대로)", "중간값 · 부분합은 잠깐 쓰고 버려서 저장량에 안 들어감"),
            "② ④만 새 항 · ① 바이트 추가 · ③ 계수",
            "모두 같은 틀 안 — B에 더하기 · 대역폭에 계수 곱하기 · op 하나 더 더하기")
    mr.save(f)


# ------------------------------------------------------------------ s6 완성된 식
def s6():
    f = frame("s6-final", "Sparse 완성 — Full 식에서 출발해 ① ~ ⑤를 차례로 얹은 식",
              "DSA · decode 1스텝 · 층 1개 · 요청 B개면 바이트 · 행 수에 B를 곱함")
    sparse_left(f, "final")
    formula(f, "t_sparse = t색인 + t top-k + t골라읽기 + t합치기",
            [("t색인 = max( (T÷b)·r_I ÷ BW_eff , F색인 ÷ P_FP8 )", READ_C, False),
             ("t top-k = 측정 식 (행 수, 후보 T÷b)", MISS_C, False),
             ("t골라읽기 = max( k·r ÷ (BW_eff·η(b·r)) , F ÷ P )", READ_C, False),
             ("t합치기 = 2·B부분 ÷ BW (split) · + n_op · t고정", INK, False)],
            ("저장량 M = T·r + (T ÷ b)·r_I", "메모리 모델 → 배치 크기 · 선점 (roofline과 따로)"),
            "config: B · M · F · b · 행 수  /  측정: η · top-k · t고정",
            "Full의 max(T·r ÷ BW, F ÷ P)에 '읽기량 · η · b · top-k 항 · 부가 항'을 차례로 얹은 것")
    mr.save(f)


ALL = (s0, s1, s2, s3, s4, s5, s6)

if __name__ == "__main__":
    only = sys.argv[1:]
    for g in ALL:
        if not only or g.__name__ in only:
            g()
