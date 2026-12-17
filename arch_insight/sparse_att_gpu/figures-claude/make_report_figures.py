"""sparse-kv-read-report-claude.md 그림 (이름이 r로 시작).

  python make_report_figures.py          → 이 폴더에 r*.svg · r*.png (PNG는 headless Chrome 2배)
  python make_report_figures.py r01 r03  → 이름에 r01 · r03이 들어간 그림만

양식과 도구는 make_figures.py · make_deepdive_figures.py에서 가져옴 (SVG 직접 작성, 둥근 카드).
연산 · 차원 · 바이트는 dataflow-claude/models/{mla-v31,dsa-v32}/algo.yaml에서 읽음.
가설별 근거는 본문 4장과 같음 (FlashMLA 코드 ba89a34 · FlashInfer · Walker 2024 등).
"""
import math
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_figures import (Fig, card, pill, arrow, title, takeaway, save, text_w, esc, FONT,  # noqa: E402
                          INK, MUTED, AXIS, GRID, BOX, BOX_E, MEM, MEM_L, CMP, CMP_L,
                          IDX, IDX_L, CVT, CVT_L, GRAY_L, GRAY_M)
from make_deepdive_figures import HL, HL_E, num, brace  # noqa: E402

W4, G4, X4 = 330, 30, 45        # 카드 4장을 나란히 놓는 그림의 공통 격자


# ---------------------------------------------------------------- 수치 (dataflow-claude의 algo.yaml)
def dims():
    p = os.path.join(HERE, "..", "..", "dataflow-claude", "models", "dsa-v32", "algo.yaml")
    with open(p, encoding="utf-8") as fh:
        a = yaml.safe_load(fh)
    d = {k: v["value"] for k, v in a["dims"].items()}
    d["kv_row"] = a["formats"]["kv_row"]["options"]["fp8"]["value"]       # FlashMLA FP8 sparse decode가 읽는 형식
    d["kv_row_bf16"] = a["formats"]["kv_row"]["options"]["bf16"]["value"]  # FlashMLA dense decode가 읽는 형식
    d["idx_row"] = a["formats"]["idx_row"]["options"]["fp8"]["value"]
    return d


D = dims()
T, K = D["T"], D["k"]
KV_ALL = T * D["kv_row_bf16"]       # Full MLA가 스텝마다 읽는 KV (dense 커널 · BF16)
IDX_ALL = T * D["idx_row"]          # DSA 색인 키
KV_SEL = K * D["kv_row"]            # DSA가 고른 KV


def n(v):
    return f"{v:,}"


# ---------------------------------------------------------------- 0. 보고서의 흐름
def r00_logic():
    f = Fig("r00-logic", 1500, 330)
    title(f, "이 보고서의 흐름", "기준을 정함 → 연산을 나란히 비교함 → 차이를 좁힘 → 가설을 검증함 → 결론")
    steps = [("비교 기준", ["Full MLA (dense)와", "DSA (sparse)를 비교함"], "FlashMLA 커널 2개 기준", GRAY_L),
             ("연산 흐름 비교", ["텐서 연산을 같은 순서로", "나란히 놓음"], "추가 2곳 · 변경 1곳", GRAY_L),
             ("차이 = KV 읽기", ["전부 읽기 → 고른 2,048행", "주소가 흩어지는 유일한 읽기"], "읽는 KV는 64분의 1", HL),
             ("가설 4가지 검증", ["행 1개를 읽는 비용이", "늘어나는지 하나씩 확인함"], "3개 확인 · 1개 미확정", GRAY_L),
             ("결론", ["행 1개는 약 1.5배 비쌈", "읽는 행은 64분의 1"], "128K에서 약 44배 빠름", IDX_L)]
    CW, CG, X0, Y0, H = 264, 25, 40, 110, 185
    for i, (head, rows, res, rc) in enumerate(steps):
        x = X0 + i * (CW + CG)
        card(f, x, Y0, CW, H, "#ffffff", HL_E if i == 2 else BOX_E)
        num(f, x + 32, Y0 + 40, i + 1, INK)
        f.text(x + 56, Y0 + 47, head, 19, weight=700)
        f.lines(x + 20, Y0 + 86, rows, 14.5, gap=24, color=MUTED)
        pill(f, x + 20, Y0 + 158, res, rc, size=14.5)
        if i < len(steps) - 1:
            arrow(f, x + CW + 3, Y0 + H / 2, x + CW + CG - 3, Y0 + H / 2, AXIS, 2)
    save(f)


# ---------------------------------------------------------------- 2. 연산 흐름 비교
def r01_flow():
    f = Fig("r01-flow-compare", 1500, 780)
    title(f, "attention 연산 흐름 — Full MLA와 DSA (실제 커널 기준)",
          f"층 1개 · 새 토큰 1개 생성(decode) · 요청 1개 · [행 수 × 폭] · T = 문맥 토큰 수 (128K면 {n(T)})")
    cols = [("① 쿼리 · KV 만들기", 170), ("② 색인 점수", 220), ("③ top-k", 160),
            ("④ KV 읽기", 240), ("⑤ attention 계산", 250), ("⑥ 출력 투영", 140)]
    CX, CG = 216, 12
    xs, x = [], CX
    for _, w in cols:
        xs.append(x)
        x += w + CG
    for (h, w), x in zip(cols, xs):
        f.text(x + w / 2, 138, h, 15.5, "middle", 700, MUTED)

    same1 = ("x → q [128 × 576]", ["새 KV 1행을", "KV cache 끝에 붙임"], None, None)
    same6 = ("[128 × 512]", ["→ y [7,168]"], None, None)
    lanes = [
        ("Full MLA", ["DeepSeek-V3.1", "dense attention"], "KV 전부 읽음", MEM_L, 158,
         {3: (4, "FlashMLA dense decode 커널 · KV는 BF16 (1행 1,152 B)", MUTED, 600)}, [
            ("same", same1), ("none", None), ("none", None),
            ("same", ("KV 전부 읽기", ["KV cache [T × 576]", "T행을 처음부터 끝까지", "BF16 그대로 씀"], "연속 읽기 · T행 전부", MEM_L)),
            ("same", ("QK → softmax → PV", ["q [128 × 576]", "× KV [T × 576]", "→ 출력 [128 × 512]"], None, None)),
            ("same", same6)]),
        ("DSA", ["DeepSeek-V3.2", "sparse attention"], "2,048행만 읽음", CMP_L, 423,
         {1: (1, "DeepGEMM 색인 점수 커널", MUTED, 600),
          3: (4, "FlashMLA FP8 sparse decode 커널 · KV는 FP8 (1행 656 B) — 이 보고서의 기준", INK, 700)}, [
            ("same", same1),
            ("add", ("색인 점수 매기기", ["색인 q [64 × 128]", "× 색인 키 [T × 128]", "→ 토큰별 점수 [T]"], "연속 읽기 · T행 전부", MEM_L)),
            ("add", ("2,048개 고르기", ["점수 [T]", "→ 선택 위치 [2,048]"], None, None)),
            ("chg", ("고른 KV만 읽기", ["선택 위치 [2,048]로", "KV cache에서 골라 읽음", "FP8 → BF16으로 바꿈"],
                     "흩어 읽기 · 2,048행", CMP_L)),
            ("same", ("QK → softmax → PV", ["q [128 × 576]", "× 선택 KV [2,048 × 576]", "→ 출력 [128 × 512]"],
                      "같은 연산 · 행 수만 T → 2,048", GRAY_L)),
            ("same", same6)]),
    ]
    LH, CH = 247, 175
    for name, sub, tag, tc, y, kern, cells in lanes:
        f.rect(40, y, 1420, LH, BOX, BOX_E, 14, 1.5)
        f.text(62, y + 56, name, 25, weight=700)
        f.lines(62, y + 84, sub, 13.5, gap=20, color=MUTED)
        pill(f, 62, y + 156, tag, tc, size=14.5)
        for i, ((kind, cell), (_, w), x) in enumerate(zip(cells, cols, xs)):
            cy = y + 20
            if kind == "none":
                f.rect(x, cy, w, CH, "#ffffff", GRAY_M, 10, 1.4, "6 5")
                f.text(x + w / 2, cy + CH / 2 + 6, "없음", 16, "middle", 600, AXIS)
            else:
                fill, edge, sw = {"same": ("#ffffff", BOX_E, 1.4), "add": (IDX_L, IDX, 1.8),
                                  "chg": (HL, HL_E, 2.4)}[kind]
                head, rows, pl, pc = cell
                f.rect(x, cy, w, CH, fill, edge, 10, sw)
                f.text(x + w / 2, cy + 38, head, 16.5, "middle", 700)
                f.lines(x + w / 2, cy + 66, rows, 14, gap=22, anchor="middle",
                        color=INK if kind != "same" else MUTED)
                if pl:
                    pill(f, x + w / 2, cy + CH - 20, pl, pc, size=13, anchor="middle")
            if i < len(cols) - 1:
                arrow(f, x + w + 1, cy + CH / 2, x + w + CG - 1, cy + CH / 2, AXIS, 1.6)
        for a, (b, lab, col, wt) in kern.items():      # 실제 커널 1개가 맡는 범위
            brace(f, xs[a] + 4, xs[b] + cols[b][1] - 4, y + 201, lab, 13.5, col, wt)
    # 범례
    ly, lx = 708, 40
    for fill, edge, dash, lab in [("#ffffff", BOX_E, None, "두 구조가 같음"), (IDX_L, IDX, None, "DSA에서 추가됨"),
                                  (HL, HL_E, None, "읽는 방식이 바뀜"), ("#ffffff", GRAY_M, "5 4", "해당 연산 없음")]:
        f.rect(lx, ly - 15, 22, 20, fill, edge, 5, 1.5, dash)
        f.text(lx + 31, ly, lab, 14.5, color=MUTED)
        lx += 31 + len(lab) * 14.5 + 26
    lx += 10
    for fill, lab in [(MEM_L, "연속 읽기"), (CMP_L, "흩어 읽기")]:
        lx += pill(f, lx, ly, lab, fill, size=13.5) + 10
    f.text(lx + 2, ly, "= KV cache · 색인 키를 HBM에서 읽는 방식", 14.5, color=MUTED)
    takeaway(f, 752, "DSA는 색인 점수 · top-k를 더하고, KV를 전부 읽는 대신 고른 2,048행만 읽음 → 주소가 흩어지는 읽기는 ④ 한 곳")
    save(f)


# ---------------------------------------------------------------- 2.3 읽는 양
def r02_bytes():
    f = Fig("r02-read-bytes", 1500, 500)
    title(f, "attention이 스텝마다 HBM에서 읽는 캐시 데이터 — Full MLA의 KV 읽기 = 100%",
          "문맥 128K · 요청 1개 · 층 1개 · 실제 커널의 저장 형식 기준 · 가중치와 작은 벡터는 두 구조가 거의 같아 뺌")
    BX, BW, BH = 600, 760, 44
    rows = [("Full MLA", "KV cache 전부", f"{n(T)}행 × {n(D['kv_row_bf16'])} B (BF16) · 연속", 1.0, MEM, "100%", 130),
            ("DSA", "색인 키 전부", f"{n(T)}행 × {D['idx_row']} B (FP8) · 연속", IDX_ALL / KV_ALL, IDX,
             f"{IDX_ALL / KV_ALL * 100:.0f}%", 250),
            ("", "고른 KV", f"{n(K)}행 × {D['kv_row']} B (FP8) · 흩어짐", KV_SEL / KV_ALL, CMP,
             f"{KV_SEL / KV_ALL * 100:.1f}%", 340)]
    for gx in (0, 0.25, 0.5, 0.75, 1.0):
        f.line(BX + gx * BW, 112, BX + gx * BW, 410, GRID, 1.5)
        f.text(BX + gx * BW, 434, f"{gx * 100:.0f}%", 14, "middle", color=MUTED)
    f.rect(40, 232, 1420, 170, BOX, BOX_E, 14, 1.5)
    for grp, name, sub, v, c, lab, y in rows:
        if grp:
            f.text(64, y + 30, grp, 23, weight=700)
        f.text(250, y + 20, name, 18, weight=700)
        f.text(250, y + 43, sub, 14, color=MUTED)
        f.rect(BX, y, max(v * BW, 4), BH, c, "none", 5)
        f.text(BX + max(v * BW, 4) + 12, y + 30, lab, 20, weight=700)
    # 흩어 읽기 표시
    hx = BX + KV_SEL / KV_ALL * BW + 80
    arrow(f, hx + 40, 362, hx + 4, 362, HL_E, 2.2)
    f.rect(hx + 46, 342, 330, 40, HL, HL_E, 20, 1.5)
    f.text(hx + 211, 368, "주소가 흩어지는 유일한 읽기", 16, "middle", 700)
    f.text(BX + IDX_ALL / KV_ALL * BW + 70, 280, f"DSA 합계 {(IDX_ALL + KV_SEL) / KV_ALL * 100:.0f}% — Full MLA의 약 8분의 1",
           15, color=MUTED, weight=600)
    takeaway(f, 474, f"DSA가 읽는 양은 약 8분의 1 · 그중 흩어 읽는 것은 고른 KV({KV_SEL / KV_ALL * 100:.1f}%)뿐 → 남는 질문은 '이 흩어 읽기가 느린가'")
    save(f)


# ---------------------------------------------------------------- 3 · 4.5 가설과 판정 (같은 틀)
HYP = [
    ("바이트 낭비", MEM,
     ["필요한 양보다 많은 바이트를", "HBM에서 가져올 것임"],
     ["메모리는 32 B 단위로 내줌", "4 B씩 흩어 읽으면 8배를 가져옴"],
     ["행 656 B 안은 이어서 읽음", "섹터 21개 중 16 B만 낭비 (2.4%)"],
     "성립하지 않음", IDX_L, "근거: 코드 · 계산값", "4.1절"),
    ("주소 대기", IDX,
     ["주소를 알아내느라 기다림이", "두 번 이어질 것임"],
     ["읽을 행이 인덱스 목록에 적혀 있고", "그 목록도 HBM에 있음"],
     ["다음 블록 인덱스를 미리 읽음", "버퍼 2개로 읽기와 계산을 겹침"],
     "구현으로 해소됨", IDX_L, "근거: 코드 (남은 대기 시간은 공개 수치 없음)", "4.2절"),
    ("옮기는 방법", CVT,
     ["TMA를 못 써서 스레드의 일이", "늘고 속도가 떨어질 것임"],
     ["Hopper TMA는 간격이 일정한", "타일만 옮김 · 흩어진 행은 못 옮김"],
     ["스레드의 일은 실제로 늘어남", "속도: decode 1% 이내 · prefill 약 10%"],
     "성립 · decode 영향은 작음", CVT_L, "근거: 코드 · FlashInfer 실측", "4.3절"),
    ("HBM 대역폭", CMP,
     ["흩어진 주소로는 HBM 대역폭을", "다 쓰지 못할 것임"],
     ["단순하게 구현한 흩어 읽기의", "실측은 7 ~ 17% (연속은 약 90%)"],
     ["직접 잰 공개 값은 없음", "비슷한 측정으로는 80%대 (추정)"],
     "미확정 · 실측 필요", CMP_L, "근거: 다른 GPU의 실측에서 추정", "4.4절"),
]


def _formula(f, y):
    card(f, 40, y, 1420, 92, "#ffffff", BOX_E)
    f.text(70, y + 55, "KV 읽기 시간", 22, weight=700)
    f.text(222, y + 55, "=", 22, weight=700)
    f.rect(262, y + 16, 330, 60, MEM_L, "none", 10)
    f.text(427, y + 42, "읽는 행 수", 18.5, "middle", 700)
    f.text(427, y + 64, "DSA가 64분의 1 (문맥 128K)", 13.5, "middle", color=MUTED)
    f.text(622, y + 55, "×", 22, "middle", 700)
    f.rect(652, y + 16, 380, 60, HL, HL_E, 10, 1.5)
    f.text(842, y + 42, "행 1개를 읽는 비용", 18.5, "middle", 700)
    f.text(842, y + 64, "흩어지면 얼마나 비싸지나", 13.5, "middle")
    arrow(f, 1150, y + 46, 1044, y + 46, HL_E, 2.4)
    f.text(1162, y + 53, "가설 4가지가 따지는 것", 17.5, weight=700)


def _hyp(name, t, sub, verdict, tk):
    f = Fig(name, 1500, 720)
    title(f, t, sub)
    _formula(f, 105)
    Y0, H = 222, 400
    for i, (head, c, hyp, why, res, vd, vc, ev, sec) in enumerate(HYP):
        x = X4 + i * (W4 + G4)
        card(f, x, Y0, W4, H, "#ffffff", BOX_E, bar=c)
        f.text(x + 22, Y0 + 50, f"가설 {i + 1}", 14, weight=700, color=MUTED)
        f.text(x + 22, Y0 + 82, head, 23, weight=700)
        f.text(x + 22, Y0 + 122, "가설", 13.5, weight=700, color=MUTED)
        f.lines(x + 22, Y0 + 150, hyp, 15.5, gap=26, weight=400 if verdict else 600)
        f.line(x + 22, Y0 + 200, x + W4 - 22, Y0 + 200, BOX_E, 1.5)
        if verdict:
            f.text(x + 22, Y0 + 232, "검증 결과", 13.5, weight=700, color=MUTED)
            f.lines(x + 22, Y0 + 260, res, 15.5, gap=26, weight=600)
            pill(f, x + 22, Y0 + 336, vd, vc, size=16)
            f.text(x + 22, Y0 + 376, ev, 12.5, color=MUTED)
        else:
            f.text(x + 22, Y0 + 232, "이렇게 예상하는 이유", 13.5, weight=700, color=MUTED)
            f.lines(x + 22, Y0 + 260, why, 15.5, gap=26)
            pill(f, x + 22, Y0 + 346, "검증 → " + sec, GRAY_L, size=15)
    takeaway(f, 676, tk)
    save(f)


def r03_hypotheses():
    _hyp("r03-hypotheses", "흩어 읽기가 비효율적일 것이라는 가설 4가지",
         "행 1개를 읽는 비용이 늘어날 수 있는 곳 — 가져오는 양 · 기다리는 시간 · 옮기는 일 · 메모리 속도", False,
         "가설마다 '왜 그렇게 예상하나 → 코드 · 문서 · 측정으로 확인 → 판정' 순서로 검증함 (4장)")


def r04_verdicts():
    _hyp("r04-verdicts", "가설 4가지의 검증 결과",
         "기준: FlashMLA FP8 sparse decode 커널(Hopper · H800) · 같은 틀에 검증 결과와 판정을 채운 그림", True,
         "3가지는 코드와 측정으로 확인됨 — 손해가 없거나 작음 · HBM 대역폭만 직접 잰 값이 없어 실측 대상")

# ---------------------------------------------------------------- 1.2 기준 커널의 읽기 경로
def r05_kernel_path():
    f = Fig("r05-kernel-path", 1500, 540)
    title(f, "기준 커널의 KV 읽기 경로 — FlashMLA FP8 sparse decode",
          "CTA 1개가 64토큰 블록 1개를 준비해 계산하기까지 (Hopper · head 128개) · 아래 = 각 가설이 걸리는 자리")
    cells = [("인덱스 읽기", ["선택 위치 32개 (각 4 B)", "다음 블록 것을 미리 읽음"], "HBM → 레지스터", MEM_L, False),
             ("주소 계산", ["page 번호 × 41,984 B", "+ page 안 위치 × 656 B"], "CUDA core", CVT_L, False),
             ("KV 행 읽기", ["흩어진 32행 × 656 B", "스레드 128개가 16 B씩 load"], "HBM → 레지스터", MEM_L, True),
             ("FP8 → BF16 변환", ["값 512개를 BF16으로 바꾸고", "scale을 곱함"], "CUDA core", CVT_L, False),
             ("shared memory", ["BF16 64행이 모임", "32행은 짝 CTA에게서 받음"], "SM 안", GRAY_L, False),
             ("attention 계산", ["QK → softmax → PV", "head 64개 × 64행"], "Tensor Core", CMP_L, False)]
    CW, CG, X0, Y0, H = 220, 20, 40, 118, 178
    xs = [X0 + i * (CW + CG) for i in range(6)]
    for i, ((head, rows, unit, uc, hl), x) in enumerate(zip(cells, xs)):
        f.rect(x, Y0, CW, H, HL if hl else "#ffffff", HL_E if hl else BOX_E, 12, 2.4 if hl else 1.5)
        num(f, x + 28, Y0 + 34, i + 1, INK)
        f.text(x + 50, Y0 + 41, head, 18, weight=700)
        f.lines(x + 18, Y0 + 80, rows, 14, gap=22, color=INK if hl else MUTED)
        pill(f, x + 18, Y0 + H - 22, unit, uc, size=13.5)
        if i < 5:
            arrow(f, x + CW + 2, Y0 + H / 2, x + CW + CG - 2, Y0 + H / 2, AXIS, 2)
    by = Y0 + H + 14

    def tag(x, y, i):
        head, c = HYP[i][0], HYP[i][1]
        f.raw(f'<circle cx="{x + 9:.1f}" cy="{y - 5:.1f}" r="7" fill="{c}"/>')
        f.text(x + 24, y, f"가설 {i + 1} · {head}", 15.5, weight=700)

    f.raw(f'<path d="M{xs[0] + 4:.1f},{by:.1f} v8 H{xs[1] + CW - 4:.1f} v-8" fill="none" stroke="{AXIS}" stroke-width="1.6"/>')
    tag(xs[0] + 130, by + 40, 1)
    f.text(xs[0] + 130, by + 64, "인덱스가 와야 주소가 나옴", 13.5, color=MUTED)
    f.raw(f'<path d="M{xs[2] + 4:.1f},{by:.1f} v8 H{xs[2] + CW - 4:.1f} v-8" fill="none" stroke="{AXIS}" stroke-width="1.6"/>')
    for k, (i, note) in enumerate([(0, "가져오는 바이트"), (2, "누가 옮기나"), (3, "HBM이 내주는 속도")]):
        tag(xs[2] + 6, by + 40 + k * 44, i)
        f.text(xs[2] + 30, by + 58 + k * 44, note, 13, color=MUTED)
    f.raw(f'<path d="M{xs[3] + 4:.1f},{by:.1f} v8 H{xs[3] + CW - 4:.1f} v-8" fill="none" stroke="{AXIS}" stroke-width="1.6"/>')
    f.lines(xs[3] + CW / 2, by + 38, ["흩어 읽기와 별개", "(KV를 FP8로 저장해서 생긴 일)"], 13.5, gap=20, anchor="middle", color=MUTED)
    f.raw(f'<path d="M{xs[4] + 4:.1f},{by:.1f} v8 H{xs[5] + CW - 4:.1f} v-8" fill="none" stroke="{AXIS}" stroke-width="1.6"/>')
    f.lines((xs[4] + xs[5] + CW) / 2, by + 38, ["dense 커널과 같은 일", "(읽기와 겹쳐서 돎)"], 13.5, gap=20, anchor="middle", color=MUTED)
    takeaway(f, 508, "가설 4가지는 모두 ① ~ ③(읽을 곳을 알아내 HBM에서 가져오기)에 걸림 · ④ 변환은 FP8 저장에서 온 별개의 일")
    save(f)


# ---------------------------------------------------------------- 2.2 행렬로 본 연산 (dense · sparse)
TOK = "#7a4fd6"                      # 토큰 수 축 (T · 2,048)
XIN = "#8b90a0"                      # 입력 x
NT, GAPR, CELL, GAP = 24, 16, 10, 12   # 토큰 축은 24칸으로 줄여 그림 (16번째 뒤에 줄임표)
SEL = [1, 5, 12, 18, 22]             # sparse에서 고른 행 (개념도 · 실제로는 64행 중 1행꼴)
LOW = [.2, .3, .12, .28, .1, .3, .22, .15, .3, .1, .18, .26, .3, .14, .3, .2, .1, .24, .3, .16, .28, .12, .3, .3]
PROB = [.14, .5, .1, .2, .12, .62, .16, .1, .22, .1, .14, .18, .7, .12, .1, .2, .1, .14, .55, .12, .1, .22, .95, .3]


def grid(f, x, y, rows, cols, color, ra=None, ca=None, gap_r=None, gap_c=None, base=0.8, div_c=None):
    """행렬 1개 = 칸 격자. ra · ca = 행 · 열별 진하기. gap_r · gap_c = 그 번호 앞에 줄임표 틈. div_c = 세로 구분선."""
    c = CELL
    w = cols * c + (GAP if gap_c else 0)
    h = rows * c + (GAP if gap_r else 0)
    f.rect(x - 3, y - 3, w + 6, h + 6, "#ffffff", GRAY_M, 4, 1.2)
    out = []
    for i in range(rows):
        yy = y + i * c + (GAP if gap_r and i >= gap_r else 0)
        for j in range(cols):
            xx = x + j * c + (GAP if gap_c and j >= gap_c else 0)
            a = ra[i] if ra else ca[j] if ca else base
            out.append(f'<rect x="{xx + .5:.1f}" y="{yy + .5:.1f}" width="{c - 1}" height="{c - 1}" rx="1.5" '
                       f'fill="{color}" fill-opacity="{a}"/>')
    f.raw("".join(out))
    if gap_r:
        f.text(x + w / 2, y + gap_r * c + GAP / 2 + 4.5, "⋮", 12, "middle", 700, MUTED)
    if gap_c:
        f.text(x + gap_c * c + GAP / 2, y + h / 2 + 4, "…", 12, "middle", 700, MUTED)
    if div_c:
        f.line(x + div_c * c, y - 3, x + div_c * c, y + h + 3, INK, 1.3)
    return w, h


def row_y(top, i):
    return top + i * CELL + (GAP if i >= GAPR else 0) + CELL / 2


def dim(f, x1, y1, x2, y2, label, color=MUTED, weight=600, size=12.5):
    """양쪽 화살표 치수선. 가로면 글자를 위에, 세로면 왼쪽에 세워 씀."""
    f.line(x1, y1, x2, y2, color, 1.5)
    a = math.atan2(y2 - y1, x2 - x1)
    for x, y, d in ((x1, y1, a + math.pi), (x2, y2, a)):
        p = [(x, y), (x - 7 * math.cos(d - 0.45), y - 7 * math.sin(d - 0.45)),
             (x - 7 * math.cos(d + 0.45), y - 7 * math.sin(d + 0.45))]
        f.raw('<polygon points="' + " ".join(f"{px:.1f},{py:.1f}" for px, py in p) + f'" fill="{color}"/>')
    if abs(y2 - y1) < 1:
        f.text((x1 + x2) / 2, y1 - 7, label, size, "middle", weight, color)
    else:
        cx, cy = x1 - 8, (y1 + y2) / 2
        f.raw(f'<text transform="rotate(-90 {cx:.1f} {cy:.1f})" x="{cx:.1f}" y="{cy:.1f}" font-family="{FONT}" '
              f'font-size="{size}" text-anchor="middle" font-weight="{weight}" fill="{color}">{esc(label)}</text>')


def rich(f, x, y, parts, size=14, anchor="start"):
    """색이 섞인 한 줄. parts = [(글자, 색, 굵기)]"""
    sp = "".join(f'<tspan fill="{c}" font-weight="{w}">{esc(t)}</tspan>' for t, c, w in parts)
    f.raw(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" text-anchor="{anchor}" '
          f'xml:space="preserve">{sp}</text>')


def junc(f, x, y, r=12):
    f.raw(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="#ffffff" stroke="{INK}" stroke-width="1.8"/>')
    f.text(x, y + 6, "×", 18, "middle", 700)


def wbox(f, x, y, w=46, h=28):
    f.rect(x, y - h / 2, w, h, GRAY_L, GRAY_M, 6, 1.4)
    f.text(x + w / 2, y + 5.5, "W", 15, "middle", 700, MUTED)


def tag(f, x, y, i, s, size=15.5):
    num(f, x + 11, y - 5.5, i, INK, 11)
    f.text(x + 29, y, s, size, weight=700)


def route(f, pts, color=INK, sw=1.8):
    for a, b in zip(pts[:-2], pts[1:-1]):
        f.line(a[0], a[1], b[0], b[1], color, sw)
    arrow(f, pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color, sw)


PH6 = 580        # 패널 1개의 높이


def _panel(f, py, sparse):
    """구조 1개의 attention 연산을 행렬로 그림. 두 패널의 틀과 자리는 같고, 달라지는 곳만 색을 칠함."""
    yq, RT, TT, TM = py + 122, py + 166, py + 228, py + 354      # 쿼리 줄 · 영역 위 · 긴 행렬 위 · 긴 행렬 가운데
    XKV, XJ, XS, XA, XT = 626, 825, 900, 925, 1176               # KV cache · 곱하기 · 오른쪽 열 · 그 화살표 · 설명
    f.rect(40, py, 1420, PH6, BOX, BOX_E, 14, 1.5)
    name = "DSA (sparse)" if sparse else "Full MLA (dense)"
    f.text(60, py + 40, name, 23, weight=700)
    f.text(60 + text_w(name, 23) + 18, py + 40,
           "지난 토큰마다 점수를 매겨 2,048개를 고르고, 고른 KV만 읽어 계산함" if sparse
           else "지난 토큰 T개의 KV를 전부 읽어 계산함", 15.5, color=MUTED)

    # ① 쿼리 만들기 (두 구조가 같음)
    tag(f, 60, py + 70, 1, "쿼리 만들기")
    f.text(60, yq - 30, "입력 x · 새 토큰 1개", 13, weight=700)
    f.text(60, yq - 13, "[1 × 7,168]", 12.5, color=MUTED)
    grid(f, 60, yq - 5, 1, 7, XIN)
    arrow(f, 136, yq, 196, yq, INK, 1.8)
    wbox(f, 200, yq)
    arrow(f, 249, yq, 271, yq, INK, 1.8)
    grid(f, 276, yq - 30, 6, 9, CMP, div_c=8)
    dim(f, 276, yq - 41, 366, yq - 41, "576")
    f.text(378, yq - 12, "쿼리 q [128 × 576]", 14, weight=700)
    f.text(378, yq + 22, "새 토큰이 찾는 것 · head 128개", 13, color=MUTED)
    route(f, [(371, yq), (XJ - 13, yq)])

    # ② 색인 점수 · ③ top-k
    if sparse:
        f.rect(54, RT, 528, 400, IDX_L, IDX, 12, 1.8)
        tag(f, 110, RT + 24, 2, "색인 점수")
        f.text(139, RT + 43, "지난 토큰마다 작은 키로 점수를 매김", 13, color=MUTED)
        route(f, [(95, yq + 9), (95, TM), (116, TM)])
        wbox(f, 120, TM)
        arrow(f, 169, TM, 191, TM, INK, 1.8)
        grid(f, 196, TM - 15, 3, 2, IDX)
        f.text(206, TM + 38, "색인 q", 13.5, "middle", 700)
        f.text(206, TM + 55, "[64 × 128]", 12.5, "middle", color=MUTED)
        f.text(236, TM + 7, "×", 20, "middle", 700)
        dim(f, 276, TT, 276, TT + 252, f"T행 ({n(T)})", TOK, 700)
        grid(f, 288, TT, NT, 2, IDX, gap_r=GAPR)
        arrow(f, 315, TM, 388, TM, INK, 1.8)
        f.text(350, TM - 9, "행마다 점수", 12.5, "middle", color=MUTED)
        grid(f, 394, TT, NT, 1, IDX, ra=[1 if i in SEL else LOW[i] for i in range(NT)], gap_r=GAPR)
        tag(f, 448, RT + 24, 3, "top-k")
        f.text(448, RT + 43, "점수가 높은 2,048개", 13, color=MUTED)
        f.rect(452, TT - 3, 28, 258, INK, rx=8)
        f.raw(f'<text transform="rotate(-90 471 {TM:.1f})" x="471" y="{TM:.1f}" font-family="{FONT}" font-size="14" '
              f'text-anchor="middle" font-weight="700" fill="#ffffff">top-k · 높은 행만 통과</text>')
        for i in SEL:
            f.line(409, row_y(TT, i), 450, row_y(TT, i), INK, 1.4)
            arrow(f, 482, row_y(TT, i), XKV - 6, row_y(TT, i), INK, 1.4)
        f.text(298, TT + 276, "색인 키", 14, "middle", 700)
        f.text(298, TT + 294, "[T × 128]", 12.5, "middle", color=MUTED)
        f.text(399, TT + 276, "토큰별 점수", 14, "middle", 700)
        f.text(399, TT + 294, "[T]", 12.5, "middle", color=MUTED)
        f.text(531, TT + 276, "선택 위치", 14, "middle", 700)
        f.text(531, TT + 294, "[2,048]", 12.5, "middle", color=MUTED)
        f.text(531, TT + 311, "= 읽을 행 번호", 12.5, "middle", color=MUTED)
        pill(f, 180, TT + 322, "HBM에서 연속 읽기 · T행 전부", MEM_L, size=13)
    else:
        f.rect(54, RT, 528, 400, "#ffffff", GRAY_M, 12, 1.4, "6 5")
        f.text(318, TM - 8, "② 색인 점수 · ③ top-k 없음", 16.5, "middle", 700, AXIS)
        f.text(318, TM + 18, "고르지 않고 T행을 전부 읽음", 14, "middle", color=AXIS)

    # ④ KV 읽기
    f.rect(590, RT, 296, 400, HL if sparse else "#ffffff", HL_E if sparse else BOX_E, 12, 2.4 if sparse else 1.5)
    tag(f, 728, RT + 24, 4, "KV 읽기")
    dim(f, XKV, TT - 11, XKV + 90, TT - 11, "576")
    if sparse:
        grid(f, XKV, TT, NT, 9, MEM, ra=[.92 if i in SEL else .13 for i in range(NT)], gap_r=GAPR, div_c=8)
        for k, i in enumerate(SEL):
            arrow(f, XKV + 95, row_y(TT, i), 775, TM - 20 + k * 10, MEM, 1.3)
        grid(f, 780, TM - 25, 5, 9, MEM, base=.92, div_c=8)
        f.text(XJ, TM + 48, "고른 KV", 14, "middle", 700)
        rich(f, XJ, TM + 66, [("[", MUTED, 400), ("2,048", TOK, 700), (" × 576]", MUTED, 400)], 12.5, "middle")
        f.text(XJ, TM + 83, "FP8 → BF16 변환", 12.5, "middle", color=MUTED)
        route(f, [(XJ, TM - 30), (XJ, yq + 13)], MEM, 2)
        arrow(f, 875, TM, XA - 13, TM, MEM, 2)
    else:
        dim(f, XKV - 14, TT, XKV - 14, TT + 252, f"T행 ({n(T)})", TOK, 700)
        grid(f, XKV, TT, NT, 9, MEM, gap_r=GAPR, base=.85, div_c=8)
        f.text(772, TM - 13, "T행 전부", 13.5, "middle", 700, TOK)
        f.line(XKV + 95, TM, XJ, TM, MEM, 5)
        route(f, [(XJ, TM), (XJ, yq + 13)], MEM, 5)
        arrow(f, XJ, TM, XA - 13, TM, MEM, 5)
        f.raw(f'<circle cx="{XJ}" cy="{TM:.1f}" r="5.5" fill="{MEM}"/>')
    f.text(604, TT + 276, "KV cache [T × 576]", 14.5, weight=700)
    f.text(604, TT + 295, "고른 행만 읽음 · 실제로는 64행 중 1행꼴" if sparse
           else "지난 토큰마다 1행 · 새 토큰도 끝에 1행을 붙임", 13, color=MUTED)
    pill(f, 604, TT + 322, "HBM에서 흩어 읽기 · 2,048행만" if sparse else "HBM에서 연속 읽기 · T행 전부",
         CMP_L if sparse else MEM_L, size=13)

    # ⑤ attention 계산 (식은 같고 열 수만 다름)
    tag(f, XS, py + 50, 5, "attention 계산 — 두 구조가 같은 식 (QK → softmax → PV)")
    junc(f, XJ, yq)
    arrow(f, XJ + 13, yq, XS - 6, yq, INK, 1.8)
    f.text(XS - 8, yq - 21, "128", 12, "end", 600, MUTED)
    nc = 5 if sparse else NT
    for top, ca, base in ((yq - 30, None, .6), (py + 220, [.3, .45, .6, .5, .95] if sparse else PROB, None)):
        if sparse:
            f.rect(XS - 3, top - 3, 258, 66, "none", GRAY_M, 4, 1.2, "5 4")
            f.text(XS + 156, top + 35, "dense에서는 여기까지 (T열)", 12.5, "middle", color=AXIS)
        grid(f, XS, top, 6, nc, CMP, ca=ca, base=base or .8, gap_c=None if sparse else GAPR)
    if sparse:
        dim(f, XS, yq - 41, XS + 50, yq - 41, "2,048열", TOK, 700)
    else:
        dim(f, XS, yq - 41, XS + 252, yq - 41, f"T열 ({n(T)})", TOK, 700)
    kcol = "2,048" if sparse else "T"
    rich(f, XT, yq - 12, [("점수 [128 × ", INK, 700), (kcol, TOK, 700), ("]", INK, 700)], 15)
    f.lines(XT, yq + 9, ["고른 토큰마다 관련도 점수 1개" if sparse else "지난 토큰마다 관련도 점수 1개",
                         "q × KV 행렬곱 · head 128개가 따로"], 13, gap=19, color=MUTED)
    arrow(f, XA, yq + 33, XA, py + 171, INK, 1.8)
    pill(f, XA, py + 191, "softmax", INK, "#ffffff", size=14, anchor="middle")
    f.text(XA + 50, py + 191, "점수를 합이 1인 비율로 바꿈", 13, color=MUTED)
    arrow(f, XA, py + 201, XA, py + 216, INK, 1.8)
    rich(f, XT, py + 244, [("확률 [128 × ", INK, 700), (kcol, TOK, 700), ("]", INK, 700)], 15)
    f.text(XT, py + 265, "어느 토큰을 얼마나 볼지 (합 = 1)", 13, color=MUTED)
    arrow(f, XA, py + 283, XA, TM - 13, INK, 1.8)
    junc(f, XA, TM)
    f.text(XA + 22, TM + 5, "확률 × KV 행렬곱 (KV의 앞 512)", 13, color=MUTED)
    arrow(f, XA, TM + 13, XA, py + 396, INK, 1.8)
    grid(f, XS, py + 400, 6, 8, CMP)
    f.text(XS + 104, py + 424, "출력 [128 × 512]", 15, weight=700)
    f.text(XS + 104, py + 445, "확률대로 KV를 섞은 결과 · 두 구조가 같은 크기", 13, color=MUTED)
    arrow(f, XA, py + 464, XA, py + 492, INK, 1.8)
    tag(f, XS, py + 517, 6, "출력 투영 (W) → y [1 × 7,168]", 14.5)
    f.text(1440, py + 558, "실제 커널: ② DeepGEMM 색인 점수 · ④ ⑤ FlashMLA FP8 sparse decode" if sparse
           else "실제 커널: ④ ⑤ FlashMLA dense decode", 13, "end", color=MUTED)


def _matrix_fig(name, panels, h, ttl, take):
    f = Fig(name, 1500, h)
    title(f, ttl, f"층 1개 · 새 토큰 1개를 만들 때(decode) · T = 지난 토큰 수 (문맥 128K면 {n(T)}) · 칸 수는 줄여 그림")
    # 읽는 법
    y = 112
    grid(f, 42, y - 17, 2, 3, MEM)
    f.text(84, y, "네모 = 행렬 [행 수 × 폭]", 14, color=MUTED)
    x = 268
    for a in (.9, .13):
        f.raw(f'<rect x="{x}" y="{y - 12}" width="13" height="13" rx="2" fill="{MEM}" fill-opacity="{a}"/>')
        x += 17
    f.text(x + 4, y, "진한 칸 = 읽거나 계산함 · 옅은 칸 = 읽지 않음", 14, color=MUTED)
    dim(f, 640, y - 5, 684, y - 5, "", TOK)
    f.text(694, y, "보라색 = 토큰 수 (dense는 T · sparse는 2,048)", 14, weight=700, color=TOK)
    x = 1040
    for c, lab in ((MEM, "KV"), (IDX, "색인"), (CMP, "쿼리 · 점수 · 출력")):
        f.raw(f'<rect x="{x}" y="{y - 12}" width="13" height="13" rx="2" fill="{c}" fill-opacity=".85"/>')
        f.text(x + 19, y, lab, 14, color=MUTED)
        x += 19 + text_w(lab, 14) + 18
    y = 140
    wbox(f, 42, y - 5, 34, 22)
    f.text(84, y, "가중치 행렬 (모델이 학습한 값)", 14, color=MUTED)
    junc(f, 318, y - 5, 10)
    f.text(336, y, "행렬곱", 14, color=MUTED)
    x = 420
    for fill, edge, dash, lab in ((IDX_L, IDX, None, "DSA가 더한 단계"), (HL, HL_E, None, "읽는 방식이 바뀐 단계"),
                                  ("#ffffff", GRAY_M, "5 4", "해당 단계 없음")):
        f.rect(x, y - 15, 22, 20, fill, edge, 5, 1.5, dash)
        f.text(x + 30, y, lab, 14, color=MUTED)
        x += 30 + text_w(lab, 14) + 26
    py = 160
    for sp in panels:
        _panel(f, py, sp)
        py += PH6 + 18
    takeaway(f, py + 22, take)
    save(f)


def r06_matrix():
    _matrix_fig("r06-matrix-compare", (False, True), 160 + 2 * (PH6 + 18) + 44,
                "행렬로 본 attention 연산 — Full MLA (dense)와 DSA (sparse)",
                "곱하는 식은 같고 토큰 축만 다름: dense는 T행 전부, sparse는 점수로 고른 2,048행 → 점수 · 확률도 T열에서 2,048열로 줄어듦")


def r06a_matrix_dense():
    _matrix_fig("r06a-matrix-dense", (False,), 160 + PH6 + 18 + 44, "행렬로 본 attention 연산 — Full MLA (dense)",
                "KV cache T행을 전부 읽어 곱함 → 문맥이 길수록 읽는 양과 계산이 같이 늘어남")


def r06b_matrix_sparse():
    _matrix_fig("r06b-matrix-sparse", (True,), 160 + PH6 + 18 + 44, "행렬로 본 attention 연산 — DSA (sparse)",
                "작은 색인 키로 2,048행을 고른 뒤 그 행만 읽어 곱함 → 문맥이 길어져도 ④ · ⑤의 크기는 그대로")



ALL = [r00_logic, r01_flow, r02_bytes, r03_hypotheses, r04_verdicts, r05_kernel_path,
       r06_matrix, r06a_matrix_dense, r06b_matrix_sparse]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(w in fn.__name__ for w in want):
            fn()
