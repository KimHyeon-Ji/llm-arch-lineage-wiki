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
            ("add", ("2,048개 고르기", ["점수 [T] →", "top-k 인덱스", "[2,048]"], None, None)),
            ("chg", ("고른 KV만 읽기", ["top-k 인덱스 [2,048]로", "KV cache에서 골라 읽음", "FP8 → BF16으로 바꿈"],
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
CTX = [(4096, "4K"), (8192, "8K"), (16384, "16K"), (32768, "32K"), (65536, "64K"), (131072, "128K")]


def read_bytes(t, b=1):
    """층 1개 · decode 1스텝에 HBM에서 읽는 캐시 바이트: (Full MLA KV, DSA 색인 키, DSA 고른 KV)."""
    return b * t * D["kv_row_bf16"], b * t * D["idx_row"], b * min(t, K) * D["kv_row"]


def r02_bytes():
    f = Fig("r02-read-bytes", 1500, 640)
    title(f, "attention이 스텝마다 HBM에서 읽는 캐시 데이터 — 문맥 길이 · 배치별",
          f"층 1개 · decode 1스텝 · Full MLA = KV cache 전부 (BF16 {n(D['kv_row_bf16'])} B/행) · "
          f"DSA = 색인 키 전부 ({D['idx_row']} B/행) + 고른 KV {n(K)}행 (FP8 {D['kv_row']} B/행)")

    # ── 왼쪽: 문맥 길이별 (같은 문맥의 Full MLA = 100%)
    f.rect(40, 104, 880, 476, BOX, BOX_E, 14, 1.5)
    t1 = "문맥 길이별 — 같은 문맥의 Full MLA를 100%로"
    f.text(64, 138, t1, 18, weight=700)
    f.text(64 + text_w(t1, 18) + 16, 138, "요청 1개 기준 · 배치가 달라도 같은 비율", 14, color=MUTED)
    lx = 64
    for c, lab, y in ((MEM, "Full MLA · KV cache 전부 (연속 읽기)", 168),
                      (IDX, "DSA · 색인 키 전부 (연속 읽기) — 늘 11%", 168),
                      (CMP, "DSA · 고른 KV 2,048행 (흩어 읽기) — 문맥이 길수록 비중이 줄어듦", 192)):
        if y == 192:
            lx = 64
        f.rect(lx, y - 13, 16, 16, c, rx=3)
        f.text(lx + 24, y, lab, 14, weight=600 if c == CMP else 400, color=INK if c == CMP else MUTED)
        lx += 24 + text_w(lab, 14) + 30
    PX0, PX1, Y100, Y0 = 118, 896, 232, 482
    pp = (Y0 - Y100) / 100
    for g in (0, 25, 50, 75, 100):
        f.line(PX0, Y0 - g * pp, PX1, Y0 - g * pp, GRID, 1.5)
        f.text(PX0 - 10, Y0 - g * pp + 5, f"{g}%", 13, "end", color=MUTED)
    gw, bw = (PX1 - PX0) / len(CTX), 38
    for i, (t, lab) in enumerate(CTX):
        full, idx, sel = read_bytes(t)
        gx = PX0 + i * gw
        f.rect(gx + 14, Y100, bw, Y0 - Y100, MEM, rx=4)
        f.text(gx + 14 + bw / 2, Y100 + 19, "100%", 12, "middle", 700, "#ffffff")
        hi, hs = idx / full * 100 * pp, max(sel / full * 100 * pp, 3)
        f.rect(gx + 60, Y0 - hi, bw, hi, IDX, rx=3)
        f.text(gx + 60 + bw / 2, Y0 - hi / 2 + 5, f"{idx / full * 100:.0f}%", 12.5, "middle", 700, "#ffffff")
        f.rect(gx + 60, Y0 - hi - hs, bw, hs, CMP, HL_E, 3, 1.6)
        v = sel / full * 100
        f.text(gx + 60 + bw + 6, Y0 - hi - hs / 2 + 5, f"{v:.0f}%" if v >= 3 else f"{v:.1f}%", 13, weight=700, color=CMP)
        f.text(gx + 60 + bw / 2, Y0 - hi - hs - 9, f"{(idx + sel) / full * 100:.0f}%", 17, "middle", 700)
        f.text(gx + gw / 2, 507, f"문맥 {lab}", 15.5, "middle", 700)
        f.text(gx + gw / 2, 527, f"Full MLA = {full / 1e6:.1f} MB" if full < 1e8 else f"Full MLA = {full / 1e6:.0f} MB",
               12.5, "middle", color=MUTED)
    s4, s128 = read_bytes(CTX[0][0]), read_bytes(CTX[-1][0])
    f.text(64, 560, f"※ 요청 1개의 실제 양: Full MLA는 문맥에 비례함 ({s4[0] / 1e6:.1f} MB → {s128[0] / 1e6:.0f} MB) · "
                    f"색인 키도 비례함 ({s4[1] / 1e6:.1f} MB → {s128[1] / 1e6:.1f} MB) · 고른 KV는 {s128[2] / 1e6:.1f} MB로 고정",
           13, color=MUTED)

    # ── 오른쪽: 배치별 (실제 양)
    f.rect(940, 104, 520, 476, BOX, BOX_E, 14, 1.5)
    f.text(964, 138, "배치별 — 스텝마다 읽는 양", 18, weight=700)
    f.text(964, 168, "층 1개 · 모든 요청의 문맥 길이가 같을 때", 14, color=MUTED)
    f.text(964, 192, "실선 = 문맥 128K · 점선 = 문맥 32K", 14, color=MUTED)
    QX0, QX1, BMAX, GMAX = 1016, 1272, 128, 20
    qx, qy = (QX1 - QX0) / BMAX, (Y0 - Y100) / GMAX
    for g in (0, 5, 10, 15, 20):
        f.line(QX0, Y0 - g * qy, QX1, Y0 - g * qy, GRID, 1.5)
        f.text(QX0 - 10, Y0 - g * qy + 5, f"{g} GB" if g == 20 else str(g), 13, "end", color=MUTED)
    for bt in (1, 32, 64, 128):
        f.text(QX0 + bt * qx, 507, str(bt), 13, "middle", color=MUTED)
    f.text((QX0 + QX1) / 2, 529, "배치 (동시에 처리하는 요청 수)", 13, "middle", color=MUTED)
    f.lines(QX0 + 14, 252, ["배치가 늘면 두 구조 모두", "같은 배수로 늘어남", "→ 비율은 그대로",
                            "    (128K 12% · 32K 15%)"], 13.5, gap=20, weight=600)
    for t, lab, dash in ((131072, "128K", None), (32768, "32K", "7 5")):
        for kind, col, sw in (("Full MLA", MEM, 3.2), ("DSA", INK, 2.6)):
            def gb(bt):
                full, idx, sel = read_bytes(t, bt)
                return (full if kind == "Full MLA" else idx + sel) / 1e9
            f.line(QX0 + qx, Y0 - gb(1) * qy, QX1, Y0 - gb(BMAX) * qy, col, sw, dash)
            for bt in (16, 32, 64, 128):
                f.raw(f'<circle cx="{QX0 + bt * qx:.1f}" cy="{Y0 - gb(bt) * qy:.1f}" r="4.2" fill="{col}"/>')
            ye = Y0 - gb(BMAX) * qy
            if t == 131072 and kind == "Full MLA":
                f.text(QX1 + 12, ye + 2, f"{kind} {lab}", 13.5, weight=700, color=col)
                f.text(QX1 + 12, ye + 20, f"{gb(BMAX):.1f} GB", 13.5, weight=700)
            else:
                rich(f, QX1 + 12, ye + 4.5, [(f"{kind} {lab}", col, 700), (f" · {gb(BMAX):.1f} GB", INK, 600)], 13)
    r4 = sum(read_bytes(4096)[1:]) / read_bytes(4096)[0] * 100
    r128 = sum(read_bytes(131072)[1:]) / read_bytes(131072)[0] * 100
    takeaway(f, 618, f"Full MLA 대비 DSA가 읽는 양은 문맥이 길수록 작아짐 (4K {r4:.0f}% → 128K {r128:.0f}%) · 배치는 양만 늘리고 비율은 그대로 · "
                     "흩어 읽는 것은 고른 KV뿐")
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
     ["읽을 행이 top-k 인덱스에 적혀 있고", "그 목록도 HBM에 있음"],
     ["다음 블록의 top-k 인덱스를 미리 읽음", "버퍼 2개로 읽기와 계산을 겹침"],
     "구현으로 해소됨", IDX_L, "근거: 코드 (남은 대기 시간은 공개 수치 없음)", "4.2절"),
    ("옮기는 방법", CVT,
     ["TMA를 못 써서 스레드의 일이", "늘고 속도가 떨어질 것임"],
     ["Hopper TMA는 간격이 일정한", "타일만 옮김 · 흩어진 행은 못 옮김"],
     ["스레드의 일은 실제로 늘어남", "속도: decode 1% 이내 · prefill 약 10%"],
     "성립 · decode 영향은 작음", CVT_L, "근거: 코드 · FlashInfer 실측", "4.3절"),
    ("HBM 대역폭", CMP,
     ["흩어진 주소로는 HBM 대역폭을", "다 쓰지 못해 읽기가 느릴 것임"],
     ["단순하게 구현한 흩어 읽기의", "실측은 7 ~ 17% (연속은 약 90%)"],
     ["쓰는 양은 약 29%로 낮음 (환산)", "계산이 속도를 정함 · 직접 실측은 없음"],
     "사용률은 낮지만 병목 아님", CMP_L, "근거: 문서 값 환산 · 다른 GPU의 실측", "4.4절"),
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
         "손해는 없거나 작음 · HBM 대역폭은 약 29%만 쓰지만 계산이 속도를 정하기 때문임 — H800에서 직접 잰 값은 남은 확인")

# ---------------------------------------------------------------- 1.2 기준 커널의 읽기 경로
def r05_kernel_path():
    f = Fig("r05-kernel-path", 1500, 540)
    title(f, "기준 커널의 KV 읽기 경로 — FlashMLA FP8 sparse decode",
          "CTA 1개가 64토큰 블록 1개를 준비해 계산하기까지 (Hopper · head 128개) · 아래 = 각 가설이 걸리는 자리")
    cells = [("인덱스 읽기", ["top-k 인덱스 32개 (각 4 B)", "다음 블록 것을 미리 읽음"], "HBM → 레지스터", MEM_L, False),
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
    """단계 표지 = 검은 번호 + 굵은 이름. 두 패널에서 같은 번호는 같은 단계. 반환값 = 전체 폭."""
    t = str(i)
    bw = max(22, text_w(t, 13.5) + 15)
    f.rect(x, y - 16.5, bw, 22, INK, rx=11)
    f.text(x + bw / 2, y - 0.8, t, 13.5, "middle", 700, "#ffffff")
    f.text(x + bw + 7, y, s, size, weight=700)
    return bw + 7 + text_w(s, size)


def tagc(f, cx, y, i, s, size=14):
    """가운데 맞춘 단계 표지."""
    w = max(22, text_w(str(i), 13.5) + 15) + 7 + text_w(s, size)
    tag(f, cx - w / 2, y, i, s, size)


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
    f.text(60, yq - 30, "입력 x · 새 토큰 1개", 13, weight=700)
    f.text(60, yq - 13, "[1 × 7,168]", 12.5, color=MUTED)
    grid(f, 60, yq - 5, 1, 7, XIN)
    arrow(f, 136, yq, 196, yq, INK, 1.8)
    wbox(f, 200, yq)
    arrow(f, 249, yq, 271, yq, INK, 1.8)
    grid(f, 276, yq - 30, 6, 9, CMP, div_c=8)
    dim(f, 276, yq - 41, 366, yq - 41, "576")
    w = tag(f, 378, yq - 11, 1, "쿼리 만들기", 15)
    f.text(378 + w + 10, yq - 11, "입력 x × 가중치 W (투영)", 13, color=MUTED)
    rich(f, 378, yq + 22, [("쿼리 q [128 × 576]", INK, 700), ("   새 토큰이 찾는 것 · head 128개", MUTED, 400)], 14)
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
        tagc(f, 206, TM + 38, 2, "색인 q", 13.5)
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
        tagc(f, 298, TT + 276, 2, "색인 키")
        f.text(298, TT + 294, "[T × 128]", 12.5, "middle", color=MUTED)
        tagc(f, 399, TT + 276, 2, "토큰별 점수")
        f.text(399, TT + 294, "[T]", 12.5, "middle", color=MUTED)
        tagc(f, 524, TT + 276, 3, "top-k 인덱스")
        f.text(524, TT + 294, "[2,048]", 12.5, "middle", color=MUTED)
        f.text(524, TT + 311, "= 읽을 행 번호", 12.5, "middle", color=MUTED)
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
        tagc(f, XJ, TM + 48, 4, "고른 KV")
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
    tag(f, 604, TT + 276, 4, "KV cache [T × 576]", 14.5)
    f.text(604, TT + 295, "고른 행만 읽음 · 실제로는 64행 중 1행꼴" if sparse
           else "지난 토큰마다 1행 · 새 토큰도 끝에 1행을 붙임", 13, color=MUTED)
    pill(f, 604, TT + 322, "HBM에서 흩어 읽기 · 2,048행만" if sparse else "HBM에서 연속 읽기 · T행 전부",
         CMP_L if sparse else MEM_L, size=13)

    # ⑤ attention 계산 (식은 같고 열 수만 다름)
    tag(f, XS, py + 50, 5, "attention 계산 — QK → softmax → PV (두 구조가 같은 식)")
    junc(f, XJ, yq)
    f.text(XJ, yq - 21, "QK", 15.5, "middle", 700)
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
    w = tag(f, XT, yq - 15, "5-1", "QK", 15.5)                      # 행렬마다 옆에 단계 · 연산 · 결과 이름
    f.text(XT + w + 10, yq - 15, "q × KV 행렬곱", 13, color=MUTED)
    rich(f, XT, yq + 8, [("점수 [128 × ", INK, 700), (kcol, TOK, 700), ("]", INK, 700)], 15)
    f.text(XT, yq + 27, ("고른" if sparse else "지난") + " 토큰마다 관련도 점수 · head마다 따로", 13, color=MUTED)
    arrow(f, XA, yq + 33, XA, py + 171, INK, 1.8)
    pill(f, XA, py + 191, "softmax", INK, "#ffffff", size=14, anchor="middle")
    arrow(f, XA, py + 201, XA, py + 216, INK, 1.8)
    w = tag(f, XT, py + 235, "5-2", "softmax", 15.5)
    f.text(XT + w + 10, py + 235, "합이 1인 비율로 바꿈", 13, color=MUTED)
    rich(f, XT, py + 258, [("확률 [128 × ", INK, 700), (kcol, TOK, 700), ("]", INK, 700)], 15)
    f.text(XT, py + 277, "어느 토큰을 얼마나 볼지", 13, color=MUTED)
    arrow(f, XA, py + 283, XA, TM - 13, INK, 1.8)
    junc(f, XA, TM)
    f.text(XA + 22, TM + 5.5, "PV", 15.5, weight=700)
    arrow(f, XA, TM + 13, XA, py + 396, INK, 1.8)
    grid(f, XS, py + 400, 6, 8, CMP)
    w = tag(f, XS + 104, py + 415, "5-3", "PV", 15.5)
    f.text(XS + 104 + w + 10, py + 415, "확률 × KV 행렬곱 (KV의 앞 512)", 13, color=MUTED)
    f.text(XS + 104, py + 438, "출력 [128 × 512]", 15, weight=700)
    f.text(XS + 104, py + 457, "확률대로 KV를 섞은 결과 · 두 구조가 같은 크기", 13, color=MUTED)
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
    tag(f, x + 4, y, 1, "", 14)
    f.text(x + 34, y, "번호 = 단계 (두 구조에서 같은 번호는 같은 단계)", 14, color=MUTED)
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



# ---------------------------------------------------------------- 4.1 가설 1: 섹터와 낭비
def r07_sector():
    f = Fig("r07-sector-waste", 1500, 800)
    title(f, "같은 128 B를 읽을 때 HBM에서 가져오는 양 — 읽는 모양별 비교",
          "섹터 = HBM이 데이터를 내주는 최소 단위 32 B (일부만 필요해도 32 B가 통째로 옴) · 낭비 = 가져온 양 − 필요한 양")
    X0, SW, SH = 440, 32, 28          # 가로 1 px = 1 B · 1칸 = 섹터 32 B

    def sector(x, y, need=None, fetched=True):
        """섹터 1칸. need = (시작 B, 길이 B) = 필요한 부분. fetched = HBM에서 가져오는 섹터인가."""
        f.rect(x, y, SW, SH, MEM_L if fetched else "#ffffff", "#9db9e0" if fetched else GRAY_M, 3, 1.1)
        if need:
            a, ln = need
            full = ln >= SW
            f.rect(x + a + (1.5 if full else 0), y + 1.5, ln - (3 if full else 0), SH - 3, MEM, rx=2 if ln > 6 else 1)

    def run(x, y, nbytes, lead=1, tail=1):
        """이어진 nbytes를 그림 (앞뒤로 가져오지 않는 섹터 lead · tail칸). 반환값 = 필요한 부분의 시작 x."""
        for k in range(lead):
            sector(x + k * SW, y, None, False)
        x += lead * SW
        k, left = 0, nbytes
        while left > 0:
            sector(x + k * SW, y, (0, min(left, SW)))
            left -= SW
            k += 1
        for j in range(tail):
            sector(x + (k + j) * SW, y, None, False)
        return x

    def head(y, i, name, desc):
        num(f, 77, y + 33, i, INK)
        f.text(100, y + 40, name, 19, weight=700)
        f.lines(64, y + 67, desc, 14, gap=21, color=MUTED)

    def result(y, line, verdict, fill):
        f.text(1440, y + 40, line, 17.5, "end", 700)
        pill(f, 1440, y + 74, verdict, fill, size=15, anchor="end")

    # 범례 · 열 이름
    lx = 64
    for fill, edge, lab in ((MEM, MEM, "필요한 바이트"), (MEM_L, "#9db9e0", "같이 딸려 오는 바이트 (쓰지 않음)"),
                            ("#ffffff", GRAY_M, "가져오지 않는 섹터")):
        f.rect(lx, 99, 26, 18, fill, edge, 3, 1.1)
        f.text(lx + 34, 114, lab, 14, color=MUTED)
        lx += 34 + text_w(lab, 14) + 28
    f.text(lx + 6, 114, "· 1칸 = 섹터 32 B", 14, color=MUTED)
    for x, anchor, lab in ((64, "start", "읽는 모양 (필요한 양 128 B)"), (X0, "start", "메모리에서 걸치는 섹터"),
                           (1440, "end", "HBM에서 가져오는 양 · 필요한 양 대비")):
        f.text(x, 148, lab, 14, anchor, 700, MUTED)

    # ① 연속
    y = 160
    card(f, 40, y, 1420, 112, "#ffffff")
    head(y, 1, "연속 읽기", ["한 곳에서 128 B를 이어서 읽음", "예: Full MLA의 KV 읽기 (dense)"])
    run(X0, y + 30, 128)
    f.text(X0, y + 84, "섹터 4개가 모두 필요한 바이트로 참", 13.5, color=MUTED)
    result(y, "섹터 4개 = 128 B", "1배 · 낭비 없음", IDX_L)

    # ② 잘게 흩어짐
    y = 282
    card(f, 40, y, 1420, 140, "#ffffff")
    head(y, 2, "잘게 흩어 읽기", ["32곳에서 4 B씩 읽음", "가설 1이 가정한 경우", "(4 B씩 읽을 때 가장 나쁜 경우)"])
    for k in range(32):
        sector(X0 + (k % 16) * 43, y + 22 + (k // 16) * 38, ((k * 5 + 2) % 8 * 4, 4))
    f.text(X0, y + 122, "섹터마다 4 B만 쓰고 28 B는 쓰지 않음", 13.5, color=MUTED)
    result(y, "섹터 32개 = 1,024 B", "8배 · 낭비 896 B (87.5%)", CMP_L)

    # ③ 기준 커널 (같은 128 B)
    y = 432
    card(f, 40, y, 1420, 126, HL, HL_E)
    head(y, 3, "기준 커널", ["2곳(토큰 2개)에서 64 B씩 읽음", "load 명령 1번이 토큰 1개에서", "읽는 양 = 64 B = 섹터 2개"])
    for g, lab in enumerate(("토큰 A의 KV 행 중 64 B", "토큰 B의 KV 행 중 64 B")):
        gx = X0 + g * 250
        run(gx, y + 40, 64)
        f.text(gx + SW + 32, y + 30, lab, 13, "middle", color=MUTED)
        if g == 0:
            f.text(gx + 4 * SW + 61, y + 60, "…", 18, "middle", 700, MUTED)
    f.text(X0, y + 94, "실제 명령 1번은 토큰 8개에서 64 B씩 = 512 B → 섹터 16개 (같은 1배)", 13.5, color=MUTED)
    result(y, "섹터 4개 = 128 B", "1배 · 낭비 없음", IDX_L)

    # ③ 기준 커널 · 행 1개 전체
    f.text(64, 592, "기준 커널이 KV 행 1개를 다 읽으면 — 필요한 양 656 B", 14, weight=700, color=MUTED)
    y = 604
    card(f, 40, y, 1420, 132, HL, HL_E)
    head(y, 3, "기준 커널 · 행 1개", ["같은 행에 load 명령을 11번", "이어 내서 656 B를 모두 읽음"])
    xs = run(X0, y + 44, 656, lead=0, tail=0)
    f.text(xs + 672, y + 34, "끝 섹터의 16 B는 이웃 행의 바이트 (낭비)", 13, "end", 700, CMP)
    brace(f, xs + 1, xs + 511, y + 76, "FP8 값 512 B", 13)
    brace(f, xs + 513, xs + 655, y + 76, "scale 16 B + RoPE 128 B", 13)
    result(y, "섹터 21개 = 672 B", "1.02배 · 낭비 16 B (2.4%)", IDX_L)
    takeaway(f, 774, "낭비는 '흩어졌는가'가 아니라 '한 곳에서 이어 읽는 양이 섹터 32 B보다 큰가'로 정해짐 → 기준 커널의 낭비는 2.4%")
    save(f)


# ---------------------------------------------------------------- 4.2 가설 2: top-k 인덱스와 블록
def r08_prefetch():
    f = Fig("r08-index-prefetch", 1500, 790)
    title(f, "top-k 인덱스 읽기와 KV 행 읽기 — 기준 커널의 블록 단위 처리",
          "decode 1스텝 · 요청 1개 · top-k 인덱스 = top-k가 고른 2,048개의 행 번호 (HBM에 있는 목록)")

    # ── 위: top-k 인덱스와 블록
    card(f, 40, 104, 1420, 256, BOX)
    t1 = "top-k 인덱스와 블록"
    f.text(64, 140, t1, 19, weight=700)
    f.text(64 + text_w(t1, 19) + 16, 140, "커널은 2,048행을 한꺼번에 읽지 않고, 64행씩 32번에 나눠 '읽기 → 계산'을 반복함", 14.5, color=MUTED)
    f.text(64, 186, "top-k 인덱스", 15.5, weight=700)
    f.text(64, 206, "[2,048] · HBM", 13, color=MUTED)
    BX, BW, BG = 230, 34, 3
    for k in range(32):
        hl = k in (10, 11)
        x = BX + k * (BW + BG)
        f.rect(x, 166, BW, 36, IDX if hl else IDX_L, IDX, 5, 1.3)
        lab = {0: "0", 1: "1", 10: "n", 11: "n+1", 31: "31"}.get(k)
        if lab:
            f.text(x + BW / 2, 189, lab, 13, "middle", 700, "#ffffff" if hl else INK)
    bx = BX + 10 * (BW + BG)
    f.line(bx + BW / 2, 204, bx + BW / 2, 218, IDX, 1.6)
    f.text(bx - 6, 235, "블록 1개 = top-k 인덱스 64개 → KV 64행 · shared memory 버퍼 1개에 들어가는 양 (2,048 ÷ 64 = 32블록)",
           14, weight=600)
    f.lines(64, 284, ["블록 1개를", "처리하는 순서"], 14.5, gap=21, weight=700)
    steps = [("top-k 인덱스 64개 읽기", "HBM → 레지스터", IDX_L, IDX, True),
             ("주소 계산", "곱셈 · 덧셈 (HBM을 읽지 않음)", "#ffffff", BOX_E, False),
             ("KV 64행 읽기", "HBM → SM · 행마다 656 B", MEM_L, MEM, True),
             ("shared memory 버퍼", "64행이 모임 (버퍼는 2개)", "#ffffff", BOX_E, False),
             ("계산 QK · PV", "Tensor Core", CMP_L, CMP, False)]
    for i, (a, b, fill, edge, wait) in enumerate(steps):
        x = 230 + i * 242
        f.rect(x, 256, 220, 62, fill, edge, 10, 1.5)
        num(f, x + 22, 276, i + 1, INK, 11)
        f.text(x + 40, 282, a, 15, weight=700)
        f.text(x + 16, 305, b, 12.5, color=MUTED)
        if i < 4:
            arrow(f, x + 222, 287, x + 240, 287, AXIS, 2)
        if wait:
            f.text(x + 110, 341, "HBM을 다녀옴 (기다림)", 13, "middle", 700, MEM)

    # ── 아래: 순서 비교 (같은 틀)
    LY, BH = (462, 518, 574), 40          # 줄 3개: top-k 인덱스 · KV 행 · 계산

    def lanes(x0, head, sub):
        card(f, x0, 378, 700, 330, BOX)
        f.text(x0 + 24, 414, head, 19, weight=700)
        f.text(x0 + 24, 438, sub, 14, color=MUTED)
        for y, lab in zip(LY, ("top-k 인덱스 읽기", "KV 행 읽기", "계산 QK · PV")):
            f.text(x0 + 24, y + 26, lab, 14.5, weight=700)

    def box(x, lane, w, lab):
        fill, edge = ((IDX_L, IDX), (MEM_L, MEM), (CMP_L, CMP))[lane]
        f.rect(x, LY[lane], w, BH, fill, edge, 7, 1.5)
        f.text(x + w / 2, LY[lane] + 26, lab, 13.5, "middle", 700)

    # 왼쪽: 가설이 예상한 순서
    lanes(40, "가설이 예상한 순서", "블록마다 top-k 인덱스 → KV 행을 차례로 기다림")
    x = 222
    for b in ("n", "n+1"):
        box(x, 0, 54, b)
        box(x + 60, 1, 112, f"블록 {b}")
        box(x + 178, 2, 66, b)
        f.line(x + 57, LY[0] - 8, x + 57, LY[2] + BH + 8, GRAY_M, 1.3, "4 4")
        x += 250
    pill(f, 716, 678, "블록마다 HBM을 두 번 차례로 기다림 → KV 읽기가 끊김", "#ffffff", size=14.5, anchor="end")

    # 오른쪽: 기준 커널
    lanes(760, "기준 커널의 순서", "다음 블록의 top-k 인덱스를 미리 읽고, KV 읽기와 계산을 겹침")
    x = 942
    box(x, 0, 54, "n")
    for k, (b, nb, pb) in enumerate((("n", "n+1", "n−1"), ("n+1", "n+2", "n"), ("n+2", "n+3", "n+1"))):
        sx = x + 60 + k * 118
        f.line(sx - 3, LY[0] - 8, sx - 3, LY[2] + BH + 8, GRAY_M, 1.3, "4 4")
        box(sx, 0, 54, nb)
        box(sx, 1, 112, f"블록 {b}")
        box(sx, 2, 66, pb)
        if k < 2:
            arrow(f, sx + 50, LY[0] + BH + 1, sx + 122, LY[1] - 2, IDX, 1.8)
    f.text(x + 60, LY[2] + BH + 28, "같은 칸(점선 사이) = 같은 시간에 겹쳐서 함", 13, color=MUTED)
    pill(f, 1436, 678, "top-k 인덱스 대기가 KV 읽기 뒤에 숨음 · KV 읽기는 계산과 겹침", HL, size=14.5, anchor="end")
    takeaway(f, 754, "top-k 인덱스를 한 블록 앞서 읽어 둠 → 블록을 시작할 때 주소를 바로 계산함 → 인덱스 대기가 KV 읽기를 끊지 않음")
    save(f)



# ---------------------------------------------------------------- 4.3 가설 3: 주소 계산 · 옮기는 명령
def r09_address():
    f = Fig("r09-address", 1500, 662)
    title(f, "주소 계산 — dense는 블록에 1개, sparse는 행마다 1개",
          "CTA 1개가 64행 블록 1개를 준비할 때 · 네모 1개 = KV 행 1개 (아래 숫자 = 행 번호) · 진한 네모 = 이번 블록에서 읽는 행")
    NB, PW, SX = 40, 14.3, 104

    def strip(x0, on):
        for k in range(NB):
            hit = k in on
            f.rect(x0 + k * PW, 292, PW - 2.5, 34, MEM if hit else "#ffffff", MEM if hit else GRAY_M, 2.5, 1.1)
        f.text(x0 + PW / 2 - 1, 344, "0", 11.5, "middle", color=MUTED)
        f.text(x0 + (NB - 1) * PW + PW / 2 - 1, 344, str(NB - 1), 11.5, "middle", color=MUTED)

    def base(x0, name, sub, pl, pc):
        card(f, x0, 104, 700, 372, "#ffffff")
        f.text(x0 + 24, 142, name, 20, weight=700)
        pill(f, x0 + 676, 142, pl, pc, size=15.5, anchor="end")
        f.text(x0 + 24, 168, sub, 14, color=MUTED)
        f.text(x0 + 24, 306, "KV cache", 14, weight=700)
        f.text(x0 + 24, 324, "(HBM)", 13, color=MUTED)

    # dense
    x0 = 40
    base(x0, "dense (Full MLA)", "블록의 64행이 메모리에서 붙어 있음", "주소 1개", MEM_L)
    f.rect(x0 + 24, 194, 214, 42, IDX_L, IDX, 8, 1.4)
    f.text(x0 + 131, 221, "block table → page 번호 1개", 13.5, "middle", 700)
    arrow(f, x0 + 240, 215, x0 + 266, 215, AXIS, 2)
    f.rect(x0 + 270, 194, 150, 42, "#ffffff", INK, 8, 1.6)
    f.text(x0 + 345, 221, "시작 주소 1개", 14.5, "middle", 700)
    on = set(range(12, 28))
    xs = x0 + SX + 12 * PW
    arrow(f, x0 + 345, 238, xs + 6, 288, INK, 1.8)
    strip(x0 + SX, on)
    brace(f, xs, xs + 16 * PW - 2.5, 330, "블록 64행 — 붙어 있고 간격이 일정함 (행마다 1,152 B)", 13.5)
    f.lines(x0 + 24, 408, ["시작 주소 1개와 일정한 간격만 알면 64행의 위치가 모두 정해짐",
                           "→ 주소 계산은 블록마다 1번"], 14.5, gap=25, weight=600)

    # sparse
    x0 = 760
    base(x0, "sparse (DSA)", "블록의 행이 메모리 곳곳에 떨어져 있음", "주소 32개 · 행마다 1개", HL)
    on = [2, 6, 11, 15, 22, 27, 33, 38]
    f.text(x0 + 24, 220, "top-k 인덱스", 14, weight=700)
    for j, k in enumerate(on):
        bx = x0 + 146 + j * 66
        f.rect(bx, 196, 52, 38, IDX_L, IDX, 7, 1.4)
        f.text(bx + 26, 221, str(k), 14, "middle", 700)
        arrow(f, bx + 26, 236, x0 + SX + k * PW + PW / 2 - 1, 289, INK, 1.5)
    strip(x0 + SX, set(on))
    f.text(x0 + 350, 366, "top-k 인덱스 1개 → 주소 1개 (그림은 8행만 그림 · CTA 1개가 읽는 것은 32행)", 13.5, "middle", color=MUTED)
    f.lines(x0 + 24, 408, ["행마다 top-k 인덱스로 주소를 따로 계산함 (계산만 함 · HBM을 읽지 않음)",
                           "주소 = page 번호 × page 크기 + page 안 위치 × 656 B  → 블록마다 32번"], 14.5, gap=25, weight=600)

    # sparse의 32
    card(f, 40, 490, 1420, 104, BOX)
    f.text(64, 526, "sparse 쪽 숫자가 32인 이유", 16, weight=700)
    f.lines(64, 552, ["sparse 커널은 CTA 2개가 한 쌍으로 같은 64행을 씀 (head 128개를 64개씩 나눠 계산)",
                      "→ 읽기 · 변환을 32행씩 나눠 하고 결과를 서로 건넴 → CTA 1개가 직접 읽는 것은 32행 · 주소도 32개"],
            14, gap=22, color=MUTED)
    dx = 1016
    f.rect(dx, 508, 204, 36, MEM_L, MEM, 7, 1.4)
    f.text(dx + 102, 532, "CTA A가 읽는 32행", 14, "middle", 700)
    f.rect(dx + 210, 508, 204, 36, CVT_L, CVT, 7, 1.4)
    f.text(dx + 312, 532, "CTA B가 읽는 32행", 14, "middle", 700)
    brace(f, dx, dx + 414, 548, "블록 64행 · 변환한 뒤 서로 건네 둘 다 64행을 가짐", 13)
    takeaway(f, 632, "dense는 블록마다 주소 1개 · sparse는 행마다 1개 (CTA 1개에 32개) → 주소 계산이 스레드의 일로 추가됨")
    save(f)


def r10_copy():
    f = Fig("r10-copy-commands", 1500, 682)
    title(f, "옮기는 명령 — TMA 명령(dense)과 warp load 명령(sparse)",
          "CTA 1개가 블록 1개의 KV를 HBM에서 shared memory로 옮길 때 · 파란 굵은 화살표 = 데이터가 지나는 길 · 가는 화살표 = 명령")

    def base(x0, name, sub, pl, pc, notes):
        card(f, x0, 104, 700, 500, "#ffffff")
        f.text(x0 + 24, 142, name, 20, weight=700)
        pill(f, x0 + 676, 142, pl, pc, size=15.5, anchor="end")
        f.text(x0 + 24, 168, sub, 14, color=MUTED)
        f.line(x0 + 24, 446, x0 + 676, 446, BOX_E, 1.5)
        f.lines(x0 + 24, 480, notes, 14.5, gap=30)

    # dense: TMA
    x0 = 40
    base(x0, "dense (Full MLA)", "스레드는 명령만 내고, 데이터는 TMA 장치가 옮김", "TMA 명령 9개", MEM_L,
         ["· 명령 1개가 타일 1개(64행 × 값 64개)를 통째로 옮김 → 9개면 블록 전체",
          "· 데이터가 스레드의 레지스터를 거치지 않음 → 스레드는 명령만 냄",
          "· 조건: 간격이 일정한 사각형이어야 함 → 흩어진 행에는 쓰지 못함 (Hopper)"])
    for bx, lab in ((x0 + 30, "HBM · KV 블록 [64행 × 576]"), (x0 + 490, "shared memory (SM 안)")):
        f.text(bx, 214, lab, 13.5, weight=700)
        for k in range(9):
            f.rect(bx + k * 20, 224, 18.5, 116, MEM if k == 0 else MEM_L, MEM, 2.5, 1.1)
    f.text(x0 + 30, 362, "타일 9개 · 진한 타일 = 명령 1개가 옮기는 양", 12.5, color=MUTED)
    f.rect(x0 + 282, 246, 136, 72, "#ffffff", INK, 10, 1.8)
    f.text(x0 + 350, 280, "TMA 장치", 16, "middle", 700)
    f.text(x0 + 350, 301, "하드웨어 복사", 12.5, "middle", color=MUTED)
    arrow(f, x0 + 214, 282, x0 + 278, 282, MEM, 5)
    arrow(f, x0 + 422, 282, x0 + 486, 282, MEM, 5)
    f.raw(f'<circle cx="{x0 + 350}" cy="398" r="8" fill="{INK}"/>')
    f.text(x0 + 350, 428, "스레드 1개", 14, "middle", 700)
    arrow(f, x0 + 350, 388, x0 + 350, 322, INK, 1.8)
    f.text(x0 + 364, 352, "TMA 명령 9개", 14, weight=700)
    f.text(x0 + 364, 371, "'이 타일을 옮겨라'", 12.5, color=MUTED)

    # sparse: warp load
    x0 = 760
    base(x0, "sparse (DSA)", "스레드가 주소를 계산해 직접 읽고, 변환해서 저장함", "warp load 명령 44번", HL,
         ["· 명령 1번 = 스레드 32개가 16 B씩 읽음 = 8행에서 64 B씩",
          "· 행 1개(656 B)에 명령 11번 → warp 4개 × 11번 = 44번 (32행)",
          "· 데이터가 스레드의 레지스터를 거침 → 주소 계산 · 변환 · 저장도 스레드의 일"])
    f.text(x0 + 30, 214, "HBM · 흩어진 KV 행", 13.5, weight=700)
    for j, off in enumerate((0, 26, 8, 34)):
        bx, by = x0 + 30 + off, 230 + j * 30
        f.rect(bx, by, 150, 18, MEM_L, MEM, 3, 1.1)
        f.rect(bx + 30, by + 1.5, 15, 15, MEM, rx=2)
    f.lines(x0 + 30, 362, ["행 1개 = 656 B", "진한 부분 = 명령 1번이 읽는 64 B"], 12.5, gap=18, color=MUTED)
    f.text(x0 + 262, 214, "스레드 128개 (warp 4개)", 13.5, weight=700)
    for r in range(4):
        for i in range(32):
            cx = x0 + 266 + i * 5.3 + (i // 4) * 2.4
            f.raw(f'<circle cx="{cx:.1f}" cy="{240 + r * 26}" r="2.1" fill="{INK}"/>')
    f.lines(x0 + 266, 362, ["점 4개 묶음 = 행 1개", "(스레드 4개 × 16 B)"], 12.5, gap=18, color=MUTED)
    arrow(f, x0 + 218, 279, x0 + 256, 279, MEM, 5)
    for j, (lab, fill, edge) in enumerate((("레지스터", "#ffffff", BOX_E), ("FP8 → BF16 변환", CVT_L, CVT),
                                           ("shared memory (SM 안)", MEM_L, MEM))):
        by = 226 + j * 44
        f.rect(x0 + 494, by, 182, 32, fill, edge, 7, 1.4)
        f.text(x0 + 585, by + 21.5, lab, 13.5, "middle", 700)
        if j < 2:
            arrow(f, x0 + 585, by + 33, x0 + 585, by + 43, MEM, 3)
    arrow(f, x0 + 458, 242, x0 + 490, 242, MEM, 5)
    f.text(x0 + 350, 424, "스레드가 명령을 내고 데이터도 직접 받음", 13.5, "middle", 700)
    takeaway(f, 650, "dense는 스레드 1개가 TMA 명령 9개만 냄 · sparse는 스레드 128개가 주소 계산 → load 44번 → 변환 → 저장을 직접 함 → 늘어나는 것은 스레드의 일")
    save(f)



# ---------------------------------------------------------------- 4.4 가설 4: HBM 대역폭
H800_BW, H800_TF_REAL = 3350.0, 865.0            # GB/s · TFLOPS (FlashMLA dense 설계 문서: 3.35 TB/s · throttling 뒤 약 865)
FLOP_ROW = 2 * 128 * (576 + 512)                  # KV 행 1개 · 요청 1개의 행렬곱 = 278,528 FLOP (tests/lib.py의 식)


def kv_need(tflops, row_bytes=656):
    """커널이 그 속도로 돌 때 KV를 읽는 속도 (GB/s)."""
    return tflops * 1e12 / FLOP_ROW * row_bytes / 1e9


def _chk(rows, size, maxw, where):
    for t in rows:
        if text_w(t, size) > maxw:
            print(f"  [넘침] {where}: {text_w(t, size):.0f} > {maxw:.0f} · {t}")


def r11_bw_causes():
    CW, CH, Y0 = 700, 290, 196
    f = Fig("r11-bw-causes", 1500, Y0 + 2 * (CH + 14) + 66)
    title(f, "흩어 읽으면 HBM 대역폭이 낮아지는 원인 — 읽기 경로의 4곳",
          "스레드가 낸 읽기 요청이 HBM에 닿기까지 · 원인마다 공개 실측값과 기준 커널의 상태를 적음")
    P = [("SM · warp", "읽기 요청을 냄"), ("TLB", "주소를 바꿈"), ("L2 cache", "32 B 섹터 단위로 요청"), ("HBM", "채널 · bank · row")]
    PW_, PG, PX = 262, 100, 76
    for i, (a, b) in enumerate(P):
        x = PX + i * (PW_ + PG)
        f.rect(x, 110, PW_, 62, "#ffffff", INK, 10, 1.6)
        num(f, x + 30, 141, i + 1)
        f.text(x + 54, 136, a, 16.5, weight=700)
        f.text(x + 54, 157, b, 13, color=MUTED)
        if i < 3:
            arrow(f, x + PW_ + 8, 131, x + PW_ + PG - 8, 131, INK, 1.8)
            arrow(f, x + PW_ + PG - 8, 152, x + PW_ + 8, 152, MEM, 3.5)
    f.text(PX + PW_ + PG / 2, 123, "요청", 12, "middle", color=MUTED)
    f.text(PX + PW_ + PG / 2, 172, "데이터", 12, "middle", color=MEM)
    C = [("요청을 겹쳐 내지 못함", "SM · warp", "실측 16.5% → 35%",
          ["HBM을 다녀오는 데 약 330 ns가 걸림 (A100 · 466 cycle)",
           "warp는 결과가 올 때까지 멈춤 → 나가 있는 요청이 적으면 HBM이 쉼"],
          ["A100 · embedding 조회 · PyTorch 기본: 329.5 GB/s (16.5%)",
           "warp 수 조정 + 미리 읽기를 넣으면 약 700 GB/s (35%)"],
          ["top-k 인덱스 미리 읽기 · 256 B 미리 가져오기 힌트 · 버퍼 2개",
           "남은 대기 시간은 공개된 측정이 없음"]),
         ("TLB가 덮는 범위를 넘음", "TLB", "실측 1,240 → 200 GB/s",
          ["TLB에 없는 주소를 읽으면 주소를 다시 찾아야 함 (page walk)",
           "흩어 읽는 범위가 넓을수록 자주 생김"],
          ["A100 · 무작위 위치 128 B 읽기: 범위 64 GB까지 약 1,240 GB/s",
           "범위가 78 GB면 약 200 GB/s"],
          ["커널 호출 1번이 읽는 범위 = 층 1개의 KV cache (약 1.3 GB 이하)",
           "H800의 TLB 범위는 공개되지 않음"]),
         ("섹터 32 B의 일부만 씀", "L2 cache", "실측 연속의 1/4",
          ["HBM 데이터는 32 B 단위로 옴",
           "32 B보다 작게 띄엄띄엄 읽으면 나머지는 버림"],
          ["P100 · 8 B 값을 32 ~ 64 B 간격으로 읽기:",
           "쓸모 있는 대역폭이 연속 읽기의 1/4"],
          ["행 656 B가 이어져 있어 섹터 21개를 거의 다 씀",
           "낭비 2.4% (4.1절)"]),
         ("row를 매번 새로 엶", "HBM", "실측 4.5 ~ 35%",
          ["DRAM은 row를 열어야 읽을 수 있고, 여는 데 고정 시간이 듦",
           "흩어 읽으면 매번 새로 엶 → 한 번에 읽는 양이 작을수록 손해"],
          ["FPGA · HBM2 채널 1개 · 매번 같은 bank의 다른 row (최악):",
           "32 B씩 4.5% · 256 B씩 35% (최대 13.27 GB/s 대비)"],
          ["행 1개 656 B를 한 곳에서 읽음 (한 번 열어 많이 읽음)",
           "GPU 전체 실측(A100): 무작위 128 ~ 512 B 읽기 65 ~ 84%"])]
    for i, (name, where, hd, why, meas, ker) in enumerate(C):
        x, y = 40 + (i % 2) * 720, Y0 + (i // 2) * (CH + 14)
        card(f, x, y, CW, CH, "#ffffff")
        num(f, x + 36, y + 38, i + 1)
        f.text(x + 60, y + 45, name, 19, weight=700)
        f.text(x + 60 + text_w(name, 19) + 14, y + 45, where, 13.5, color=MUTED)
        pill(f, x + CW - 24, y + 44, hd, HL, size=14.5, anchor="end")
        for j, (lab, rows, w) in enumerate((("원인", why, 400), ("실측", meas, 600), ("기준 커널", ker, 400))):
            yy = y + 96 + j * 68
            f.line(x + 24, yy - 27, x + CW - 24, yy - 27, BOX_E, 1.2)
            f.text(x + 24, yy, lab, 13.5, weight=700, color=MUTED)
            f.lines(x + 116, yy, rows, 14.5, gap=23, weight=w)
            _chk(rows, 14.5, CW - 116 - 18, f"r11 {name}")
    takeaway(f, Y0 + 2 * (CH + 14) + 26,
             "네 원인 모두 한 번에 읽는 양이 작거나 · 범위가 넓거나 · 요청이 덜 겹칠 때 커짐 → 기준 커널은 656 B 행을 층 1개 범위에서 겹쳐 읽음")
    save(f)


def r12_bw_measured():
    A100, EMB, FPGA, GRY = 1900.0, 2000.0, 13.27, "#8e98ad"
    G = [("연속 읽기 (비교 기준)", None,
          [("dense 커널의 KV 읽기", "H800 · FlashMLA dense · memory-bound 설정 · 개발사 공개 수치", 3000 / H800_BW, "3,000 GB/s · 90%", MEM)]),
         ("GPU 전체가 무작위 위치를 읽음 — 요청을 가득 겹쳐 낸 측정",
          "A100 · 모든 SM의 모든 warp가 읽음 · 이론 최대 약 1,900 GB/s (Walker 2024)",
          [("한 곳에서 512 B씩", "범위 64 GB 이하", 1600 / A100, "약 1,600 GB/s · 84%", CMP),
           ("한 곳에서 256 B씩", "범위 64 GB 이하", 1400 / A100, "약 1,400 GB/s · 74%", CMP),
           ("한 곳에서 128 B씩", "범위 64 GB 이하 · 그림에서 읽은 값", 1240 / A100, "약 1,240 GB/s · 65%", CMP),
           ("한 곳에서 128 B씩 · 범위 78 GB", "TLB가 덮는 범위(64 GB)를 넘김 · 그림에서 읽은 값", 200 / A100, "약 200 GB/s · 11%", CMP)]),
         ("실제 프로그램 — 요청이 덜 겹친 구현", "Nsight Compute로 잰 HBM 읽기 대역폭",
          [("embedding 조회 · 미리 읽기 추가", "A100 · 행 512 B · warp 수 조정 + 미리 읽기 (Jain 외 2024)", 700 / EMB, "약 700 GB/s · 35%", CMP),
           ("embedding 조회 · PyTorch 기본", "A100 · 행 512 B · SM에 warp 24개만 상주 (Jain 외 2024)", 329.5 / EMB, "329.5 GB/s · 16.5%", CMP),
           ("DSA 단순 구현 · gather() 후 attention", "H200 · 같은 구현의 dense는 36.0% (Levy 2026)", 0.073, "7.3%", CMP)]),
         ("HBM 소자만 따로 잰 값 — 매번 같은 bank의 다른 row를 읽는 최악의 경우",
          "FPGA(Alveo U280) · HBM2 채널 1개 · 최대 13.27 GB/s · 그림에서 읽은 값 (Shuhai 2020)",
          [("한 곳에서 256 B씩", "요청마다 row를 새로 엶", 4.6 / FPGA, "약 4.6 GB/s · 35%", GRY),
           ("한 곳에서 32 B씩", "요청마다 row를 새로 엶", 0.6 / FPGA, "약 0.6 GB/s · 4.5%", GRY)])]
    PITCH, top = 46, 132
    H = top + sum(30 + (20 if sub else 0) + PITCH * len(rows) + 14 for _, sub, rows in G)
    f = Fig("r12-bw-measured", 1500, H + 142)
    title(f, "흩어 읽을 때의 HBM 대역폭 — 공개 실측값과 측정 조건",
          "막대 = 그 장치의 최대 대역폭 대비 실제로 읽은 속도 (장치가 서로 달라 비율로 비교함) · 줄마다 장치 · 읽는 모양 · 출처를 적음")
    BX, BW = 740, 520
    px = lambda e: BX + e * BW
    lx = 1010
    for nm, c in (("연속 읽기", MEM), ("흩어 읽기 (GPU)", CMP), ("흩어 읽기 (HBM 소자만)", GRY)):
        f.rect(lx, 100, 20, 14, c, "none", 4)
        f.text(lx + 27, 112, nm, 13.5)
        lx += 27 + text_w(nm, 13.5) + 22
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        f.line(px(t), top, px(t), H - 6, GRID, 1.5)
        f.text(px(t), H + 14, f"{t * 100:.0f}%", 13.5, "middle", color=MUTED)
    y = top
    for head, sub, rows in G:
        f.text(40, y + 17, head, 15.5, weight=700)
        if sub:
            f.text(40, y + 37, sub, 12.5, color=MUTED)
            _chk([sub], 12.5, BX - 56, "r12 sub")
        y += 30 + (20 if sub else 0)
        for nm, cond, e, lab, c in rows:
            f.text(60, y + 17, nm, 15.5, weight=600)
            f.text(60, y + 35, cond, 12.5, color=MUTED)
            _chk([cond], 12.5, BX - 76, "r12 cond")
            f.rect(BX, y + 7, max(e * BW, 3), 26, c, "none", 4)
            f.text(px(e) + 10, y + 26, lab, 15.5, weight=700)
            y += PITCH
        y += 14
    f.lines(40, H + 48, ["※ embedding 조회 = 추천 모델이 큰 표에서 인덱스로 행을 골라 읽는 연산. 인덱스를 읽고 그 행을 흩어 읽는다는 점이 고른 KV 읽기와 같아서 비교함",
                         "※ 그림에서 읽은 값 = 논문이 그래프로만 준 값을 눈금으로 읽은 것 (약 ±5%)"], 13, gap=21, color=MUTED)
    takeaway(f, H + 112, "요청을 가득 겹쳐 내면 흩어 읽기도 65 ~ 84% · 낮은 값(4.5 ~ 35%)은 읽는 단위가 작거나 · TLB 범위를 넘거나 · 요청이 덜 겹친 경우임")
    save(f)


def r13_bw_need():
    need, need_max = kv_need(410), kv_need(H800_TF_REAL)
    fb, fb_d, cap = FLOP_ROW / 656, FLOP_ROW / 1152, H800_TF_REAL * 1e3 / H800_BW
    lo, hi = 0.80 * H800_BW, 0.87 * H800_BW
    f = Fig("r13-bw-need", 1500, 790)
    title(f, "H800에서 기준 커널의 HBM 대역폭 — 쓰는 양과 HBM이 낼 수 있는 양",
          "가로축 = HBM 읽기 속도 (H800 최대 3,350 GB/s = 100%) · decode · batch 128 · top-k 2,048 · head 128개")
    BX, BW = 620, 640
    px = lambda g: BX + g / H800_BW * BW
    top, bot = 118, 436
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        f.line(px(t * H800_BW), top, px(t * H800_BW), bot, GRID, 1.5)
        f.text(px(t * H800_BW), bot + 20, f"{t * 100:.0f}%", 13.5, "middle", color=MUTED)
        f.text(px(t * H800_BW), bot + 38, f"{t * H800_BW:,.0f}" + (" GB/s" if t == 1 else ""), 12, "middle", color=MUTED)

    def row(y, nm, cond, g, lab, fill, stroke="none", dash=None, rng=None):
        f.text(60, y + 19, nm, 16, weight=600)
        f.text(60, y + 38, cond, 12.5, color=MUTED)
        _chk([cond], 12.5, BX - 76, "r13 cond")
        f.rect(BX, y + 8, g / H800_BW * BW, 28, fill, stroke, 4, 1.6, dash)
        if rng:
            f.line(px(rng[0]), y + 22, px(rng[1]), y + 22, CMP, 3)
            for xx in (px(rng[0]), px(rng[1])):
                f.line(xx, y + 14, xx, y + 30, CMP, 3)
        f.text(px(g) + 10, y + 28, lab, 15.5, weight=700)

    f.text(40, 142, "HBM이 낼 수 있는 양", 16, weight=700)
    row(156, "연속 읽기 (dense 커널)", "문서 · memory-bound 설정에서 나온 값", 3000, "3,000 GB/s · 90%", MEM)
    row(212, "흩어 읽기 · 656 B 행", "추정 · A100 실측(무작위 128 ~ 512 B · 65 ~ 84%)을 옮김", hi,
        "약 2,700 ~ 2,900 · 80%대 (추정)", CMP_L, CMP, "6 4", (lo, hi))
    f.text(40, 300, "기준 커널이 쓰는 양", 16, weight=700)
    row(314, "지금 · 공개 성능 410 TFLOPS", "문서 값으로 환산 · KV 행을 모두 HBM에서 읽는다고 본 상한", need,
        f"약 {round(need, -1):,.0f} GB/s · {need / H800_BW * 100:.0f}%", CMP)
    row(370, "계산이 실용 최대 865 TFLOPS로 돌 때", "계산값 · 계산이 지금의 2.1배로 빨라진 경우", need_max,
        f"약 {round(need_max, -1):,.0f} GB/s · {need_max / H800_BW * 100:.0f}%", "#ffffff", CMP, "6 4")
    # 여유
    ya = 282
    f.line(px(need), ya - 12, px(need), 322, INK, 1.4, "4 4")
    arrow(f, px(need) + 4, ya, px(lo) - 4, ya, INK, 1.8)
    arrow(f, px(lo) - 4, ya, px(need) + 4, ya, INK, 1.8)
    f.text((px(need) + px(lo)) / 2, ya - 9, f"낼 수 있는 양이 쓰는 양의 약 {lo / need:.1f}배 (추정)", 13.5, "middle", 700)
    # 이유
    cy = 496
    card(f, 40, cy, 1420, 208, BOX)
    f.text(64, cy + 38, "쓰는 양이 낮은 이유 — KV 1 B를 읽을 때 따라오는 계산이 많음", 17, weight=700)
    f.lines(64, cy + 72, [f"· DSA: KV 행 1개(656 B)를 읽으면 행렬곱 {FLOP_ROW:,} FLOP을 함 → 1 B당 {fb:.0f} FLOP",
                          f"· H800이 낼 수 있는 비율: 865 TFLOPS ÷ 3,350 GB/s = 1 B당 {cap:.0f} FLOP",
                          f"· {fb:.0f} > {cap:.0f} → 계산이 먼저 꽉 참 · 실제 속도 410 TFLOPS ÷ {fb:.0f} = 약 {round(need, -1):,.0f} GB/s",
                          f"· Full MLA는 행이 1,152 B라 1 B당 {fb_d:.0f} FLOP → {cap:.0f}과 비슷해 HBM도 거의 다 씀"],
            14.5, gap=29)
    mx, mw = 900, 430                                   # 작은 막대: 1 B당 FLOP
    sx = lambda v: mx + v / 500 * mw
    f.text(mx, cy + 62, "KV 1 B당 행렬곱 (FLOP)", 13, weight=700, color=MUTED)
    for j, (nm, v, c) in enumerate((("Full MLA", fb_d, MEM), ("DSA", fb, CMP))):
        by = cy + 80 + j * 46
        f.text(mx - 12, by + 21, nm, 14, "end", 700)
        f.rect(mx, by, v / 500 * mw, 30, c, "none", 4)
        f.text(sx(v) - 10, by + 21, f"{v:.0f}", 15, "end", 700, "#ffffff")
    f.line(sx(cap), cy + 70, sx(cap), cy + 176, INK, 2, "6 4")
    f.text(sx(cap), cy + 194, f"H800이 낼 수 있는 비율 {cap:.0f}", 13, "middle", 700)
    takeaway(f, 754, f"기준 커널은 HBM 대역폭의 약 {need / H800_BW * 100:.0f}%만 씀 · 계산이 속도를 정하기 때문이며, HBM이 낼 수 있는 양(추정 80%대)이 모자라서가 아님")
    save(f)


ALL = [r00_logic, r01_flow, r02_bytes, r03_hypotheses, r04_verdicts, r05_kernel_path,
       r06_matrix, r06a_matrix_dense, r06b_matrix_sparse, r07_sector, r08_prefetch, r09_address, r10_copy,
       r11_bw_causes, r12_bw_measured, r13_bw_need]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(w in fn.__name__ for w in want):
            fn()
