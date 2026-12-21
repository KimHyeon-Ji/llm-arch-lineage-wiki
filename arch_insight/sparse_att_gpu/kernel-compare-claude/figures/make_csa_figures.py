"""csa-hca-claude.md 그림 (이름이 c로 시작).

  python make_csa_figures.py          → 이 폴더에 c*.svg · c*.png
  python make_csa_figures.py c01      → 이름에 c01이 들어간 그림만

수치: DeepSeek-V4-Flash config (head 64 × 512 · KV head 1 · 색인 64 × 128 · top-k 512 · 창 128 · CSA m=4 · HCA m=128),
FlashMLA main 98cea92 (V4.1 형식 FP8 528 B · FP4 288 B · B200 sparse decode 최대 1,024 TFLOPS), FlashMLA ba89a34 (V4.0 형식 584 B).
"""
import sys

from common import *  # noqa: F401,F403

FLOP_E = 2 * 64 * (512 + 512)          # 엔트리 1개 · 요청 1개 = 131,072 FLOP (FlashMLA tests/lib.py의 식)
R40, R41, R41F = 584, 528, 288         # V4.0 FP8 · V4.1 FP8 · V4.1 FP4 (바이트/엔트리)
IDXB = 132                             # 색인 키 1줄 (FP8 128 + scale 4)
K, W = 512, 128                        # 선택하는 엔트리 · 최근 창


def c01_matrix():
    q = dict(q_dim="512", q_label="쿼리 q [64 × 512]", q_div=8, heads="64",
             out_label="출력 [64 × 512]", proj_label="출력 투영 → y [1 × 4,096]")
    full = dict(q, name="Full MLA", sub="비교 기준 · 같은 차원 · 압축 · 선택 없음", mode="dense",
                kv=dict(label="KV cache [T × 512]", rows="T행", dim="512", div=8),
                read_pill="연속 읽기 · T행 전부", cols_label="T열", kcol="T")
    hca = dict(q, name="HCA", sub="128토큰 → 엔트리 1개로 압축해 저장 · 선택하지 않음", mode="dense", narrow=True,
               dense_note="Full은 T열", hl_kv=False,
               none_note=["② 색인 점수 · ③ top-k 없음", "압축 엔트리를 전부 읽음"],
               kv=dict(label="압축 KV [T/128 × 512]", rows="T/128행", dim="512", div=8),
               window="창 128행 (원본)", read_pill="연속 읽기 · T/128행 + 창 128행",
               cols_label="T/128 + 128열", kcol="T/128 + 128")
    csa = dict(q, name="CSA", sub="4토큰 → 엔트리 1개로 압축해 저장 · 512개만 선택함", mode="token", sel_rows=ESEL,
               dense_note="Full은 T열",
               idx=dict(keys="색인 키", keys_shape="[T/4 × 128]", rows="T/4행", score="점수", score_shape="[T/4]",
                        topk="top-k 인덱스", topk_shape="[512]", read="연속 읽기 · T/4행"),
               kv=dict(label="압축 KV [T/4 × 512]", rows="T/4행", dim="512", div=8),
               sel_shape=[("[", MUTED, 400), ("512", TOK, 700), (" × 512]", MUTED, 400)],
               window="창 128행 (원본)", read_pill="흩어 읽기 · 512행 + 창 128행", cols_label="640열", kcol="640")
    matrix_fig("c01-matrix", "행렬로 본 attention 연산 — Full MLA · HCA · CSA",
               "DeepSeek-V4-Flash 차원 · 층 1개 · decode 1스텝 · T = 지난 토큰 수 · 칸 수는 줄여 그림 · 512 중 마지막 64 = RoPE",
               [full, hca, csa], added="CSA가 더한 단계", extra_legend=((WIN, "최근 창 (원본)"),))


def c02_bytes():
    ctxs = [(8192, "8K"), (32768, "32K"), (131072, "128K"), (524288, "512K"), (1048576, "1M")]
    f = Fig("c02-read-bytes", 1500, 585)
    title(f, "스텝마다 읽는 캐시 양 — 같은 문맥의 Full MLA = 100%",
          "층 1개 · decode 1스텝 · 세 구조 모두 V4.0 FP8 형식(엔트리 584 B) · 색인 키 132 B · 요청 수가 달라도 비율은 같음")
    legend(f, 40, 127, [(MEM, "Full MLA · KV 전부 (연속)"), (IDX, "CSA · 색인 키 (연속)"),
                        (CMP, "CSA · 선택한 512행 + 창 (흩어 읽기)"), ("#7fb0ec", "HCA · 압축 엔트리 전부 + 창 (연속)")], 15, 34)
    PX0, PX1, Y100, Y0 = 100, 1460, 180, 500
    pp = (Y0 - Y100) / 100
    for g in (0, 50, 100):
        f.line(PX0, Y0 - g * pp, PX1, Y0 - g * pp, GRID, 1.5)
        f.text(PX0 - 12, Y0 - g * pp + 5, f"{g}%", 14, "end", color=MUTED)
    gw, bw = (PX1 - PX0) / len(ctxs), 52
    for i, (t, lab) in enumerate(ctxs):
        full = t * R40
        idx, sel = t / 4 * IDXB / full * 100, (K + W) * R40 / full * 100
        hca = (t / 128 + W) * R40 / full * 100
        gx = PX0 + i * gw + 14
        f.rect(gx, Y100, bw, Y0 - Y100, MEM, rx=4)
        f.text(gx + bw / 2, Y100 + 22, "100%", 13.5, "middle", 700, WHITE)
        x2 = gx + bw + 10
        h1, h2 = idx * pp, max(sel * pp, 3)
        f.rect(x2, Y0 - h1, bw, h1, IDX, rx=3)
        f.rect(x2, Y0 - h1 - h2, bw, h2, CMP, rx=3)
        f.text(x2 + bw / 2, Y0 - h1 - h2 - 28, f"{idx + sel:.1f}%", 17, "middle", 700)
        f.text(x2 + bw / 2, Y0 - h1 - h2 - 10, f"선택한 {sel:.1f}%" if sel >= .1 else f"선택한 {sel:.2f}%", 12, "middle", 600, CMP)
        x3 = x2 + bw + 10
        h3 = max(hca * pp, 3)
        f.rect(x3, Y0 - h3, bw, h3, "#7fb0ec", rx=3)
        f.text(x3 + bw / 2, Y0 - h3 - 10, f"{hca:.1f}%", 17, "middle", 700)
        f.text(x2 + bw / 2, 560, f"문맥 {lab}", 16.5, "middle", 700)
        for xx, s in ((gx, "Full"), (x2, "CSA"), (x3, "HCA")):
            f.text(xx + bw / 2, Y0 + 18, s, 12, "middle", 600, MUTED)
    save(f)


def c03_verdicts():
    verdict_cards("c03-added-ops", "Full MLA 대비 추가 연산 — 처리 방식",
                  "CSA 층 · decode 1스텝 · 기준: V4 공개 참조 코드 · FlashMLA SM100 커널 · SGLang 배포 설명",
                  [("추가 연산 1", "압축", CVT, ["토큰마다 투영 1번", "4토큰마다 가중합"],
                    ["별도 커널 1개", "HBM 왕복 5 → 2번"], "별도 비용 · 작음", CVT_L),
                   ("추가 연산 2", "색인 점수", IDX, ["색인 키 T/4줄", "전부 읽음"],
                    ["별도 커널", "문맥에 비례"], "숨기지 못함", CMP_L),
                   ("추가 연산 3", "top-k", IDX, ["점수 T/4개 중", "512개 선택함"],
                    ["별도 커널", "14 µs + 후보 수 비례"], "숨기지 못함", CMP_L),
                   ("추가 연산 4", "흩어 읽기 · 변환", CMP, ["선택한 512행 모으기", "FP8 · FP4 → BF16"],
                    ["읽기 · 변환 전담", "warp가 계산과 겹침"], "같은 커널에서 숨김", IDX_L),
                   ("추가 연산 5", "창 합치기", WIN, ["원본 128행도", "같이 softmax"],
                    ["같은 커널의", "같은 반복문에서 읽음"], "같은 커널에서 숨김", IDX_L)])


def c04_copy():
    f = Fig("c04-copy", 1500, 440)
    title(f, "선택한 엔트리의 적재 방식 — Hopper는 스레드, Blackwell은 복사 장치(TMA gather4)",
          "블록 1개(엔트리 64행)를 HBM에서 shared memory로 복사할 때 · CTA 1개 기준 · 같은 저장소(FlashMLA)의 두 시기 커널")
    rows = [("Hopper", "V4.0 · H800 등", False), ("Blackwell", "V4.1 · B200", True)]
    for r, (nm, sb, g4) in enumerate(rows):
        y = 108 + r * 160
        card(f, 40, y, 1420, 144, HL if g4 else WHITE, HL_E if g4 else BOX_E)
        f.text(68, y + 66, nm, 22, weight=700)
        f.text(68, y + 94, sb, 15, color=MUTED)
        cy = y + 72
        pick = {1, 4, 6}
        for i in range(8):
            f.rect(236, cy - 44 + i * 10, 140, 8, MEM if i in pick else GRAY_L, rx=2)
        f.text(306, cy + 60, "HBM", 14, "middle", 600, MUTED)
        arrow(f, 384, cy, 432, cy, MEM, 3)
        if g4:
            f.rect(440, cy - 40, 220, 80, GRAY_L, GRAY_M, 12, 1.6)
            f.text(550, cy - 4, "TMA gather4", 19, "middle", 700)
            f.text(550, cy + 22, "흩어진 4행을 한 번에", 13.5, "middle", color=MUTED)
        else:
            f.rect(440, cy - 40, 220, 80, MEM_L, MEM, 12, 1.6)
            f.text(550, cy - 4, "스레드 128개", 19, "middle", 700)
            f.text(550, cy + 22, "주소 계산 · 3번에 나눠 읽음", 13.5, "middle", color=MUTED)
        boxes = ([("shared memory", "FP8 그대로", BOX, BOX_E, MEM), ("변환 전담 128스레드", "FP8 · FP4 → BF16 타일", CVT_L, CVT, CVT)]
                 if g4 else
                 [("읽은 스레드가 변환", "레지스터에서 FP8 → BF16", CVT_L, CVT, CVT), ("shared memory", "BF16로 씀", BOX, BOX_E, MEM)])
        for k, (t1, t2, fill, edge, ac) in enumerate(boxes):
            x = 720 + k * 280
            arrow(f, x - 56, cy, x - 8, cy, ac, 3)
            f.rect(x, cy - 40, 220, 80, fill, edge, 12, 1.6)
            f.text(x + 110, cy - 4, t1, 16 if len(t1) > 10 else 17, "middle", 700)
            f.text(x + 110, cy + 22, t2, 13.5, "middle", color=MUTED)
        f.text(1330, cy + 2, "명령 16개" if g4 else "행마다 3갈래", 25, "middle", 700, INK if g4 else CMP)
        f.text(1330, cy + 30, "스레드 1개 · 64행" if g4 else "FP8 · RoPE · scale", 14, "middle", color=MUTED)
    save(f)


def c05_time():
    mma = FLOP_E / B200["bf16"]                      # BF16 행렬곱만 · B200 스펙
    act = FLOP_E / 1024e12                           # 공개 최대 1,024 TFLOPS
    mix = (W * R41 + K * R41F) / (W + K)             # 창 FP8 + 선택한 엔트리 FP4 = 평균 336 B
    rd = lambda b: ns(b / B200["bw"])
    rows = [("CSA (V4.1 실제 형식)", f"창 FP8 528 B + 선택한 엔트리 FP4 288 B · 평균 {mix:.0f} B",
             [(ns(mma), CMP, "행렬곱"), (ns(act - mma), CVT, "변환 등")], rd(mix),
             f"계산 > 읽기 ({act / (mix / B200['bw']):.1f}배)", "HBM 효율이 33% 아래로 떨어져야 memory-bound", "hl"),
            ("(가정) 전부 FP8로 저장", "엔트리 528 B · 흩어 읽기",
             [(ns(mma), CMP, "행렬곱"), (ns(act - mma), CVT, "변환 등")], rd(R41),
             f"계산 > 읽기 ({act / (R41 / B200['bw']):.1f}배)", "compute-bound 유지 · 차이가 줄어듦", "solid"),
            ("(가정) 변환 없이 FP8로 곱함", "행렬곱 FP8 4,500 TFLOPS · 엔트리 528 B",
             [(ns(FLOP_E / B200["fp8"]), CMP, "")], rd(R41),
             f"읽기 > 계산 ({R41 / B200['bw'] / (FLOP_E / B200['fp8']):.1f}배)", "memory-bound → 흩어 읽기 효율이 곧 속도", "dash")]
    time_rows("c05-hbm", "엔트리 1개를 처리하는 시간 — 계산과 읽기 중 긴 쪽이 속도를 정함",
              "B200 · 요청 1개 · head 64개 · query 1개 · 계산: 공개 최대 1,024 TFLOPS (행렬곱만은 BF16 스펙 2,250) · 읽기: HBM 스펙 8,000 GB/s",
              rows, 0.15, (0, 0.05, 0.1, 0.15))


CE_US = FLOP_E / 1024e12 * 1e6            # 엔트리 1개 계산 (µs) · 공개 최대 1,024 TFLOPS · 읽기 528 B(0.073 ns)보다 김
REUSE = 8 / 38                             # V4.1: 38층 중 8층만 새로 선택


def csa_dense(t, b):
    """Full MLA (같은 차원 가정): 토큰마다 엔트리 1개와 같은 계산 · compute-bound."""
    return b * t * CE_US


def csa_sparse(t, b, reuse=1.0):
    att = b * (W + min(K, t // 4)) * CE_US
    idx = seq_us(b * t / 4 * IDXB)               # 색인 점수: 색인 키 읽기가 행렬곱(후보당 16,384 FLOP · FP8)보다 김
    tk = topk_rows_us(b, t / 4, K)
    return [(att, CMP), (reuse * idx, IDX), (reuse * tk, TOPK_COL)]


def c06_latency():
    ctxs = [8192, 32768, 131072, 1048576]

    def rows(b):
        return lambda t: (csa_dense(t, b), [("새로 선택하는 층", csa_sparse(t, b)),
                                             ("V4.1 층 평균", csa_sparse(t, b, REUSE))])

    def foot(b):
        be = breakeven(lambda t: csa_dense(t, b), lambda t: csa_sparse(t, b))
        sel = ("모든 문맥에서 빠름" if be and be <= 1024 else
               f"약 {be_lab(be)}부터 빠름" if be and be < 2 ** 20 else "1M까지 dense와 비슷하거나 느림")
        return ("선택 층 · 층 평균 모두 모든 문맥에서 빠름" if sel == "모든 문맥에서 빠름"
                else f"새로 선택하는 층: {sel} · 층 평균: 모든 문맥에서 빠름")

    latency_fig("c06-latency", "Full MLA (dense) 대비 CSA 층 시간 — 요청이 많으면 모든 문맥에서 빠르고, 요청 1개는 재사용이 있어야 빠름",
                "B200 · decode 1스텝 · 층 1개 · 요청마다 쿼리 1개 · 계산 1,024 TFLOPS (공개 최대) · top-k = B200 실측 직선 · 추정 · V4.1 층 평균 = 선택 단계 × 8/38",
                [(f"요청 {b}개", foot(b), rows(b)) for b in (1, 64)], ctxs)


ALL = [c01_matrix, c02_bytes, c03_verdicts, c04_copy, c05_time, c06_latency]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(w in fn.__name__ for w in want):
            fn()
