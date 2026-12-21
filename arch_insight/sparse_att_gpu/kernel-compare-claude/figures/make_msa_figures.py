"""msa-claude.md 그림 (이름이 m으로 시작).

  python make_msa_figures.py          → 이 폴더에 m*.svg · m*.png
  python make_msa_figures.py m01      → 이름에 m01이 들어간 그림만

수치: MiniMax-M3 config (q head 64 · KV head 4 · head 128 · 블록 128토큰 · top-k 16 = 2,048토큰 · KV FP8),
MiniMax-M3.1 (KV · 색인 키 NVFP4 · K 또는 V 타일 1개 9,216 B / 128토큰 — MSA nv_dev 0fb4f84 static_assert),
MiniMax-M4 = MSA2 (q head 128 · KV 1개 · 256폭 · K = V · V는 RoPE 뺀 192폭 · 블록 16토큰 = 4 KiB · top-k 128 · FP8).
"""
import sys

from common import *  # noqa: F401,F403

HQ, HKV, D = 64, 4, 128                  # M3
G = HQ // HKV                            # KV head 1개를 같이 쓰는 q head = 16
BLK, TOPK = 128, 16
KV_TOK = HKV * 2 * D                     # 토큰 1개 · K + V · KV head 4개 · FP8 = 1,024 B
IDX_TOK = 128                            # 색인 키 1개 (FP8 128폭, vLLM M3.1 설명: KV의 1/8)
SEL_B = HKV * TOPK * BLK * 2 * D         # 쿼리 토큰 1개가 읽는 선택한 KV = 2 MiB
FP4_TOK = HKV * 2 * 9216 / BLK           # NVFP4: 576 B
FLOP_T = HKV * G * 2 * (D + D)           # 토큰 1개 · KV head 4개 = 32,768 FLOP
FLOP_T2 = 128 * 2 * (256 + 192)          # MSA2: 114,688 FLOP
KV2_TOK = 256                            # MSA2: K = V 한 벡터 · FP8


def m01_matrix():
    gqa = dict(name="GQA (dense)", sub="비교 기준 · MiniMax-M3 차원 · KV head 1개 몫 (4개 중)", mode="dense",
               q_dim="128", q_label="쿼리 q [16 × 128]", heads="16",
               out_label="출력 [16 × 128]", proj_label="KV head 4개 몫을 모아 출력 투영 → y",
               kv=dict(label="K · V cache [T × 256]", rows="T행", kv_split=("K 128", "V 128")),
               read_pill="연속 읽기 · T행 전부", cols_label="T열", kcol="T")
    msa = dict(name="MSA", sub="MiniMax-M3 · KV head마다 128토큰 블록 16개를 선택함", mode="block",
               q_dim="128", q_label="쿼리 q [16 × 128]", heads="16",
               out_label="출력 [16 × 128]", proj_label="KV head 4개 몫을 모아 출력 투영 → y",
               idx=dict(keys="색인 키", keys_shape="[T × 128]", rows="T행", score="블록 점수",
                        score_shape="[T/128]", topk="top-k 블록", topk_shape="[16]", q_note="색인 q",
                        read="연속 읽기 · T행", tok_keys=True),
               kv=dict(label="K · V cache [T × 256]", rows="T행", kv_split=("K 128", "V 128")),
               sel_name="선택 블록 16개", sel_shape=[("[", MUTED, 400), ("2,048", TOK, 700), (" × 256]", MUTED, 400)],
               read_pill="블록 단위 읽기 · 2,048행", cols_label="2,048열", kcol="2,048", dense_note="dense는 T열")
    msa2 = dict(name="MSA2", sub="MiniMax-M4 · head 128개가 KV 1개를 같이 씀 · 16토큰 블록 128개를 선택함", mode="block",
                q_dim="256", q_label="쿼리 q [128 × 256]", q_div=7, heads="128",
                out_label="출력 [128 × 192]", proj_label="출력 투영 → y",
                idx=dict(keys="색인 키", keys_shape="[T/4 × 128]", rows="T/4행 (4토큰 → 1)", score="블록 점수",
                         score_shape="[T/16]", topk="top-k 블록", topk_shape="[128]", q_note="색인 q 16",
                         read="연속 읽기 · T/4행 (FP4)", tok_keys=True),
                kv=dict(label="KV cache [T × 256] · K = V", rows="T행", dim="256", div=7),
                sel_name="선택 블록 128개", sel_shape=[("[", MUTED, 400), ("2,048", TOK, 700), (" × 256]", MUTED, 400)],
                read_pill="블록 단위 읽기 · 2,048행", cols_label="2,048열", kcol="2,048", dense_note="dense는 T열")
    matrix_fig("m01-matrix", "행렬로 본 attention 연산 — GQA (dense) · MSA · MSA2",
               "층 1개 · decode 1스텝 · 쿼리 토큰 1개 · T = 지난 토큰 수 · GQA · MSA는 KV head 1개 몫 · 블록 1개 = 4칸으로 줄여 그림",
               [gqa, msa, msa2], added="MSA가 더한 단계")


def m02_bytes():
    ctxs = [(4096, "4K"), (8192, "8K"), (32768, "32K"), (131072, "128K"), (1048576, "1M")]

    def segs(t):
        dense = t * KV_TOK
        return [(t * IDX_TOK / dense * 100, IDX), (min(SEL_B, dense) / dense * 100, CMP)]

    bytes_bars("m02-read-bytes", "스텝마다 읽는 캐시 양 — 같은 문맥의 GQA (dense) = 100%",
               "MiniMax-M3 · 층 1개 · decode 1스텝 · 쿼리 토큰 1개 · KV FP8 (토큰마다 1,024 B) · 색인 키 FP8 128 B · 요청 수가 달라도 비율은 같음",
               [(MEM, "GQA · KV 전부 (연속)"), (IDX, "MSA · 색인 키 (연속)"), (CMP, "MSA · 선택한 블록 64개 = 2 MiB (블록 단위)")],
               ctxs, "GQA", segs, h=560,
               note="선택한 블록 = KV head 4개 × 16블록 · 문맥 4K에서는 T행의 절반을 선택함")


def m03_verdicts():
    verdict_cards("m03-added-ops", "GQA (dense) 대비 추가 연산 — 처리 방식",
                  "MSA 층 · decode 1스텝 · 기준: MSA 저장소 nv_dev 브랜치의 B200 sparse decode 커널 (KV NVFP4) · 논문 · vLLM 설명",
                  [("추가 연산 1", "색인 점수", IDX, ["색인 키 T줄 전부 읽음", "토큰마다 128 B"],
                    ["별도 커널", "16K부터 KV보다 많이 읽음"], "숨기지 못함", CMP_L),
                   ("추가 연산 2", "top-k", IDX, ["블록 T/128개 중", "16개 · KV head마다"],
                    ["별도 커널", "후보가 적음 (1M → 8,192)"], "숨기지 못함 · 작음", CVT_L),
                   ("추가 연산 3", "블록 읽기", CMP, ["선택한 블록 16개", "K · V 각 16 KiB 연속"],
                    ["블록 1개 = TMA 1번", "8단 버퍼"], "흩어짐 손해 거의 없음", IDX_L),
                   ("추가 연산 4", "변환 (NVFP4)", CVT, ["NVFP4 → FP8", "행렬곱은 FP8"],
                    ["변환 전담 warp 4개", "읽기와 겹침"], "같은 커널에서 숨김", IDX_L),
                   ("주의할 점", "추측 토큰 (MTP)", MUTED, ["토큰마다 블록을", "따로 선택함"],
                    ["토큰마다 따로 읽음", "겹친 블록도 다시"], "읽기가 늘어남", CMP_L)])


def m04_copy():
    f = Fig("m04-copy", 1500, 300)
    title(f, "선택한 블록의 적재 방식 — 블록 1개가 연속 9 KiB라 TMA 명령 1번으로 복사함",
          "MSA 저장소 nv_dev 브랜치 B200 sparse decode 커널 (KV NVFP4) · CTA 1개 · KV head 1개 · 블록 128토큰의 K 또는 V 타일 1개")
    y = 108
    card(f, 40, y, 1420, 160, HL, HL_E)
    cy = y + 80
    for i in range(8):
        f.rect(70, cy - 44 + i * 11, 150, 9, MEM if i in (2, 3) else GRAY_L, rx=2)
    f.text(145, cy + 64, "HBM · 블록 = 연속 9 KiB", 13.5, "middle", 600, MUTED)
    steps = [("TMA 1번", "블록 1개 (K 또는 V)", GRAY_L, GRAY_M, MEM),
             ("shared memory", "8단 버퍼 · NVFP4 그대로", BOX, BOX_E, MEM),
             ("변환 전담 warp 4개", "NVFP4 → FP8", CVT_L, CVT, CVT),
             ("FP8 행렬곱", "q head 16개 × 블록", CMP_L, CMP, CMP)]
    for k, (t1, t2, fill, edge, ac) in enumerate(steps):
        x = 300 + k * 260
        arrow(f, x - 56, cy, x - 8, cy, ac, 3)
        f.rect(x, cy - 40, 200, 80, fill, edge, 12, 1.6)
        f.text(x + 100, cy - 4, t1, 17 if text_w(t1, 17) < 190 else 15.5, "middle", 700)
        f.text(x + 100, cy + 22, t2, 13.5, "middle", color=MUTED)
    f.text(1370, cy - 2, "최대 72 KiB", 24, "middle", 700)
    f.text(1370, cy + 26, "동시에 진행 중인 읽기", 14, "middle", color=MUTED)
    save(f)


def m05_time():
    rd = lambda b: ns(b / B200["bw"])
    c8 = ns(FLOP_T / B200["fp8"])
    c2 = ns(FLOP_T2 / B200["fp8"])
    rows = [("MSA (KV FP8)", f"토큰 1개 = {KV_TOK:,} B · q head 16개가 KV 1개를 같이 씀",
             [(c8, CMP, "")], rd(KV_TOK), f"읽기 > 계산 ({rd(KV_TOK) / c8:.0f}배)", "memory-bound · HBM 효율이 곧 속도", "hl"),
            ("MSA (KV NVFP4)", f"토큰 1개 = {FP4_TOK:.0f} B · 변환 시간 제외",
             [(c8, CMP, "")], rd(FP4_TOK), f"읽기 > 계산 ({rd(FP4_TOK) / c8:.0f}배)", "읽는 양을 줄인 만큼 빨라짐", "solid"),
            ("MSA2 (KV FP8)", "토큰 1개 = 256 B · q head 128개가 KV 1개를 같이 씀",
             [(c2, CMP, "")], rd(KV2_TOK), f"균형 (읽기 {rd(KV2_TOK) / c2:.1f}배)", "계산 효율 80% 아래면 compute-bound", "solid")]
    time_rows("m05-hbm", "토큰 1개를 처리하는 시간 — 계산과 읽기 중 긴 쪽이 속도를 정함",
              "B200 · 요청 1개 · 쿼리 토큰 1개 · 계산: FP8 스펙 4,500 TFLOPS (실제는 더 김) · 읽기: HBM 스펙 8,000 GB/s · MSA는 KV head 4개 합계",
              rows, 0.15, (0, 0.05, 0.1, 0.15),
              legend_items=[(CMP, "행렬곱 (FP8 스펙 기준)"), (MEM, "HBM 읽기")])


def m06_offload():
    f = Fig("m06-offload", 1500, 400)
    title(f, "MSA2의 KV를 SSD에 두기 (MFlashKV) — 블록 1개 = SSD 페이지 1개 (4 KiB)",
          "MiniMax-M4 · HBM에는 색인 키 · 고정 블록 · 최근에 쓴 블록만 · 놓친 블록만 SSD에서 4 KiB씩 읽음 · 수치는 논문 (GPU 종류는 밝히지 않음)")
    # SSD
    f.rect(40, 110, 330, 250, BOX, BOX_E, 14, 1.5)
    f.text(205, 150, "SSD (로컬 · 원격)", 20, "middle", 700)
    for i in range(10):
        f.rect(70 + (i % 5) * 54, 180 + (i // 5) * 44, 46, 34, MEM_L, MEM, 4, 1.2)
    f.text(205, 300, "지난 토큰 전체 KV", 15, "middle", 600)
    f.text(205, 324, "블록 1개 = 4 KiB 페이지 1개", 13.5, "middle", color=MUTED)
    # 화살표
    arrow(f, 380, 235, 600, 235, MEM, 3.5)
    f.text(490, 210, "놓친 블록만 4 KiB 읽기", 15, "middle", 700)
    f.text(490, 262, "GPU가 NVMe 명령을 만듦", 13.5, "middle", color=MUTED)
    f.text(490, 284, "CPU를 거치지 않음", 13.5, "middle", color=MUTED)
    # HBM
    f.rect(610, 110, 520, 250, HL, HL_E, 14, 2)
    f.text(870, 150, "GPU HBM", 20, "middle", 700)
    items = [("색인 키 (압축)", IDX_L, IDX), ("sink · 최근 블록 (고정)", WIN_L, WIN),
             ("최근에 쓴 블록 캐시 (LRU)", MEM_L, MEM)]
    for k, (t, fill, edge) in enumerate(items):
        f.rect(640, 172 + k * 58, 460, 46, fill, edge, 8, 1.4)
        f.text(660, 201 + k * 58, t, 15.5, weight=700)
    f.text(1086, 317, "적중 91.5%", 16, "end", 700, MEM)
    # 결과
    f.text(1160, 160, "층 · 요청이 캐시를 같이 씀", 15, weight=700)
    f.lines(1160, 194, ["2층 앞 상태로 미리 선택해", "필요 0.12 ~ 0.28 ms 전에", "KV가 도착함"], 14.5, gap=23, color=MUTED)
    f.text(1160, 292, "처리량 53.8K tok/s", 17, weight=700)
    f.text(1160, 318, "전부 HBM에 둘 때 38.8K", 14, color=MUTED)
    save(f)


def msa_dense(t, b):
    """GQA dense (같은 차원 · KV FP8): KV 전부를 연속으로 읽음 · memory-bound."""
    return b * seq_us(t * KV_TOK)


def msa_sparse(t, b):
    att = b * seq_us(min(t, TOPK * BLK) * KV_TOK)     # 선택한 블록: 연속 16 KiB라 연속 읽기 효율로 봄
    idx = b * seq_us(t * IDX_TOK)
    tk = topk_rows_us(HKV * b, t / BLK, TOPK)        # KV head마다 따로 고름
    return [(att, CMP), (idx, IDX), (tk, TOPK_COL)]


def m07_latency():
    ctxs = [8192, 32768, 131072, 1048576]

    def foot(b):
        be = breakeven(lambda t: msa_dense(t, b), lambda t: msa_sparse(t, b))
        return f"손익 분기: 약 {be_lab(be)}토큰"

    latency_fig("m07-latency", "GQA (dense) 대비 MSA 층 시간 — 약 2.5K부터 빠르고, 긴 문맥에서는 색인 키 읽기가 한계",
                "B200 · decode 1스텝 · 층 1개 · 요청마다 쿼리 1개 · KV FP8 · 읽기 = HBM 스펙의 90% · top-k = B200 실측 직선 · 추정",
                [(f"요청 {b}개", foot(b), (lambda b: lambda t: (msa_dense(t, b), [("", msa_sparse(t, b))]))(b))
                 for b in (1, 64)], ctxs)


ALL = [m01_matrix, m02_bytes, m03_verdicts, m04_copy, m05_time, m06_offload, m07_latency]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(w in fn.__name__ for w in want):
            fn()
