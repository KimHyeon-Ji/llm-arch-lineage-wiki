"""qsa-claude.md 그림 (이름이 q로 시작).

  python make_qsa_figures.py          → 이 폴더에 q*.svg · q*.png
  python make_qsa_figures.py q01      → 이름에 q01이 들어간 그림만

수치: Qwen3.8-Flash-Next config (q head 24 · KV head 2 · head 256 · 색인 4 × 128 · 4토큰 → 색인 키 1개 ·
선택하는 블록 512개 = 2,048토큰 + 끝 3토큰 = 2,051), SGLang 9aa213f (KV BF16 기본 · 색인 키 BF16 64 B/토큰),
B200 실측: SGLang PR #51976 (층 1개 · TP8 · BF16 · 문맥 32K), MI355X 실측: ROCm aiter PR #6670 (토큰마다 무작위 위치).
비교 (q06): A100 무작위 512 B씩 84% (Walker 2024) · H800 FlashMLA dense 3,000 GB/s = 90%.
"""
import sys

from common import *  # noqa: F401,F403

HQ, HKV, D = 24, 2, 256
KV_TOK = HKV * 2 * D * 2                 # 토큰 1개 · K + V · KV head 2개 · BF16 = 2,048 B
IDX_TOK = 128 * 2 / 4                    # 색인 키 BF16 128폭 ÷ 4토큰 = 64 B/토큰
SEL = 512 * 4 + 3                        # 2,051 토큰
FLOP_T = HQ * 2 * (D + D)                # 24,576 FLOP


def q01_matrix():
    gqa = dict(name="GQA (dense)", sub="비교 기준 · Qwen3.8 차원 · KV head 1개 몫 (2개 중)", mode="dense",
               q_dim="256", q_label="쿼리 q [12 × 256]", heads="12",
               out_label="출력 [12 × 256]", proj_label="KV head 2개 몫을 모아 출력 투영 → y",
               kv=dict(label="K · V cache [T × 512]", rows="T행", kv_split=("K 256", "V 256")),
               read_pill="연속 읽기 · T행 전부", cols_label="T열", kcol="T")
    qsa = dict(name="QSA", sub="Qwen3.8-Flash-Next · 4토큰 블록 512개를 선택함 · head 24개 · KV head 2개가 같이 씀", mode="block",
               q_dim="256", q_label="쿼리 q [12 × 256]", heads="12",
               out_label="출력 [12 × 256]", proj_label="KV head 2개 몫을 모아 출력 투영 → y",
               idx=dict(keys="색인 키", keys_shape="[T/4 × 128]", rows="T/4행", score="점수",
                        score_shape="[T/4]", topk="top-k 블록", topk_shape="[512]", q_note="색인 q 4",
                        read="연속 읽기 · T/4행"),
               kv=dict(label="K · V cache [T × 512]", rows="T행", kv_split=("K 256", "V 256")),
               sel_name="선택 블록 512개", sel_shape=[("[", MUTED, 400), ("2,051", TOK, 700), (" × 512]", MUTED, 400)],
               read_pill="토큰 단위 읽기 · 2,051행", cols_label="2,051열", kcol="2,051", dense_note="dense는 T열")
    matrix_fig("q01-matrix", "행렬로 본 attention 연산 — GQA (dense) · QSA",
               "층 1개 · decode 1스텝 · 쿼리 토큰 1개 · T = 지난 토큰 수 · KV head 1개 몫 · 블록 1개 = 4토큰 = 4칸 · 2,051 = 2,048 + 끝 3토큰",
               [gqa, qsa], added="QSA가 더한 단계")


def q02_bytes():
    ctxs = [(8192, "8K"), (32768, "32K"), (131072, "128K"), (262144, "256K"), (1048576, "1M")]

    def segs(t):
        return [(IDX_TOK / KV_TOK * 100, IDX), (SEL / t * 100, CMP)]

    bytes_bars("q02-read-bytes", "스텝마다 읽는 캐시 양 — 같은 문맥의 GQA (dense) = 100%",
               "Qwen3.8 · 층 1개 · decode 1스텝 · 쿼리 토큰 1개 · KV BF16 (토큰마다 2,048 B) · 색인 키 BF16 (토큰마다 64 B) · 요청 수가 달라도 비율은 같음",
               [(MEM, "GQA · KV 전부 (연속)"), (IDX, "QSA · 색인 키 (연속)"), (CMP, "QSA · 선택한 2,051토큰 (흩어 읽기)")],
               ctxs, "GQA", segs, h=560,
               note="SGLang 기본 경로는 선택한 KV를 한 번 더 복사해 읽음")


def q03_verdicts():
    verdict_cards("q03-added-ops", "GQA (dense) 대비 추가 연산 — 처리 방식",
                  "QSA 층 · decode 1스텝 · 기준: SGLang 9aa213f의 B200 기본 경로 · LMSYS 배포 설명",
                  [("추가 연산 1", "색인 키 압축", CVT, ["4토큰 평균 → 정규화", "→ 위치 회전"],
                    ["별도 커널 2개", "4토큰마다 1번"], "별도 비용 · 작음", CVT_L),
                   ("추가 연산 2", "색인 점수", IDX, ["색인 키 T/4줄", "전부 읽음 · 64 B/토큰"],
                    ["별도 커널 (TileLang)", "다른 stream과 겹침"], "숨기지 못함", CMP_L),
                   ("추가 연산 3", "top-k", IDX, ["점수 T/4개 중", "블록 512개"],
                    ["별도 커널", "512블록 이하면 생략"], "숨기지 못함", CMP_L),
                   ("추가 연산 4", "선택한 KV 복사", CMP, ["블록 → 토큰 2,051개", "새 버퍼에 복사"],
                    ["복사 뒤 dense 커널", "선택한 KV를 3번 다룸"], "숨기지 못함 · 3배", CMP_L),
                   ("줄인 것", "추측 토큰 (MTP)", MUTED, ["draft 단계도", "블록을 선택해야 함"],
                    ["앞에서 선택 결과를", "그대로 다시 씀"], "선택 단계 생략", IDX_L)])


def q04_time():
    c = ns(FLOP_T / B200["bf16"])
    rd = lambda b: ns(b / B200["bw"])
    rows = [("QSA (KV BF16)", f"토큰 1개 = {KV_TOK:,} B · q head 12개가 KV 1개를 같이 씀",
             [(c, CMP, "")], rd(KV_TOK), f"읽기 > 계산 ({rd(KV_TOK) / c:.0f}배)", "memory-bound · HBM 효율이 곧 속도", "hl"),
            ("QSA (KV FP8)", "토큰 1개 = 1,024 B",
             [(c, CMP, "")], rd(1024), f"읽기 > 계산 ({rd(1024) / c:.0f}배)", "읽는 양이 절반 → 빨라짐", "solid"),
            ("QSA (KV FP4)", "토큰 1개 = 576 B (값 + 16개마다 scale) · Blackwell 기본",
             [(c, CMP, "")], rd(576), f"읽기 > 계산 ({rd(576) / c:.0f}배)", "FP4에서도 memory-bound", "solid")]
    time_rows("q04-hbm", "토큰 1개를 처리하는 시간 — 계산과 읽기 중 긴 쪽이 속도를 정함",
              "B200 · 요청 1개 · 쿼리 토큰 1개 · KV head 2개 합계 · 계산: BF16 스펙 2,250 TFLOPS (실제는 더 김) · 읽기: HBM 스펙 8,000 GB/s",
              rows, 0.3, (0, 0.1, 0.2, 0.3),
              legend_items=[(CMP, "행렬곱 (BF16 스펙 기준)"), (MEM, "HBM 읽기")])


def q05_copy():
    rows = [("쿼리 256개 · 기본 경로", "선택한 KV를 새 버퍼에 복사 → dense 커널", [(262, CMP)], "262 µs", False),
            ("쿼리 256개 · 직접 읽기", "선택한 자리를 바로 읽음 (PR · 기본 아님)", [(91, MEM)], "91 µs", True),
            ("쿼리 256개 · 하한", "선택한 KV를 HBM에서 한 번 읽는 시간", [(84, GRAY_M)], "84 µs", False),
            ("쿼리 64개 · 기본 경로", "", [(70, CMP)], "70 µs", False),
            ("쿼리 64개 · 직접 읽기", "", [(32, MEM)], "32 µs", True),
            ("쿼리 64개 · 하한", "", [(21, GRAY_M)], "21 µs", False)]
    hbars("q05-copy", "선택한 KV를 읽는 방법에 따른 attention 시간 — 기본 경로는 하한의 약 3배",
          "B200 · QSA 층 1개 · TP8 (GPU 1장 = q head 3개 · KV head 1개) · KV BF16 · 문맥 32K · 2,051토큰 · SGLang PR #51976 실측",
          rows, 280, (0, 50, 100, 150, 200, 250), lambda t: f"{t} µs", lab_w=440, h_row=60,
          legend_items=[(CMP, "기본 경로 (복사 → dense)"), (MEM, "직접 읽기"), (GRAY_M, "HBM 읽기 하한")])


def q06_concurrency():
    b64 = 64 * SEL * 1024 / 32e-6 / 8e12 * 100
    b256 = 256 * SEL * 1024 / 91e-6 / 8e12 * 100
    rows = [("비교 · 연속 읽기", "H800 · FlashMLA dense 커널의 KV 읽기 · 개발사 공개 수치 3,000 GB/s", [(90, MEM)], "90%", False),
            ("비교 · 무작위 위치를 512 B씩", "A100 · GPU 전체가 최대한 많은 요청을 동시에 보냄 · 범위 64 GB 이하 (Walker 2024)", [(84, CVT)], "84%", False),
            ("MI355X · 쿼리 1개", "BF16 · 토큰마다 무작위 위치 · 0.22 TB/s · 동시 읽기 요청량이 적음", [(0.22 / 8 * 100, GRAY_M)], "3%", False),
            ("MI355X · 쿼리 128개", "BF16 · 같은 조건 · 6.27 TB/s", [(6.27 / 8 * 100, CVT)], "78%", True),
            ("MI355X · 쿼리 128개 · FP8", "읽기 단위 256 B · 읽는 양 절반 · 3.95 TB/s (시간은 20%만 줄어듦)", [(3.95 / 8 * 100, CVT)], "49%", False),
            ("B200 · 쿼리 64개", "BF16 · 직접 읽기 · 4.2 TB/s (환산)", [(b64, CVT)], f"{b64:.0f}%", False),
            ("B200 · 쿼리 256개", "BF16 · 직접 읽기 · 5.9 TB/s (환산)", [(b256, CVT)], f"{b256:.0f}%", True)]
    hbars("q06-concurrency", "QSA가 선택한 KV를 읽을 때의 HBM 효율 — 공개 실측과 비교",
          "막대 = 그 GPU의 HBM 스펙 대비 실제 읽기 속도 · QSA 읽기 단위 = 토큰 1개 · KV head 1개의 K 또는 V (BF16 512 B) · 2,051토큰 · 두 GPU 모두 HBM 스펙 8 TB/s",
          rows, 100, (0, 25, 50, 75, 100), lambda t: f"{t}%", lab_w=560, h_row=64,
          legend_items=[(MEM, "연속 읽기 (비교)"), (CVT, "흩어 읽기"), (GRAY_M, "흩어 읽기 · 동시 읽기 요청량이 적음")])


EFF_Q = {1: 0.03, 64: 0.53}               # 쿼리 수별 흩어 읽기 HBM 효율 (MI355X 쿼리 1개 · B200 쿼리 64개 공개 실측)


def qsa_dense(t, b):
    """GQA dense (같은 차원 · KV BF16): KV 전부를 연속으로 읽음 · memory-bound."""
    return b * seq_us(t * KV_TOK)


def qsa_sparse(t, b, copy=1.0):
    att = copy * b * seq_us(SEL * KV_TOK, EFF_Q[b])  # 직접 읽기 · copy = 기본 경로(복사)일 때 배수
    idx = b * seq_us(t * IDX_TOK)
    tk = topk_rows_us(b, t / 4, 512)
    return [(att, CMP), (idx, IDX), (tk, TOPK_COL)]


def q07_latency():
    ctxs = [8192, 32768, 131072, 1048576]

    def foot(b):
        be = breakeven(lambda t: qsa_dense(t, b), lambda t: qsa_sparse(t, b))
        return f"손익 분기: 약 {be_lab(be)}토큰 (선택한 KV를 읽는 HBM 효율 {EFF_Q[b] * 100:.0f}%)"

    latency_fig("q07-latency", "GQA (dense) 대비 QSA 층 시간 — 요청 64개는 약 3.5K부터, 요청 1개는 약 200K부터 빠름",
                "B200 · decode 1스텝 · 층 1개 · 요청마다 쿼리 1개 · KV BF16 · 직접 읽기 · 선택한 KV 효율 = 쿼리 수별 실측 · top-k = B200 실측 직선 · 추정",
                [(f"요청 {b}개", foot(b), (lambda b: lambda t: (qsa_dense(t, b), [("", qsa_sparse(t, b))]))(b))
                 for b in (1, 64)], ctxs)


ALL = [q01_matrix, q02_bytes, q03_verdicts, q04_time, q05_copy, q06_concurrency, q07_latency]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(w in fn.__name__ for w in want):
            fn()
