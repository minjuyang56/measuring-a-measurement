r"""표 1 '모델 평균' 열의 출처를 로그에서 직접 재계산한다 (GPU 0 · 비용 0).

왜 필요한가. 표 1 은 세 행의 마지막 칸을 **모델별 AUC 의 산술평균**으로 정의한다.
그런데 근거 로그들은 집계를 **셋** 적는다:
  (ㄱ) 풀링   — 모델별 폴드밖 점수를 (모델,문제) 행으로 모아 AUC 한 번
  (ㄴ) 점수평균 — 세 모델 점수를 평균한 1차원으로 AUC 한 번  <- org_train 로그가 '모델평균' 이라 부른다
  (ㄷ) 모델별 AUC 의 산술평균                                 <- 표 1 이 쓰는 값
#ORG-TRAIN 행에서 (ㄱ) 과 (ㄷ) 가 소수 셋째 자리까지 같아지므로 어느 쪽을 적었는지
사람이 구분할 수 없다. 그 혼동이 리뷰어 지적의 내용이었고, 이 스크립트가 그 칸의 출처다.

숫자 검증기(`report_numbers_check.py`)는 문자열 일치만 보므로 이런 파생값을 보증하지
못한다 — 실제로 0.5727 이 무관한 Olmo 엔트로피 JSON 에 우연히 들어 있어 '확인됨' 으로
찍혔다. 그래서 파생값을 여기서 다시 계산해 로그로 남긴다. 추정은 하지 않는다:
파싱에 실패하거나 로그가 같이 적은 값과 어긋나면 **멈춘다**.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
OUT = RES / "table1_aggregates.txt"

NUM = r"([01]\.\d+)"
TOL = 5e-4


def read(name: str) -> str:
    p = RES / name
    if not p.exists():
        raise SystemExit("없는 로그: %s" % p)
    return p.read_text(encoding="utf-8", errors="replace")


def mean(v: list[float]) -> float:
    return sum(v) / len(v)


def sections(text: str) -> list[str]:
    """'## ' 로 시작하는 절 단위로 쪼갠다 (머리말은 버린다)."""
    return ["## " + s for s in text.split("## ")[1:]]


def pick(text: str, model_keys: list[str], pat: str) -> list[float]:
    """모델 키가 머리글에 있는 절에서 pat 의 첫 수를 뽑는다."""
    out = []
    for key in model_keys:
        hit = None
        for sec in sections(text):
            head = sec.splitlines()[0]
            if key in head:
                g = re.search(pat, sec)
                if g:
                    hit = float(g.group(1))
                break
        if hit is None:
            raise SystemExit("AUC 를 못 찾았다: %s (패턴 %s)" % (key, pat))
        out.append(hit)
    return out


def check(label: str, got: float, logged: float) -> str:
    ok = abs(got - logged) < TOL
    if not ok:
        raise SystemExit("%s: 재계산 %.4f vs 로그 %.4f — 어긋난다" % (label, got, logged))
    return "일치"


def main() -> int:
    L: list[str] = []
    w = L.append
    w("표 1 '모델 평균' 열 — 근거 로그에서 재계산 (문자열 파싱 · 추정 없음)")
    w("정의: 그 열은 **모델별 AUC 세 개의 산술평균**이다. 다른 집계와 섞지 않는다.")
    w("")

    # ---------------- 1행: 자체 k=8 (층 정합) ----------------
    t1 = read("cr_layer_matched.txt")
    keys1 = ["Skywork", "Olmo", "DeepSeek"]
    fixed = pick(t1, keys1, r"L/2 고정\s*AUC \*\*" + NUM)
    cv = pick(t1, keys1, r"4후보 내부CV\s*AUC \*\*" + NUM)
    g = re.search(r"모델평균 — 층 4후보 \*\*" + NUM + r"\*\*\s*vs\s*층 L/2 고정 \*\*" + NUM, t1)
    if not g:
        raise SystemExit("cr_layer_matched.txt 의 모델평균 줄을 못 찾았다")
    log_cv, log_fixed = float(g.group(1)), float(g.group(2))
    w("[1행] ours, k=8   (cr_layer_matched.txt)")
    w("  층 L/2 고정  모델별 %s -> 평균 %.4f  (로그 %.3f · %s)"
      % (" / ".join("%.3f" % v for v in fixed), mean(fixed), log_fixed,
         check("1행 L/2", mean(fixed), log_fixed)))
    w("  층 4후보 CV  모델별 %s -> 평균 %.4f  (로그 %.3f · %s)"
      % (" / ".join("%.3f" % v for v in cv), mean(cv), log_cv,
         check("1행 4후보", mean(cv), log_cv)))
    w("  -> 표 1 은 L/2 정합판 %.3f 를 쓰고 4후보 %.3f 를 캡션에 같이 적는다"
      % (round(mean(fixed), 3), round(mean(cv), 3)))
    w("")

    # ---------------- 2행: organisers, transfer ----------------
    t2 = read("org_sub2048_transfer.txt")
    keys2 = ["Skywork-OR1-Math-7B", "Olmo-3-7B-Think", "DeepSeek-R1-0528-Qwen3-8B"]
    per2 = pick(t2, keys2, r"\*\*AUC " + NUM)
    g2 = re.search(r"모델평균 AUC \*\*" + NUM, t2)
    if not g2:
        raise SystemExit("org_sub2048_transfer.txt 의 모델평균 줄을 못 찾았다")
    w("[2행] organisers, transfer   (org_sub2048_transfer.txt)")
    w("  모델별 %s -> 평균 %.4f  (로그 %.3f · %s)"
      % (" / ".join("%.3f" % v for v in per2), mean(per2), float(g2.group(1)),
         check("2행", mean(per2), float(g2.group(1)))))
    w("  이 로그의 '모델평균' 은 (ㄷ) 와 같은 정의다.")
    w("")

    # ---------------- 3행: organisers, direct training ----------------
    t3 = read("org_train_report.txt")
    per3 = []
    for key in ["Skywork-OR1-Math-7B", "Olmo-3-7B-Think", "DeepSeek-R1-0528-Qwen3"]:
        g3 = re.search(r"A 프로브 · " + re.escape(key) + r"[^\n]*?" + NUM, t3)
        if not g3:
            raise SystemExit("org_train_report.txt 에서 %s 행을 못 찾았다" % key)
        per3.append(float(g3.group(1)))
    pool = re.search(r"풀링 99행\s*" + NUM, t3)
    savg = re.search(r"모델평균 33행\s*" + NUM, t3)
    if not (pool and savg):
        raise SystemExit("org_train_report.txt 의 풀링/점수평균 줄을 못 찾았다")
    m3, p3, s3 = mean(per3), float(pool.group(1)), float(savg.group(1))
    w("[3행] organisers, direct training   (org_train_report.txt)")
    w("  모델별 %s" % " / ".join("%.3f" % v for v in per3))
    w("  (ㄷ) 모델별 AUC 평균   %.4f  -> 표 1 에 %.3f" % (m3, round(m3, 3)))
    w("  (ㄱ) 풀링 99행         %.3f  <- 표 2 P2 가 적는 값 (주지표)" % p3)
    w("  (ㄴ) 점수평균 33행     %.3f  <- 로그가 '모델평균' 이라 부르지만 (ㄷ) 가 아니다" % s3)
    w("  (ㄷ)-(ㄱ) = %+.4f  -> 소수 셋째 자리까지 %s"
      % (m3 - p3, "같다 (표 1 캡션에 명시)" if abs(m3 - p3) < TOL else "다르다"))
    w("  (ㄷ)-(ㄴ) = %+.4f  -> 서로 다른 통계임을 수치로 확인" % (m3 - s3))
    w("")
    w("한계: 로그의 '모델별 AUC' 세 수를 읽어 평균만 다시 낸다.")
    w("      그 세 수의 타당성은 각 실험의 사전등록 1회 실행이 보증한다.")

    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print("\n저장 %s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
