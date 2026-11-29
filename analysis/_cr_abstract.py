r"""초록 재작성 (EJxd/jEia 가독성 지적 — 수정 목록 8번).

고치는 것 넷:
  1. 내부 모순 — 2문장("통과한 규칙 하나가 있다")과 끝 문장("아무것도 null 을 못 넘는다")이
     충돌했다. 표 2 에서 H3·H4·H5(자연종료)가 실제로 null 을 넘는다. 정확한 서술은
     **"사전등록한 것 중엔 없다"** 이고, 넘는 행은 탐색이며 그 설정이 최종셋 예산 밖이다.
  2. 숫자 과밀 — 15개 이상 -> 핵심만.
  3. 정의 없는 용어 — max_drop · k=8 · '24 -> 0' · shuffle-null 폭 0.41 을 빼거나 풀어 쓴다.
  4. 흐름 — 문제 -> 방법 -> 결과 -> 원인 후보 -> 의미.

지키는 것 둘 (리뷰어 요구라 양보하지 않는다):
  * EJxd (1): 원인을 단정하지 않고 '유력한 후보' 로 둔다.
  * EJxd (2): 재실행 일치율을 **분모와 함께**, 그리고 **같은 설정 / 설정 바뀜을 구분**해 적는다.

주의: LaTeX 마커를 정규식으로 찾지 않는다 — `\end` 의 `\e` 가 정규식 이스케이프와 충돌해
한 번 죽었다. 문자열 탐색만 쓴다.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

TEX = Path(__file__).resolve().parents[1] / "reports" / "aimo_interp_report.tex"
BS = chr(92)
BEG = BS + "begin{abstract}"
END = BS + "end{abstract}"

NEW = r"""We tried to predict, from a model's internal states, whether a correct answer to an olympiad
problem survives answer-preserving edits, pre-registering more than twenty hypotheses and running
each once.

A mid-generation probe reaches AUC $0.850$ on 93 labels we generated ourselves and
$0.573$--$0.610$ on theirs, same features and protocol --- both inside their shuffle
nulls. On their 33 problems nothing we pre-registered clears its own shuffle null,
problem length included, and the constant ``all robust'' predictor is above most of our methods;
the one rule that does clear is exploratory and needs a budget the final set cannot buy.

The gap is not the classifier (five variants; \emph{fewer} learned parameters score worse) nor the
labelling rule (our thresholds reproduce theirs on all 82 public rows). The leading candidate we
can measure is \textbf{label resolution}: our labels average 8 samples per problem against roughly
100 for theirs, and re-runs at identical settings agree on $16/17$ problems at 8 samples but
$14/19$ at 4, and on about two thirds when a setting also changed.

At this scale even a planted $20\sigma$ signal reaches only $0.53 \pm 0.09$. Report the
resolution and re-run agreement of self-generated labels beside any probe score from them."""


def words(s: str) -> int:
    s = re.sub(BS + r"[a-zA-Z]+\*?", " ", s)
    s = re.sub(r"[{}$~" + BS + BS + r"]", " ", s)
    return len([w for w in s.split() if any(c.isalnum() for c in w)])


def main() -> int:
    t = TEX.read_text(encoding="utf-8")
    i, j = t.find(BEG), t.find(END)
    if i < 0 or j < 0 or j <= i:
        raise SystemExit("초록 블록을 못 찾았다")
    old = t[i + len(BEG):j].strip("\n")
    if old.strip() == NEW.strip():
        print("이미 적용돼 있다 (멱등)")
        return 0
    print("옛 초록 %d 단어 -> 새 초록 %d 단어" % (words(old), words(NEW)))
    TEX.write_text(t[:i + len(BEG)] + "\n" + NEW + "\n" + t[j:], encoding="utf-8")
    print("교체 완료")
    return 0


if __name__ == "__main__":
    sys.exit(main())
