r"""revision_log.md §16 — 최종 수정 1~5 기록."""
from __future__ import annotations

import sys
from pathlib import Path

LOG = Path(__file__).resolve().parents[1] / "revision_log.md"

SEC = """

## §16 최종 수정 — 셔플 민감도, 배제 표현, 그리고 **사전등록을 거꾸로 적고 있었다** (2026-11-29)

### 1. 셔플 검정 민감도 — 폴드를 순열마다 다시 만들어도 결론이 같다
`analysis/cr_meanauc_null_refit.py` 신규 · `experiments/results/cr_meanauc_null_refit.txt` ·
CPU 1000회 · GPU 0. §15 의 널은 폴드를 **참 라벨로 층화해 한 번 고정**했고, 그 조건 때문에
섞은 라벨에서 내부 훈련분이 퇴화했다(Skywork 524/1000 · DeepSeek 965/1000 · Olmo 0/1000).
이 판은 회차마다 **`yp` 자신으로 층화한 폴드**를 새로 만들고 표준화·PCA 도 그 훈련분으로
다시 적합한다 → **퇴화가 구조적으로 사라진다**(층화가 각 폴드에 두 클래스를 보장한다).

| 지표 | 관측 | 폴드 고정 95%선 | **폴드 재생성 95%선** | 단측 p |
|---|---:|---:|---:|---:|
| 모델평균 AUC | 0.850 | 0.648 | **0.674** | 0.001 (불변) |
| 길이잔차 | 0.785 | 0.632 | **0.657** | 0.002 (불변) |
모델별 재생성 널: Skywork [0.18, 0.88] ▲ · Olmo [0.23, 0.78] · DeepSeek [0.14, 0.94].

**널이 조금 넓어졌다**(내가 §15 에서 '퇴화가 널을 깎을지 모른다' 고 적은 방향과 같은 부호이고,
크기는 0.026·0.025 로 작다). **판정은 바뀌지 않는다.** 그래서 지시의 두 갈래 중 '비슷하면
Supporting detail 에 한 문장' 쪽을 택했고, 조건부 문구("under our permutation procedure with
folds held fixed")는 **붙이지 않았다** — 조건이 결과를 바꾸지 않는다는 것을 쟀기 때문이다.
**DeepSeek 정상 섞기 35회차 한계는 지시대로 그대로 적었다**: 새 문장 끝에
"That is a sensitivity check, not a replacement for the count above: DeepSeek still contributes
only 3 spurious problems, and the fixed-fold comparison it supports rests on 35 clean draws."

### 2. 배제 표현 세 곳을 초록·결론과 같은 강도로
| 위치 | 이전 | 이후 |
|---|---|---|
| §1 Claims 2 제목 | "The classifier and the label rule **are excluded as causes**." | "**Changing the classifier does not close the gap, and our decision thresholds match the organisers'.**" |
| §3 소제목 | "It is **neither** the classifier **nor** the label rule." | "**Changing the classifier does not close the gap, and the thresholds match theirs.**" |
| Limitations | "**What we do exclude, by direct measurement, is** the classifier and the decision rule." | "**What direct measurement does support is narrower**: changing the classifier does not close the gap, and our decision thresholds match the organisers' on all 82 public rows." |
이유: 다섯 분류기의 폭(0.232)이 **행 재추출 폭(0.49~0.76)보다 작다** — 그 비교로는 '원인에서
배제' 를 주장할 수 없고, 말할 수 있는 것은 '바꿔도 격차가 닫히지 않는다' 까지다.

### 3. "by construction" 두 곳을 관찰 서술로
| 위치 | 이전 | 이후 |
|---|---|---|
| §2 | "so a model×problem interaction **is absent by construction**" | "**is not observable in the public data**" |
| Limitations | "The model×problem component is **unmeasurable on the public training set by construction**, since all 11 problems appearing for more than one model carry identical labels." | "**is not observable in the public training data**: all 11 problems that appear under two or more models carry the same label." |
**Supporting detail 의 "narrower ... by construction" 은 건드리지 않았다**(지시대로 — 독립 추출
셋의 평균이 분산 1/3 이라는 것은 수학적 사실이다).

### 4. 창 2048 — **논문이 사전등록을 거꾸로 적고 있었다**
커밋 순서로 확인했다(회상이 아니다):
| 커밋 | 시각 | 내용 |
|---|---|---|
| `bb668aa` | 10-11 10:48 | **#GEN-PROBE 사전등록(생성 전)** — "풀링 = 풀이 토큰 **앞 512개** 평균" · "**민감도: 앞 256 · 앞 2048**" |
| `ca8420a` | 10-11 15:54 | 결과: **주창 512 미입증**(모델평균 0.619 < null 상단 0.73) |
| `ed32705` | 10-12 10:53 | `#SUB-GEN2048` — **창 2048** 로 제출물 작성 |
즉 **2048 은 사전등록에서 민감도였고, 주창 512 가 통과하지 못한 뒤에 간판이 됐다.**
그런데 §2 는 그 순서를 **뒤집어** 적고 있었다:
> 이전: "**$W{=}2048$ is reported here; 256 and 512 were pre-registered sensitivities.**"
> 이후: "**$W{=}512$ was the pre-registered primary window and 256 and 2048 its sensitivities;
> $W{=}512$ did not clear its null (model mean $0.619$, Table~\\ref{tab:negatives}), so the
> $W{=}2048$ reported here is an exploratory choice made after seeing all three windows.**"
**이것은 사실 오류였고 표 1 의 프로브 세 행 전부가 그 창에서 나온다** — 그래서 §2 에서
한 번 밝히면 표 1·3절·Supporting detail 이 전부 그 단서 아래 읽힌다. 0.619 는 이미
부록 B(negatives) 표에 들어 있어 새 숫자가 아니다.

### 5. 응답 노트 (4,998자 / 한도 5,000)
새 문단 하나 — "**W=2048 is exploratory — my §2 had it backwards**" (사전등록 주창이 512 였고
통과하지 못했다는 사실 + 커밋 시각 셋) · A1 문단에 폴드 재생성 결과(0.648→0.674 ·
0.632→0.657 · p 불변 · 35회차 한계)를 넣었다. 머리말에 "**one mis-stated pre-registration**" 을
추가해 철회를 먼저 알린다. 자리는 수치 없는 수식어 20여 곳에서 만들었다 — **리뷰어가 요구한
수는 하나도 빼지 않았다.**

### 검증 (전부 실측)
쪽수 계산 구역 **6쪽** · 전체 PDF 16쪽 · 오류 0 · 미정의 참조 0 · `\\TODO` 0 · 요약 **200단어** ·
숫자 **192/192 확인 · 미확인 0** · 조판 손상 0건 · Overfull 1건(부록) · 재현성 **62/62** ·
응답 노트 4,998자.
"""


def main() -> int:
    t = LOG.read_text(encoding="utf-8")
    if "## §16" in t:
        print("이미 있다 (멱등)")
        return 0
    LOG.write_text(t.rstrip("\n") + SEC, encoding="utf-8")
    print("OK   §16 추가")
    return 0


if __name__ == "__main__":
    sys.exit(main())
