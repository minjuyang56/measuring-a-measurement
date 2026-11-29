r"""민감도 — **순열마다 폴드를 새로 만드는** 널 (최종 감사 1번).

왜. `cr_meanauc_null.py` 의 널은 폴드를 **참 라벨로 층화해 한 번 고정**하고 재사용한다
(`probe_final_eval.make_plan`). 그래서 섞은 라벨에서 내부 훈련분이 한 클래스로 퇴화하고
(Skywork 524/1000 · DeepSeek 965/1000), 그 회차는 C 가 기본값으로 떨어지거나 폴드 점수가
0 이 된다. 꼬리는 깎이지 않는다는 것을 이미 쟀지만, **설계를 바꿔 다시 재는 것이 더 센 확인**이다.

이 판에서는 회차마다 `yp` **자신으로 층화한 문제 단위 폴드**를 새로 만들고 표준화·PCA 도
그 폴드의 훈련분으로 다시 적합한다 → 퇴화가 구조적으로 사라진다(층화가 각 폴드에 두 클래스를
보장한다). 관측 통계량은 그대로다(참 라벨로 층화한 폴드) — 두 경우 모두 '쓰는 라벨로 층화한
폴드' 라는 같은 대우를 받으므로 비교가 대칭이다.

바꾸지 않는 것: 순열 수열(`_perm_list`, 시드 고정) · 층 L/2 · PCA 24 · C 격자 · 폴드 수 5 ·
class_weight · 길이잔차 병기. **원본 로그·결과 파일은 건드리지 않는다.**
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from probe_final_eval import (  # noqa: E402
    _perm_list, auc_of, make_plan, nested_scores, resid,
)
from sklearn.metrics import roc_auc_score  # noqa: E402

P = ROOT / "experiments" / "results" / "probe"
OUT = ROOT / "experiments" / "results" / "cr_meanauc_null_refit.txt"

MODELS = [
    ("Skywork", "Skywork-OR1-Math-7B_gen2048.npz", 30, 0.990, 14),
    ("Olmo", "Olmo-3-7B-Think_gen2048.npz", 31, 0.686, 16),
    ("DeepSeek", "DeepSeek-R1-0528-Qwen3-8B_gen2048_supp.npz", 32, 0.874, 18),
]

LINES: list[str] = []


def say(s: str = "") -> None:
    LINES.append(s)
    print(s)


def _one(yp, X, mid, logw, folds, seed):
    """회차 하나 — **폴드를 yp 로 층화해 새로 만든다**(여기가 고정판과 다른 유일한 곳)."""
    plan = make_plan({mid: X}, yp, [mid], folds, seed)
    if plan is None:
        return None
    sp, _ = nested_scores(yp, [mid], plan)
    return roc_auc_score(yp, sp), roc_auc_score(yp, resid(sp, logw))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--perms", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()

    say("# 민감도 — 순열마다 폴드를 새로 만드는 널 (최종 감사 1번)")
    say("=" * 96)
    say("고정판(cr_meanauc_null.txt)과 **폴드 재생성만** 다르다. 순열 수열·층·PCA·C 격자는 같다.")
    say("null %d회 · 폴드는 매 회차 yp 로 층화 · 표준화·PCA 도 그 폴드 훈련분으로 재적합." % a.perms)
    say("")

    per_auc, per_res, aucs, resids = [], [], [], []
    for alias, fname, n_exp, auc_exp, mid in MODELS:
        z = np.load(P / fname, allow_pickle=True)
        k8 = np.asarray(z["gen_k"], int) == 8
        y = np.asarray(z["y"], int)[k8]
        words = np.asarray(z["words"], float)[k8]
        X = z["h%d" % mid][k8]
        if len(y) != n_exp:
            raise SystemExit("%s 행 수 %d != %d" % (alias, len(y), n_exp))
        lw = np.log(np.maximum(1.0, words))

        #  관측값은 고정판과 같아야 한다(참 라벨 층화 폴드) — 게이트
        plan0 = make_plan({mid: X}, y, [mid], 5, 0)
        s, _ = nested_scores(y, [mid], plan0)
        auc, ra = float(auc_of(y, s)), float(auc_of(y, resid(s, lw)))
        if abs(auc - auc_exp) >= 5e-4:
            raise SystemExit("게이트 실패 %s: %.4f vs 로그 %.3f" % (alias, auc, auc_exp))

        yps = _perm_list(y, a.perms)
        if a.jobs and a.jobs != 1:
            from joblib import Parallel, delayed
            res = Parallel(n_jobs=a.jobs, prefer="processes")(
                delayed(_one)(yp, X, mid, lw, 5, 0) for yp in yps)
        else:
            res = [_one(yp, X, mid, lw, 5, 0) for yp in yps]
        res = [r for r in res if r is not None]
        nl = np.array([r[0] for r in res], float)
        nlr = np.array([r[1] for r in res], float)

        lo, hi = float(np.percentile(nl, 2.5)), float(np.percentile(nl, 97.5))
        say("## %s · n %d (robust %d / spurious %d) · 층 %d · 유효 회차 %d"
            % (alias, len(y), int(y.sum()), int((1 - y).sum()), mid, len(nl)))
        say("   AUC **%.3f** · 폴드 재생성 널 95%% [%.2f, %.2f]%s" % (auc, lo, hi, " ▲" if auc > hi else ""))
        say("   길이잔차 %.3f · 널 [%.2f, %.2f]"
            % (ra, float(np.percentile(nlr, 2.5)), float(np.percentile(nlr, 97.5))))
        say("")
        per_auc.append(nl); per_res.append(nlr); aucs.append(auc); resids.append(ra)

    m = min(len(x) for x in per_auc)
    A = np.vstack([x[:m] for x in per_auc])
    R = np.vstack([x[:m] for x in per_res])
    obs, obs_r = float(np.mean(aucs)), float(np.mean(resids))
    dA, dR = A.mean(0), R.mean(0)

    say("=" * 96)
    say("## 모델평균의 널 — 폴드 재생성 · 공통 회차 %d" % m)
    say("")
    say("| 지표 | 관측 | 95%ile | 97.5%ile | 단측 p | (고정판 95%ile) |")
    say("|---|---:|---:|---:|---:|---:|")
    for lab, o, d, fixed in (("AUC", obs, dA, 0.648), ("길이잔차", obs_r, dR, 0.632)):
        p95 = float(np.percentile(d, 95))
        pv = float((np.sum(d >= o) + 1) / (len(d) + 1))
        say("| %s | %.3f | **%.3f** | %.3f | **%.3f** | %.3f |"
            % (lab, o, p95, float(np.percentile(d, 97.5)), pv, fixed))
    say("")
    say("## 읽는 법")
    say("* 폴드를 회차마다 yp 로 층화해 다시 만들면 퇴화가 구조적으로 사라진다. 그래서 이 판은")
    say("  '폴드 고정' 이라는 조건을 뺀 결과다 — 두 판이 비슷하면 그 조건에 의존하지 않는다는 뜻이다.")
    say("* 남는 한계는 그대로다: DeepSeek 는 32문제 중 spurious 가 3건뿐이라 널이 넓고,")
    say("  고정판에서 **퇴화 없는 정상 회차가 35개뿐**이었다. 이 판은 그 비교를 대체하지 않는다.")

    OUT.write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print("\n저장 %s" % OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
